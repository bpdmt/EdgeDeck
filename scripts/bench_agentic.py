"""T29 Agentic 多轮评测基准：主 Agent 拆分 6 个子 Agent × 2 轮（共享 system+tools+KB 前缀），
对比「分段最长前缀缓存（T24）」与「整段前缀不做分段（每次完整 prefill）」的端到端墙钟与 prefill 成本。

脚本自带服务生命周期（每个模式独立拉起服务、缓存从零开始）：
  python scripts/bench_agentic.py --backend gpu   → results/bench_agentic.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SYSTEM = ("你是本地桌面 Agent 总控。负责把值班运维请求分派给子 Agent（检索/变更/审批/复盘），"
          "每个子 Agent 只回答分配给自己的问题，回答必须简洁、不超过两句话，并优先引用手册条目。")
TOOLS = ("工具定义：①kb_search(关键词)→返回手册片段；②ticket_create(标题,负责人,截止)→建工单；"
         "③gray_release(服务,比例)→灰度放量；④calendar_book(日期,时长)→预约变更窗口。需要时先调用工具再回答。")
KB_ONE = ("知识库 ALM-2003 值班手册：P1 告警 5 分钟内响应，P2 告警 30 分钟内响应，P3 告警 4 小时内响应；"
          "所有发布必须走灰度流程，先放量 10% 观察 15 分钟，指标无异常后再放量 50% 与 100%；"
          "数据库变更需要 DBA 审批并准备回滚脚本；超过 300 字的长工单必须拆成子任务并指派负责人；"
          "值班交接需记录未闭环事项、当前告警与变更窗口；周五晚 20:00 后禁止非紧急发布；"
          "缓存清理、日志轮转、证书续期每月由平台组统一执行并留档。")
KB = "\n".join(f"【手册副本 {i + 1}】{KB_ONE}" for i in range(3))

AGENTS = [
    ("retriever", "子 Agent-检索：只负责从手册找对应条目，回答一句、不超过 20 字。"),
    ("triager", "子 Agent-定级：只负责判断告警等级与响应时限，回答一句、不超过 20 字。"),
    ("change", "子 Agent-变更：只负责检查发布窗口与灰度观察时长，回答一句、不超过 20 字。"),
    ("dba", "子 Agent-DBA：只负责数据库变更审批与回滚要求，回答一句、不超过 20 字。"),
    ("ticket", "子 Agent-工单：只负责长工单拆子任务与指派负责人，回答一句、不超过 20 字。"),
    ("handover", "子 Agent-交接：只负责值班交接记录要素，回答一句、不超过 20 字。"),
]

QUESTIONS = {
    "retriever": ["P1 告警的响应时限是多少？", "缓存清理由谁负责、多久一次？"],
    "triager": ["P2 告警多久响应？", "P3 告警多久响应？"],
    "change": ["发布灰度先放量多少、观察多久？", "周五晚上能发布吗？"],
    "dba": ["数据库变更需要什么审批和准备？", "回滚脚本是必须的吗？"],
    "ticket": ["超过 300 字的工单怎么处理？", "子任务要指派给谁？"],
    "handover": ["值班交接要记录哪些内容？", "交接还需要记录当前告警吗？"],
}


def http_json(url: str, obj: dict | None = None, timeout: float = 120):
    data = None if obj is None else json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"},
                                 method="GET" if obj is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_ready(base: str, proc: subprocess.Popen, timeout: float = 120.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            if http_json(f"{base}/api/stats", timeout=2).get("backend"):
                return round(time.perf_counter() - t0, 2)
        except Exception:  # noqa: BLE001
            time.sleep(0.4)
    raise TimeoutError("server not ready")


def wait_deck(base: str, ids: list[str], timeout: float = 300.0) -> list[dict]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        ts = {t["id"]: t for t in http_json(f"{base}/api/tasks?limit=200")["tasks"]}
        cur = [ts.get(i, {"status": "missing"}) for i in ids]
        if all(t.get("status") in ("done", "error", "cancelled") for t in cur):
            return cur
        time.sleep(0.1)
    return cur


def build_waves(mode: str) -> list[dict]:
    """三波工作负载（真实 Agentic 编排顺序）：
      wave0：主 Agent 规划（前缀 [SYSTEM, TOOLS, KB]，把三段共享上下文预热进缓存）；
      wave1：6 个子 Agent 第 1 轮并发（前缀 = 共享三段 + 各自角色指令 → 期望命中 3/4 段）；
      wave2：6 个子 Agent 第 2 轮并发（前缀再追加第 1 轮问答历史 → 期望命中 4/5 段）。
    mode=whole 时把每条的 prefixes 拼成一个整段字符串（不做分段缓存，每条都是不同长前缀 → 每次完整 prefill）。
    """
    def pack(name: str, segs: list[str], prompt: str) -> dict:
        pre = ["\n\n".join(segs)] if mode == "whole" else segs
        return {"agent": name, "prefixes": pre, "prompt": prompt}

    base = [SYSTEM, TOOLS, KB]
    w0 = [pack("planner", base, "请把本次值班请求拆给检索、定级、变更、DBA、工单、交接 6 个子 Agent，只列名字。")]
    w1, w2 = [], []
    for agent, role in AGENTS:
        q1, q2 = QUESTIONS[agent]
        segs = base + [role]
        w1.append(pack(f"{agent}-r1", segs, f"【{agent} 第1轮】{q1}"))
        hist = f"对话历史：用户问「{q1}」；助手已答（略）。"
        w2.append(pack(f"{agent}-r2", segs + [hist], f"【{agent} 第2轮】{q2}"))
    return [{"wave": "planner", "reqs": w0}, {"wave": "turn1", "reqs": w1}, {"wave": "turn2", "reqs": w2}]


def run_mode(mode: str, backend: str, port: int) -> dict:
    env = os.environ.copy()
    env.update({"EDGE_BACKEND": backend, "EDGE_PORT": str(port), "EDGE_ROUTE": "local", "PYTHONIOENCODING": "utf-8"})
    env.pop("EDGE_CLOUD_BASE_URL", None)
    proc = subprocess.Popen([sys.executable, "-m", "edge_deck.server"], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        startup_s = wait_ready(base, proc)
        waves = build_waves(mode)
        per, wave_wall = [], {}
        t0 = time.perf_counter()
        for w in waves:
            tw = time.perf_counter()
            ids = []
            for r in w["reqs"]:
                resp = http_json(f"{base}/api/tasks", {"prefixes": r["prefixes"], "prompt": r["prompt"], "agent": r["agent"],
                                                       "title": r["agent"], "priority": 5})
                ids.append(resp["tasks"][0]["id"])
            snaps = wait_deck(base, ids)
            wave_wall[w["wave"]] = round(time.perf_counter() - tw, 3)
            for s in snaps:
                r = s.get("result") or {}
                per.append({
                    "wave": w["wave"], "id": s["id"], "agent": s.get("agent") or s["title"], "status": s["status"],
                    "prefix_cache_level": r.get("prefix_cache_level"), "prefix_segments_matched": r.get("prefix_segments_matched"),
                    "prefix_segments_total": r.get("prefix_segments_total"), "prefix_prefill_s": r.get("prefix_prefill_s"),
                    "queue_wait_s": s.get("queue_wait_s"), "runtime_s": s.get("runtime_s"),
                    "total_s": r.get("total_s"), "answer_chars": len(r.get("text") or ""),
                })
        wall_s = round(time.perf_counter() - t0, 3)
        stats = http_json(f"{base}/api/stats")
        levels = {}
        for p in per:
            levels[p["prefix_cache_level"]] = levels.get(p["prefix_cache_level"], 0) + 1
        return {
            "mode": mode, "startup_s": startup_s, "wall_s": wall_s, "wave_wall_s": wave_wall, "n": len(per),
            "ok": sum(1 for p in per if p["status"] == "done"), "errors": [p for p in per if p["status"] != "done"],
            "sum_prefix_prefill_s": round(sum(p["prefix_prefill_s"] or 0 for p in per), 3),
            "levels": levels,
            "prefix_cache": stats.get("prefix_cache"),
            "latency": stats.get("latency", {}).get("local"),
            "tokens": stats.get("tokens"),
            "per_request": per,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_name = args.out or f"bench_agentic_{args.backend}.json"
    RESULTS.mkdir(exist_ok=True)
    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": args.backend, "workload": {
        "agents": len(AGENTS), "turns_per_agent": 2, "requests": len(AGENTS) * 2 + 1,
        "waves": ["planner", "turn1(6 agents)", "turn2(6 agents)"],
        "system_chars": len(SYSTEM), "tools_chars": len(TOOLS), "kb_chars": len(KB)}}
    seg = run_mode("segmented", args.backend, args.port)
    whole = run_mode("whole", args.backend, args.port)
    report["segmented"] = seg
    report["whole"] = whole
    report["speedup_wall"] = round(whole["wall_s"] / max(1e-9, seg["wall_s"]), 2)
    report["prefill_saved_ratio"] = round(1 - seg["sum_prefix_prefill_s"] / max(1e-9, whole["sum_prefix_prefill_s"]), 3)
    report["pass"] = (seg["ok"] == seg["n"] and whole["ok"] == whole["n"]
                      and seg["levels"].get("partial", 0) == seg["n"] - 1)
    out = RESULTS / out_name
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("segmented", "whole")}, ensure_ascii=False, indent=2))
    for m in ("segmented", "whole"):
        r = report[m]
        print(m, "wall_s=", r["wall_s"], "sum_prefill_s=", r["sum_prefix_prefill_s"], "levels=", r["levels"],
              "p50/p95=", r["latency"]["total_ms"]["p50"], r["latency"]["total_ms"]["p95"], "ok=", r["ok"], "/", r["n"])


if __name__ == "__main__":
    main()
