"""把整组任务一次加入 EdgeDeck 任务池（POST /api/tasks count=N），通过 /api/tasks 回收排队/推理/前缀命中数据。

用法（先启动服务）：
    .venv\\Scripts\\python.exe scripts\\bench_pool.py --label cpu_long --chars 900 --tasks 4
    .venv\\Scripts\\python.exe scripts\\bench_pool.py --label gpu_long --chars 900 --tasks 4 --url http://127.0.0.1:8099
输出：results/bench_pool_<label>.json + 控制台 markdown 表
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KB = (
    "【内部知识库摘要】ALM-2003 值班手册：告警分三级，P1 需 5 分钟内响应并通知值班组长，P2 需 30 分钟内响应，P3 次日处理。"
    "发布检查清单：1）确认变更单已审批；2）灰度 10% 观察 15 分钟；3）核心指标错误率低于 0.5%；4）回滚脚本已演练。"
    "交接摘要模板：本班次处理告警数、未闭环事项、风险提示、下一班次重点关注。"
)
PROMPTS = [
    "按值班手册，P1 告警响应时限是多少？",
    "发布检查清单第 3 条是什么？",
    "交接摘要模板包含哪几项？",
    "P2 告警响应时限是多少？",
]


def post(url: str, obj: dict, timeout: int = 30) -> dict:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(url: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="cpu_long")
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--chars", type=int, default=900, help="目标 system 前缀长度（近似字符数）")
    ap.add_argument("--tasks", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    system = KB
    while len(system) < args.chars:
        system = system + KB
    system = system[: args.chars]
    prompts = (PROMPTS * 10)[: args.tasks]

    t_submit = time.perf_counter()
    payload = {"system": system, "prompt": prompts[0], "agent": "pool", "priority": 5, "count": args.tasks}
    # 每任务问题不同：先批量提交同题拿到 pool 排队，再逐个改 prompt 不可行；改为逐条提交以小间隔进入同一队列
    ids = []
    for i, p in enumerate(prompts):
        r = post(f"{args.url}/api/tasks", {"system": system, "prompt": p, "agent": f"pool-{i + 1}", "priority": 5, "count": 1})
        ids.append(r["tasks"][0]["id"])
    submit_s = round(time.perf_counter() - t_submit, 3)

    terminal = {"done", "error", "cancelled"}
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        t = get(f"{args.url}/api/tasks?limit=100")
        mine = [x for x in t["tasks"] if x["id"] in ids]
        if mine and all(x["status"] in terminal for x in mine):
            break
        time.sleep(0.3)
    wall_s = round(time.perf_counter() - t_submit, 3)

    rows = []
    for x in sorted(mine, key=lambda x: x["started_at"] or 0):
        res = x.get("result") or {}
        rows.append({
            "id": x["id"], "agent": x["agent"], "status": x["status"], "priority": x["priority"],
            "queue_wait_s": x.get("queue_wait_s"), "runtime_s": x.get("runtime_s"),
            "prefix_cache_hit": res.get("prefix_cache_hit"), "prefix_prefill_s": res.get("prefix_prefill_s"),
            "infer_s": res.get("infer_s"), "total_s": res.get("total_s"), "chars_out": len((res.get("text") or "")),
        })
    done = [r for r in rows if r["status"] == "done"]
    n = max(1, len(done))
    stats = get(f"{args.url}/api/stats")
    summary = {
        "label": args.label, "url": args.url, "system_chars": len(system), "tasks": args.tasks,
        "submit_s": submit_s, "wall_s": wall_s,
        "avg_queue_wait_s": round(sum(r["queue_wait_s"] for r in done) / n, 3),
        "avg_infer_s": round(sum(r["infer_s"] for r in done) / n, 3),
        "avg_total_s": round(sum(r["total_s"] for r in done) / n, 3),
        "prefix_hits": sum(1 for r in done if r["prefix_cache_hit"]),
        "prefix_misses": sum(1 for r in done if r["prefix_cache_hit"] is False),
        "backend": stats.get("backend"), "workers": stats.get("workers"),
        "rows": rows, "stats_pool": stats.get("pool"), "prefix_cache": stats.get("prefix_cache"),
    }
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"bench_pool_{args.label}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[{args.label}] backend={summary['backend']} system_chars={len(system)} tasks={args.tasks} wall_s={wall_s}")
    print("| ID | Agent | 状态 | 排队(s) | 推理(s) | 合计(s) | 前缀命中 | 前缀prefill(s) | 输出字数 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['id']} | {r['agent']} | {r['status']} | {r['queue_wait_s']} | {r['infer_s']} | {r['total_s']} | {r['prefix_cache_hit']} | {r['prefix_prefill_s']} | {r['chars_out']} |")
    print(f"AVG: wait={summary['avg_queue_wait_s']}s infer={summary['avg_infer_s']}s total={summary['avg_total_s']}s hits={summary['prefix_hits']} misses={summary['prefix_misses']}")
    print("saved:", out)


if __name__ == "__main__":
    main()