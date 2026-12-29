"""T21 多 worker 并发压测：同一份 EdgeDeck，对比 EDGE_WORKERS=1/2/4 在 4 条同前缀长任务下的墙钟与延迟。

脚本自带服务生命周期：逐个拉起 `python -m edge_deck.server`（每个 worker 数一次），提交 4 条同 system 前缀任务，
回收任务池指标后关闭。结果：results/bench_workers_<backend>.json

运行：.venv\\Scripts\\python.exe scripts\\bench_workers.py --backend gpu --workers 1,2,4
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
SYSTEM = (
    "你是本地桌面 Agent 系统，回答必须简洁，不超过三句话。以下是值班手册知识库："
    "ALM-2003 值班手册：P1 告警 5 分钟内响应，P2 告警 30 分钟内响应，P3 告警 4 小时内响应；"
    "所有发布必须走灰度流程，先放量 10% 观察 15 分钟，指标无异常后再逐步放量到 50% 和 100%；"
    "数据库变更需要 DBA 审批并准备回滚脚本；超过 300 字的长工单必须拆成子任务并指派负责人；"
    "值班交接需记录未闭环事项、当前告警与变更窗口；周五晚 20:00 后禁止非紧急发布；"
    "缓存清理、日志轮转、证书续期每月由平台组统一执行并留档。"
)
PROMPTS = [
    "P1 告警多久响应？",
    "发布灰度的观察时长是多少？",
    "长工单怎么处理？",
    "周五晚上可以发布吗？",
]


def http_json(url: str, obj: dict | None = None, timeout: float = 30):
    data = None if obj is None else json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"},
                                 method="GET" if obj is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 90):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            s = http_json(f"http://127.0.0.1:{port}/api/stats", timeout=2)
            if s.get("backend"):
                return round(time.perf_counter() - t0, 2)
        except Exception:  # noqa: BLE001
            time.sleep(0.4)
    raise TimeoutError("server not ready")


def run_one(workers: int, backend: str, port: int):
    env = os.environ.copy()
    env.update({"EDGE_BACKEND": backend, "EDGE_WORKERS": str(workers), "EDGE_PORT": str(port),
                "EDGE_ROUTE": "local", "PYTHONIOENCODING": "utf-8"})
    env.pop("EDGE_CLOUD_BASE_URL", None)
    t_start = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "edge_deck.server"], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        startup_s = wait_ready(port, proc)
        base = f"http://127.0.0.1:{port}"
        t0 = time.perf_counter()
        ids = []
        for i, p in enumerate(PROMPTS):
            r = http_json(f"{base}/api/tasks", {"system": SYSTEM, "prompt": p, "agent": f"agent-{i}", "title": p, "priority": 5})
            ids.append(r["tasks"][0]["id"])
        # 轮询直到全部 done/error
        while True:
            ts = http_json(f"{base}/api/tasks?limit=50")["tasks"]
            by_id = {t["id"]: t for t in ts}
            states = [by_id.get(i, {}).get("status") for i in ids]
            if all(s in ("done", "error", "cancelled") for s in states):
                break
            time.sleep(0.02)
        wall_s = round(time.perf_counter() - t0, 3)
        rows = [by_id[i] for i in ids]
        stats = http_json(f"{base}/api/stats")
        return {
            "workers": workers, "backend": backend, "startup_s": startup_s, "wall_s": wall_s,
            "avg_queue_wait_s": round(sum(r["queue_wait_s"] for r in rows) / len(rows), 3),
            "avg_runtime_s": round(sum(r["runtime_s"] for r in rows) / len(rows), 3),
            "avg_total_s": round(sum(r["queue_wait_s"] + r["runtime_s"] for r in rows) / len(rows), 3),
            "max_total_s": round(max(r["queue_wait_s"] + r["runtime_s"] for r in rows), 3),
            "states": dict((s, sum(1 for x in rows if x["status"] == s)) for s in set(r["status"] for r in rows)),
            "prefix_cache": stats.get("prefix_cache"), "tokens": stats.get("tokens"),
            "errors": stats.get("errors"),
            "rows": [{k: r.get(k) for k in ("id", "status", "queue_wait_s", "runtime_s")} for r in rows],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    ap.add_argument("--workers", default="1,2,4")
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()
    ns = [int(x) for x in args.workers.split(",")]
    results = []
    for w in ns:
        r = run_one(w, args.backend, args.port)
        results.append(r)
        print(json.dumps(r, ensure_ascii=False))
        time.sleep(0.5)
    summary = {f"w{r['workers']}": {"wall_s": r["wall_s"], "avg_total_s": r["avg_total_s"],
                                    "max_total_s": r["max_total_s"], "prefix_cache": r["prefix_cache"]} for r in results}
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": args.backend, "tasks": len(PROMPTS),
           "system_chars": len(SYSTEM), "results": results, "summary": summary}
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / f"bench_workers_{args.backend}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary", json.dumps(summary, ensure_ascii=False))
    print("saved:", f)


if __name__ == "__main__":
    main()