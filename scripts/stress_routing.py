"""T19 端云协同压测：并发溢出、云端超时/500 回退、auto vs local 吞吐对比。

前置：mock_cloud.py 监听 9999；EdgeDeck 监听 8099 且
EDGE_CLOUD_BASE_URL=http://127.0.0.1:9999/v1、EDGE_CLOUD_TIMEOUT_S=1.5、EDGE_ROUTE=auto、
EDGE_ROUTE_QUEUE_THRESHOLD=2、EDGE_CLOUD_FALLBACK=1、EDGE_BACKEND=gpu。

运行：.venv\\Scripts\\python.exe scripts\\stress_routing.py
输出：results/stress_routing.json
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8099"
SYSTEM = "你是本地桌面 Agent 系统。回答必须简洁，一句话以内。"


def post(path: str, obj: dict, timeout: int = 120) -> dict:
    d = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{URL}{path}", data=d, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str) -> dict:
    with urllib.request.urlopen(f"{URL}{path}", timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def burst(n: int, route: str, tag: str) -> dict:
    res, errs = [], []

    def go(i):
        try:
            res.append(post("/api/chat", {"system": SYSTEM, "prompt": f"{tag} 第{i}题：说明任务池。", "agent": f"{tag}-{i}", "route": route}))
        except Exception as e:  # noqa: BLE001
            errs.append(f"{type(e).__name__}: {e}")

    t0 = time.perf_counter()
    ths = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    wall = round(time.perf_counter() - t0, 3)
    providers = {}
    for r in res:
        providers[r.get("provider")] = providers.get(r.get("provider"), 0) + 1
    return {"n": n, "route": route, "wall_s": wall, "errors": errs, "providers": providers,
            "ok": len(res) == n and not errs}


def main():
    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}, "cases": {}}

    s0 = get("/api/stats")
    report["routing_config"] = s0.get("routing")
    report["backend"] = s0.get("backend")

    # 1) auto 并发 8 条：前 2 条本地，其余因排队积压溢出云端
    a = burst(8, "auto", "auto8")
    report["cases"]["auto_burst_8"] = a
    report["checks"]["auto_burst_overflow"] = a["ok"] and a["providers"].get("cloud", 0) >= 4 and a["providers"].get("local", 0) >= 1

    # 2) local 强制并发 8 条（全部排队串行）作对照
    l = burst(8, "local", "local8")
    report["cases"]["local_burst_8"] = l
    report["checks"]["local_burst_ok"] = l["ok"] and l["providers"].get("local", 0) == 8
    report["cases"]["speedup_auto_vs_local"] = round(l["wall_s"] / max(1e-9, a["wall_s"]), 2)

    # 3) 强制云端 + [SLOW]（mock 睡 5s > 超时 1.5s）→ 超时回退本地
    t0 = time.perf_counter()
    r = post("/api/chat", {"system": SYSTEM, "prompt": "[SLOW] 云端很慢时怎么办？", "agent": "slow", "route": "cloud"})
    report["cases"]["cloud_timeout_fallback"] = {"wall_s": round(time.perf_counter() - t0, 3), "provider": r.get("provider"),
                                                 "fallback": r.get("fallback"), "chars": len(r.get("text", ""))}
    report["checks"]["cloud_timeout_fallback"] = r.get("provider") == "local" and r.get("fallback") is True and len(r.get("text", "")) > 0

    # 4) 强制云端 + [FAIL]（mock 返回 500）→ 立即回退本地
    t0 = time.perf_counter()
    r = post("/api/chat", {"system": SYSTEM, "prompt": "[FAIL] 云端报错时怎么办？", "agent": "fail", "route": "cloud"})
    report["cases"]["cloud_500_fallback"] = {"wall_s": round(time.perf_counter() - t0, 3), "provider": r.get("provider"),
                                             "fallback": r.get("fallback"), "chars": len(r.get("text", ""))}
    report["checks"]["cloud_500_fallback"] = r.get("provider") == "local" and r.get("fallback") is True and len(r.get("text", "")) > 0

    # 5) 云端流式 + [FAIL] → SSE 回退本地流式，仍能收到 delta 与 done
    body = json.dumps({"system": SYSTEM, "prompt": "[FAIL] 流式失败回退", "agent": "fail-stream", "route": "cloud"}).encode("utf-8")
    req = urllib.request.Request(f"{URL}/api/chat/stream", data=body, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    deltas, done_ev = 0, None
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                try:
                    ev = json.loads(line[5:].strip())
                except Exception:  # noqa: BLE001
                    continue
                if ev.get("event") == "delta":
                    deltas += 1
                elif ev.get("event") == "done":
                    done_ev = ev.get("result")
    report["cases"]["cloud_stream_fail_fallback"] = {"deltas": deltas, "provider": (done_ev or {}).get("provider"),
                                                     "fallback": (done_ev or {}).get("fallback")}
    report["checks"]["cloud_stream_fail_fallback"] = deltas >= 1 and (done_ev or {}).get("provider") == "local" and (done_ev or {}).get("fallback") is True

    # 6) 长上下文 auto → 云端（2 条并发，均不占本地 worker）
    long_prompt = "请总结值班手册：" + ("P1 告警 5 分钟内响应，发布需灰度 10% 观察 15 分钟。" * 10)
    res = []

    def go_long(i):
        res.append(post("/api/chat", {"system": SYSTEM, "prompt": f"{long_prompt}（第{i}条）", "agent": f"long-{i}"}))

    ths = [threading.Thread(target=go_long, args=(i,)) for i in range(2)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    report["cases"]["auto_long_2"] = {"providers": [x.get("provider") for x in res], "chars": [len(x.get("text", "")) for x in res]}
    report["checks"]["auto_long_cloud"] = all(x.get("provider") == "cloud" for x in res)

    s1 = get("/api/stats")
    report["routing_counts_after"] = s1.get("routing", {}).get("counts")
    report["pool_after"] = s1.get("pool")
    report["errors_after"] = s1.get("errors")
    report["checks"]["no_server_errors"] = s1.get("errors", 0) == 0

    report["pass"] = all(report["checks"].values())
    out = ROOT / "results" / "stress_routing.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()