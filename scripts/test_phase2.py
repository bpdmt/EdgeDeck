"""Phase-2 新特性验收（T24–T28）：分段前缀缓存 / 云端熔断退避 / 运行中取消 / 长任务让出 / p50-p95 / 云端真实 usage。

前置：mock_cloud 监听 9999；EdgeDeck 监听 8099，环境变量建议：
  EDGE_BACKEND=gpu EDGE_WORKERS=1 EDGE_ROUTE=auto
  EDGE_CLOUD_BASE_URL=http://127.0.0.1:9999/v1 EDGE_CLOUD_TIMEOUT_S=1.5 EDGE_ROUTE_QUEUE_THRESHOLD=2 EDGE_CLOUD_FALLBACK=1
  EDGE_CB_FAIL_THRESHOLD=2 EDGE_CB_COOLDOWN_S=3 EDGE_YIELD_GRACE_S=1.0 EDGE_YIELD_MAX=2
  EDGE_CLOUD_PRICE_IN=2 EDGE_CLOUD_PRICE_OUT=8
运行：.venv\\Scripts\\python.exe scripts\\test_phase2.py   → results/phase2_features.json
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8099"


def post(path: str, obj: dict, timeout: int = 180) -> dict:
    d = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{URL}{path}", data=d, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str) -> dict:
    with urllib.request.urlopen(f"{URL}{path}", timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_task(tid: str, want=("done", "error", "cancelled"), timeout: float = 120.0) -> dict:
    t0 = time.perf_counter()
    last = None
    while time.perf_counter() - t0 < timeout:
        last = get(f"/api/tasks/{tid}")
        if last.get("status") in want:
            return last
        time.sleep(0.05)
    return last or {}


def main():
    rep = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}, "cases": {}}
    checks = rep["checks"]

    sys1 = "系统提示：你是本地桌面 Agent，回答必须简洁，不超过两句话。"
    tools = "工具定义：[检索(关键词), 日历(日期), 邮件(收件人)]，需要时先调用工具再回答。"
    kb = ("知识库 ALM-2003 值班手册：P1 告警 5 分钟内响应，P2 告警 30 分钟内响应，P3 告警 4 小时内响应；"
          "所有发布必须走灰度流程，先放量 10% 观察 15 分钟；数据库变更需要 DBA 审批并准备回滚脚本；"
          "超过 300 字的长工单必须拆成子任务并指派负责人；值班交接需记录未闭环事项、当前告警与变更窗口。")

    # ---------- A. T24 分段最长前缀缓存 ----------
    a = {}
    r1 = post("/api/chat", {"prefixes": [sys1], "prompt": "什么是任务池？", "agent": "seg-1", "route": "local"})
    a["seg1_cold"] = {k: r1.get(k) for k in ("prefix_cache_hit", "prefix_cache_level", "prefix_segments_matched", "prefix_segments_total", "prefix_prefill_s")}
    r2 = post("/api/chat", {"prefixes": [sys1, tools], "prompt": "怎么检索？", "agent": "seg-2", "route": "local"})
    a["seg2_partial"] = {k: r2.get(k) for k in ("prefix_cache_hit", "prefix_cache_level", "prefix_segments_matched", "prefix_segments_total", "prefix_prefill_s")}
    r3 = post("/api/chat", {"prefixes": [sys1, tools, kb], "prompt": "P1 告警多久响应？", "agent": "seg-3", "route": "local"})
    a["seg3_partial"] = {k: r3.get(k) for k in ("prefix_cache_hit", "prefix_cache_level", "prefix_segments_matched", "prefix_segments_total", "prefix_prefill_s")}
    r4 = post("/api/chat", {"prefixes": [sys1, tools, kb], "prompt": "灰度观察多久？", "agent": "seg-4", "route": "local"})
    a["seg3_full_hit"] = {k: r4.get(k) for k in ("prefix_cache_hit", "prefix_cache_level", "prefix_segments_matched", "prefix_segments_total", "prefix_prefill_s")}
    r5 = post("/api/chat", {"prefixes": [sys1, "工具定义：只有日历。"], "prompt": "今天有会吗？", "agent": "seg-5", "route": "local"})
    a["seg1_fork"] = {k: r5.get(k) for k in ("prefix_cache_hit", "prefix_cache_level", "prefix_segments_matched", "prefix_segments_total", "prefix_prefill_s")}
    rep["cases"]["T24_segmented_prefix"] = a
    checks["T24_first_miss"] = r1.get("prefix_cache_level") == "miss" and r1.get("prefix_segments_matched") == 0
    checks["T24_partial_1_of_2"] = r2.get("prefix_cache_level") == "partial" and r2.get("prefix_segments_matched") == 1 and r2.get("prefix_segments_total") == 2
    checks["T24_partial_2_of_3"] = r3.get("prefix_cache_level") == "partial" and r3.get("prefix_segments_matched") == 2
    checks["T24_full_3_of_3"] = r4.get("prefix_cache_level") == "full" and r4.get("prefix_segments_matched") == 3 and r4.get("prefix_prefill_s") == 0.0
    checks["T24_fork_1_of_2"] = r5.get("prefix_cache_level") == "partial" and r5.get("prefix_segments_matched") == 1
    checks["T24_outputs_nonempty"] = all(len(x.get("text", "")) > 0 for x in (r1, r2, r3, r4, r5))

    # ---------- B. T28 云端真实 usage / 透传 ----------
    b = {}
    c1 = post("/api/chat", {"system": sys1, "prompt": "用一句话说明端云协同。", "agent": "cloud-u1", "route": "cloud"})
    u1 = c1.get("usage") or {}
    b["cloud_nonstream"] = {"provider": c1.get("provider"), "usage": u1}
    checks["T28_cloud_usage_reported"] = c1.get("provider") == "cloud" and u1.get("usage_source") == "cloud_reported" \
        and u1.get("prompt_tokens") == 12 and u1.get("completion_tokens") == 8 and u1.get("total_tokens") == 20
    checks["T28_cloud_cost_estimated"] = u1.get("estimated_cost_usd", 0) > 0
    # 云端流式：SSE 末块 usage
    body = json.dumps({"system": sys1, "prompt": "流式云端 usage 检查", "agent": "cloud-u2", "route": "cloud"}).encode("utf-8")
    req = urllib.request.Request(f"{URL}/api/chat/stream", data=body, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    done_res, deltas = None, 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                ev = json.loads(p)
            except Exception:  # noqa: BLE001
                continue
            if ev.get("event") == "delta":
                deltas += 1
            elif ev.get("event") == "done":
                done_res = ev.get("result")
    us = (done_res or {}).get("usage") or {}
    b["cloud_stream"] = {"deltas": deltas, "provider": (done_res or {}).get("provider"), "usage": us}
    checks["T28_cloud_stream_usage"] = deltas >= 2 and us.get("usage_source") == "cloud_reported" and us.get("prompt_tokens") == 12
    # OpenAI 兼容接口透出真实 usage
    o = post("/v1/chat/completions", {"model": "edge", "messages": [{"role": "system", "content": sys1}, {"role": "user", "content": "端云协同是什么？"}],
                                      "metadata": {"route": "cloud"}})
    b["openai_cloud_usage"] = o.get("usage")
    checks["T28_openai_cloud_usage"] = (o.get("usage") or {}).get("prompt_tokens") == 12 and (o.get("x_edgedeck") or {}).get("provider") == "cloud"
    rep["cases"]["T28_cloud_usage"] = b

    # ---------- C. T25 云端熔断退避 ----------
    c = {}
    s = get("/api/stats")
    c["circuit_initial"] = s.get("routing", {}).get("circuit")
    checks["T25_circuit_initial_closed"] = c["circuit_initial"].get("state") == "closed"
    f1 = post("/api/chat", {"system": sys1, "prompt": "[FAIL] 云端挂了 1", "agent": "cb-1", "route": "cloud"})
    c["fail_1"] = {"provider": f1.get("provider"), "fallback": f1.get("fallback"), "reason": f1.get("fallback_reason")}
    f2 = post("/api/chat", {"system": sys1, "prompt": "[FAIL] 云端挂了 2", "agent": "cb-2", "route": "cloud"})
    c["fail_2"] = {"provider": f2.get("provider"), "fallback": f2.get("fallback"), "reason": f2.get("fallback_reason")}
    st = get("/api/stats")
    cb = st.get("routing", {}).get("circuit", {})
    c["circuit_after_2_fails"] = cb
    checks["T25_breaker_opens"] = cb.get("state") == "open" and cb.get("trips", 0) >= 1 and cb.get("failures", 0) >= 2
    checks["T25_fail_fallback_local"] = f1.get("provider") == "local" and f1.get("fallback") is True and f2.get("provider") == "local"

    long_prompt = "请总结值班手册要点：" + ("P1 告警 5 分钟内响应，发布需灰度 10% 观察 15 分钟，长工单要拆子任务。" * 10)
    a1 = post("/api/chat", {"system": sys1, "prompt": long_prompt, "agent": "cb-auto", "route": "auto"})
    c["auto_while_open"] = {"provider": a1.get("provider"), "route": a1.get("route"), "fallback": a1.get("fallback")}
    checks["T25_auto_skips_cloud_when_open"] = a1.get("provider") == "local" and a1.get("route") == "local" and a1.get("fallback") is False
    e1 = post("/api/chat", {"system": sys1, "prompt": "显式云端请求在熔断期间的行为", "agent": "cb-explicit", "route": "cloud"})
    c["explicit_cloud_while_open"] = {"provider": e1.get("provider"), "fallback": e1.get("fallback"), "reason": e1.get("fallback_reason")}
    checks["T25_explicit_cloud_rejected"] = e1.get("provider") == "local" and e1.get("fallback_reason") == "circuit_open"
    c["counts_during_open"] = get("/api/stats").get("routing", {}).get("counts")
    checks["T25_circuit_rejected_counted"] = c["counts_during_open"].get("circuit_rejected", 0) >= 1

    time.sleep(3.4)  # 等冷却结束（EDGE_CB_COOLDOWN_S=3）
    probe = post("/api/chat", {"system": sys1, "prompt": long_prompt, "agent": "cb-probe", "route": "auto"})
    cb2 = get("/api/stats").get("routing", {}).get("circuit", {})
    c["probe_after_cooldown"] = {"provider": probe.get("provider"), "circuit": cb2}
    checks["T25_half_open_probe_recovers"] = probe.get("provider") == "cloud" and cb2.get("state") == "closed"
    rep["cases"]["T25_circuit_breaker"] = c

    # ---------- D. T26 运行中任务取消 ----------
    d = {}
    long_write = "请写一篇约 800 字的说明文，主题是操作系统的进程调度算法，要求分章节、有小标题。"
    r = post("/api/tasks", {"system": sys1, "prompt": long_write, "agent": "cancel-me", "priority": 5})
    tid = r["tasks"][0]["id"]
    t0 = time.perf_counter()
    while True:
        snap = get(f"/api/tasks/{tid}")
        if snap.get("status") == "running":
            break
        if time.perf_counter() - t0 > 30:
            break
        time.sleep(0.03)
    time.sleep(0.5)
    tc = time.perf_counter()
    c_resp = post(f"/api/tasks/{tid}/cancel", {})
    final = wait_task(tid, timeout=15)
    cancel_latency = round(time.perf_counter() - tc, 3)
    d["cancel_running"] = {"id": tid, "cancel_resp_status": c_resp.get("status"), "cancel_requested": c_resp.get("cancel_requested"),
                           "final_status": final.get("status"), "final_error": final.get("error"),
                           "cancel_to_terminal_s": cancel_latency, "runtime_s": final.get("runtime_s"),
                           "partial_result_chars": len(((final.get("result") or {}).get("text") or ""))}
    checks["T26_cancel_running"] = final.get("status") == "cancelled" and cancel_latency < 2.0
    rep["cases"]["T26_cancel_running"] = d

    # ---------- E. T26 长任务让出（高优先级等待 → 低优先长任务中止重排）----------
    e = {}
    r = post("/api/tasks", {"system": sys1, "prompt": long_write, "agent": "long-low", "priority": 5, "stream": True})
    long_id = r["tasks"][0]["id"]
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 30:
        if get(f"/api/tasks/{long_id}").get("status") == "running":
            break
        time.sleep(0.03)
    time.sleep(1.4)  # 超过让出宽限期 1.0s
    r2 = post("/api/tasks", {"system": sys1, "prompt": "用一句话说明什么是优先级调度。", "agent": "hi-prio", "priority": 1})
    hi_id = r2["tasks"][0]["id"]
    hi_final = wait_task(hi_id, timeout=60)
    long_final = wait_task(long_id, timeout=180)
    e = {
        "long_id": long_id, "hi_id": hi_id,
        "hi_status": hi_final.get("status"), "hi_finished_at": hi_final.get("finished_at"), "hi_runtime_s": hi_final.get("runtime_s"),
        "long_status": long_final.get("status"), "long_yields_snapshot": long_final.get("yields"),
        "long_result_yields": (long_final.get("result") or {}).get("yields"),
        "long_runtime_s": long_final.get("runtime_s"), "long_chars": len(((long_final.get("result") or {}).get("text") or "")),
        "long_finished_at": long_final.get("finished_at"),
    }
    checks["T26_long_task_yielded"] = long_final.get("status") == "done" and (long_final.get("yields") or 0) >= 1
    checks["T26_high_priority_first"] = hi_final.get("status") == "done" and (hi_final.get("finished_at") or 0) <= (long_final.get("finished_at") or 0)
    rep["cases"]["T26_yield"] = e

    # ---------- F. T27 延迟分位数观测 ----------
    s = get("/api/stats")
    lat = s.get("latency", {})
    rep["cases"]["T27_latency"] = lat
    loc = lat.get("local", {})
    checks["T27_latency_p50_p95"] = loc.get("n", 0) >= 3 and "p50" in loc.get("total_ms", {}) and "p95" in loc.get("total_ms", {}) \
        and loc["total_ms"]["p95"] >= loc["total_ms"]["p50"] > 0
    checks["T27_latency_ttft_present"] = "ttft_ms" in loc and "p95" in loc["ttft_ms"] and lat.get("cloud", {}).get("n", 0) >= 2

    # ---------- G. 计数一致性 ----------
    s = get("/api/stats")
    pc = s.get("prefix_cache", {})
    rep["cases"]["final_prefix_cache"] = pc
    rep["cases"]["final_routing"] = s.get("routing", {}).get("counts")
    rep["cases"]["final_pool"] = s.get("pool")
    checks["T24_partial_hits_counted"] = pc.get("partial_hits", 0) >= 3
    checks["no_server_errors"] = s.get("errors", 0) == 0

    rep["pass"] = all(bool(v) for v in checks.values())
    out = ROOT / "results" / "phase2_features.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pass": rep["pass"], "checks": checks}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
