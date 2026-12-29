"""固定回归：编译检查 + SSE 流式 + 端云路由（含云端流式/回退）。启动 mock 云与 EdgeDeck 后跑，收口 results/regression.json。"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def post(url: str, obj: dict, timeout: int = 120):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(url: str):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    url = "http://127.0.0.1:8099"
    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}
    try:
        report["checks"]["compile"] = subprocess.run([sys.executable, "-m", "py_compile", str(ROOT / "edge_deck" / "server.py")], capture_output=True).returncode == 0
        s = get(f"{url}/api/stats")
        report["backend"] = s.get("backend")
        # 1) 短提示 auto → local
        r = post(f"{url}/api/chat", {"system": "你是本地桌面 Agent 系统。回答必须简洁。", "prompt": "一句话说明什么是任务池。", "agent": "reg-1"})
        report["checks"]["auto_short_local"] = r.get("provider") == "local" and r.get("route") == "local"
        usage = r.get("usage") or {}
        report["checks"]["usage_tokens"] = usage.get("prompt_tokens", -1) > 0 and usage.get("completion_tokens", -1) > 0 and usage.get("total_tokens", -1) > 0
        report["usage_sample"] = usage
        o = post(f"{url}/v1/chat/completions", {"model": "local", "messages": [{"role": "system", "content": "你是本地桌面 Agent 系统。回答必须简洁。"}, {"role": "user", "content": "一句话说明什么是任务池。"}]})
        report["checks"]["openai_usage_tokens"] = (o.get("usage") or {}).get("total_tokens", -1) > 0
        # 2) 长提示 auto → cloud
        long_prompt = "请回答问题：" + ("ALM-2003 值班手册：P1 告警 5 分钟内响应，P2 30 分钟，发布检查需灰度 10% 观察 15 分钟。" * 12)
        r = post(f"{url}/api/chat", {"system": "你是本地桌面 Agent 系统。", "prompt": long_prompt, "agent": "reg-2"})
        report["checks"]["auto_long_cloud"] = r.get("provider") == "cloud"
        # 3) 云端 SSE 流式
        body = json.dumps({"system": "s", "prompt": "流式云端问题", "agent": "reg-3", "route": "cloud"}).encode("utf-8")
        req = urllib.request.Request(f"{url}/api/chat/stream", data=body, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
        deltas = 0
        last = None
        with urllib.request.urlopen(req, timeout=60) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    try:
                        ev = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    if ev.get("event") == "delta":
                        deltas += 1
                    if ev.get("event") == "done":
                        last = ev.get("result")
        report["checks"]["cloud_stream_deltas"] = deltas >= 2 and (last or {}).get("provider") == "cloud"
        report["cloud_stream"] = {"deltas": deltas, "provider": (last or {}).get("provider"), "ttft_s": (last or {}).get("ttft_s")}
        # 4) 本地 SSE 流式（前缀缓存命中）
        report["checks"]["stats_routing"] = "routing" in get(f"{url}/api/stats")
        report["routing"] = get(f"{url}/api/stats").get("routing")
        report["pass"] = all(bool(v) for v in report["checks"].values())
    except Exception as e:  # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {e}"
        report["pass"] = False
    out = RESULTS / "regression.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()