"""SSE 流式冒烟：POST /api/chat/stream 与 OpenAI 兼容 stream=true，记录首 token 延迟。"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request


def sse_call(url: str, payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    t0 = time.perf_counter()
    first_delta_s = None
    text = ""
    done_obj = None
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("event") == "delta":
                if first_delta_s is None:
                    first_delta_s = time.perf_counter() - t0
                n_chunks += 1
                text += obj["delta"]
            elif obj.get("event") == "done":
                done_obj = obj["result"]
            elif obj.get("event") == "error":
                return {"error": obj.get("error")}
            elif obj.get("object") == "chat.completion.chunk":
                delta = (obj["choices"][0].get("delta") or {}).get("content")
                if delta:
                    if first_delta_s is None:
                        first_delta_s = time.perf_counter() - t0
                    n_chunks += 1
                    text += delta
                if obj.get("x_edgedeck"):
                    done_obj = obj["x_edgedeck"]
    wall = round(time.perf_counter() - t0, 3)
    return {"client_ttft_s": round(first_delta_s, 3) if first_delta_s is not None else None,
            "n_chunks": n_chunks, "wall_s": wall, "text_len": len(text),
            "text": text[:60], "server_result": done_obj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    args = ap.parse_args()
    system = "你是本地桌面 Agent 系统。回答必须简洁。"
    prompt = "用三句话说明什么是前缀缓存。"
    print("API stream:", json.dumps(sse_call(f"{args.url}/api/chat/stream", {"system": system, "prompt": prompt, "agent": "sse-a"}), ensure_ascii=False))
    print("API stream (same prefix, 2nd):", json.dumps(sse_call(f"{args.url}/api/chat/stream", {"system": system, "prompt": "用一句话说明什么是任务池。", "agent": "sse-b"}), ensure_ascii=False))
    print("OpenAI stream:", json.dumps(sse_call(f"{args.url}/v1/chat/completions", {"model": "gemma-4-E2B-it-litertlm", "stream": True, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}), ensure_ascii=False))


if __name__ == "__main__":
    main()