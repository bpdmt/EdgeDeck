"""litert-lm serve 内置 OpenAI 服务并发行为对照：2 个并发请求，看 TTFT/总耗时与是否串行。"""
import argparse
import json
import threading
import time
import urllib.request


def call(url: str, model: str, prompt: str, out: list, idx: int):
    t0 = time.perf_counter()
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64}
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            obj = json.loads(r.read().decode("utf-8"))
        text = obj["choices"][0]["message"]["content"]
        out.append({"i": idx, "total_s": round(time.perf_counter() - t0, 3), "text": text[:30]})
    except Exception as e:  # noqa: BLE001
        out.append({"i": idx, "error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9379")
    args = ap.parse_args()
    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=20) as r:
        models = json.loads(r.read().decode("utf-8"))
    mid = (models.get("data") or [{}])[0].get("id")
    print("model:", mid)
    out = []
    t0 = time.perf_counter()
    ths = [threading.Thread(target=call, args=(args.url, mid, f"用一句话回答第{i + 1}个问题：什么是 KV 缓存？", out, i)) for i in range(2)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    print("concurrent2 wall_s:", round(time.perf_counter() - t0, 3), "results:", out)


if __name__ == "__main__":
    main()