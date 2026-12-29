"""多 Engine 实例并行 benchmark：评估在显存允许下多开 Engine 做并行推理（模拟连续批处理）的加速比。

运行：.venv\\Scripts\\python.exe scripts\\bench_multi_engine.py --backend gpu --engines 1,2
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import litert_lm

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models" / "gemma-4-E2B-it.litertlm")
SYSTEM = "你是本地桌面 Agent 系统。回答必须简洁，不超过两句话。"
PROMPTS = ["什么是 KV 缓存？", "什么是前缀共享？", "什么是任务队列？", "什么是端云协同？"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    ap.add_argument("--engines", default="1,2")
    ap.add_argument("--tasks", type=int, default=4)
    args = ap.parse_args()
    ns = [int(x) for x in args.engines.split(",")]
    backend = litert_lm.Backend.GPU if args.backend == "gpu" else litert_lm.Backend.CPU
    prompts = (PROMPTS * 10)[: args.tasks]
    results = []

    for n in ns:
        t0 = time.perf_counter()
        engines = [litert_lm.Engine(MODEL, backend=backend, max_num_tokens=2048) for _ in range(n)]
        bases = []
        for e in engines:
            b = e.create_session()
            b.run_prefill([SYSTEM])
            bases.append(b)
        load_s = round(time.perf_counter() - t0, 2)

        per_engine_rows = [[] for _ in range(n)]

        def work(idx):
            e, b = engines[idx], bases[idx]
            for p in prompts[idx::n]:
                t1 = time.perf_counter()
                s = b.clone()
                try:
                    s.run_prefill([p])
                    r = s.run_decode()
                    txt = "".join(getattr(r, "texts", []) or [])
                    per_engine_rows[idx].append({"prompt": p, "s": round(time.perf_counter() - t1, 3), "chars": len(txt)})
                finally:
                    s.close()

        t0 = time.perf_counter()
        ths = [threading.Thread(target=work, args=(i,)) for i in range(n)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        wall_s = round(time.perf_counter() - t0, 3)
        for b in bases:
            b.close()
        for e in engines:
            e.close()

        rows = [r for sub in per_engine_rows for r in sub]
        results.append({
            "engines": n, "backend": args.backend, "tasks": args.tasks, "load_s": load_s,
            "wall_s": wall_s, "avg_task_s": round(sum(r["s"] for r in rows) / max(1, len(rows)), 3),
            "per_engine": per_engine_rows,
        })
        print(json.dumps(results[-1], ensure_ascii=False))

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"bench_multi_engine_{args.backend}.json"
    out.write_text(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()