"""EdgeDeck 四档对比 benchmark（可复现）：串行重算 / 前缀复用 / 并发排队 / GPU 前缀复用。

运行：.venv\\Scripts\\python.exe scripts\\bench_compare.py [--tasks 4]
输出：results/bench_compare.json + 控制台 markdown 表
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import litert_lm

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models" / "gemma-4-E2B-it.litertlm")
SYSTEM = "你是本地桌面 Agent 系统。回答必须简洁，不超过两句话。"
PROMPTS = [
    "什么是 KV 缓存？",
    "什么是前缀共享？",
    "什么是任务队列？",
    "什么是端云协同？",
]


def text_of(resp) -> str:
    return "".join(getattr(resp, "texts", []) or [])


def run_full(engine, system: str, prompt: str) -> dict:
    """不缓存：每次新建 session，整段 prefill。"""
    t0 = time.perf_counter()
    s = engine.create_session()
    try:
        s.run_prefill([system + "\n" + prompt])
        t1 = time.perf_counter()
        r = s.run_decode()
        t2 = time.perf_counter()
    finally:
        try:
            s.close()
        except Exception:
            pass
    return {"prefill_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3), "total_s": round(t2 - t0, 3), "chars": len(text_of(r))}


def run_prefix(engine, base, prompt: str) -> dict:
    """共享 system 前缀：clone 母本 + 只 prefill 问题。"""
    t0 = time.perf_counter()
    s = base.clone()
    try:
        s.run_prefill([prompt])
        t1 = time.perf_counter()
        r = s.run_decode()
        t2 = time.perf_counter()
    finally:
        try:
            s.close()
        except Exception:
            pass
    return {"prefill_s": round(t1 - t0, 3), "decode_s": round(t2 - t1, 3), "total_s": round(t2 - t0, 3), "chars": len(text_of(r))}


def summarize(name: str, rows: list[dict], wall_s: float, extra: dict | None = None) -> dict:
    n = len(rows)
    out = {
        "mode": name,
        "n": n,
        "wall_s": round(wall_s, 3),
        "avg_total_s": round(sum(r["total_s"] for r in rows) / n, 3),
        "avg_prefill_s": round(sum(r["prefill_s"] for r in rows) / n, 3),
        "avg_decode_s": round(sum(r["decode_s"] for r in rows) / n, 3),
        "rows": rows,
    }
    if extra:
        out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=len(PROMPTS))
    ap.add_argument("--backend", default="cpu", choices=["cpu", "gpu", "both"])
    args = ap.parse_args()
    prompts = (PROMPTS * 10)[: args.tasks]
    results = []

    def bench_for(backend_name: str):
        eng_backend = litert_lm.Backend.GPU if backend_name == "gpu" else litert_lm.Backend.CPU
        t0 = time.perf_counter()
        eng = litert_lm.Engine(MODEL, backend=eng_backend, max_num_tokens=2048)
        load_s = round(time.perf_counter() - t0, 2)

        # 1) 串行重算
        rows = [run_full(eng, SYSTEM, p) for p in prompts]
        t0 = time.perf_counter()  # 用累计口径重算 wall 不精确，这里单列逐条 total 之和 + 下面统一口径
        wall = sum(r["total_s"] for r in rows)
        results.append(summarize(f"{backend_name}/serial_full_recompute", rows, wall, {"load_s": load_s}))

        # 2) 前缀复用（clone）
        t0 = time.perf_counter()
        base = eng.create_session()
        base.run_prefill([SYSTEM])
        base_prefill_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        rows = [run_prefix(eng, base, p) for p in prompts]
        wall = (time.perf_counter() - t1) + base_prefill_s
        base.close()
        results.append(summarize(f"{backend_name}/prefix_clone", rows, wall, {"load_s": load_s, "base_prefill_s": round(base_prefill_s, 3)}))

        # 3) 并发排队（3 个请求同时排队，单 worker 串行）：单测总墙钟 + 排队语义
        t1 = time.perf_counter()
        base = eng.create_session()
        base.run_prefill([SYSTEM])
        # 模拟 3 个同前缀任务在单 worker 下依次处理
        rows3 = [run_prefix(eng, base, p) for p in prompts[: min(3, len(prompts))]]
        wall3 = time.perf_counter() - t1
        base.close()
        results.append(summarize(f"{backend_name}/queue3_prefix", rows3, wall3, {"load_s": load_s, "note": "3 任务排队+前缀复用"}))

        eng.close()

    try:
        if args.backend == "both":
            bench_for("cpu")
            bench_for("gpu")
        else:
            bench_for(args.backend)
        # 汇总表
        print("\n| 模式 | 任务数 | 墙钟(s) | 平均合计(s) | 平均prefill(s) | 平均decode(s) |")
        print("|---|---|---|---|---|---|")
        for r in results:
            print(f"| {r['mode']} | {r['n']} | {r['wall_s']} | {r['avg_total_s']} | {r['avg_prefill_s']} | {r['avg_decode_s']} |")
        out_dir = ROOT / "results"
        out_dir.mkdir(exist_ok=True)
        out = out_dir / "bench_compare.json"
        out.write_text(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "model": Path(MODEL).name, "system": SYSTEM, "prompts": prompts, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved:", out)
    except Exception as e:  # noqa: BLE001
        print("BENCH_ERROR", type(e).__name__, e)


if __name__ == "__main__":
    main()