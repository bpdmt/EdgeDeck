"""T18 连续批处理预研：同一个 Engine 内多 Session 的三种调度方式实测。

- sequential：两个任务依次完整 decode（基线）
- threaded：两个线程各持一个 Session 同时 decode（看是否真并行）
- interleaved：两个 Session 的 run_decode_stream 在同一线程里逐 token 交替推进（协作式“软件批处理”）

运行：.venv\\Scripts\\python.exe scripts\\bench_interleave.py --backend gpu
输出：results/bench_interleave.json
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
SYSTEM = (
    "你是本地桌面 Agent 系统，回答必须简洁，不超过三句话。"
    "值班手册：P1 告警 5 分钟内响应，P2 告警 30 分钟内响应，发布需灰度 10% 观察 15 分钟，"
    "所有变更必须留回滚方案，超过 300 字的工单要拆成子任务。"
)
PROMPTS = [
    "用三句话说明任务池的作用。",
    "用三句话说明前缀缓存的作用。",
]


def new_ready_session(engine, base, prompt):
    s = base.clone()
    s.run_prefill([prompt])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    args = ap.parse_args()
    backend = litert_lm.Backend.GPU if args.backend == "gpu" else litert_lm.Backend.CPU

    t0 = time.perf_counter()
    engine = litert_lm.Engine(MODEL, backend=backend, max_num_tokens=2048)
    base = engine.create_session()
    base.run_prefill([SYSTEM])
    load_s = round(time.perf_counter() - t0, 3)

    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": args.backend, "load_s": load_s,
           "prompts": PROMPTS, "modes": {}}

    # 1) sequential baseline
    seq_times = []
    texts = []
    for p in PROMPTS:
        s = new_ready_session(engine, base, p)
        t1 = time.perf_counter()
        chunks = 0
        parts = []
        for chunk in s.run_decode_stream():
            d = "".join(getattr(chunk, "texts", []) or [])
            if d:
                chunks += 1
                parts.append(d)
        seq_times.append(round(time.perf_counter() - t1, 3))
        texts.append("".join(parts))
        s.close()
    out["modes"]["sequential"] = {"wall_s": round(sum(seq_times), 3), "per_task_s": seq_times,
                                  "chars": [len(t) for t in texts]}
    print("sequential", json.dumps(out["modes"]["sequential"], ensure_ascii=False))

    # 2) two threads, each own Session, same Engine
    th_rows = [None, None]
    barrier = threading.Barrier(2)

    def work(i):
        s = new_ready_session(engine, base, PROMPTS[i])
        try:
            barrier.wait()
            t1 = time.perf_counter()
            chunks = 0
            parts = []
            for chunk in s.run_decode_stream():
                d = "".join(getattr(chunk, "texts", []) or [])
                if d:
                    chunks += 1
                    parts.append(d)
            th_rows[i] = {"s": round(time.perf_counter() - t1, 3), "chunks": chunks, "chars": len("".join(parts)),
                          "t_start": round(t1, 3), "t_end": round(time.perf_counter(), 3)}
        finally:
            s.close()

    ths = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    t_wall0 = time.perf_counter()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    wall = round(time.perf_counter() - t_wall0, 3)
    out["modes"]["threaded"] = {"wall_s": wall, "tasks": th_rows,
                                "overlap_ratio": round(min(th_rows[0]["s"], th_rows[1]["s"]) / max(1e-9, wall), 3)}
    print("threaded", json.dumps(out["modes"]["threaded"], ensure_ascii=False))

    # 3) cooperative token-level interleave in one thread
    s1 = new_ready_session(engine, base, PROMPTS[0])
    s2 = new_ready_session(engine, base, PROMPTS[1])
    g1 = s1.run_decode_stream()
    g2 = s2.run_decode_stream()
    parts = [[], []]
    done_at = [None, None]
    alive = [True, True]
    steps = 0
    t1 = time.perf_counter()
    while alive[0] or alive[1]:
        for i, g in enumerate((g1, g2)):
            if not alive[i]:
                continue
            try:
                chunk = next(g)
            except StopIteration:
                alive[i] = False
                done_at[i] = round(time.perf_counter() - t1, 3)
                continue
            d = "".join(getattr(chunk, "texts", []) or [])
            if d:
                parts[i].append(d)
            if i == 0:
                steps += 1
    inter_wall = round(time.perf_counter() - t1, 3)
    s1.close()
    s2.close()
    out["modes"]["interleaved"] = {
        "wall_s": inter_wall, "steps": steps, "avg_step_ms": round(1000 * inter_wall / max(1, steps), 2),
        "done_at_s": done_at, "chars": [len("".join(p)) for p in parts],
    }
    print("interleaved", json.dumps(out["modes"]["interleaved"], ensure_ascii=False))

    seq = out["modes"]["sequential"]["wall_s"]
    inter = out["modes"]["interleaved"]["wall_s"]
    thread = out["modes"]["threaded"]["wall_s"]
    out["summary"] = {
        "seq_wall_s": seq, "threaded_wall_s": thread, "interleaved_wall_s": inter,
        "threaded_vs_seq": round(thread / max(1e-9, seq), 2),
        "interleaved_vs_seq": round(inter / max(1e-9, seq), 2),
        "threaded_overlap_ratio": out["modes"]["threaded"]["overlap_ratio"],
    }
    base.close()
    engine.close()
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    f = out_dir / f"bench_interleave_{args.backend}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary", json.dumps(out["summary"], ensure_ascii=False))
    print("saved:", f)


if __name__ == "__main__":
    main()