"""EdgeDeck 预研冒烟：LiteRT-LM Python API 加载、TTFT、吞吐与多会话并发探底。"""
import sys, time, threading, json
from pathlib import Path
import litert_lm

MODEL = Path(__file__).resolve().parents[1] / "models" / "gemma-4-E2B-it.litertlm"


def run_once(engine, prompt, tag):
    t0 = time.perf_counter()
    conv = engine.create_conversation()
    first = None
    ntok = 0
    for chunk in conv.send_message_stream(prompt):
        if first is None:
            first = time.perf_counter() - t0
        txt = getattr(chunk, "text", None) or (chunk.get("text") if isinstance(chunk, dict) else None)
        if txt:
            ntok += len(txt)
    total = time.perf_counter() - t0
    conv.close()
    return {"tag": tag, "ttft_s": round(first or -1, 3), "total_s": round(total, 3), "chars": ntok}


def main():
    t0 = time.perf_counter()
    eng = litert_lm.Engine(str(MODEL), max_num_tokens=2048)
    load_s = time.perf_counter() - t0
    print(json.dumps({"event": "engine_loaded", "seconds": round(load_s, 2)}, ensure_ascii=False))

    print(json.dumps(run_once(eng, "一句话说明什么是 KV 缓存。", "warm1"), ensure_ascii=False))
    print(json.dumps(run_once(eng, "一句话说明什么是 KV 缓存。", "warm2_same_prompt"), ensure_ascii=False))

    out = []
    ths = []
    for i in range(2):
        th = threading.Thread(target=lambda i=i: out.append(run_once(eng, f"第{i+1}个问题：简述什么是连续批处理。", f"thread{i+1}")))
        ths.append(th)
    t1 = time.perf_counter()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    wall = time.perf_counter() - t1
    print(json.dumps({"event": "concurrent2", "wall_s": round(wall, 2), "results": out}, ensure_ascii=False))
    eng.close()


if __name__ == "__main__":
    main()