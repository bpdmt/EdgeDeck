"""探底 LiteRT-LM 低层 Session API：流式块结构、run_prefill/run_decode、clone 共享前缀。"""
import time, json
from pathlib import Path
import litert_lm

MODEL = Path(__file__).resolve().parents[1] / "models" / "gemma-4-E2B-it.litertlm"


def chunk_text(msg):
    t = getattr(msg, "channels", None) or {}
    if t:
        return "".join(str(v) for v in t.values())
    return str(getattr(msg, "contents", ""))


def main():
    eng = litert_lm.Engine(str(MODEL), max_num_tokens=2048)

    # 1) 流式块结构
    conv = eng.create_conversation()
    chunks = []
    for c in conv.send_message_stream("用三个词描述秋天。", thinking_config=litert_lm.ThinkingConfig(enable_thinking=False, thinking_token_budget=0)):
        chunks.append(c)
        if len(chunks) <= 2:
            print("CHUNK_TYPE", type(c).__name__, "channels=", list(getattr(c, "channels", {}).keys())[:5], "contents=", repr(str(getattr(c, "contents", "")))[:80])
        if len(chunks) >= 3:
            break
    print("stream_break_ok n=", len(chunks))
    conv.close()

    # 2) Session: prefill + decode + clone 共享前缀
    sess = eng.create_session()
    prefix = "你是一个本地桌面 Agent 系统。系统提示：所有回答必须简洁。\n"
    t0 = time.perf_counter()
    sess.run_prefill([prefix])
    t_prefill = time.perf_counter() - t0
    print(json.dumps({"event": "prefill", "s": round(t_prefill, 3)}))

    c1 = sess.clone()
    t0 = time.perf_counter()
    c1.run_prefill(["问题1：什么是前缀缓存？"])
    r1 = c1.run_decode()
    print(json.dumps({"event": "clone1", "s": round(time.perf_counter() - t0, 3), "text": (r1.texts[0][:60] if r1.texts else "")}, ensure_ascii=False))

    c2 = sess.clone()
    t0 = time.perf_counter()
    c2.run_prefill(["问题2：什么是连续批处理？"])
    r2 = c2.run_decode()
    print(json.dumps({"event": "clone2", "s": round(time.perf_counter() - t0, 3), "text": (r2.texts[0][:60] if r2.texts else "")}, ensure_ascii=False))

    # 3) 不 clone 直接再次 prefill 的时间对照
    t0 = time.perf_counter()
    s2 = eng.create_session()
    s2.run_prefill([prefix + "问题3：什么是 KV 缓存？"])
    r3 = s2.run_decode()
    t_full = time.perf_counter() - t0
    print(json.dumps({"event": "no_clone_full", "s": round(t_full, 3), "text": (r3.texts[0][:60] if r3.texts else "")}, ensure_ascii=False))

    for x in (sess, c1, c2, s2):
        try:
            x.close()
        except Exception:
            pass
    eng.close()


if __name__ == "__main__":
    main()