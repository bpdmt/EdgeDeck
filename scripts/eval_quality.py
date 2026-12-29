"""任务质量评测：同一组 ALM-2003 值班手册问题，对比 gemma-4-E2B vs gemma-4-E4B（GPU）回答质量与耗时。

判分规则：每题给若干关键词，命中 ≥1 记为正确（可复核 `results/eval_quality.json` 里的原文）。
运行：.venv\\Scripts\\python.exe scripts\\eval_quality.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import litert_lm

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "gemma-4-E2B": ROOT / "models" / "gemma-4-E2B-it.litertlm",
    "gemma-4-E4B": ROOT / "models" / "gemma-4-E4B-it.litertlm",
}
SYSTEM = (
    "【内部知识库摘要】ALM-2003 值班手册：告警分三级，P1 需 5 分钟内响应并通知值班组长，P2 需 30 分钟内响应，P3 次日处理。"
    "发布检查清单：1）确认变更单已审批；2）灰度 10% 观察 15 分钟；3）核心指标错误率低于 0.5%；4）回滚脚本已演练。"
    "交接摘要模板：本班次处理告警数、未闭环事项、风险提示、下一班次重点关注。"
    "回答要求：只根据以上手册回答，先给结论，再给依据，不超过 60 字。"
)
CASES = [
    ("按值班手册，P1 告警响应时限是多少？", ["5 分钟", "5分钟", "五分钟"]),
    ("发布检查清单第 3 条是什么？", ["0.5%", "0.5％", "错误率低于"]),
    ("交接摘要模板包含哪几项？", ["告警数", "未闭环", "风险提示", "下一班次"]),
    ("P2 告警响应时限是多少？", ["30 分钟", "30分钟", "三十分钟"]),
    ("发布前灰度观察多久、比例多少？", ["10%", "10％", "15 分钟", "15分钟"]),
    ("什么是连续批处理？", ["请求", "批次", "拼", "调度", "并发"]),
]


def ask(engine, prompt: str):
    t0 = time.perf_counter()
    s = engine.create_session()
    try:
        s.run_prefill([prompt])
        r = s.run_decode()
        text = "".join(getattr(r, "texts", []) or [])
        return text, round(time.perf_counter() - t0, 3)
    finally:
        try:
            s.close()
        except Exception:
            pass


def main():
    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "system": SYSTEM, "models": {}}
    for name, path in MODELS.items():
        if not path.exists():
            report["models"][name] = {"error": "model file missing"}
            continue
        t0 = time.perf_counter()
        eng = litert_lm.Engine(str(path), backend=litert_lm.Backend.GPU, max_num_tokens=2048)
        load_s = round(time.perf_counter() - t0, 2)
        base = eng.create_session()
        base.run_prefill([SYSTEM])
        rows = []
        for q, keys in CASES:
            s = base.clone()
            t1 = time.perf_counter()
            try:
                s.run_prefill([q])
                r = s.run_decode()
                text = "".join(getattr(r, "texts", []) or [])
            finally:
                s.close()
            dur = round(time.perf_counter() - t1, 3)
            hit = [k for k in keys if k in text.replace(" ", " ") or k.replace(" ", "") in text.replace(" ", "")]
            rows.append({"q": q, "answer": text.strip(), "seconds": dur, "keywords_hit": hit, "pass": bool(hit)})
        base.close()
        eng.close()
        report["models"][name] = {
            "load_s": load_s, "n": len(rows),
            "acc": round(sum(1 for r in rows if r["pass"]) / len(rows), 3),
            "avg_s": round(sum(r["seconds"] for r in rows) / len(rows), 3),
            "rows": rows,
        }
        print(f"== {name} load={load_s}s acc={report['models'][name]['acc']} avg_s={report['models'][name]['avg_s']}")
        for r in rows:
            print(("PASS " if r["pass"] else "FAIL "), r["q"], "|", r["answer"][:60], "|", r["keywords_hit"])
    out = ROOT / "results" / "eval_quality.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out)


if __name__ == "__main__":
    main()