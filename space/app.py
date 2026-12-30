"""EdgeDeck 魔搭创空间 Demo（Gradio）。

启动后自动在同一个容器里拉起 EdgeDeck 服务（CPU 后端，127.0.0.1:8099），
模型从魔搭下载到本地（首次约 2.4GB，之后复用缓存）。页面提供：
  1) 任务池演示：一次提交多条同前缀任务，观察前缀命中 / 排队 / 墙钟；
  2) 流式对话：看 TTFT 与前缀复用；
  3) 运行中取消 / 高优先级插队（长任务让出）；
  4) 资源与观测面板：分段前缀命中、p50/p95、云端熔断状态。

本地调试：
    pip install gradio litert-lm==0.21.0 litert-lm-api==0.21.0
    python space/app.py            # 若本机已有 EdgeDeck 在 8099（EDGE_EXTERNAL=1）则直接复用
环境变量：
    EDGE_DECK_URL   EdgeDeck 地址（默认 http://127.0.0.1:8099）
    EDGE_EXTERNAL=1 不自动拉起服务，直接连 EDGE_DECK_URL
    EDGE_BACKEND    自动拉起服务时的后端（默认 cpu）
    EDGE_MODEL      模型路径（默认 models/gemma-4-E2B-it.litertlm）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import gradio as gr

BASE_URL = os.environ.get("EDGE_DECK_URL", "http://127.0.0.1:8099").rstrip("/")
MODEL_URL = os.environ.get(
    "EDGE_MODEL_URL",
    "https://www.modelscope.cn/models/litert-community/gemma-4-E2B-it-litert-lm/resolve/master/gemma-4-E2B-it.litertlm",
)
DEFAULT_SYSTEM = "你是本地桌面 Agent 系统。回答必须简洁，不超过两句话。"
DEFAULT_PROMPT = "用一句话说明什么是 KV 缓存。"

_autostart_state = {"started": False, "error": None}


def http_json(path: str, obj: dict | None = None, timeout: float = 120):
    data = None if obj is None else json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers={"Content-Type": "application/json; charset=utf-8"},
                                 method="GET" if obj is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def deck_ready() -> bool:
    try:
        return bool(http_json("/api/stats", timeout=2).get("backend"))
    except Exception:  # noqa: BLE001
        return False


def _download_model(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "edge-deck-space"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(8 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dst)


def _autostart() -> None:
    """后台线程：确保 EdgeDeck 服务可用（必要时下载模型并拉起进程）。"""
    if os.environ.get("EDGE_EXTERNAL") == "1" or deck_ready():
        return
    if _autostart_state["started"]:
        return
    _autostart_state["started"] = True
    try:
        root = Path(__file__).resolve().parent
        model = Path(os.environ.get("EDGE_MODEL", root / "models" / "gemma-4-E2B-it.litertlm"))
        if not model.exists():
            _download_model(model)
        env = os.environ.copy()
        env.setdefault("EDGE_BACKEND", "cpu")
        env.setdefault("EDGE_PORT", "8099")
        env["EDGE_MODEL"] = str(model)
        env["EDGE_ROUTE"] = "local"
        env["PYTHONUNBUFFERED"] = "1"
        subprocess.Popen([sys.executable, "-m", "edge_deck.server"], cwd=str(root), env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:  # noqa: BLE001
        _autostart_state["error"] = f"{type(e).__name__}: {e}"


def _ensure():
    if not deck_ready() and not _autostart_state["started"]:
        _autostart()
    for _ in range(240):
        if deck_ready():
            return True
        time.sleep(1.0)
    return False


def status_md() -> str:
    if _ensure():
        try:
            s = http_json("/api/stats", timeout=5)
            circ = (s.get("routing") or {}).get("circuit") or {}
            lat = ((s.get("latency") or {}).get("local") or {}).get("total_ms") or {}
            return (f"**EdgeDeck 就绪** · 后端 `{s.get('backend')}` · 模型 `{s.get('model')}` · workers {s.get('workers')}  \n"
                    f"前缀命中 {s['prefix_cache']['hits']}/{s['prefix_cache']['hits'] + s['prefix_cache']['misses']}"
                    f"（分段部分命中 {s['prefix_cache'].get('partial_hits', 0)}）· p50/p95 {lat.get('p50', '-')}/{lat.get('p95', '-')} ms"
                    f" · 云端熔断 `{circ.get('state', '-')}`")
        except Exception as e:  # noqa: BLE001
            return f"服务可达但读取统计失败：{e}"
    err = _autostart_state.get("error")
    return "EdgeDeck 尚未就绪（CPU 后端首次加载模型需要一些时间）。" + (f" 启动错误：{err}" if err else "")


def stats_table():
    try:
        http_json("/api/stats", timeout=5)
    except Exception:  # noqa: BLE001
        _ensure()
    s = http_json("/api/stats", timeout=10)
    rows = []
    for provider, d in (s.get("latency") or {}).items():
        for metric in ("total_ms", "ttft_ms", "queue_wait_ms"):
            v = d.get(metric) or {}
            rows.append([provider, metric, d.get("n", 0), v.get("p50", "-"), v.get("p95", "-"), v.get("max", "-")])
    return rows


def submit_batch(system: str, prompt: str, count: int, priority: int, use_prefixes: bool):
    if not _ensure():
        return "服务未就绪", []
    count = int(max(1, min(8, count)))
    body = {"system": system, "prompt": prompt, "agent": "space-agent", "priority": int(priority), "count": count}
    if use_prefixes:
        # 演示 T24 分段前缀：把 system 拆成 角色 + 工具 + 知识库 三段（如果用户输入里用 | 分隔）
        segs = [s.strip() for s in system.split("|") if s.strip()]
        if len(segs) >= 2:
            body["prefixes"] = segs
    r = http_json("/api/tasks", body)
    ids = [t["id"] for t in r["tasks"]]
    return f"已提交 {len(ids)} 条任务：{', '.join(ids)}（agent 前缀 {body['agent']}）", list_tasks()


def list_tasks():
    try:
        ts = http_json("/api/tasks?limit=40", timeout=10)["tasks"]
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for t in reversed(ts):
        r = t.get("result") or {}
        rows.append([t["id"], t["agent"], t["status"], t["priority"],
                     t.get("queue_wait_s") if t.get("started_at") else "-",
                     t.get("runtime_s") if t.get("started_at") else "-",
                     r.get("prefix_cache_level") or "-", t.get("yields", 0),
                     (r.get("text") or t.get("error") or "")[:80]])
    return rows


def cancel_latest():
    if not _ensure():
        return "服务未就绪", []
    ts = http_json("/api/tasks?limit=40", timeout=10)["tasks"]
    target = None
    for t in reversed(ts):
        if t["status"] == "running" and not t.get("cancel_requested"):
            target = t
            break
    if target is None:
        for t in reversed(ts):
            if t["status"] == "queued":
                target = t
                break
    if target is None:
        return "没有可取消的任务", list_tasks()
    r = http_json(f"/api/tasks/{target['id']}/cancel", {})
    return f"已请求取消 {r['id']}（状态 {r['status']}，cancel_requested={r.get('cancel_requested')}）", list_tasks()


def stream_chat(system: str, prompt: str):
    if not _ensure():
        yield "服务未就绪"
        return
    t0 = time.perf_counter()
    body = json.dumps({"system": system, "prompt": prompt, "agent": "space-stream"}).encode("utf-8")
    req = urllib.request.Request(f"{BASE_URL}/api/chat/stream", data=body,
                                 headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    text, ttft = "", None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:  # noqa: BLE001
                continue
            if ev.get("event") == "delta":
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
                text += ev["delta"]
                yield f"⏱ TTFT {ttft:.0f} ms\n\n{text}"
            elif ev.get("event") == "done":
                res = ev.get("result") or {}
                yield (f"✅ 完成 · TTFT {(res.get('ttft_s') or 0) * 1000:.0f} ms · 推理 {(res.get('infer_s') or 0) * 1000:.0f} ms"
                       f" · 前缀 {res.get('prefix_cache_level')} · 路由 {res.get('provider')}\n\n{text}")
            elif ev.get("event") == "error":
                yield f"❌ {ev.get('error')}"


threading.Thread(target=_autostart, daemon=True).start()

with gr.Blocks(title="EdgeDeck · LiteRT 本地多 Agent 并发推理") as demo:
    gr.Markdown("# EdgeDeck · 本地多 Agent 并发推理与端云协同演示\n"
                "LiteRT-LM 之上的桌面推理服务层：优先级任务池、**分段最长前缀 KV 缓存**、运行中取消/长任务让出、**云端熔断退避**、p50/p95 观测。")
    status = gr.Markdown("正在检查 EdgeDeck 服务……")
    with gr.Tab("任务池"):
        system = gr.Textbox(label="系统前缀（用 | 分成 角色 | 工具 | 知识库 三段可演示分段前缀缓存）", value=DEFAULT_SYSTEM, lines=2)
        prompt = gr.Textbox(label="任务提示词", value=DEFAULT_PROMPT, lines=2)
        with gr.Row():
            count = gr.Slider(1, 8, value=3, step=1, label="一次提交条数")
            priority = gr.Slider(1, 9, value=5, step=1, label="优先级（1 最高）")
            use_prefixes = gr.Checkbox(value=True, label="按 | 分段前缀")
        with gr.Row():
            b_submit = gr.Button("提交任务", variant="primary")
            b_refresh = gr.Button("刷新任务池")
            b_cancel = gr.Button("取消/中止最近一个任务")
        msg = gr.Textbox(label="操作结果")
        table = gr.Dataframe(headers=["ID", "Agent", "状态", "优先", "排队(s)", "推理(s)", "前缀命中", "让出次数", "输出"],
                             interactive=False, label="任务池（最近 40 条）")
    with gr.Tab("流式对话"):
        s_sys = gr.Textbox(label="系统提示", value=DEFAULT_SYSTEM, lines=2)
        s_prompt = gr.Textbox(label="问题", value="什么是前缀缓存复用？", lines=2)
        b_stream = gr.Button("流式对话（看 TTFT）", variant="primary")
        out_stream = gr.Textbox(label="回答", lines=10)
    with gr.Tab("观测面板"):
        b_stats = gr.Button("刷新延迟分位数")
        stats_df = gr.Dataframe(headers=["provider", "指标", "样本数", "p50(ms)", "p95(ms)", "max(ms)"],
                                interactive=False, label="延迟 p50/p95")

    b_submit.click(submit_batch, [system, prompt, count, priority, use_prefixes], [msg, table])
    b_refresh.click(list_tasks, None, table)
    b_cancel.click(cancel_latest, None, [msg, table])
    b_stream.click(stream_chat, [s_sys, s_prompt], out_stream)
    b_stats.click(stats_table, None, stats_df)
    demo.load(status_md, None, status)
    demo.load(list_tasks, None, table)
    demo.load(stats_table, None, stats_df)

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
