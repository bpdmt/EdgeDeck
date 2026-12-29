"""EdgeDeck 服务层：LiteRT-LM 本地推理 + 任务池 + 子 Agent + 共享前缀 KV 缓存 + 资源统计。

零额外依赖（Python 标准库），启动：
    .venv\\Scripts\\python.exe -m edge_deck.server
环境变量：
    EDGE_MODEL   模型路径（默认 models/gemma-4-E2B-it.litertlm）
    EDGE_BACKEND cpu | gpu（默认 cpu）
    EDGE_MAX_TOKENS  KV 上限（默认 2048）
    EDGE_WORKERS  推理 worker / 并发上限（默认 GPU=2、CPU=1；多 Session 重叠 decode 实测 GPU 收益约 1.5×）
    EDGE_PORT     端口（默认 8099）
    EDGE_PREFIX_CACHE_MAX 前缀 KV 母本上限（默认 8）
    云端费用估算：EDGE_CLOUD_PRICE_IN / EDGE_CLOUD_PRICE_OUT（美元 / 1M tokens，默认 0）
API：
    POST /api/tasks            {system,prompt,agent,title,priority,count} 提交任务（count 可一次提交多条）
    GET  /api/tasks            任务池列表（最近 100 条）
    GET  /api/tasks/<id>       单个任务
    POST /api/tasks/<id>/cancel 取消排队中的任务
    POST /api/chat             同步对话（内部走任务池）
    POST /v1/chat/completions  OpenAI 兼容（内部走任务池）
    GET  /api/stats            资源面板数据
    GET  /                     控制台页面
"""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import queue
import threading
import time
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import litert_lm

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(Path(os.environ.get("EDGE_MODEL", ROOT / "models" / "gemma-4-E2B-it.litertlm")).resolve())
BACKEND = os.environ.get("EDGE_BACKEND", "cpu").lower()
MAX_TOKENS = int(os.environ.get("EDGE_MAX_TOKENS", "2048"))
WORKERS = int(os.environ.get("EDGE_WORKERS", "2" if BACKEND == "gpu" else "1"))
PORT = int(os.environ.get("EDGE_PORT", "8099"))
PREFIX_CACHE_MAX = int(os.environ.get("EDGE_PREFIX_CACHE_MAX", "8"))
TASK_HISTORY_MAX = 200

# 端云混合路由配置
CLOUD_BASE = os.environ.get("EDGE_CLOUD_BASE_URL", "").rstrip("/")   # 例：https://api.example.com/v1
CLOUD_KEY = os.environ.get("EDGE_CLOUD_API_KEY", "")
CLOUD_MODEL = os.environ.get("EDGE_CLOUD_MODEL", "gpt-4o-mini")
ROUTE_DEFAULT = os.environ.get("EDGE_ROUTE", "auto")                  # local | cloud | auto
CLOUD_THRESHOLD_CHARS = int(os.environ.get("EDGE_CLOUD_THRESHOLD_CHARS", "300"))
ROUTE_QUEUE_THRESHOLD = int(os.environ.get("EDGE_ROUTE_QUEUE_THRESHOLD", "2"))
CLOUD_TIMEOUT_S = float(os.environ.get("EDGE_CLOUD_TIMEOUT_S", "30"))
CLOUD_FALLBACK = os.environ.get("EDGE_CLOUD_FALLBACK", "1") == "1"
# 云端费用估算（美元 / 1M tokens；默认 0 表示未配置单价）
CLOUD_PRICE_IN = float(os.environ.get("EDGE_CLOUD_PRICE_IN", "0"))
CLOUD_PRICE_OUT = float(os.environ.get("EDGE_CLOUD_PRICE_OUT", "0"))


def _text_of(resp_or_msg) -> str:
    """兼容 Message(contents) 与 Responses(texts)。"""
    t = getattr(resp_or_msg, "texts", None)
    if t:
        return "".join(t)
    return str(getattr(resp_or_msg, "contents", ""))


class PrefixKVCache:
    """system 前缀 → 已 prefill 的 Session（KV 状态），命中时 clone 复用。

    并发 miss 同一前缀时用 singleflight 合并：只有第一个线程做 prefill，其余线程等待后命中。
    """

    def __init__(self, engine, max_entries: int = PREFIX_CACHE_MAX):
        self.engine = engine
        self.max_entries = max_entries
        self._d: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}
        self.hits = 0
        self.misses = 0
        self.dedup_waits = 0

    @staticmethod
    def _key(prefix: str) -> str:
        return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]

    def acquire(self, prefix: str):
        """返回 (session, hit, prefill_s)。命中时返回 clone；未命中时新建并 prefill 后缓存母本。"""
        if not prefix:
            return self.engine.create_session(), False, 0.0
        key = self._key(prefix)
        while True:
            with self._lock:
                base = self._d.get(key)
                if base is not None:
                    self._d.move_to_end(key)
                    self.hits += 1
                    return base.clone(), True, 0.0
                ev = self._inflight.get(key)
                if ev is None:
                    ev = threading.Event()
                    self._inflight[key] = ev
                    owner = True
                else:
                    self.dedup_waits += 1
                    owner = False
            if not owner:
                ev.wait()
                continue
            try:
                t0 = time.perf_counter()
                base = self.engine.create_session()
                base.run_prefill([prefix])
                prefill_s = time.perf_counter() - t0
                with self._lock:
                    self.misses += 1
                    self._d[key] = base
                    while len(self._d) > self.max_entries:
                        _, old = self._d.popitem(last=False)
                        try:
                            old.close()
                        except Exception:
                            pass
                    sess = base.clone()
                return sess, False, prefill_s
            finally:
                with self._lock:
                    self._inflight.pop(key, None)
                ev.set()


class Task:
    __slots__ = ("id", "title", "agent", "system", "prompt", "priority", "status", "created_at",
                 "started_at", "finished_at", "result", "error", "done", "seq", "stream_q", "route")

    def __init__(self, seq, id, title, agent, system, prompt, priority, stream: bool = False, route: str = "auto"):
        self.seq = seq
        self.id = id
        self.title = title
        self.agent = agent
        self.system = system
        self.prompt = prompt
        self.priority = priority
        self.route = route
        self.status = "queued"
        self.created_at = time.time()
        self.started_at = None
        self.finished_at = None
        self.result = None
        self.error = None
        self.done = threading.Event()
        self.stream_q: queue.Queue | None = queue.Queue() if stream else None

    def snapshot(self) -> dict:
        return {
            "id": self.id, "title": self.title, "agent": self.agent, "priority": self.priority,
            "status": self.status, "created_at": round(self.created_at, 3),
            "started_at": round(self.started_at, 3) if self.started_at else None,
            "finished_at": round(self.finished_at, 3) if self.finished_at else None,
            "queue_wait_s": round((self.started_at or time.time()) - self.created_at, 3),
            "runtime_s": round((self.finished_at or time.time()) - (self.started_at or time.time()), 3) if self.started_at else 0,
            "result": self.result, "error": self.error,
        }


class TaskPool:
    """优先级任务池：queued → running → done/error/cancelled，worker 从堆中按 (priority, seq) 取任务。"""

    def __init__(self, run_fn, workers: int):
        self.run_fn = run_fn
        self.workers = workers
        self._cond = threading.Condition()
        self._tasks: OrderedDict[str, Task] = OrderedDict()
        self._heap: list[tuple[int, int, str]] = []
        self._seq = 0
        self._running = 0
        for i in range(workers):
            threading.Thread(target=self._worker, daemon=True, name=f"edge-worker-{i}").start()

    def submit(self, system: str, prompt: str, agent: str = "default", title: str = "",
               priority: int = 5, task_id: str | None = None, stream: bool = False, route: str = "auto",
               immediate: bool = False) -> Task:
        with self._cond:
            self._seq += 1
            tid = task_id or f"t{self._seq:04d}"
            task = Task(self._seq, tid, title or prompt[:24], agent, system, prompt, priority, stream=stream, route=route)
            self._tasks[tid] = task
            if immediate:
                threading.Thread(target=self._run_task, args=(task,), daemon=True, name="edge-cloud").start()
            else:
                heapq.heappush(self._heap, (priority, self._seq, tid))
            while len(self._tasks) > TASK_HISTORY_MAX:
                old_id, old = next(iter(self._tasks.items()))
                if old.status in ("queued", "running"):
                    break
                self._tasks.popitem(last=False)
            self._cond.notify_all()
        return task

    def get(self, tid: str) -> dict | None:
        with self._cond:
            t = self._tasks.get(tid)
            return t.snapshot() if t else None

    def list(self, limit: int = 100) -> list[dict]:
        with self._cond:
            tasks = list(self._tasks.values())[-limit:]
            return [t.snapshot() for t in tasks]

    def cancel(self, tid: str) -> dict | None:
        with self._cond:
            t = self._tasks.get(tid)
            if not t:
                return None
            if t.status == "queued":
                t.status = "cancelled"
                t.finished_at = time.time()
                t.done.set()
                self._cond.notify_all()
            return t.snapshot()

    def counts(self) -> dict:
        with self._cond:
            c = {"queued": 0, "running": 0, "done": 0, "error": 0, "cancelled": 0}
            for t in self._tasks.values():
                c[t.status] = c.get(t.status, 0) + 1
            c["running"] = self._running
            return c

    def _worker(self):
        while True:
            with self._cond:
                while True:
                    if not self._heap:
                        self._cond.wait()
                        continue
                    _, _, tid = heapq.heappop(self._heap)
                    t = self._tasks.get(tid)
                    if t is not None and t.status == "queued":
                        break
            self._run_task(t)

    def _run_task(self, t: Task):
        with self._cond:
            t.status = "running"
            t.started_at = time.time()
            self._running += 1
        try:
            res = self.run_fn(t)
            t.result = res
            t.status = "done"
            if t.stream_q is not None:
                t.stream_q.put(("done", res))
        except Exception as e:  # noqa: BLE001
            t.error = f"{type(e).__name__}: {e}"
            t.status = "error"
            if t.stream_q is not None:
                t.stream_q.put(("error", t.error))
        finally:
            t.finished_at = time.time()
            with self._cond:
                self._running -= 1
                self._cond.notify_all()
            t.done.set()


class Deck:
    def __init__(self):
        t0 = time.perf_counter()
        backend = litert_lm.Backend.GPU if BACKEND == "gpu" else litert_lm.Backend.CPU
        self.engine = litert_lm.Engine(MODEL, backend=backend, max_num_tokens=MAX_TOKENS)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.cache = PrefixKVCache(self.engine)
        self.pool = TaskPool(self._execute, WORKERS)
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.requests = 0
        self.done = 0
        self.errors = 0
        self.recent: list[dict] = []
        self.agents: dict[str, dict] = {}
        self.route_counts = {"local": 0, "cloud": 0, "cloud_fallback": 0}
        self.tokens = {"prompt": 0, "completion": 0, "cloud_cost_usd": 0.0}

    # ---------- token 用量与费用估算 ----------
    def _count_tokens(self, text: str):
        if not text:
            return 0
        try:
            return len(self.engine.tokenize(text))
        except Exception:  # noqa: BLE001
            return None

    def _usage(self, system: str, prompt: str, text: str, provider: str) -> dict:
        pt, ct = self._count_tokens(system), self._count_tokens(prompt)
        comp = self._count_tokens(text)
        prompt_tokens = None if pt is None or ct is None else pt + ct
        total = None if prompt_tokens is None or comp is None else prompt_tokens + comp
        cost = 0.0
        if provider == "cloud" and prompt_tokens is not None and comp is not None:
            cost = round((prompt_tokens * CLOUD_PRICE_IN + comp * CLOUD_PRICE_OUT) / 1_000_000, 8)
        elif provider == "cloud":
            cost = None
        with self.lock:
            if prompt_tokens is not None:
                self.tokens["prompt"] += prompt_tokens
            if comp is not None:
                self.tokens["completion"] += comp
            if cost:
                self.tokens["cloud_cost_usd"] = round(self.tokens["cloud_cost_usd"] + cost, 8)
        return {
            "prompt_tokens": prompt_tokens if prompt_tokens is not None else -1,
            "completion_tokens": comp if comp is not None else -1,
            "total_tokens": total if total is not None else -1,
            "estimated_cost_usd": cost if cost is not None else -1,
            "price_per_1m_usd": {"input": CLOUD_PRICE_IN, "output": CLOUD_PRICE_OUT} if provider == "cloud" else None,
        }

    # ---------- 端云路由 ----------
    def _resolve_route(self, task: Task) -> str:
        req = (task.route or "auto").lower()
        if req == "cloud" and CLOUD_BASE:
            return "cloud"
        return "local"

    def _call_cloud(self, task: Task) -> tuple[str, float]:
        """云端调用；task.stream_q 非空时走云端 SSE 并逐块转发。返回 (text, ttft_s)。"""
        t0 = time.perf_counter()
        stream = task.stream_q is not None
        body = {
            "model": CLOUD_MODEL, "stream": stream,
            "messages": [{"role": "system", "content": task.system}, {"role": "user", "content": task.prompt}],
        }
        req = urllib.request.Request(
            f"{CLOUD_BASE}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {CLOUD_KEY}"},
            method="POST",
        )
        if not stream:
            with urllib.request.urlopen(req, timeout=CLOUD_TIMEOUT_S) as r:
                data = json.loads(r.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"], time.perf_counter() - t0
        parts = []
        ttft = None
        with urllib.request.urlopen(req, timeout=CLOUD_TIMEOUT_S) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(delta)
                    task.stream_q.put(("chunk", delta))
        return "".join(parts), ttft if ttft is not None else (time.perf_counter() - t0)

    def _execute(self, task: Task) -> dict:
        route = self._resolve_route(task)
        fallback = False
        if route == "cloud":
            try:
                t0 = time.perf_counter()
                text, cloud_ttft = self._call_cloud(task)
                t_end = time.perf_counter()
                res = {
                    "text": text, "agent": task.agent, "route": "cloud", "provider": "cloud", "fallback": False,
                    "ttft_s": round(cloud_ttft, 3),
                    "prefix_cache_hit": False, "prefix_prefill_s": 0.0,
                    "queue_wait_s": round(task.started_at - task.created_at, 3),
                    "infer_s": round(t_end - t0, 3),
                    "total_s": round(time.time() - task.created_at, 3),
                }
                res["usage"] = self._usage(task.system, task.prompt, text, "cloud")
                with self.lock:
                    self.done += 1
                    self.route_counts["cloud"] += 1
                    self.recent = (self.recent + [res])[-20:]
                    a = self.agents.setdefault(task.agent, {"requests": 0})
                    a["requests"] += 1
                return res
            except Exception as e:  # noqa: BLE001
                if not CLOUD_FALLBACK:
                    raise
                fallback = True
                with self.lock:
                    self.route_counts["cloud_fallback"] += 1
        t0 = time.perf_counter()
        sess, hit, prefill_s = self.cache.acquire(task.system)
        try:
            sess.run_prefill([task.prompt])
            if task.stream_q is not None:
                parts = []
                ttft_s = None
                for chunk in sess.run_decode_stream():
                    delta = "".join(getattr(chunk, "texts", []) or [])
                    if not delta:
                        continue
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    parts.append(delta)
                    task.stream_q.put(("chunk", delta))
                text = "".join(parts)
            else:
                resp = sess.run_decode()
                text = _text_of(resp)
                ttft_s = None
            t_end = time.perf_counter()
        finally:
            try:
                sess.close()
            except Exception:
                pass
        res = {
            "text": text, "agent": task.agent, "route": route, "provider": "local", "fallback": fallback,
            "prefix_cache_hit": hit,
            "prefix_prefill_s": round(prefill_s, 3),
            "queue_wait_s": round(task.started_at - task.created_at, 3),
            "infer_s": round(t_end - t0, 3),
            "total_s": round(time.time() - task.created_at, 3),
        }
        if ttft_s is not None:
            res["ttft_s"] = round(ttft_s, 3)
        res["usage"] = self._usage(task.system, task.prompt, text, "local")
        with self.lock:
            self.done += 1
            self.route_counts["local"] += 1
            self.recent = (self.recent + [res])[-20:]
            a = self.agents.setdefault(task.agent, {"requests": 0})
            a["requests"] += 1
        return res

    def submit(self, system: str, prompt: str, agent: str = "default", title: str = "",
               priority: int = 5, stream: bool = False, route: str | None = None) -> Task:
        with self.lock:
            self.requests += 1
        req = (route or ROUTE_DEFAULT or "auto").lower()
        if req == "auto":
            if not CLOUD_BASE:
                req = "local"
            elif self.pool.counts()["queued"] >= ROUTE_QUEUE_THRESHOLD:
                req = "cloud"  # 本地排队积压 → 立即溢出云端（独立线程，不占本地 worker）
            elif (len(system) + len(prompt)) >= CLOUD_THRESHOLD_CHARS:
                req = "cloud"  # 长上下文 → 云端
            else:
                req = "local"
        if req == "cloud" and not CLOUD_BASE:
            req = "local"
        return self.pool.submit(system, prompt, agent, title, priority, stream=stream, route=req,
                                immediate=(req == "cloud"))

    def chat_sync(self, system: str, prompt: str, agent: str = "default", route: str | None = None):
        t = self.submit(system, prompt, agent, priority=0, route=route)
        t.done.wait()
        if t.status == "error":
            self.errors += 1
            return False, t.error
        return True, t.result

    def stats(self) -> dict:
        with self.lock:
            s = {
                "started_at": self.started_at, "uptime_s": round(time.time() - self.started_at, 1),
                "model": Path(MODEL).name, "backend": BACKEND, "max_tokens": MAX_TOKENS,
                "workers": WORKERS, "load_s": self.load_s,
                "requests": self.requests, "done": self.done, "errors": self.errors,
                "prefix_cache": {"hits": self.cache.hits, "misses": self.cache.misses, "dedup_waits": self.cache.dedup_waits},
                "tokens": dict(self.tokens),
                "agents": dict(self.agents), "recent": list(self.recent),
                "routing": {
                    "default": ROUTE_DEFAULT, "cloud_configured": bool(CLOUD_BASE),
                    "cloud_model": CLOUD_MODEL if CLOUD_BASE else None,
                    "cloud_threshold_chars": CLOUD_THRESHOLD_CHARS,
                    "cloud_fallback": CLOUD_FALLBACK, "counts": dict(self.route_counts),
                    "cloud_price_per_1m_usd": {"input": CLOUD_PRICE_IN, "output": CLOUD_PRICE_OUT},
                },
            }
        s["pool"] = self.pool.counts()
        s["active"] = s["pool"]["running"]
        s["queued"] = s["pool"]["queued"]
        return s


DECK: Deck | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "EdgeDeck/0.2"

    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()

    # ---------- SSE 工具 ----------
    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def _sse(self, obj):
        payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):
        if self.path.startswith("/api/stats"):
            self._send(200, DECK.stats())
        elif self.path.startswith("/api/tasks/"):
            tid = self.path.split("/api/tasks/")[1].split("?")[0]
            t = DECK.pool.get(tid)
            self._send(200, t) if t else self._send(404, {"error": "task not found"})
        elif self.path.startswith("/api/tasks"):
            lim = 100
            if "limit=" in self.path:
                try:
                    lim = int(self.path.split("limit=")[1].split("&")[0])
                except ValueError:
                    pass
            self._send(200, {"tasks": DECK.pool.list(lim), "counts": DECK.pool.counts()})
        elif self.path == "/" or self.path.startswith("/index"):
            html = (ROOT / "edge_deck" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = self._body()
        except Exception as e:  # noqa: BLE001
            self._send(400, {"error": f"bad json: {e}"})
            return

        if self.path.startswith("/api/tasks/") and self.path.endswith("/cancel"):
            tid = self.path.split("/api/tasks/")[1].rsplit("/cancel", 1)[0]
            t = DECK.pool.cancel(tid)
            self._send(200, t) if t else self._send(404, {"error": "task not found"})
            return

        if self.path.startswith("/api/tasks"):
            system = body.get("system", "")
            prompt = body.get("prompt", "")
            agent = body.get("agent", "default")
            title = body.get("title", "")
            priority = int(body.get("priority", 5))
            route = body.get("route")
            count = max(1, min(int(body.get("count", 1)), 20))
            tasks = []
            for i in range(count):
                p = prompt if count == 1 else f"{prompt}（任务{i + 1}/{count}）"
                a = agent if count == 1 else f"{agent}-{i + 1}"
                t = DECK.submit(system, p, a, title, priority, route=route)
                tasks.append(t.snapshot())
            self._send(202, {"tasks": tasks})
            return

        if self.path.startswith("/api/chat/stream"):
            system = body.get("system", "")
            prompt = body.get("prompt") or body.get("message") or ""
            agent = body.get("agent", "default")
            task = DECK.submit(system, prompt, agent, priority=0, stream=True, route=body.get("route"))
            self._sse_start()
            self._sse({"event": "accepted", "task_id": task.id})
            while True:
                kind, val = task.stream_q.get()
                if kind == "chunk":
                    self._sse({"event": "delta", "delta": val})
                elif kind == "done":
                    self._sse({"event": "done", "result": val})
                    self._sse("[DONE]")
                    break
                else:
                    self._sse({"event": "error", "error": val})
                    self._sse("[DONE]")
                    break
            return

        if self.path.startswith("/api/chat"):
            system = body.get("system", "")
            prompt = body.get("prompt") or body.get("message") or ""
            agent = body.get("agent", "default")
            t = DECK.submit(system, prompt, agent, priority=0, route=body.get("route"))
            t.done.wait()
            if t.status == "error":
                DECK.errors += 1
                ok, res = False, t.error
            else:
                ok, res = True, t.result
            self._send(200 if ok else 500, res if ok else {"error": res})
            return

        if self.path.startswith("/v1/chat/completions"):
            msgs = body.get("messages", [])
            system = "\n".join(m["content"] for m in msgs if m.get("role") == "system")
            user = "\n".join(m["content"] for m in msgs if m.get("role") == "user")
            agent = body.get("metadata", {}).get("agent", "openai")
            route = body.get("metadata", {}).get("route")
            if body.get("stream"):
                task = DECK.submit(system, user, agent, priority=0, stream=True, route=route)
                self._sse_start()
                cid = f"chatcmpl-edgedeck-{int(time.time() * 1000)}"
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                           "model": body.get("model", "gemma-4-E2B-it-litertlm"),
                           "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
                while True:
                    kind, val = task.stream_q.get()
                    if kind == "chunk":
                        self._sse({"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                                   "model": body.get("model", "gemma-4-E2B-it-litertlm"),
                                   "choices": [{"index": 0, "delta": {"content": val}, "finish_reason": None}]})
                    elif kind == "done":
                        self._sse({"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                                   "model": body.get("model", "gemma-4-E2B-it-litertlm"),
                                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                   "usage": val.get("usage"),
                                   "x_edgedeck": val})
                        self._sse("[DONE]")
                        break
                    else:
                        self._sse({"error": val})
                        self._sse("[DONE]")
                        break
                return
            ok, res = DECK.chat_sync(system, user, agent, route=route)
            if not ok:
                self._send(500, {"error": res})
                return
            self._send(200, {
                "id": f"chatcmpl-edgedeck-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "gemma-4-E2B-it-litertlm"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]}, "finish_reason": "stop"}],
                "usage": res.get("usage") or {"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1},
                "x_edgedeck": res,
            })
            return

        self._send(404, {"error": "not found"})


def main():
    global DECK
    print(json.dumps({"event": "loading", "model": MODEL, "backend": BACKEND, "workers": WORKERS}, ensure_ascii=False), flush=True)
    DECK = Deck()
    print(json.dumps({"event": "ready", "port": PORT, "load_s": DECK.load_s}, ensure_ascii=False), flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()