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
    分段最长前缀缓存：请求可带 prefixes=[system, tools, kb]（或 body.prefix_segments），
      服务端按「最长已缓存前缀」命中，只 prefill 剩余分段，命中级别记录在 prefix_cache_level
    云端费用估算：EDGE_CLOUD_PRICE_IN / EDGE_CLOUD_PRICE_OUT（美元 / 1M tokens，默认 0）
    云端熔断：EDGE_CB_FAIL_THRESHOLD 连续失败阈值（默认 3）、EDGE_CB_COOLDOWN_S 冷却秒（默认 10）
    让出：EDGE_YIELD_GRACE_S 流式任务运行超过该秒数且池中有更高优先级等待时让出（默认 1.0，0 关闭）、EDGE_YIELD_MAX 最多让出次数（默认 2）
    云端透传：EDGE_CLOUD_MAX_TOKENS（默认 0 不传）、EDGE_CLOUD_TEMPERATURE（默认空不传）、EDGE_CLOUD_HEADERS（JSON 对象，额外请求头）
API：
    POST /api/tasks            {system,prompt,agent,title,priority,count,prefixes} 提交任务（count 可一次提交多条）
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
CLOUD_MAX_TOKENS = int(os.environ.get("EDGE_CLOUD_MAX_TOKENS", "0"))
CLOUD_TEMPERATURE = os.environ.get("EDGE_CLOUD_TEMPERATURE", "")
try:
    CLOUD_EXTRA_HEADERS = json.loads(os.environ.get("EDGE_CLOUD_HEADERS", "") or "{}")
    if not isinstance(CLOUD_EXTRA_HEADERS, dict):
        CLOUD_EXTRA_HEADERS = {}
except json.JSONDecodeError:
    CLOUD_EXTRA_HEADERS = {}
# 熔断退避（T25）
CB_FAIL_THRESHOLD = int(os.environ.get("EDGE_CB_FAIL_THRESHOLD", "3"))
CB_COOLDOWN_S = float(os.environ.get("EDGE_CB_COOLDOWN_S", "10"))
# 长任务让出（T26）
YIELD_GRACE_S = float(os.environ.get("EDGE_YIELD_GRACE_S", "1.0"))
YIELD_MAX = int(os.environ.get("EDGE_YIELD_MAX", "2"))
# 延迟观测窗口（T27）
LATENCY_WINDOW = 500


class _TaskYield(Exception):
    """流式长任务让出：高优先级任务在排队时主动中止当前 decode，稍后重新排队。"""


def _percentile(sorted_vals: list[float], q: float) -> float:
    """线性插值百分位数（q ∈ [0,100]），输入已升序。"""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


class CircuitBreaker:
    """云端熔断器：closed →（连续失败达阈值）open →（冷却到期）half_open 探测 → closed / open。

    allow() 决定是否放行云端调用；auto 路由在熔断打开期间直接走本地，不再打云端。
    """

    def __init__(self, fail_threshold: int = CB_FAIL_THRESHOLD, cooldown_s: float = CB_COOLDOWN_S):
        self.fail_threshold = max(1, int(fail_threshold))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._lock = threading.Lock()
        self.state = "closed"
        self.failures = 0
        self.trips = 0
        self.rejected = 0
        self.opened_at: float | None = None
        self.probe_inflight = False
        self.last_error = None

    def allow(self) -> bool:
        with self._lock:
            now = time.time()
            if self.state == "closed":
                return True
            if self.state == "open":
                if self.opened_at is not None and (now - self.opened_at) >= self.cooldown_s:
                    self.state = "half_open"
                    self.probe_inflight = True
                    return True
                self.rejected += 1
                return False
            # half_open：只放行一个探测请求
            if not self.probe_inflight:
                self.probe_inflight = True
                return True
            self.rejected += 1
            return False

    def available(self) -> bool:
        """只读探测：auto 路由阶段判断云端当前是否可用（不消耗半开探测名额）。"""
        with self._lock:
            if self.state == "closed":
                return True
            if self.state == "open" and self.opened_at is not None and (time.time() - self.opened_at) >= self.cooldown_s:
                return True
            return False

    def record_success(self):
        with self._lock:
            self.state = "closed"
            self.failures = 0
            self.opened_at = None
            self.probe_inflight = False

    def record_failure(self, err: str = ""):
        with self._lock:
            self.failures += 1
            self.last_error = str(err)[:200]
            if self.state == "half_open" or self.failures >= self.fail_threshold:
                self.state = "open"
                self.opened_at = time.time()
                self.trips += 1
                self.probe_inflight = False

    def snapshot(self) -> dict:
        with self._lock:
            retry_in = None
            if self.state == "open" and self.opened_at is not None:
                retry_in = round(max(0.0, self.cooldown_s - (time.time() - self.opened_at)), 2)
            return {
                "state": self.state, "failures": self.failures, "trips": self.trips,
                "rejected": self.rejected, "fail_threshold": self.fail_threshold,
                "cooldown_s": self.cooldown_s, "retry_in_s": retry_in, "last_error": self.last_error,
            }


def _text_of(resp_or_msg) -> str:
    """兼容 Message(contents) 与 Responses(texts)。"""
    t = getattr(resp_or_msg, "texts", None)
    if t:
        return "".join(t)
    return str(getattr(resp_or_msg, "contents", ""))


class PrefixKVCache:
    """前缀 → 已 prefill 的 Session（KV 状态），命中时 clone 复用。

    T24：支持分段前缀（如 [system, tools, kb]）。chunk 边界天然是 token 边界，可逐段复用 KV：
      1) 整段（full）命中 → 直接 clone，零 prefill；
      2) 部分命中 → 取最长的已缓存累积前缀 k 段（k<n-1 → 1），clone 后只 prefill 剩余段；
      3) 全部未命中 → 新建 Session，prefill 整段并缓存为母本。
    母本以「累积前缀全文」的哈希为 key 存入 LRU；请求结束后把完整累积前缀缓存下来，供更长前缀复用。
    并发 miss 同一前缀时用 singleflight 合并：只有第一个线程做 prefill，其余线程等待后命中。
    """

    SEG_SEP = "\n\n"

    def __init__(self, engine, max_entries: int = PREFIX_CACHE_MAX):
        self.engine = engine
        self.max_entries = max_entries
        self._d: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}
        self.hits = 0
        self.misses = 0
        self.partial_hits = 0
        self.dedup_waits = 0

    @staticmethod
    def _key(prefix: str) -> str:
        return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def join_segments(cls, segs: list[str]) -> str:
        return cls.SEG_SEP.join(s for s in segs if s)

    def _store(self, key: str, base) -> None:
        """持锁调用：写入母本并做 LRU 淘汰。"""
        self._d[key] = base
        self._d.move_to_end(key)
        while len(self._d) > self.max_entries:
            _, old = self._d.popitem(last=False)
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass

    def acquire(self, prefix: str = "", segments: list[str] | None = None):
        """返回 (session, hit, prefill_s, matched_segments, total_segments)。

        hit=True 表示至少复用了 1 段已缓存前缀（整段命中或部分命中）；matched==total 即整段命中。
        """
        raw = list(segments) if segments else ([prefix] if prefix else [])
        segs = [s for s in raw if s]
        if not segs:
            return self.engine.create_session(), False, 0.0, 0, 0
        total = len(segs)
        full = self.join_segments(segs)
        key = self._key(full)
        while True:
            with self._lock:
                base = self._d.get(key)
                if base is not None:
                    self._d.move_to_end(key)
                    self.hits += 1
                    return base.clone(), True, 0.0, total, total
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
                # 最长已缓存累积前缀 k 段（从 n-1 往 1 找）
                matched, parent = 0, None
                for k in range(total - 1, 0, -1):
                    with self._lock:
                        b = self._d.get(self._key(self.join_segments(segs[:k])))
                        if b is not None:
                            self._d.move_to_end(self._key(self.join_segments(segs[:k])))
                            matched, parent = k, b
                            break
                t0 = time.perf_counter()
                if parent is not None:
                    base = parent.clone()
                    rest = self.join_segments(segs[matched:])
                    if rest:
                        base.run_prefill([rest])
                else:
                    base = self.engine.create_session()
                    base.run_prefill([full])
                prefill_s = time.perf_counter() - t0
                with self._lock:
                    self.misses += 1
                    if matched:
                        self.partial_hits += 1
                    self._store(key, base)
                    sess = base.clone()
                return sess, matched > 0, prefill_s, matched, total
            finally:
                with self._lock:
                    self._inflight.pop(key, None)
                ev.set()


class Task:
    __slots__ = ("id", "title", "agent", "system", "prompt", "priority", "status", "created_at",
                 "started_at", "finished_at", "result", "error", "done", "seq", "stream_q", "route",
                 "segments", "cancel_requested", "cancel_fn", "yields")

    def __init__(self, seq, id, title, agent, system, prompt, priority, stream: bool = False, route: str = "auto",
                 segments: list[str] | None = None):
        self.seq = seq
        self.id = id
        self.title = title
        self.agent = agent
        self.system = system
        self.prompt = prompt
        self.priority = priority
        self.route = route
        self.segments = [s for s in (segments or ([system] if system else [])) if s]
        self.cancel_requested = False
        self.cancel_fn = None
        self.yields = 0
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
            "segments": len(self.segments), "yields": self.yields, "cancel_requested": self.cancel_requested,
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
               immediate: bool = False, segments: list[str] | None = None) -> Task:
        with self._cond:
            self._seq += 1
            tid = task_id or f"t{self._seq:04d}"
            task = Task(self._seq, tid, title or prompt[:24], agent, system, prompt, priority, stream=stream, route=route,
                        segments=segments)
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
        """取消任务：排队中直接移除；运行中置 cancel_requested 并调用 Session.cancel_process() 中断 decode。"""
        fn = None
        with self._cond:
            t = self._tasks.get(tid)
            if not t:
                return None
            if t.status == "queued":
                t.status = "cancelled"
                t.finished_at = time.time()
                t.done.set()
                self._cond.notify_all()
            elif t.status == "running":
                t.cancel_requested = True
                fn = t.cancel_fn
            snap = t.snapshot()
        if fn is not None:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass
        return snap

    def has_higher_priority_waiting(self, prio: int) -> bool:
        """池中是否有优先级数字更小（更紧急）的任务在排队。"""
        with self._cond:
            for p, _, tid in self._heap:
                if p >= prio:
                    break
                t = self._tasks.get(tid)
                if t is not None and t.status == "queued":
                    return True
            return False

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
        requeued = False
        try:
            res = self.run_fn(t)
            if t.cancel_requested:
                t.status = "cancelled"
                t.error = "cancelled by user"
                if t.stream_q is not None:
                    t.stream_q.put(("error", "cancelled by user"))
            else:
                t.result = res
                t.status = "done"
                if t.stream_q is not None:
                    t.stream_q.put(("done", res))
        except _TaskYield:
            requeued = not t.cancel_requested
            if not requeued:
                t.status = "cancelled"
                t.error = "cancelled by user"
                if t.stream_q is not None:
                    t.stream_q.put(("error", "cancelled by user"))
        except Exception as e:  # noqa: BLE001
            if t.cancel_requested:
                t.status = "cancelled"
                t.error = "cancelled by user"
                if t.stream_q is not None:
                    t.stream_q.put(("error", "cancelled by user"))
            else:
                t.error = f"{type(e).__name__}: {e}"
                t.status = "error"
                if t.stream_q is not None:
                    t.stream_q.put(("error", t.error))
        finally:
            with self._cond:
                self._running -= 1
                if requeued:
                    # 长任务让出：回到排队堆，等待更紧急的任务先跑
                    t.status = "queued"
                    t.started_at = None
                    t.cancel_fn = None
                    heapq.heappush(self._heap, (t.priority, t.seq, t.id))
                self._cond.notify_all()
            if not requeued:
                t.finished_at = time.time()
                t.cancel_fn = None
                t.done.set()


class Deck:
    def __init__(self):
        t0 = time.perf_counter()
        backend = litert_lm.Backend.GPU if BACKEND == "gpu" else litert_lm.Backend.CPU
        self.engine = litert_lm.Engine(MODEL, backend=backend, max_num_tokens=MAX_TOKENS)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.cache = PrefixKVCache(self.engine)
        self.pool = TaskPool(self._execute, WORKERS)
        self.breaker = CircuitBreaker(CB_FAIL_THRESHOLD, CB_COOLDOWN_S)
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.requests = 0
        self.done = 0
        self.errors = 0
        self.recent: list[dict] = []
        self.agents: dict[str, dict] = {}
        self.route_counts = {"local": 0, "cloud": 0, "cloud_fallback": 0, "circuit_rejected": 0}
        self.tokens = {"prompt": 0, "completion": 0, "cloud_cost_usd": 0.0}
        # T27 延迟观测：按 provider 记录最近 LATENCY_WINDOW 条样本
        self.latency: dict[str, dict[str, list[float]]] = {
            "local": {"queue_wait_ms": [], "ttft_ms": [], "infer_ms": [], "total_ms": []},
            "cloud": {"queue_wait_ms": [], "ttft_ms": [], "infer_ms": [], "total_ms": []},
        }

    def _observe(self, provider: str, res: dict) -> None:
        if provider not in self.latency:
            return
        with self.lock:
            d = self.latency[provider]
            for key, src in (("queue_wait_ms", "queue_wait_s"), ("ttft_ms", "ttft_s"),
                             ("infer_ms", "infer_s"), ("total_ms", "total_s")):
                v = res.get(src)
                if v is None:
                    continue
                arr = d[key]
                arr.append(float(v) * 1000.0)
                if len(arr) > LATENCY_WINDOW:
                    del arr[: len(arr) - LATENCY_WINDOW]

    def latency_stats(self) -> dict:
        out = {}
        with self.lock:
            snap = {p: {k: list(v) for k, v in d.items()} for p, d in self.latency.items()}
        for provider, d in snap.items():
            item = {"n": len(d["total_ms"])}
            for key, vals in d.items():
                s = sorted(vals)
                item[key] = {
                    "p50": round(_percentile(s, 50), 1), "p95": round(_percentile(s, 95), 1),
                    "max": round(s[-1], 1) if s else 0.0,
                }
            out[provider] = item
        return out

    # ---------- token 用量与费用估算 ----------
    def _count_tokens(self, text: str):
        if not text:
            return 0
        try:
            return len(self.engine.tokenize(text))
        except Exception:  # noqa: BLE001
            return None

    def _usage(self, system: str, prompt: str, text: str, provider: str, cloud_usage: dict | None = None) -> dict:
        pt, ct = self._count_tokens(system), self._count_tokens(prompt)
        comp = self._count_tokens(text)
        prompt_tokens = None if pt is None or ct is None else pt + ct
        source = "tokenizer"
        # T28：云端在响应里返回了真实 usage 时优先采用
        if provider == "cloud" and isinstance(cloud_usage, dict) and (cloud_usage.get("prompt_tokens") or 0) > 0:
            prompt_tokens = int(cloud_usage["prompt_tokens"])
            if cloud_usage.get("completion_tokens") is not None:
                comp = int(cloud_usage["completion_tokens"])
            source = "cloud_reported"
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
            "usage_source": source,
            "price_per_1m_usd": {"input": CLOUD_PRICE_IN, "output": CLOUD_PRICE_OUT} if provider == "cloud" else None,
        }

    # ---------- 端云路由 ----------
    def _resolve_route(self, task: Task) -> str:
        req = (task.route or "auto").lower()
        if req == "cloud" and CLOUD_BASE:
            return "cloud"
        return "local"

    def _call_cloud(self, task: Task) -> tuple[str, float, dict | None]:
        """云端调用（OpenAI 兼容 /chat/completions）。task.stream_q 非空时走云端 SSE 并逐块转发。

        返回 (text, ttft_s, usage)；usage 为云端响应里的真实 usage（没有则 None）。T28。
        """
        t0 = time.perf_counter()
        stream = task.stream_q is not None
        body = {
            "model": CLOUD_MODEL, "stream": stream,
            "messages": [{"role": "system", "content": task.system}, {"role": "user", "content": task.prompt}],
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        if CLOUD_MAX_TOKENS > 0:
            body["max_tokens"] = CLOUD_MAX_TOKENS
        if CLOUD_TEMPERATURE != "":
            try:
                body["temperature"] = float(CLOUD_TEMPERATURE)
            except ValueError:
                pass
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {CLOUD_KEY}", **CLOUD_EXTRA_HEADERS}
        req = urllib.request.Request(
            f"{CLOUD_BASE}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        if not stream:
            with urllib.request.urlopen(req, timeout=CLOUD_TIMEOUT_S) as r:
                data = json.loads(r.read().decode("utf-8"))
            if task.cancel_requested:
                return "", time.perf_counter() - t0, None
            return data["choices"][0]["message"]["content"], time.perf_counter() - t0, data.get("usage")
        parts = []
        ttft = None
        usage = None
        with urllib.request.urlopen(req, timeout=CLOUD_TIMEOUT_S) as r:
            for raw in r:
                if task.cancel_requested:
                    break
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
                if obj.get("usage"):
                    usage = obj["usage"]
                delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(delta)
                    task.stream_q.put(("chunk", delta))
        return "".join(parts), ttft if ttft is not None else (time.perf_counter() - t0), usage

    def _execute(self, task: Task) -> dict:
        route = self._resolve_route(task)
        fallback = False
        fallback_reason = None
        seg_total = len(task.segments)
        if route == "cloud":
            if not self.breaker.allow():
                # T25 熔断打开：不再打云端，直接本地（或报错）
                if not CLOUD_FALLBACK:
                    raise RuntimeError("cloud circuit open")
                fallback = True
                fallback_reason = "circuit_open"
                with self.lock:
                    self.route_counts["circuit_rejected"] += 1
            else:
                try:
                    t0 = time.perf_counter()
                    text, cloud_ttft, cloud_usage = self._call_cloud(task)
                    if task.cancel_requested:
                        raise RuntimeError("cancelled by user")
                    t_end = time.perf_counter()
                    res = {
                        "text": text, "agent": task.agent, "route": "cloud", "provider": "cloud", "fallback": False,
                        "fallback_reason": None,
                        "ttft_s": round(cloud_ttft, 3),
                        "prefix_cache_hit": False, "prefix_cache_level": "none",
                        "prefix_segments_matched": 0, "prefix_segments_total": seg_total,
                        "prefix_prefill_s": 0.0,
                        "queue_wait_s": round(task.started_at - task.created_at, 3),
                        "infer_s": round(t_end - t0, 3),
                        "total_s": round(time.time() - task.created_at, 3),
                    }
                    res["usage"] = self._usage(task.system, task.prompt, text, "cloud", cloud_usage)
                    self.breaker.record_success()
                    with self.lock:
                        self.done += 1
                        self.route_counts["cloud"] += 1
                        self.recent = (self.recent + [res])[-20:]
                        a = self.agents.setdefault(task.agent, {"requests": 0})
                        a["requests"] += 1
                    self._observe("cloud", res)
                    return res
                except Exception as e:  # noqa: BLE001
                    if task.cancel_requested:
                        raise
                    self.breaker.record_failure(f"{type(e).__name__}: {e}")
                    if not CLOUD_FALLBACK:
                        raise
                    fallback = True
                    fallback_reason = type(e).__name__
                    with self.lock:
                        self.route_counts["cloud_fallback"] += 1
        t0 = time.perf_counter()
        sess, hit, prefill_s, matched, total_segs = self.cache.acquire(task.system, task.segments)
        level = "full" if (hit and matched == total_segs) else ("partial" if hit else "miss")
        task.cancel_fn = sess.cancel_process
        try:
            if task.cancel_requested:
                raise RuntimeError("cancelled by user")
            sess.run_prefill([task.prompt])
            if task.stream_q is not None:
                parts = []
                ttft_s = None
                for chunk in sess.run_decode_stream():
                    if task.cancel_requested:
                        break
                    delta = "".join(getattr(chunk, "texts", []) or [])
                    if not delta:
                        continue
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    parts.append(delta)
                    task.stream_q.put(("chunk", delta))
                    # T26 长任务让出：高优先级任务在排队且已跑过宽限期 → 中止 decode，稍后重新排队
                    if (YIELD_GRACE_S > 0 and task.priority > 0 and task.yields < YIELD_MAX
                            and (time.perf_counter() - t0) >= YIELD_GRACE_S
                            and self.pool.has_higher_priority_waiting(task.priority)):
                        try:
                            sess.cancel_process()
                        except Exception:  # noqa: BLE001
                            pass
                        task.yields += 1
                        raise _TaskYield()
                text = "".join(parts)
            else:
                resp = sess.run_decode()
                text = _text_of(resp)
                ttft_s = None
            if task.cancel_requested:
                raise RuntimeError("cancelled by user")
            t_end = time.perf_counter()
        finally:
            task.cancel_fn = None
            try:
                sess.close()
            except Exception:  # noqa: BLE001
                pass
        res = {
            "text": text, "agent": task.agent, "route": route, "provider": "local", "fallback": fallback,
            "fallback_reason": fallback_reason,
            "prefix_cache_hit": hit, "prefix_cache_level": level,
            "prefix_segments_matched": matched, "prefix_segments_total": total_segs,
            "prefix_prefill_s": round(prefill_s, 3),
            "queue_wait_s": round(task.started_at - task.created_at, 3),
            "infer_s": round(t_end - t0, 3),
            "total_s": round(time.time() - task.created_at, 3),
        }
        if ttft_s is not None:
            res["ttft_s"] = round(ttft_s, 3)
        if task.yields:
            res["yields"] = task.yields
        res["usage"] = self._usage(task.system, task.prompt, text, "local")
        with self.lock:
            self.done += 1
            self.route_counts["local"] += 1
            self.recent = (self.recent + [res])[-20:]
            a = self.agents.setdefault(task.agent, {"requests": 0})
            a["requests"] += 1
        self._observe("local", res)
        return res

    def submit(self, system: str, prompt: str, agent: str = "default", title: str = "",
               priority: int = 5, stream: bool = False, route: str | None = None,
               segments: list[str] | None = None) -> Task:
        with self.lock:
            self.requests += 1
        if segments:
            segments = [s for s in segments if s]
            system = PrefixKVCache.join_segments(segments)
        req = (route or ROUTE_DEFAULT or "auto").lower()
        if req == "auto":
            if not CLOUD_BASE:
                req = "local"
            elif not self.breaker.available():
                req = "local"  # T25 熔断打开/冷却中 → 直接本地，不再打云端
            elif self.pool.counts()["queued"] >= ROUTE_QUEUE_THRESHOLD:
                req = "cloud"  # 本地排队积压 → 立即溢出云端（独立线程，不占本地 worker）
            elif (len(system) + len(prompt)) >= CLOUD_THRESHOLD_CHARS:
                req = "cloud"  # 长上下文 → 云端
            else:
                req = "local"
        if req == "cloud" and not CLOUD_BASE:
            req = "local"
        return self.pool.submit(system, prompt, agent, title, priority, stream=stream, route=req,
                                immediate=(req == "cloud"), segments=segments)

    def chat_sync(self, system: str, prompt: str, agent: str = "default", route: str | None = None,
                  segments: list[str] | None = None):
        t = self.submit(system, prompt, agent, priority=0, route=route, segments=segments)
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
                "prefix_cache": {"hits": self.cache.hits, "misses": self.cache.misses, "partial_hits": self.cache.partial_hits,
                                 "dedup_waits": self.cache.dedup_waits, "entries": len(self.cache._d),
                                 "max_entries": self.cache.max_entries},
                "tokens": dict(self.tokens),
                "agents": dict(self.agents), "recent": list(self.recent),
                "routing": {
                    "default": ROUTE_DEFAULT, "cloud_configured": bool(CLOUD_BASE),
                    "cloud_model": CLOUD_MODEL if CLOUD_BASE else None,
                    "cloud_threshold_chars": CLOUD_THRESHOLD_CHARS,
                    "cloud_fallback": CLOUD_FALLBACK, "counts": dict(self.route_counts),
                    "cloud_price_per_1m_usd": {"input": CLOUD_PRICE_IN, "output": CLOUD_PRICE_OUT},
                    "circuit": self.breaker.snapshot(),
                    "yield": {"grace_s": YIELD_GRACE_S, "max_yields": YIELD_MAX},
                },
            }
        s["pool"] = self.pool.counts()
        s["active"] = s["pool"]["running"]
        s["queued"] = s["pool"]["queued"]
        s["latency"] = self.latency_stats()
        return s


DECK: Deck | None = None


def _prefixes(body: dict) -> list[str] | None:
    """T24：请求可带 prefixes=[system, tools, kb] 分段前缀（按顺序累积复用），没有则返回 None。"""
    p = body.get("prefixes")
    if isinstance(p, list):
        segs = [str(x) for x in p if x]
        if segs:
            return segs
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "EdgeDeck/0.6"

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
            segments = _prefixes(body)
            stream = bool(body.get("stream"))
            count = max(1, min(int(body.get("count", 1)), 20))
            tasks = []
            for i in range(count):
                p = prompt if count == 1 else f"{prompt}（任务{i + 1}/{count}）"
                a = agent if count == 1 else f"{agent}-{i + 1}"
                t = DECK.submit(system, p, a, title, priority, stream=stream, route=route, segments=segments)
                tasks.append(t.snapshot())
            self._send(202, {"tasks": tasks})
            return

        if self.path.startswith("/api/chat/stream"):
            system = body.get("system", "")
            prompt = body.get("prompt") or body.get("message") or ""
            agent = body.get("agent", "default")
            task = DECK.submit(system, prompt, agent, priority=0, stream=True, route=body.get("route"),
                               segments=_prefixes(body))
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
            t = DECK.submit(system, prompt, agent, priority=0, route=body.get("route"), segments=_prefixes(body))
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
            segments = _prefixes(body)
            if body.get("stream"):
                task = DECK.submit(system, user, agent, priority=0, stream=True, route=route, segments=segments)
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
            ok, res = DECK.chat_sync(system, user, agent, route=route, segments=segments)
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