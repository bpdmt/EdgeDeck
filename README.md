# EdgeDeck · 魔搭 AI 公开赛 2027 课题 7.2 预研

> GitHub：https://github.com/bpdmt/EdgeDeck ｜ 魔搭镜像：https://modelscope.cn/models/bpdmtcc/EdgeDeck ｜ 创空间 Demo：https://www.modelscope.cn/studios/bpdmtcc/EdgeDeck （直链 https://bpdmtcc-edgedeck.ms.show ）

课题：**7.2 面向 AI 桌面的 LiteRT 多 Agent 并发推理服务与端云协同**
目标：在 LiteRT-LM 之上构建本地服务层（连续批处理、多子 Agent 并发、共享前缀 KV 缓存、端云混合路由）+ 可复现的 Agentic 评测基准。

## 2026-12-30 开跑状态

- 环境：Windows 11，Python 3.12.10，uv venv `.venv`
- 依赖：`litert-lm==0.21.0`、`litert-lm-api==0.21.0`（PyPI）
- 模型：`litert-community/gemma-4-E2B-it-litert-lm` → `models/gemma-4-E2B-it.litertlm`（2366.9 MB，从魔搭下载，SHA256 `3bbd6af6…27415` 校验通过）
- 冒烟：
  - CLI `litert-lm run models\gemma-4-E2B-it.litertlm --prompt "..."` 正常出中文回答（含 `17*23=391`），进程总耗时约 10.3s（含加载）
  - Python API `scripts/bench_smoke.py`：Engine 加载 0.2s；单请求 TTFT 0.34–0.40s、总耗时约 3s
- 关键发现（待深挖）：同一 `Engine` 上两个线程各自 `create_conversation()` 并发发送时，**表现为串行**（第二个请求 TTFT 0.65→37.2s，墙钟 73s 量级），说明 Python 侧没有原生连续批处理/并发调度——这正是本课题要补的服务层缺口；同时 `send_message_stream` 返回块结构未解析出文本（`chars=0`），需进一步看 `litert_lm` 的 chunk 结构。

## 目录

```
EdgeDeck/
  .venv/                      # uv 虚拟环境
  models/                     # litertlm 模型（不进 git）
  scripts/bench_smoke.py      # 加载/TTFT/并发冒烟
  README.md
```

## 第一轮深挖结果（同日）

- **流式块结构已确认**：`send_message_stream` 产出 `Message`，文本在 `msg.contents`（`channels` 为空），第一版 `bench_smoke.py` 读 `.text` 得到 chars=0 属解析写法问题。
- **Session 低层 API 可用**：`Engine.create_session()` → `run_prefill([text])` → `clone()` → `run_prefill([question])` → `run_decode()`（返回 `Responses.texts`）。
  - 实测（CPU）：共享 system 前缀 prefill 0.24s；clone 后单个问题 1.10–1.57s；不复用前缀整段重算 4.99s → **共享前缀 clone 约 3–4 倍提速**。
- **GPU 后端可用**：`backend=Backend.GPU` 在 RTX 5060 Ti 上加载 5.21s，`run_decode` 0.55s（CPU 同题约 1.1–1.5s）。NPU 未装驱动（日志提示 kLiteRtStatusErrorNotFound）。
- **并发仍是串行**：Python 层没有连续批处理；服务层用队列 + worker 串行调度，靠前缀缓存和排队分派提吞吐。

## edge-deck 服务层原型（已跑通，CPU 后端）

```
edge_deck/
  server.py     # 标准库 HTTP 服务：任务池 + /api/chat /v1/chat/completions /api/stats /（控制台页）
  index.html    # 资源面板 + 任务池表格 + 提交/并发/优先级/取消
start-edge-deck.bat
```

- 机制：`system` 前缀 → SHA256 → 已 prefill 的母本 Session 缓存（LRU 8 个）；命中后 `clone()` 复用 KV；worker 串行推理
- **任务池（v0.2）**：`queued → running → done / error / cancelled`；按 `(priority, seq)` 小顶堆调度（数字越小越优先），`EDGE_WORKERS` 决定并发 worker；历史保留最近 200 条；排队中的任务可取消
  - API：`POST /api/tasks` `{system,prompt,agent,title,priority,count}`（`count` 可一次提交 ≤20 条）→ 202；`GET /api/tasks?limit=`；`GET /api/tasks/<id>`；`POST /api/tasks/<id>/cancel`；`/api/chat` 与 `/v1/chat/completions` 内部也走任务池（priority=0）
  - `/api/stats` 增加 `pool: {queued, running, done, error, cancelled}`、`active`、`queued`
- 实测（`EDGE_BACKEND=cpu`，端口 8099，Gemma 4 E2B，1 worker）：
  - 单请求（前缀未命中）：前缀 prefill 0.284s，推理 2.964s
  - 同前缀并发 ×3：全部命中前缀缓存（hits 3 / misses 1），排队 0 / 1.82 / 4.05s，推理 1.76–2.45s
  - **任务池验证**：先提交 3 条 p=5 → 立即提交 1 条 p=1、1 条 p=9 并取消 p=9；执行顺序 `t0001(p5) → t0004(p1 插队) → t0002(p5) → t0003(p5)`，`t0005` 状态 cancelled，前缀命中 3/4，0 错误
- 环境变量：`EDGE_MODEL`、`EDGE_BACKEND=cpu|gpu`、`EDGE_MAX_TOKENS`、`EDGE_WORKERS`、`EDGE_PORT`、`EDGE_PREFIX_CACHE_MAX`
- 启动：双击 `start-edge-deck.bat`，或 `.venv\Scripts\python.exe -m edge_deck.server`

## 四档对比 benchmark（`scripts/bench_compare.py`）

固定 system 前缀 + 4 个问题，`--backend both --tasks 4`，结果落盘 `results/bench_compare.json`：

| 模式 | 任务数 | 墙钟(s) | 平均合计(s) | 平均 prefill(s) | 平均 decode(s) |
|---|---|---|---|---|---|
| cpu/serial_full_recompute | 4 | 10.332 | 2.583 | 0.287 | 2.296 |
| cpu/prefix_clone | 4 | 9.648 | 2.333 | 0.262 | 2.071 |
| cpu/queue3_prefix | 3 | 6.185 | 1.973 | 0.234 | 1.739 |
| gpu/serial_full_recompute | 4 | 1.389 | 0.347 | 0.026 | 0.322 |
| gpu/prefix_clone | 4 | 1.254 | 0.312 | 0.009 | 0.302 |
| gpu/queue3_prefix | 3 | 0.879 | 0.291 | 0.010 | 0.282 |

读法：
- **GPU 后端是最大变量**：同题平均 0.31s vs CPU 2.33s，约 7 倍；prefill 从 0.26s 降到 0.01s。RTX 5060 Ti 上 GPU 后端可用。
- **前缀 clone 在小负载下收益有限**（这几条 system 前缀只有 30 多字，省下的 prefill 仅 0.03s/条），要拉开差距需更长前缀（长 system/工具 schema/知识库片段）——下一版 benchmark 加长前缀组。
- queue3_prefix 平均合计更低，样本少+生成长度波动，结论留待更长前缀组复测。

## 长前缀 + 任务池实测（`scripts/bench_pool.py`）

900 字 system 前缀（ALM-2003 值班手册知识库片段）+ 4 个不同问题，逐条 POST `/api/tasks` 加入同一任务池，轮询 `/api/tasks` 回收指标，结果在 `results/bench_pool_<label>.json`：

| 组 | 后端 | 墙钟(s) | 首个任务前缀 prefill(s) | 前缀命中 | 平均排队(s) | 平均推理(s) | 平均合计(s) |
|---|---|---|---|---|---|---|---|
| cpu_long | cpu | 18.09 | 1.562 | 3/4 | 8.193 | 4.468 | 12.662 |
| gpu_long | gpu | 2.201 | 0.069 | 3/4 | 0.955 | 0.524 | 1.479 |

读法：
- 900 字前缀在 CPU 上重算要 1.56s/条，任务池前缀缓存命中后第 2–4 条直接省掉这笔开销（前缀命中 3/4），GPU 上 prefill 降到 0.069s。
- 4 条任务全部进池、单 worker 顺序执行，排队时间 = 前面任务推理之和；GPU 下 4 条总墙钟 2.2s，CPU 18.1s。
- 瓶颈仍是单 worker 串行 + decode 时长波动（输出字数 34–149 不等）；下一步多 Engine 并行/更强模型验证。

## SSE 流式输出（v0.3，已跑通）

- `POST /api/chat/stream`：SSE 事件 `accepted` → `delta`（逐 token）→ `done`（含 server 侧 `ttft_s`）→ `[DONE]`
- `POST /v1/chat/completions` 带 `stream: true`：OpenAI 兼容 `chat.completion.chunk` 流，最后一块附 `x_edgedeck` 指标
- 流式请求同样走任务池（priority=0），worker 用 `Session.run_decode_stream()` 实时推 chunk 到 task.stream_q，HTTP 线程边读边 flush
- 控制台新增「流式对话（看 TTFT）」按钮，实时显示 TTFT/推理/排队/前缀命中
- 实测（GPU，`scripts/test_stream.py`）：
  - 首次（前缀未命中）：client TTFT 0.328s，server ttft 0.285s，36 chunks，总 0.59s
  - 同前缀第 2 次：命中前缀缓存，client TTFT 0.052s，总 0.14s
  - OpenAI `stream=true`：TTFT 0.017s（前缀命中），总 0.29s

## 端云混合路由（v0.4，已用 mock 云端验证）

- 环境变量：`EDGE_CLOUD_BASE_URL`（OpenAI 兼容 `/v1` 地址）、`EDGE_CLOUD_API_KEY`、`EDGE_CLOUD_MODEL`、`EDGE_ROUTE=auto|local|cloud`（默认 auto）、`EDGE_CLOUD_THRESHOLD_CHARS=300`（auto 时 `system+prompt` 超过该字数走云端）、`EDGE_CLOUD_TIMEOUT_S`、`EDGE_CLOUD_FALLBACK=1`
- 请求级覆盖：`/api/chat`、`/api/tasks`、`/api/chat/stream` 的 `route` 字段；OpenAI 兼容接口用 `metadata.route`
- 云端调用（非流式，urllib 直连），结果里带 `route / provider / fallback`；`/api/stats.routing` 暴露配置和计数 `local / cloud / cloud_fallback`
- 无真实云 Key 时用 `scripts/mock_cloud.py`（本地 9999 口 OpenAI 兼容 mock）+ `scripts/test_routing.py` 验证，结果：
  1. auto 短提示 → `local`
  2. auto 长提示（721 字）→ `cloud`（mock 应答）
  3. 强制 `route=cloud` → `cloud`
  4. 强制 `route=local` → `local`（前缀缓存命中）
  5. `/api/chat/stream` 强制 cloud → 事件 accepted/delta/done，provider=cloud
  6. 杀掉 mock 云端后再 `route=cloud` → `provider=local, fallback=true`，`cloud_fallback` 计数 +1

## 多 Engine 实例并行评估（`scripts/bench_multi_engine.py`，GPU）

| Engine 数 | 加载(s) | 4 任务墙钟(s) | 平均单任务(s) |
|---|---|---|---|
| 1 | 2.99 | 1.401 | 0.350 |
| 2 | 4.24 | 1.213 | 0.576 |
| 3 | 5.44 | 1.201 | 0.663 |

结论：单 Engine 已基本吃满 GPU；多开只降 ~13% 墙钟，却让单任务变慢、加载变久、显存翻倍。暂不值得，服务层保持 1 Engine + 云端溢出更划算。结果在 `results/bench_multi_engine_gpu.json`。

## 端云增强 v0.5（云端流式 + 积压溢出）

- 云端 SSE 转发：流式任务（`/api/chat/stream`、OpenAI `stream=true`）走云端时以 `stream:true` 调云端并逐块转发；mock 实测 7 个 delta、云端 ttft 0.031s
- 动态路由在提交时判定：`EDGE_ROUTE_QUEUE_THRESHOLD=2` 时本地排队 ≥2 → 直接溢出云端（独立线程执行，不占本地 worker）；否则看文本 ≥300 字 → 云端，其余本地
- 溢出验证（CPU 后端，4 并发，阈值 2）：`c0→cloud`、其余 3 条 local，counts local 4 / cloud 1
- 固定回归 `scripts/run_regression.py`：compile / auto_short_local / auto_long_cloud / cloud_stream_deltas / stats_routing 全过，`results/regression.json` pass=true

## litert-lm serve 内置服务并发对照（`scripts/bench_serve.py`，已跑）

- 模型导入：`litert-lm import models\gemma-4-E2B-it.litertlm gemma4-e2b`（5.2s，落到 `~/.litert-lm/models/`）
- `litert-lm serve --port 9379` 提供 `/v1/models`、`/v1/chat/completions`
- 2 个并发请求实测：耗时 6.13s / 9.14s → **内置 serve 也是串行排队**，没有连续批处理。和我们在 Python 侧发现一致，验证了课题 7.2 要补的服务层缺口。

## 任务质量评测（`scripts/eval_quality.py`，已跑）

同一份 ALM-2003 值班手册 system + 6 道题，GPU 后端对比 E2B / E4B（E4B 3.3GB 已从魔搭下载并校验）：

| 模型 | 加载(s) | 准确率 | 平均耗时(s) | 备注 |
|---|---|---|---|---|
| gemma-4-E2B | 1.81 | 5/6 | 0.49 | KB 题 5 题全对；第 6 题“连续批处理”正确拒答（手册未提） |
| gemma-4-E4B | 8.55 | 5/6 | 0.607 | 答案更短；同样拒答第 6 题；加载慢 4.7 倍 |

结论：有知识库/模板约束的接地任务 E2B 已够用（5/5 手册问答 + 1 次正确拒答）；E4B 在这个题集上没有质量收益。

## 多 Session 并发 / 交替 decode 实测（T18，`scripts/bench_interleave.py`）

先查了 `litert_lm` 的 Python 与 C API（`_ffi.py`）：只有 `create_session / run_prefill / run_decode / run_decode_stream / clone / cancel_process` 等单序列接口，**没有 batch session 接口**（只有 embedding 引擎有 `compute_embedding_batch`）。随后在同一 Engine 上实测两种多 Session 调度（2 个任务，同一段 system 前缀）：

| 调度方式 | GPU 墙钟(s) | CPU 墙钟(s) | 说明 |
|---|---|---|---|
| sequential（依次完整 decode） | 1.115 | 4.057 | 基线 |
| threaded（两线程各持一个 Session 同时 decode） | 0.741（0.66×） | 3.645（0.90×） | GPU 上确有重叠，单任务被拉长 |
| interleaved（同线程逐 token 交替推进两个 stream） | 0.722（0.65×） | 3.461（0.85×） | GPU 平均 15.36 ms/步；CPU 108.16 ms/步；两路同时结束 |

结论：虽然没有原生连续批处理 API，但**用 `Session` + `run_decode_stream` 让 2 个会话重叠 decode 在 GPU 上能拿到约 1.5× 墙钟收益**（CPU 只有 1.1–1.2×，且两个任务互相拖慢）。这修正了早期“同一 Engine 永远严格串行”的粗结论（当时用的是 Conversation 路径）。服务层后续可以评估 `EDGE_WORKERS>1` + 前缀缓存，但要权衡单任务延迟和显存。结果：`results/bench_interleave_{gpu,cpu}.json`。

## 端云协同压测（T19，`scripts/stress_routing.py`）

mock 云端新增 `[SLOW]`（睡 5s）与 `[FAIL]`（返回 500）注入；服务配置 `EDGE_CLOUD_TIMEOUT_S=1.5`、`EDGE_ROUTE_QUEUE_THRESHOLD=2`、GPU 后端：

| 场景 | 结果 |
|---|---|
| auto 8 并发短请求 | 墙钟 0.664s；cloud 5 / local 3（排队 ≥2 后溢出云端） |
| local 强制 8 并发对照 | 墙钟 1.122s；8/8 local → **auto 溢出 1.69× 提速** |
| 强制 cloud + `[SLOW]`（超时） | 1.692s 后回退本地，provider=local, fallback=true |
| 强制 cloud + `[FAIL]`（500） | 0.181s 立即回退本地，fallback=true |
| 云端 SSE + `[FAIL]` | SSE 仍收到 18 个 delta，done 事件 provider=local, fallback=true |
| 长上下文 auto ×2 | 两条均走 cloud |
| 压测后统计 | local 14 / cloud 7 / cloud_fallback 3，errors=0，`pass: true` |

改完 mock 后原有回归 `scripts/run_regression.py` 仍全 PASS。结果：`results/stress_routing.json`。

## 干净环境复现验证（T20）

从 GitHub 干净克隆 `bpdmt/EdgeDeck`（提交 `c45df21`，27 个文件）到临时目录，`uv venv --python 3.12` + `uv pip install -r requirements.txt` 安装成功；以 `EDGE_MODEL` 指向模型（模型不入库）、`EDGE_BACKEND=gpu`、端口 8119 启动服务：3.23s 就绪，加载 1.76s，`/api/chat` 返回 30 字中文回答（local，infer 0.379s），`pass: true`。结果：`results/repro_clean_clone.json`。

## 多 worker 并发落地 + token 用量（T21/T22）

- `PrefixKVCache` 增加 singleflight：并发 miss 同一前缀只 prefill 一次，其余线程等待后命中（`/api/stats.prefix_cache.dedup_waits` 可见合并次数）
- `EDGE_WORKERS` 默认改为 GPU=2、CPU=1（可用环境变量覆盖）；`scripts/bench_workers.py` 自带服务生命周期，对比 1/2/4 workers（4 条 900+ 字同前缀任务，GPU）：

| workers | 墙钟(s) | 平均总耗时(s) | 最大总耗时(s) | 前缀缓存 | 说明 |
|---|---|---|---|---|---|
| 1 | 2.094 | 1.458 | 2.019 | hits 3 / misses 1 | 串行基线 |
| 2 | 1.794 | 1.274 | 1.761 | hits 3 / misses 1 / dedup 1 | **墙钟 -14%，平均总耗时 -13%，采用为 GPU 默认** |
| 4 | 1.883 | 1.361 | 1.866 | hits 3 / misses 1 / dedup 3 | 单任务被拉长，不优于 2 |

- token 用量：本地用 `engine.tokenize` 统计 system+prompt 与输出 token；`/api/chat`、`/api/tasks` 的 result 与 `/v1/chat/completions` 的 `usage`（含 stream 最后一块）返回真实 `prompt_tokens/completion_tokens/total_tokens`；`/api/stats.tokens` 累计总量
- 费用估算：`EDGE_CLOUD_PRICE_IN` / `EDGE_CLOUD_PRICE_OUT`（美元/1M tokens）配置后，云端结果额外返回 `estimated_cost_usd`，本地为 0；`/api/stats.routing.cloud_price_per_1m_usd` 展示单价配置
- 实测示例：本地问答 usage 18+18=36 tokens；云端长上下文 332+35=367 tokens，按 $1/$2 估算 0.000402 美元
- 回归已加入 `usage_tokens`、`openai_usage_tokens` 两项检查；默认 2 workers 下 `run_regression.py` 与 `stress_routing.py` 仍全 PASS

## v0.6 赛期预备：P1/P2 优化落地（T24–T31，2026-12-31）

新增验收脚本 `scripts/test_phase2.py`（24 项检查，结果 `results/phase2_features.json`，全 PASS）与一键复现 `scripts/run_all.py`（自动拉起 mock 云端 + 服务，依次跑 regression / phase2 / stress，结果 `results/run_all.json`，本次三套全 PASS）。

### T24 分段最长前缀缓存（system / tools / KB 多段）

- 请求参数 `prefixes: [system, tools, kb, ...]`（`/api/tasks`、`/api/chat`、`/api/chat/stream`、`/v1/chat/completions` 均支持），服务端按「最长已缓存累积前缀」命中，只 prefill 剩余分段；结果字段：`prefix_cache_level` = `full` / `partial` / `miss`、`prefix_segments_matched`、`prefix_segments_total`、`prefix_prefill_s`；`/api/stats.prefix_cache.partial_hits` 累计部分命中次数
- GPU 实测（每段 system≈30 字 / tools≈50 字 / KB≈230 字）：

| 请求 | 命中级别 | 复用段 | prefix_prefill_s |
|---|---|---|---|
| `[S]` 冷启动 | miss | 0/1 | 0.252 |
| `[S, T]` | partial | 1/2 | 0.089 |
| `[S, T, KB]` | partial | 2/3 | 0.161 |
| `[S, T, KB]` 再来一次 | **full** | 3/3 | **0.0** |
| `[S, 其它工具]` 分叉 | partial | 1/2 | 0.033 |

### T25 云端熔断退避

- `CircuitBreaker`：closed →（连续失败 `EDGE_CB_FAIL_THRESHOLD` 次）open →（冷却 `EDGE_CB_COOLDOWN_S`）half_open 单探测 → 成功 closed / 失败重新 open；`/api/stats.routing.circuit` 暴露 state / failures / trips / rejected / retry_in_s
- 实测（阈值 2、冷却 3s）：连续 2 次云端 500 → `open`（trips=1）；开闸期间 **auto 长上下文请求直接走本地**（route=local、fallback=false，不再打云端）；显式 `route=cloud` 返回 `fallback_reason=circuit_open` 且 `circuit_rejected+1`；冷却 3.4s 后探测请求成功 → `closed`

### T26 运行中任务取消 + 长任务让出

- `POST /api/tasks/<id>/cancel` 对 running 任务生效：置 `cancel_requested` 并调用 `Session.cancel_process()` 中断 decode（流式/阻塞均验证可中断，取消开销约 3–6ms）；实测取消到终态 **0.055s**，状态 `cancelled`
- 让出：流式任务运行超过 `EDGE_YIELD_GRACE_S`（默认 1.0s）且任务堆里存在更高优先级等待任务时，中止当前 decode 并回到排队堆（`EDGE_YIELD_MAX` 默认 2 次，防止饿死）；实测低优先长文任务让出 1 次（`yields=1`），高优先任务 0.341s 先完成，长任务随后完整产出（1772 字）

### T27 p50/p95 延迟观测

- `/api/stats.latency.<local|cloud>` 给出 `queue_wait_ms / ttft_ms / infer_ms / total_ms` 的 p50 / p95 / max（最近 500 条样本）；控制台资源面板同步显示 p50/p95、云端熔断状态、分段命中数

### T28 云端真实 usage 与请求透传

- 优先采用云端响应里的真实 usage（`usage_source=cloud_reported`，流式通过 `stream_options.include_usage` 取末块 usage），没有才回退本地 tokenizer；费用估算 `estimated_cost_usd` 按 `EDGE_CLOUD_PRICE_IN/OUT` 计算（实测 12+8 tokens 按 $2/$8 → 8.8e-5 USD）
- 透传：`EDGE_CLOUD_MAX_TOKENS`、`EDGE_CLOUD_TEMPERATURE`、`EDGE_CLOUD_HEADERS`（JSON 额外请求头）；`/v1/chat/completions` 的 `usage` 同步透出云端真实 usage

### T29 Agentic 多轮评测基准（`scripts/bench_agentic.py`）

主 Agent 规划 1 次 + 6 个子 Agent（检索/定级/变更/DBA/工单/交接）× 2 轮 = 13 请求（system 95 字 + tools 125 字 + KB 713 字），对比「分段最长前缀缓存」与「整段前缀不做分段」：

| 后端 | 模式 | 墙钟(s) | 前缀 prefill 合计(s) | 命中级别 | p50 / p95 (ms) |
|---|---|---|---|---|---|
| CPU | 分段（`prefixes`） | **59.698** | **5.777** | miss 1 / partial 12 | 9683 / 20871 |
| CPU | 整段（单字符串） | 71.784 | 22.304 | miss 13 | 13964 / 24172 |
| GPU | 分段 | 8.08–8.72 | 2.25–2.69 | miss 1 / partial 12 | 1864–1868 / 2711–2878 |
| GPU | 整段 | 8.58–8.72 | 1.36–1.58 | miss 13 | 1584–1593 / 3290 |

- CPU：端到端 **1.20×** 提速，前缀 prefill 总量 **−74.1%**，p50 9.68s（分段）vs 13.96s（整段）
- GPU：端到端 0.98–1.08×（差异在噪声内）——GPU 单次 prefill 本就仅 0.03–0.15s，瓶颈在 decode；收益主要体现在 CPU/受限设备与长 KB 场景
- 结果：`results/bench_agentic_cpu.json`、`results/bench_agentic_gpu.json`

### T30 一键复现（`scripts/run_all.py`）

```powershell
.venv\Scripts\python.exe scripts\run_all.py --backend gpu        # 默认三套：regression + phase2 + stress
.venv\Scripts\python.exe scripts\run_all.py --suites phase2      # 只跑新特性
```

每个 suite 用独立 env 拉起/关闭服务与 mock 云端，输出 `results/run_all.json`（本次：regression/phase2/stress 全 pass）。

### T31 魔搭创空间 Demo（已部署上线）

- 创空间：**https://www.modelscope.cn/studios/bpdmtcc/EdgeDeck**（独立直链 https://bpdmtcc-edgedeck.ms.show ），Gradio SDK 4.31.3，免费 CPU 实例 `platform/2v-cpu-8g-mem`
- 仓库内素材：`space/app.py`（Gradio：任务池、分段前缀、取消/中止、流式对话、p50/p95 观测面板）+ `space/requirements.txt` + `space/README.md`（部署与踩坑记录）；根目录 `pyproject.toml` 使 `edge-deck` 可 `pip install`
- 创空间仓库实际结构：`app.py` + 内置 `edge_deck/` + `requirements.txt`（`litert-lm==0.21.0`、`litert-lm-api==0.21.0`、`huggingface_hub==0.25.2`）+ `README.md`
- 实测（经 Gradio API 调用）：启动约 1 分钟内在状态栏显示「EdgeDeck 就绪」；提交 2 条同前缀任务 → t0001 `miss` 推理 2.99s，t0002 `full` 整段命中推理 1.99s，均返回中文回答
- 踩坑：创空间 gradio 4.31.3 需钉 `huggingface_hub==0.25.2`（新版移除 `HfFolder` 导致 ImportError）；创空间 git push 需 `https://oauth2:<token>@www.modelscope.cn/studios/<owner>/<name>.git`

## 下一步

1. 等官方初筛通知（预计 2027-01 中下旬）；通过后进课题攻坚群，与 Mentor 对齐验收口径
2. 接入真实云端 API 做端云路由实测（替换 mock，验证熔断/费用估算在真实服务上的表现）
3. 赛期继续：真实多轮工具调用 Agentic 评测、抢占/公平调度参数调优、演示视频；创空间按需升级 GPU 规格或扩充页面功能

（详细提案见 `../魔搭2027-报名选题理由与初步提案.md`；参赛说明见 `SUBMISSION.md`）