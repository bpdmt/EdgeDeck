# EdgeDeck · 参赛说明（魔搭 AI 公开赛 2027）

- 课题：**7.2 面向 AI 桌面的 LiteRT 多 Agent 并发推理服务与端云协同**
- 仓库：GitHub `https://github.com/bpdmt/EdgeDeck` ｜ 魔搭 `https://modelscope.cn/models/bpdmtcc/EdgeDeck`（两边同步镜像、互相附链接）
- 定位：在 LiteRT-LM 之上补齐桌面侧「连续批处理、多子 Agent 并发、共享前缀 KV 缓存、端云混合路由」的本地推理服务层，并配套可复现 benchmark 与回归脚本

## 一、题目要求的映射

| 题目要求 | EdgeDeck 现状 | 证据 |
|---|---|---|
| 本地服务层 | 标准库 HTTP 服务（OpenAI 兼容 + 原生 API + SSE 流式） | `edge_deck/server.py` |
| 连续批处理 / 多子 Agent 并发 | 优先级任务池（小顶堆）+ worker 并发队列 + 每 Agent 统计；运行中任务可 `Session.cancel_process()` 中止，流式长任务在高优先级排队时让出重排；实测 LiteRT-LM 原生串行（含内置 serve），服务层用队列+前缀缓存+云端溢出补 | `tasks/task_pool.json` T5/T10/T13/T26 |
| 共享前缀 KV 缓存 | 分段最长前缀缓存：`prefixes=[system, tools, kb, ...]` 按最长已缓存累积前缀命中，只 prefill 剩余分段（full / partial k/n / miss）；system 整段 SHA256 → 母本 Session（LRU）命中后 clone 复用 KV | `PrefixKVCache`；benchmark 见下 |
| 端云混合路由 | `auto/local/cloud`；长上下文（≥300 字）→ 云端、本地排队 ≥2 → 立即溢出云端（独立线程）、失败自动回退本地；云端 SSE 流式转发；**熔断退避**（连续失败开闸→冷却半开探测→恢复）、云端真实 usage 与费用估算 | `scripts/test_routing.py`、`scripts/test_overflow.py`、`scripts/test_phase2.py` |
| 可复现 Agentic 评测基准 | Agentic 多轮多子 Agent 基准（planner + 6 子 Agent × 2 轮，分段 vs 整段对照）+ 长前缀值班手册 QA + 多任务队列跑分 + E2B/E4B 质量对照 | `scripts/bench_agentic.py`、`scripts/bench_pool.py`、`scripts/eval_quality.py` |
| 可观测与复现 | `/api/stats.latency` p50/p95/max（local/cloud × queue/ttft/infer/total）、控制台面板；`scripts/run_all.py` 一键跑 regression + phase2 + stress；魔搭创空间 Demo 素材 `space/` | `results/run_all.json`、`results/phase2_features.json` |

## 二、关键实测数据（2026-12-30，Windows 11 / RTX 5060 Ti 16GB / Python 3.12）

- **前缀复用**：900 字 system 前缀 CPU prefill 1.562s，任务池前缀命中率 3/4；GPU prefill 0.069s
- **四档对比**：CPU 平均 2.58s/题 → GPU 平均 0.35s/题（约 7 倍）；结果 `results/bench_compare.json`
- **任务池**：优先级插队、取消、排队语义验证通过（t0001→t0004(p1)→t0002→t0003，t0005 cancelled）
- **SSE 流式**：GPU 首次 TTFT 0.328s，同前缀第 2 次 0.052s，OpenAI `stream=true` TTFT 0.017s
- **端云路由**：auto 短→local、长→cloud；云端 SSE 7 delta；云端不可达自动回退 local；4 并发触发溢出 cloud
- **多 Engine 并行**：1/2/3 实例墙钟 1.40/1.21/1.20s，单任务反而变慢 → 保持 1 Engine + 云端溢出
- **质量评测**：ALM-2003 手册 5 题 + 1 题超范围拒答，E2B 与 E4B 均 5/6，E2B 加载快 4.7 倍

- **多 Session 并发（T18）**：LiteRT-LM C API 无 batch 接口；同 Engine 两 Session 线程并发在 GPU 上墙钟 1.115→0.741s（0.66×），同线程 token 交替 0.722s（0.65×），CPU 仅 0.90×/0.85×
- **端云压测（T19）**：auto 8 并发 0.664s（cloud 5 / local 3）vs 强制 local 1.122s（1.69× 提速）；云端超时/500/流式失败均自动回退本地（fallback=true，errors=0）
- **干净克隆复现（T20）**：GitHub clone → uv venv → 装依赖 → 起服务 3.23s 就绪，`/api/chat` local 回答 0.379s，pass=true
- **多 worker 并发（T21）**：前缀缓存 singleflight 合并并发 miss；`EDGE_WORKERS=1/2/4` 在 4 条同前缀任务下 GPU 墙钟 2.094/1.794/1.883s → 默认 GPU=2（-14%）
- **token 用量与费用（T22）**：`/v1/chat/completions` 返回真实 usage（本地 tokenizer 统计），云端可按单价估算 `estimated_cost_usd`

**赛期预备增强（v0.6，2026-12-31，`results/phase2_features.json` 24 项全 PASS）**

- **分段最长前缀缓存（T24）**：`[S]` 冷启动 prefill 0.252s → `[S,T]` 命中 1/2 段 0.089s → `[S,T,KB]` 命中 2/3 段 0.161s → 同前缀 3/3 整段命中 0.0s；前缀分叉（只共享 S）仍命中 1/2 段 0.033s
- **云端熔断退避（T25）**：连续 2 次云端 500 开闸（trips=1），开闸期 auto 长请求直接本地、显式 cloud 返回 `circuit_open` 回退；冷却 3s 后探测成功自动恢复 closed
- **运行中取消 / 长任务让出（T26）**：`Session.cancel_process()` 中断运行中 decode，取消到终态 0.055s；流式长任务在更高优先级排队时让出重排 1 次，高优先任务 0.341s 先完成，长任务随后完整产出 1772 字
- **p50/p95 观测（T27）**：`/api/stats.latency` 给出 local/cloud × queue_wait/ttft/infer/total 的 p50/p95/max
- **云端真实 usage（T28）**：优先采用云端响应 usage（含流式），12+8 tokens 按 $2/$8 估算 8.8e-5 USD
- **Agentic 多轮基准（T29）**：13 请求（planner + 6 子 Agent × 2 轮）CPU 分段 59.70s / prefill 合计 5.78s / p50 9.68s vs 整段 71.78s / 22.30s / 13.96s → 端到端 1.20×、前缀 prefill −74.1%；GPU 端到端 0.98–1.08×（GPU prefill 本就 0.03–0.15s，瓶颈在 decode）
- **一键复现（T30）**：`scripts/run_all.py` 自动拉起 mock 云端+服务跑 regression/phase2/stress，三套全 PASS（`results/run_all.json`）
- **魔搭创空间 Demo（T31，已上线）**：https://www.modelscope.cn/studios/bpdmtcc/EdgeDeck （直链 https://bpdmtcc-edgedeck.ms.show ），免费 CPU 实例 1 分钟内就绪；实测 2 条同前缀任务：t0001 miss 推理 2.99s → t0002 full 命中 1.99s

## 三、复现步骤

```powershell
# 1) 环境
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
# 2) 模型（魔搭）
curl.exe -L -C - -o models\gemma-4-E2B-it.litertlm `
  https://www.modelscope.cn/models/litert-community/gemma-4-E2B-it-litert-lm/resolve/master/gemma-4-E2B-it.litertlm
# 3) 启动控制台（默认 CPU，GPU 用 set EDGE_BACKEND=gpu）
.venv\Scripts\python.exe -m edge_deck.server
# 4) 回归（另开终端，另起 mock 云端可选）
.venv\Scripts\python.exe scripts\mock_cloud.py
.venv\Scripts\python.exe scripts\run_regression.py
```

## 四、赛期 3 个月计划

1. **第 1 月**：连续批处理真落地（评估 LiteRT-LM C++ batch 接口 / 多 session 并行 / 抢占与公平调度），补齐 token-level 统计与评测口径
2. **第 2 月**：端云协同增强（云端流式、预算/延迟动态路由、断网降级）、桌面 UI 完整化（任务池/资源面板/流式）
3. **第 3 月**：Agentic 评测基准固化（多轮工具调用、检索问答、长上下文）、文档/复现脚本/演示视频收口