# EdgeDeck 魔搭创空间 Demo（T31 素材，待部署）

`space/app.py` 是一个 Gradio 应用：在创空间容器内自动拉起 EdgeDeck 服务（CPU 后端，127.0.0.1:8099），
首次启动时从魔搭下载 `gemma-4-E2B-it.litertlm`（约 2.4GB）到 `models/`，之后复用缓存。

页面能力：
1. **任务池**：一次提交 1–8 条同前缀任务，表格实时显示 状态 / 排队 / 推理 / 前缀命中级别（`full` / `partial k/n`）/ 让出次数；
2. **分段前缀演示**：系统前缀用 `|` 分成 `角色 | 工具 | 知识库` 三段即走 T24 分段最长前缀缓存；
3. **取消/中止**：对运行中的任务调用 `Session.cancel_process()` 中断 decode（T26）；
4. **流式对话**：SSE 看 TTFT 与前缀复用；
5. **观测面板**：local/cloud 的 p50/p95/max 延迟分位数（T27）。

## 部署步骤（需用户本人魔搭账号）

1. 魔搭控制台 → 创空间 → 新建创空间（名称如 `EdgeDeck`，SDK 选 **Gradio**，可见性公开/私有自选）；
2. 把本目录 `space/` 下的 `app.py`、`requirements.txt` 推到创空间仓库根目录（创空间仓库根需有 `app.py`）：
   ```bash
   git clone https://www.modelscope.cn/studios/<用户名>/EdgeDeck.git
   cp space/app.py space/requirements.txt <创空间仓库>/
   cd <创空间仓库> && git add . && git commit -m "EdgeDeck space demo" && git push
   ```
3. 创空间构建完成后打开页面，等状态栏显示「EdgeDeck 就绪」（CPU 首次加载模型约需数十秒）。

> 备注：免费 CPU 创空间可跑通 E2B 模型但延迟较高（实测 CPU 单题约 2.6s，GPU 约 0.35s）；
> 答辩演示若要求低延迟，可换 GPU 规格创空间，或本地启动 EdgeDeck 后设置 `EDGE_EXTERNAL=1 EDGE_DECK_URL=<服务地址>` 复用外部服务。

## 本地调试

```powershell
.venv\Scripts\python.exe -m pip install gradio
$env:EDGE_EXTERNAL="1"; $env:EDGE_DECK_URL="http://127.0.0.1:8099"
.venv\Scripts\python.exe space\app.py
```

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `EDGE_DECK_URL` | `http://127.0.0.1:8099` | EdgeDeck 服务地址 |
| `EDGE_EXTERNAL` | 空 | `1` 表示不自动拉起服务，直接连 `EDGE_DECK_URL` |
| `EDGE_BACKEND` | `cpu` | 自动拉起服务时的后端 |
| `EDGE_MODEL` | `models/gemma-4-E2B-it.litertlm` | 模型路径 |
| `EDGE_MODEL_URL` | 魔搭 litert-community 地址 | 模型下载地址 |
