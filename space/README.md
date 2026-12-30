# EdgeDeck 魔搭创空间 Demo

**已部署上线**：https://www.modelscope.cn/studios/bpdmtcc/EdgeDeck （独立访问地址 https://bpdmtcc-edgedeck.ms.show ）

- 创空间仓库：`https://www.modelscope.cn/studios/bpdmtcc/EdgeDeck.git`（master）
- 实际部署的仓库根目录：`app.py` + 内置 `edge_deck/`（server.py、index.html）+ `requirements.txt` + `README.md`
- `requirements.txt`（创空间侧）：`litert-lm==0.21.0`、`litert-lm-api==0.21.0`、`huggingface_hub==0.25.2`
  - **踩坑记录**：创空间 gradio SDK 固定 4.31.3，若不钉 `huggingface_hub==0.25.2`，运行时会因 `from huggingface_hub import HfFolder` 失败（新版已移除 HfFolder）
  - 第二次踩坑：创空间 git push 需用 `https://oauth2:<token>@www.modelscope.cn/studios/<owner>/<name>.git`，用 `<用户名>:<token>` 会 403
- 免费 CPU 实例（platform/2v-cpu-8g-mem，2 vCPU / 8GB）实测：首次加载约 1 分钟内就绪；2 条同前缀任务中第 1 条 `miss` 推理 2.99s，第 2 条 `full` 命中推理 1.99s（经 Gradio API 实测）

`space/app.py` 是一个 Gradio 应用：在创空间容器内自动拉起 EdgeDeck 服务（CPU 后端，127.0.0.1:8099），
首次启动时从魔搭下载 `gemma-4-E2B-it.litertlm`（约 2.4GB）到 `models/`，之后复用缓存。

页面能力：
1. **任务池**：一次提交 1–8 条同前缀任务，表格实时显示 状态 / 排队 / 推理 / 前缀命中级别（`full` / `partial k/n`）/ 让出次数；
2. **分段前缀演示**：系统前缀用 `|` 分成 `角色 | 工具 | 知识库` 三段即走 T24 分段最长前缀缓存；
3. **取消/中止**：对运行中的任务调用 `Session.cancel_process()` 中断 decode（T26）；
4. **流式对话**：SSE 看 TTFT 与前缀复用；
5. **观测面板**：local/cloud 的 p50/p95/max 延迟分位数（T27）。

## 部署步骤（已执行，留作复现记录；需用户本人魔搭账号）

1. 创建创空间：`modelscope create bpdmtcc/EdgeDeck --repo-type studio --sdk-type gradio --sdk-version 4.31.3 --hardware platform/2v-cpu-8g-mem --visibility public`；
2. 创空间仓库根目录放 `app.py` + `edge_deck/` + `requirements.txt`（见上），`git push https://oauth2:<token>@www.modelscope.cn/studios/bpdmtcc/EdgeDeck.git master:master`；
3. `modelscope studio deploy bpdmtcc/EdgeDeck` 触发构建（约 1–2 分钟），`modelscope studio logs bpdmtcc/EdgeDeck --type build|run` 看日志；
4. 打开页面，状态栏显示「EdgeDeck 就绪」即部署成功。

> 备注：免费 CPU 创空间可跑通 E2B 模型但延迟较高（实测单题 2–3s）；答辩演示若要求低延迟，可换 GPU 规格创空间，
> 或本地启动 EdgeDeck 后设置 `EDGE_EXTERNAL=1 EDGE_DECK_URL=<服务地址>` 复用外部服务。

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
