# Multimodal Paper RAG

基于科研论文 PDF 的多模态检索与问答。系统从正文、图表摘要和原始裁图中召回证据，按问题选择 Qwen2.5 或 Qwen3-VL 生成答案，并在原 PDF 页面高亮引用区域。整条链路使用预训练模型，无需微调。

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)

[演示](#演示) · [快速开始](#快速开始) · [系统设计](#系统设计) · [评测与复现](#评测与复现)

## 快速开始

### 1. 安装与配置

建议使用 Python 3.11。准备 Poppler（确保 `pdftoppm` 可用）、与平台匹配的 PaddlePaddle，以及支持命名分区的 Milvus Standalone 或集群。下列命令从仓库根目录在 PowerShell 中运行。[PaddleOCR 安装](https://www.paddleocr.ai/latest/en/version3.x/installation.html) · [Milvus 安装](https://milvus.io/docs/quickstart.md)

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
$rag = '.\.venv\Scripts\paper-rag.exe'
& $py -m pip install ".[text,vision,multimodal]"
Copy-Item configs/public.toml configs/local.toml
$config = 'configs/local.toml'
```

配置模板默认使用本机 Milvus（19530）、文本生成（8000）、文本嵌入（8001）和视觉生成（8002）。原图嵌入模型由应用进程加载，设备通过 `models.image_embedding.device` 指定。连接远程服务时修改 `base_url`，生成模型的 `location` 填 `remote`。`api_key_env` 与 `token_env` 填环境变量名，凭据由进程环境提供。[配置模板](configs/public.toml)

<details>
<summary>启动 vLLM 服务</summary>

在对应的推理环境分别启动三个服务，可为各服务单独分配 GPU。Qwen2.5-7B 的分页 KV 缓存由 vLLM 的 PagedAttention 机制管理。[vLLM 服务参数](https://docs.vllm.ai/en/stable/cli/serve/)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --max-model-len 8192 --max-num-seqs 8
vllm serve BAAI/bge-small-en-v1.5 --runner pooling --port 8001
vllm serve Qwen/Qwen3-VL-2B-Instruct --port 8002
```

</details>

### 2. 准备语料

从 arXiv 获取示例论文的指定版本。清单记录来源、许可、版本、SHA-256 和页旋转角，`pdf_path` 相对于清单文件。示例论文采用 arXiv 非独占分发许可，图表使用说明见 PDF 首页。PDF 和裁图保存在本地。[论文版本](https://arxiv.org/abs/1706.03762v7) · [提交许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)

<details>
<summary>下载示例论文并生成清单（PowerShell）</summary>

以下命令用于新语料目录。扩展语料时，在清单的 `documents` 数组追加条目，并逐篇记录实际来源与许可。

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest 'https://arxiv.org/pdf/1706.03762v7' -OutFile data/transformer-v7.pdf
@'
import hashlib
import json
from pathlib import Path
from pypdf import PdfReader

pdf = Path("data/transformer-v7.pdf")
entry = {
    "doc_id": "transformer-v7", "version": "v7", "pdf_path": pdf.name,
    "source": "https://arxiv.org/abs/1706.03762v7",
    "license": "https://arxiv.org/licenses/nonexclusive-distrib/1.0/",
    "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    "page_rotations": [p.rotation % 360 for p in PdfReader(pdf).pages],
}
with Path("data/manifest.json").open("x", encoding="utf-8") as out:
    json.dump({"documents": [entry]}, out, ensure_ascii=False, indent=2)
'@ | & $py -
```

</details>

### 3. 入库与启动

```powershell
& $rag import-text --config $config
& $rag import-vision --config $config --visual-dir data/visual-evidence
& $rag import-multimodal --config $config --visual-dir data/visual-evidence
& $rag serve --routed --config $config --visual-dir data/visual-evidence
```

服务默认监听 `127.0.0.1:8765`。视觉导入会缓存裁图和摘要，使用同一个输出目录重跑即可复用。

<details>
<summary>调用问答 API</summary>

响应包含答案 `claims`、坐标引用 `citations`、候选排名 `diagnostics` 和路由信息 `routing`。

```powershell
$body = @{question='In Figure 1, is the decoder on the left or the right?'; doc_ids=@('transformer-v7')}
Invoke-RestMethod http://127.0.0.1:8765/api/ask -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json) | ConvertTo-Json -Depth 12
```

</details>

## 系统设计

```mermaid
flowchart LR
    PDF[论文 PDF] --> Parse[正文解析与图表裁剪]
    Parse --> Search[正文 / 视觉摘要 / 原图检索]
    Search --> RRF[RRF 融合]
    RRF --> Route{动态路由}
    Route --> Text[Qwen2.5]
    Route --> Vision[Qwen3-VL]
    Text --> Cite[校验证据引用]
    Vision --> Cite
    Cite --> View[原 PDF 区域高亮]
```

| 环节           | 实现                                                                                                                                                                                            | 代码入口                                                                                                             |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 多模态解析     | Unstructured 提取带页码与边界框的正文块。PaddleOCR PP-StructureV3 识别图、表和公式，按坐标裁图并关联同页图注。Qwen3-VL 读取裁图生成检索摘要，缓存键包含 PDF 哈希、处理版本、模型和提示词版本。  | [正文解析](src/paper_rag/text_rag.py) · [视觉解析](src/paper_rag/visual.py)                                          |
| 跨模态检索     | 正文与视觉摘要使用同一个文本编码器，分别写入 Milvus 的 `body` 和 `visual_summary` 分区。原图使用独立向量集合，Qwen3-VL-Embedding 将文本问题与裁图编码到同一空间。三路可独立启停，可按论文过滤。 | [Milvus 分区](src/paper_rag/milvus_index.py) · [并行召回与 RRF](src/paper_rag/multimodal.py)                         |
| 动态路由与推理 | 路由器根据读图意图、正文词项覆盖率和候选图像选择模型。正文足以回答时调用 Qwen2.5；读图题将裁图、图注和相关段落交给 Qwen3-VL。文本模型拒答且存在相关图像时最多升级一次，证据不足则返回无法确认。 | [路由与 vLLM 流式客户端](src/paper_rag/routing.py)                                                                   |
| 细粒度引用     | 每条结论引用本次检索返回的证据 ID。后端检查 ID、PDF 哈希和页码，将未旋转页面上的归一化边界框变换到阅读方向，前端在原页渲染图上绘制高亮。非法引用返回 HTTP 422。                                 | [坐标变换](src/paper_rag/contracts.py) · [引用校验](src/paper_rag/text_rag.py) · [阅读器](src/paper_rag/viewer.html) |
| 质量评测       | 按论文划分调参与测试集，从证据区域、答案和引用三个层面评分。Ragas 评估正文回答的文本忠实度，依赖看图的结论保留裁图与引用供人工复核。                                                            | [评分口径](src/paper_rag/eval_metrics.py) · [实验入口](src/paper_rag/evaluation.py)                                  |

摘要能帮系统找到相关图表，但细小刻度、连线和脚注往往需要看原图。融合时，同一图表的摘要和裁图共享 `evidence_id`。RRF 累加它在各路的排名分数 `1 / (k + rank)`，保留每路排名供检查。进入视觉问答时，系统把每张命中裁图紧跟在它的证据描述之后，模型可以据此引用具体区域。

## 评测与复现

人工维护 `data/gold.jsonl`，按 `doc_id` 和 PDF 哈希隔离 `tune` 与 `test`。标注使用未旋转页面上的归一化坐标 `[x0,y0,x1,y1]`，原点位于左上角，`page_index` 从 0 开始。

<details>
<summary>Golden Set 格式示例</summary>

将示例中的文档 ID、哈希、答案和区域替换为实际标注。无答案题使用 `type: unanswerable`、`answerable: false` 和空 `regions`。

```json
{"question_id":"chart-01","split":"test","doc_id":"paper-01","pdf_sha256":"<PDF SHA-256>","type":"figure","question":"What height is reported?","reference_answer":"24 cm","answerable":true,"numeric":{"value":24,"unit":"cm","abs_tolerance":0.1},"regions":[{"page_index":0,"bbox":[0.12,0.22,0.77,0.63],"type":"figure"}]}
```

</details>

| 实验       | 固定输入下的对照                             | 主要输出                                   |
| ---------- | -------------------------------------------- | ------------------------------------------ |
| 检索消融   | 正文 → 正文＋摘要 → 三路召回                 | 基于原页区域重叠的 Recall@K                |
| 图文生成   | 同一批候选，比较是否提供原图                 | 答案匹配、数值容差、引用定位               |
| 路由消融   | 全量视觉推理与动态路由                       | 视觉调用占比、Token 用量、正确拒答与误拒答 |
| 吞吐与延迟 | 离线视觉处理冷／暖缓存，在线固定问题并发回放 | 处理耗时、成功请求数／秒、P50／P95 延迟    |

完成入库和标注后运行，每次使用新的输出目录。压测请求已启动的问答服务。

```powershell
& $py -m paper_rag.evaluation --config $config --gold data/gold.jsonl --split test --visual-dir data/visual-evidence --output data/run-001
& $py scripts/bench_routing.py --mode gpu --questions data/gold.jsonl --scoped --concurrency 4 --repeat 5 --warmup 4
```

`run.json` 保存模型、版本、参数和语料哈希，`per-question.jsonl` 保存逐题结果，`summary.json` 汇总各组指标。请求日志通过 `request_id` 关联路由、模型、Token 用量、首段模型内容延迟和端到端延迟。

安装 `.[evaluation]`、配置 `evaluation.judge` 后，可追加 `--ragas`，将文本忠实度写入 `ragas-text-faithfulness.jsonl`。图像证据人工复核写入 `image-human-review.jsonl`，支持通过 `--review-run` 合并复核结果。[评测入口](src/paper_rag/evaluation.py)
