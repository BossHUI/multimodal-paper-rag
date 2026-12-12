# Multimodal Paper RAG

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Milvus](https://img.shields.io/badge/Vector_search-Milvus-00A1EA)](src/paper_rag/milvus_index.py)
[![Qwen3-VL](https://img.shields.io/badge/Vision-Qwen3--VL-615FFF)](configs/public.toml)

面向科研论文的多模态 PDF 问答系统。用自然语言提问，系统从正文、图表摘要和原始裁图中检索证据，按需调用文本模型或视觉模型。每条回答都附有可点击的引用，打开后可在原 PDF 页面查看对应段落、图表或公式。

[应用场景](#应用场景) · [系统设计](#系统设计) · [安装](#安装) · [配置服务](#配置服务) · [导入论文](#导入论文) · [启动与使用](#启动与使用) · [HTTP API](#http-api) · [配置与维护](#配置与维护) · [常见问题](#常见问题)

## 应用场景

| 阅读任务 | 可以这样问 | 推荐方式 |
| --- | --- | --- |
| 理解论文方法 | 作者如何定义目标函数？各项分别表示什么？ | 从正文查找定义，点击引用回到推导位置 |
| 核对图表细节 | Figure 2 中蓝色虚线对应哪种方法？ | 限定论文，启用原图支路，查看图例与曲线 |
| 查找表格数值 | Table 1 中该方法的分数是多少？表头使用什么单位？ | 同时启用摘要与原图，结合表头、单元格和图注阅读 |
| 比较多篇论文 | 哪些论文讨论了相同的约束条件？ | 用 API 的 `doc_ids` 指定论文范围，按引用逐篇核对 |
| 构建阅读工具 | 如何把回答中的引用嵌入自己的 PDF 阅读器？ | 用 `evidence_ids` 查询页码和归一化高亮框 |

## 系统设计

```mermaid
flowchart TD
    PDF["论文 PDF"] --> U["Unstructured · 正文与坐标"]
    PDF --> P["PP-StructureV3 · 版面与裁图"]
    P --> S["Qwen3-VL · 图表摘要"]
    U --> T["文本嵌入"]
    S --> T
    P --> I["图文嵌入"]
    T --> B["Milvus · 正文与摘要分区"]
    I --> C["Milvus · 原图集合"]
    Q["问题与论文范围"] --> R["并行召回"]
    B --> R
    C --> R
    R --> F["按证据 ID 去重与 RRF 融合"]
    F --> D{"证据与意图路由"}
    D --> L["文本模型"]
    D --> V["视觉模型"]
    D --> N["证据不足"]
    L -->|拒答且存在相关图像| V
    L --> A["引用校验"]
    V --> A
    A --> H["原 PDF 页面高亮"]
```

### 从 PDF 到可引用的证据

- **正文**　Unstructured 逐页解析正文，保留文本块的原页序号和边界框。解析前在临时页面上处理旋转，引用时再转换到阅读方向。[正文解析](src/paper_rag/text_rag.py)
- **图、表、公式**　PaddleOCR PP-StructureV3 识别版面区域，按边界裁图，根据区域距离和水平重叠关联同页图注。Qwen3-VL 结合裁图、图注和提取文字生成检索摘要。[视觉解析](src/paper_rag/visual.py)
- **检索索引**　正文和摘要共用文本编码器，写入同一 Milvus 集合的不同分区。原图由独立的图文编码器处理，查询时用同一编码器将问题映射到原图向量空间。[索引结构](src/paper_rag/milvus_index.py)

### 从问题到原文高亮

1. 在指定论文范围内并行检索。正文、摘要和原图支路分别返回候选。
2. 同一裁图与摘要共享 `evidence_id`。每路内部去重后，按倒数排名融合（RRF）累加各路的 `1 / (rrf_k + rank)`，排名从 1 开始。
3. 对原图支路命中的融合候选，附上图片，并从正文候选中为每张图补充最多两个同页段落。视觉模型按证据顺序接收说明和对应裁图。
4. 动态路由结合读图意图、文本覆盖率和图像相关性选择模型。文本模型拒答且有相关图像时，可升级到视觉模型一次。
5. 后端逐条检查结论引用的 ID、PDF 版本和页码。阅读器用返回的 `viewport_bbox` 在原页图像上绘制高亮。

[并行检索与融合](src/paper_rag/multimodal.py) · [路由与流式客户端](src/paper_rag/routing.py) · [坐标变换](src/paper_rag/contracts.py) · [网页阅读器](src/paper_rag/viewer.html)

## 安装

### 选择运行方式

| 方式 | 启动选项 | 所需服务 | 适用场景 |
| --- | --- | --- | --- |
| 纯文本 | `serve` | Milvus、文本嵌入、文本生成 | 优先阅读可选中文字的 PDF |
| 多模态 | `serve --multimodal` | Milvus、文本嵌入、视觉生成、进程内图文嵌入 | 统一由视觉模型处理检索结果 |
| 动态路由 | `serve --routed` | 多模态所需组件及文本生成服务 | 混合阅读正文、图注、图表和公式 |

以下命令从仓库根目录执行，使用 PowerShell。建议使用 Python 3.11 的独立虚拟环境。网页由 Python 服务直接提供。

### 准备环境

- **Python 3.11 或更高版本**，安装入口和依赖组见 [pyproject.toml](pyproject.toml)。
- **Poppler**，将包含 `pdftoppm` 的目录加入 `PATH`，用于 PDF 原页渲染和裁图。
- **Milvus Standalone 或集群**，账号需能创建集合、创建和加载命名分区、写入向量及检索。[Milvus 部署指南](https://milvus.io/docs/quickstart.md)
- **视觉导入环境**，按操作系统和计算设备选择对应的 PaddlePaddle CPU 或 GPU 版本，安装到运行 `import-vision` 的 Python 环境。[PaddlePaddle 安装](https://www.paddlepaddle.org.cn/install/quick)

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
$rag = '.\.venv\Scripts\paper-rag.exe'
& $py -m pip install --upgrade pip
& $py -m pip install ".[text,vision,multimodal]"
Get-Command pdftoppm
& $rag --help
```

仅使用纯文本模式时，安装命令可简化为 `& $py -m pip install ".[text]"`。需要在本机进行视觉导入时，另外安装上面选定的 PaddlePaddle 版本。

<details>
<summary>Linux / macOS 下的应用安装与命令写法</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[text,vision,multimodal]'
cp -n configs/public.toml configs/local.toml
paper-rag --help
```

后续将 PowerShell 的 `& $rag` 换成 `paper-rag`，`& $py` 换成 `python`。配置文件路径为 `configs/local.toml`。模型服务可以部署在另一台主机上。

</details>

## 配置服务

首次使用时，复制[公开配置模板](configs/public.toml)到本地。下面的变量供后续命令复用。重新打开 PowerShell 时，重新设置这些变量即可。

```powershell
$py = '.\.venv\Scripts\python.exe'
$rag = '.\.venv\Scripts\paper-rag.exe'
$config = 'configs/local.toml'
$visual = 'data/visual-evidence'
if (-not (Test-Path $config)) {
    Copy-Item configs/public.toml $config
}
```

### 默认连接

| 配置段 | 默认组件 | 地址或运行位置 |
| --- | --- | --- |
| `[index]` | Milvus | `http://127.0.0.1:19530` |
| `[models.text]` | Qwen2.5-7B-Instruct | `http://127.0.0.1:8000/v1` |
| `[models.embedding]` | BGE-small-en-v1.5，384 维 | `http://127.0.0.1:8001/v1` |
| `[models.vision]` | Qwen3-VL-2B-Instruct | `http://127.0.0.1:8002/v1` |
| `[models.image_embedding]` | Qwen3-VL-Embedding-2B，2048 维 | 应用进程内加载，默认 CPU |

文本嵌入服务需要提供 `/v1/embeddings`，生成服务需要提供 `/v1/chat/completions`。视觉服务需支持包含 PNG 图片的多模态消息。动态路由还会请求 SSE 流式输出、JSON 对象和 Token 用量。网页与 HTTP 客户端收到聚合后的 JSON 回答。

### 使用本地 vLLM

在已安装 vLLM 的推理环境中，按所选模式分别启动需要的服务。每条命令占用一个终端。可按可用显存将服务分配到不同 GPU 或主机，并同步修改配置中的地址。vLLM 负责生成请求调度和 PagedAttention 的 KV 缓存管理。

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --max-model-len 8192 --max-num-seqs 8
```

```bash
vllm serve BAAI/bge-small-en-v1.5 --runner pooling --port 8001
```

```bash
vllm serve Qwen/Qwen3-VL-2B-Instruct --port 8002
```

### 使用远程端点

编辑 `configs/local.toml` 中对应的配置段。将 `base_url` 填到服务的 API 根路径，`model` 使用服务端接受的模型标识。以下示例替换原有的视觉模型配置段。

```toml
[models.vision]
location = "remote"
base_url = "https://your-host.example/v1"
model = "Qwen/Qwen3-VL-2B-Instruct"
api_key_env = "PAPER_RAG_VISION_API_KEY"
```

`api_key_env` 和 Milvus 的 `token_env` 填写环境变量名。可在启动应用的 PowerShell 会话中通过隐藏输入设置密钥。

```powershell
$env:PAPER_RAG_VISION_API_KEY = [System.Net.NetworkCredential]::new(
    '', (Read-Host 'Vision API key' -AsSecureString)
).Password
```

实际请求地址由 `base_url` 决定。远程视觉服务会收到用于摘要或回答的裁图和相关文本。需要在本机处理论文时，将各模型地址和索引地址指向本地服务。

## 导入论文

### 1. 注册本地 PDF

默认配置从 `data/manifest.json` 读取论文清单。先创建目录，将要阅读的 PDF 放到 `data/papers/` 下。建议使用简短、稳定的文件名，例如 `paper-01.pdf`，文件名去掉扩展名后将作为 `doc_id`。

```powershell
New-Item -ItemType Directory -Force -Path data/papers | Out-Null
```

放入 PDF 后，执行下面的命令。它会读取每篇论文的 SHA-256 和各页旋转角，首次创建清单。已有清单会触发文件存在提示，避免覆盖手工维护的条目。

```powershell
@'
import hashlib
import json
from pathlib import Path
from pypdf import PdfReader

root = Path("data")
documents = []
for pdf in sorted((root / "papers").glob("*.pdf")):
    reader = PdfReader(pdf)
    documents.append({
        "doc_id": pdf.stem,
        "pdf_path": pdf.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "page_rotations": [page.rotation % 360 for page in reader.pages],
    })

if not documents:
    raise SystemExit("Place PDF files in data/papers/ first.")
with (root / "manifest.json").open("x", encoding="utf-8") as stream:
    json.dump({"documents": documents}, stream, ensure_ascii=False, indent=2)
'@ | & $py -
```

清单采用 UTF-8 编码。每个 `doc_id` 必须唯一。页面旋转角按原 PDF 页序填写，可取 `0`、`90`、`180`、`270`。新增论文时向 `documents` 追加相同结构的条目。

| 路径 | 解析基准 |
| --- | --- |
| `corpus.manifest`、`routing.trace_log` | TOML 配置文件所在目录 |
| 清单内的 `pdf_path` | 清单所在目录 |
| 命令行中的 `--config`、`--visual-dir` | 运行命令时的当前目录 |

### 2. 建立正文索引

```powershell
& $rag import-text --config $config
```

此步骤解析带坐标的正文块，调用文本嵌入服务并写入 Milvus。纯文本用户可直接前往[启动与使用](#启动与使用)。

### 3. 提取图表并建立视觉索引

```powershell
& $rag import-vision --config $config --visual-dir $visual
& $rag import-multimodal --config $config --visual-dir $visual
```

| 命令 | 作用 | 输出位置 |
| --- | --- | --- |
| `import-vision` | 渲染 PDF、识别版面、生成裁图、关联图注并调用视觉模型生成摘要 | `$visual/pages/`、`$visual/summaries/`、`$visual/report.json` |
| `import-multimodal` | 读取视觉证据，分别编码启用的摘要和原图 | Milvus 中的摘要分区和原图集合 |

建议等每一步成功后再执行下一步。导入与启动时使用同一个 `--visual-dir`。保留原始 PDF 和裁图目录，阅读器渲染页面、视觉模型读取图片时仍会访问这些文件。

## 启动与使用

### 网页问答

按需选择下列 **一条** 启动命令。

```powershell
# 动态路由
& $rag serve --routed --config $config --visual-dir $visual

# 多模态检索，统一调用视觉模型
& $rag serve --multimodal --config $config --visual-dir $visual

# 纯文本检索与问答
& $rag serve --config $config
```

打开 [本地论文阅读器](http://127.0.0.1:8765/)。服务绑定 `127.0.0.1`，使用 `--port 9000` 可切换端口。按 `Ctrl+C` 停止服务。

1. 多模态模式下，从下拉框选定一篇论文，或保留“全部论文”。
2. 勾选要使用的检索支路。需要读取曲线、图例、表格数字时，保留 `image`。
3. 输入问题并点击“提问”。建议给出图表编号、指标名称和所需单位，例如 `In Figure 2, which method does the dashed line represent?`。
4. 点击回答下方的“查看第 N 页”，阅读器会载入对应页面，并高亮该条引用所在的段落或图表区域。

### HTTP API

在另一个 PowerShell 窗口中调用已启动的服务。

| 请求 | 用途 |
| --- | --- |
| `GET /api/mode` | 查询当前模式、可用支路和论文 ID |
| `POST /api/ask` | 提交问题，获取结论、引用及可用的诊断信息 |
| `GET /api/page?doc=paper-01&page=0` | 获取指定论文第一页的 PNG 图像，页序号从 0 开始 |

#### 发起问答

下面的命令读取当前服务的第一篇论文，并使用已启用的全部支路。修改 `question` 即可提问。

```powershell
$base = 'http://127.0.0.1:8765'
$mode = Invoke-RestMethod "$base/api/mode"
$body = @{ question = 'What problem does this paper address?' }
if ($mode.multimodal) {
    $body.doc_ids = @($mode.doc_ids[0])
    $body.branches = @($mode.branches)
}
$json = $body | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod "$base/api/ask" -Method Post `
    -ContentType 'application/json; charset=utf-8' `
    -Body ([Text.Encoding]::UTF8.GetBytes($json))
$answer | ConvertTo-Json -Depth 12
```

| 请求字段 | 类型 | 约束 |
| --- | --- | --- |
| `question` | 字符串，必填 | 去除首尾空白后为 1–2000 个字符，整个请求体最多 8192 字节 |
| `doc_ids` | 字符串数组，可选 | 多模态模式下限定论文，省略时检索全部论文 |
| `branches` | 字符串数组，可选 | 多模态模式下选择已启用支路的子集，省略时使用全部已启用支路 |

两个数组中的值均应唯一，允许值可从 `/api/mode` 获取。例如仅检索正文和摘要时，设置 `$body.branches = @('text', 'summary')` 后重新生成请求体。

#### 解析回答与引用

| 响应字段 | 内容 |
| --- | --- |
| `status` | 正常回答为 `answered`，证据不足为 `insufficient_evidence` |
| `claims[]` | 每条结论的 `text` 及其引用的 `evidence_ids` |
| `citations` | 以证据 ID 为键，记录 `doc_id`、`page_index`、`page_number` 和 `viewport_bbox` |
| `diagnostics` | 多模态模式下的支路排名、融合结果与补充上下文 ID |
| `routing` | 动态路由模式下的路径、原因、证据信号、Token 用量和阶段耗时 |
| `request_id` | 关联 HTTP 响应与服务日志的请求标识 |

下面的命令获取第一条结论的第一处引用，在浏览器中打开原页图像，并输出高亮坐标。

```powershell
if ($answer.status -eq 'answered') {
    $id = $answer.claims[0].evidence_ids[0]
    $cite = $answer.citations.$id
    $doc = [Uri]::EscapeDataString($cite.doc_id)
    $cite.viewport_bbox
    Start-Process "$base/api/page?doc=$doc&page=$($cite.page_index)"
}
```

`page_index` 用于接口请求，`page_number` 用于向读者显示。返回的 `viewport_bbox` 已应用页面旋转，坐标以当前阅读方向的左上角为原点，格式为 `[x0, y0, x1, y1]`。在宽为 `W`、高为 `H` 的页面图像上，高亮框左上角为 `(x0 × W, y0 × H)`，宽高为 `((x1 − x0) × W, (y1 − y0) × H)`。内置阅读器自动叠加高亮。[阅读器实现](src/paper_rag/viewer.html)

## 配置与维护

### 检索与路由

| 参数 | 模板值 | 调整建议 |
| --- | --- | --- |
| `retrieval.branches` | `["text", "summary", "image"]` | 正文查定义，摘要查图表主题，原图查视觉细节 |
| `retrieval.branch_limit` | `5` | 每条支路返回的候选上限 |
| `retrieval.final_limit` | `5` | 融合后的候选上限，同页补充段落另计 |
| `retrieval.rrf_k` | `60` | 取值越大，各排名之间的权重差距越小 |
| `routing.policy` | `caption_v1` | 英文问题明确询问图注时，检查图表编号、关键词覆盖、数字与单位。设为 `legacy` 可使用基础规则 |
| `routing.min_text_coverage` | `0.25` | 取值范围为 `(0, 1]`，提高阈值会收紧文本直达条件 |
| `visual.scale` | `1600` | PDF 渲染长边像素数；小字号图表可提高该值后重新导入 |
| `visual.device` | `cpu` | 版面解析使用的设备 |
| `models.image_embedding.device` | `cpu` | 图文编码器使用的设备，独立于版面解析配置 |

动态路由的路径包括 `text_direct`、`vision_direct`、`text_to_vision` 和 `insufficient_evidence`。默认日志位于 `data/routing-traces.jsonl`。查找某次请求时，可以使用 `Select-String -Path data/routing-traces.jsonl -SimpleMatch $answer.request_id`。

### 更新文档与模型

- **增删或替换 PDF**　更新清单中的路径、哈希和各页旋转角，重新执行所用模式的导入步骤，再重启问答服务。
- **重试视觉导入**　查看 `report.json` 的 `errors`，根据 `doc_id`、`page_index` 和 `stage` 定位失败位置。修复后使用同一目录重新运行 `import-vision`，随后更新视觉索引。
- **更新视觉处理逻辑**　版面解析或裁图规则变化时更新 `visual.processing_version`，摘要提示变化时更新 `visual.prompt_version`。摘要缓存键还包含论文哈希、模型标识、端点、图注和裁图内容。
- **更换嵌入模型**　同步修改模型名、维度和对应集合，重新编码相关文档。正文与摘要共享集合时，`index.collection` 和 `retrieval.summary_collection` 应一致，分区名必须不同。原图使用独立的 `retrieval.image_collection`。

## 常见问题

| 现象 | 处理方式 |
| --- | --- |
| 找不到 `paper-rag` 或 `pdftoppm` | 确认 `$rag` 指向已安装项目的虚拟环境，将 Poppler 可执行文件目录加入 `PATH` 后重开终端 |
| 提示 `SHA-256 mismatch` 或页旋转角不匹配 | 核对清单指向的 PDF 版本，重新计算哈希及旋转角，再导入受影响的论文 |
| 提示缺少 `report.json` | 先执行 `import-vision`，确认导入、建索引与启动服务使用相同的 `--visual-dir` |
| Milvus 集合、分区或维度错误 | 核对服务地址、集合名称、分区权限和编码维度，使用匹配的集合重新导入 |
| 返回 `insufficient_evidence` | 检查论文范围、图表编号和启用的检索支路；从 `diagnostics` 查看各路候选 |
| HTTP 400 | 检查请求体长度、空问题、重复的论文 ID 或未启用的支路 |
| HTTP 404 | 核对接口路径、论文 ID 和从 0 开始的页序号 |
| HTTP 422 | 回答中的引用无法通过校验。确认生成模型按要求返回 `claims`，每条结论引用当前请求提供的证据 ID |
| HTTP 502 | 根据 `request_id` 查看服务日志，检查模型地址、鉴权、索引和流式响应格式 |
