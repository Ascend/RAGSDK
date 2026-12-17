# 多模态能力融合至 RAG SDK 及 Demo 呈现方案（RFC）

## 文档元信息

| 项目 | 内容 |
| --- | --- |
| **标题** | 多模态能力融合至 RAG SDK 及 Demo 呈现方案 |
| **版本 (Version)** | v0.1 |
| **作者 (Authors)** | chenzhihan 00796025 |
| **创建日期 (Created)** | 2026-08-20 |
| **更新日期 (Updated)** | 2026-08-20 |

---

## 摘要（Abstract）

本方案以**不重构 RAG SDK 整体架构、不改动多模态算法内核**为前提，完成三件事：

1. **SDK 层融合**：将多模态模块收敛为 SDK 标准子包，明确层间接口、配置中心接入、异常与可观测性规范，形成可被第三方复用的 SDK 能力。
2. **Demo 层呈现**：基于现有前后端（`dify_graph_jianghuai.py` + `web.py`），将「多模态解析 → 切分 → 信息抽取 → 知识入库 → 检索呈现」的完整链路固化为可演示、可配置、可回溯的正式流程。
3. **Demo 试用**：目前已经在多个企业(江淮、长安)以及内部2012实验室opendataLab进行试点使用。

---

## 1. 背景与动机

### 1.1 背景

当前知识库系统（youzhen_ragsdk）以 `mx_rag/` 作为能力载体，面向企业知识库场景提供文档加载、内容切分、向量嵌入、知识图谱构建与检索问答的一体化能力。多模态能力负责把图片、图表、音频、视频中的非结构化信息转化为可检索、可图谱化的语义内容，是 SDK 区别于纯文本 RAG 方案的核心能力，已具备完整的多模态文档处理链路：

```
多模态文件解析（MinerU / VLM / ASR）→ 内容切分 → 信息抽取（实体/事件三元组）→ 知识入库（向量库 + 图谱库）→ 检索回答（图检索 / 向量检索 / 混合检索）
```

多模态支撑组件集中在 `mx_rag/graphrag/multimodal/` 下，包括文档解析（`DocumentParser`）、图片描述生成（`ImageCaptioner`）、描述质量校验（`CaptionVerifier`）、VLM 推理引擎（`VLMInferenceEngine`）与配置对象（`MultimodalConfig`）；前后端 Demo 已通过 `_process_multimodal_upload` 等编排函数完成上述全流程的串联，并在昇腾 910B 服务器上进行了部署，对外提供 SDK 的能力。目前该能力已在多个企业完成试点使用，覆盖政策文档、技术资料、音视频会议记录等典型场景，验证了从多模态解析到知识检索的端到端可用性。

### 1.2 动机

将多模态能力正式融入 RAG SDK 并在 Demo 中完整呈现，核心目的是**提升 SDK 的市场竞争力**，具体体现在以下方面：

| 方面 | 说明 |
| --- | --- |
| 补齐能力短板 | 企业语料中图片、图表、音频、视频占比持续提升，纯文本知识管线会遗漏这些信息；具备多模态解析能力已是 RAG 类产品的基本门槛 |
| 形成差异化卖点 | 多模态解析到知识图谱的端到端链路（含描述校验、图谱化、混合检索）在同类 SDK 中不多见，可作为对外宣传与交付演示的核心特征 |
| 提升交付说服力 | 通过前后端 Demo 将完整链路直观呈现，让企业客户在试点阶段即可验证能力，缩短从演示到项目落地的决策周期 |
| 沉淀 SDK 资产 | 将多模态能力收敛为 SDK 标准接口，供不同项目直接复用，避免各项目重复实现或维护各自私有的多模态处理代码 |

---

## 2. 现状分析

### 2.1 多模态模块与 SDK 的关系现状

多模态组件已位于 SDK 包内，处于"包内聚、接口未收敛"的中间态：

| 维度 | 现状 |
| --- | --- |
| 代码位置 | `mx_rag/graphrag/multimodal/`：`extractor.py`（MultimodalPrepare）、`parser.py`（DocumentParser）、`captioner.py`（ImageCaptioner）、`verifier.py`（CaptionVerifier）、`vlm_inference.py`（VLMInferenceEngine）、`multimodal_config.py`（MultimodalConfig）；模块边界清晰，各组件单一职责 |
| 对外导出 | `__init__.py` 仅导出 `MultimodalPrepare`、`MultimodalConfig`；颗粒度较小，`DocumentParser`/`ImageCaptioner`/`CaptionVerifier`/`VLMInferenceEngine` 暂不可独立复用，未纳入 SDK 能力文档与发布口径 |
| 配置接入 | `MultimodalConfig` 由 Demo 层 `_get_multimodal_config()` 从 ConfigManager 逐字段搬移构造，字段映射散落在 Demo，SDK 与 Demo 各持一份字段语义 |
| 校验机制 | `MultimodalConfig.__post_init__` 内嵌参数校验与 `SecDirCheck` 目录校验；ConfigManager 侧另有独立校验器，双份校验逻辑需保持一致 |
| 依赖方向 | Demo 依赖 SDK（合理），但 SDK 模块间依赖（`mx_rag.utils.file_check`、`mx_rag.graphrag.prompts` 等）未显式声明 |

### 2.2 后端 Demo 现状（`dify_graph_jianghuai.py`）

后端以 FastAPI 提供服务（`python3 dify_graph_jianghuai.py`，默认端口 8039，`uvicorn` 启动，loguru 落盘 `app.log` 保留 7 天）。与多模态相关的能力现状：

| 环节 | 现状实现 | 关键代码/机制 |
| --- | --- | --- |
| 入口判定 | `_check_multimodal_needed()` 判定文件是否走多模态：`.pdf/.pptx/.docx/.xls/.xlsx/图片/视频` 受 `multimodal.enabled` 总开关控制；XLS/XLSX 纳入 MinerU 单文件及批量解析，CSV 保持本地表格切分；音频走 `audio.enabled` 独立开关 | `_check_multimodal_needed`、`AUDIO_EXTENSIONS`、`MD_INGEST_EXTENSIONS`、`MINERU_BATCH_EXTENSIONS` |
| 多模态解析 | `_process_multimodal_upload()` 按类型分流：视频→`_process_video_to_documents()`（信号量限流并发）；音频→ASR 转写落盘 `{stem}.md`；图片→`image_parser` 配置分流（默认 mineru，失败降级 VLM，再降级 ImageLoader base64）；文档→`MultimodalPrepare.extract()`（`asyncio.to_thread` 异步化，per-file 临时目录隔离，按文件名匹配输出 .md） | `_process_multimodal_upload`、`_process_image_to_md`、`_process_image_via_mineru`、`_process_audio_to_documents` |
| 后处理清洗 | VLM 输出清洗：HTML 表格转 Markdown、剥离思维链过程文字 | `_html_table_to_markdown`、`_strip_chain_of_thought` |
| 切分 | `_load_and_split_documents(converted_md)`：转换 .md（含 XLS/XLSX）走「通用文档」组参数（`MarkdownTextSplitter`，完整表格行切分并重复表头）；直传 .md 走「Markdown」组；CSV 及回退本地 Loader 的 XLS/XLSX 走「CSV」组 | `_parse_file_from_disk` 的 converted_md 判定 |
| 入库 | `_ingest_file()`：embedding 分 8 文本/批（规避响应超限）→ `knowledge_db.add_file()` 单次调用 → `pipeline.build_graph(triple_instructions=...)` 抽取三元组并入图 | `_do_ingest`、`init_global_pipeline`、`get_pipeline` |
| 检索回答 | `/graph_query`、`/normal_query`、`/fusion_query` 三路检索，Reranker 不可达时回退全部召回片段，回答模型可独立配置 | `_fallback_contexts`、`_query_llm_answer` |
| 测试连通 | `/test_vlm`、`/test_mineru`、`/test_audio`、`/test_llm`、`/test_embedding`、`/test_reranker`、`/test_query_llm` 七类连接测试 | OpenAI 兼容 `/v1/models` 探测、`/openapi.json` 探测 |
| 配置 | `/get_config`、`/update_config`、`/reset_config`、`/export_config`、`/import_config` 全量配置管理；URL 规范化（ip:port 自动补路径） | `normalize_service_url`、`_NORMALIZE_RULES` |

### 2.3 前端 Demo 现状（`web.py`）

前端为 Streamlit 单页应用（`streamlit run web.py --server.port 5051`），声明「多模态解析 · 实体提取 · 混合路径检索」：

| 模块 | 现状 |
| --- | --- |
| 侧边栏配置 | 五个配置面板：抽取知识图谱模型（LLM）、检索问答模型、Embedding/Reranker、**多模态解析**（MinerU 服务地址、VLM 服务/模型/token/推理参数、音频 ASR 区块、三个连接测试按钮、保存/恢复默认）、文档切分（三组参数）；多模态配置已可视化、可热更新 |
| 文件上传 Tab | 两阶段上传：解析（≤5 文件逐文件预览，>5 文件自动入库）→ 逐文件确认/取消 → 入库；受支持扩展名覆盖文本、Office、图片、音视频、压缩包，多模态文件可走通上传链路 |
| 知识检索与问答 Tab | 三路检索模式，展示回答与带 score 的检索片段 |
| 子图谱浏览 Tab | 按需渲染子图谱（异步渲染 + 大图静态布局优化），展示信息抽取结果 |
| 图谱合并管理 Tab | 子图谱合并、删除管理 |

---

## 3. 详细设计方案

### 3.1 整体融合架构

融合后的架构维持"SDK 能力层 — Demo 应用层"两层结构，多模态能力在 SDK 层完成收敛固化，在 Demo 层完成编排呈现：

```mermaid
flowchart LR
    subgraph UI["前端 Demo（Streamlit web.py，端口 5051）"]
        U1["文件上传与预览"]
        U2["多模态配置面板"]
        U3["知识检索与问答"]
        U4["子图谱浏览"]
    end

    subgraph API["后端 Demo（FastAPI dify_graph_jianghuai.py，端口 8039）"]
        A1["配置网关"]
        A2["上传编排与多模态解析"]
        A3["切分入库与构图"]
        A4["检索入口"]
        A5["链路观测"]
    end

    subgraph SDK["SDK 能力层（mx_rag/）"]
        C1["ConfigManager 配置中心"]
        C2["multimodal 多模态子包"]
        C3["基础能力模块"]
        S1["外部服务"]
    end

    U1 --> A2
    U2 --> A1
    U3 --> A4
    U4 --> A4
    A1 --> C1
    A2 -->|构造配置| C2
    A2 -->|解析与转写| S1
    A3 --> C3
    C2 -->|MinerU VLM 嵌入| S1
    C1 -.->|默认与校验| C2
```

**架构要点：**

- **配置单一事实来源**：`ConfigManager` 的 `DEFAULT_MULTIMODAL_CONFIG` 与校验器是配置的唯一定义处；SDK 的 `MultimodalConfig` 只做类型化装载与二次防御校验；Demo 不维护自制的配置结构。
- **编排唯一入口**：后端多模态解析统一经 `_process_multimodal_upload()` 分流，SDK 侧文档类统一经 `MultimodalPrepare.extract()` 处理，避免旁路调用。
- **呈现三主线**：前端以「配置（多模态面板）→ 数据（上传预览）→ 结果（图谱 + 检索引用）」三条主线呈现完整链路。

### 3.2 SDK 层接口契约（层间接口定义）

多模态模块接口收敛为三层契约，全部落到 SDK 包内源码与文档，Demo 只感知契约不感知实现。

#### 3.2.1 对外导出契约（Public API）

`mx_rag/graphrag/multimodal/__init__.py` 扩展导出清单，形成稳定的公开 API：

```python
__all__ = [
    # 编排入口与配置（对外主接口）
    "MultimodalPrepare", "MultimodalConfig",
    # 子组件（高级复用接口）
    "DocumentParser", "ImageCaptioner", "CaptionVerifier", "VLMInferenceEngine",
    # 异常体系
    "MultimodalError", "ParserServiceError", "VLMServiceError", "CaptionVerifyError",
]
```

| 接口 | 类型 | 职责 | 变更说明 |
| --- | --- | --- | --- |
| `MultimodalPrepare(config)` | 类 | 多模态文档抽取编排入口，`extract(file_list) -> None`（产物落盘 `output_folder`） | 保持现有签名，补充异常语义文档 |
| `MultimodalConfig` | 数据类 | 全部多模态配置：`parser_server`、`vlm_servers`（外层=推理轮次，内层=负载均衡地址）、`vlm_model_name`、`vlm_model_path`、`vlm_token`、`emb_model_path`/`emb_server_url`/`emb_model_name`、`filter_type`、`output_folder`、`merge_type`、`image_parser`、`vlm_result_name`、`device`、`timeout` 等 | 与 ConfigManager 字段一一对应，字段变更统一走字段映射表 |
| `DocumentParser(config)` | 类 | `parse(file_list) -> (md_files, image_files)`，调用 MinerU 服务 | 导出，供高级用户独立解析 |
| `ImageCaptioner(config)` | 类 | `async caption(image_list) -> List[dict]`，多轮 init/fine prompt 生成描述 | 导出，含 `set_vlm_result_dir` |
| `CaptionVerifier(config)` | 类 | `verify(captions) -> List[dict]`，图文相似度过滤低质量句子（4 种过滤算法可选） | 导出，`emb_model_path` 与 `emb_server_url` 双通道 |
| `VLMInferenceEngine(config)` | 类 | `async run(batch, idx)`，服务模式/本地模型双模式推理 | 导出；服务模式要求 OpenAI Chat Completions 兼容 |

#### 3.2.2 异常体系契约

| 异常类型 | 触发场景 | 上层处理建议 |
| --- | --- | --- |
| `MultimodalError` | 多模态流程基类异常 | 捕获后记录上下文（文件、阶段、耗时） |
| `ParserServiceError` | MinerU 服务不可达/解析失败/异常产物 | 后端降级为常规解析；SDK 用户捕获后自行决定 |
| `VLMServiceError` | VLM 调用超时/失败（内部指数退避重试 10 次后仍失败） | 返回空描述或中断，由调用方决策 |
| `CaptionVerifyError` | 嵌入模型加载失败、相似度计算失败 | 可按配置跳过校验，不阻断主流程 |

现有行为语义保持不变：文件不存在抛 `FileNotFoundError`，参数非法抛 `ValueError`，文件数量/格式超限抛 `ValueError`。本期仅做语义文档化，不改变抛出类型，避免破坏既有调用方。

#### 3.2.3 配置契约（ConfigManager ↔ MultimodalConfig 映射）

新增一张显式字段映射表作为双端契约（放入 SDK 文档与代码注释），防止字段漂移：

| ConfigManager 字段（`multimodal` section） | MultimodalConfig 字段 | 校验规则（ConfigManager 侧） | 默认值 |
| --- | --- | --- | --- |
| `enabled` | —（Demo 层读取） | 布尔 | `False` |
| `parser_server` | `parser_server` | base_url 格式合法 | 空，需用户配置 |
| `vlm_servers` | `vlm_servers` | 至少 1 轮，每轮至少 1 地址，逐地址规范化（自动补 `/v1/chat/completions`） | 空，需用户配置 |
| `vlm_model_name` | `vlm_model_name` | 非空 | 空，需用户配置 |
| `vlm_model_path` | `vlm_model_path` | 本地模式二选一（与 vlm_servers 二选一） | 空 |
| `vlm_token` | `vlm_token` | 长度 ≤128，空串合法 | `""` |
| `emb_model_path` / `emb_server_url` / `emb_model_name` | 同名 | 两者至多配置一个 | 空（不校验） |
| `filter_type` / `truncate_dim` / `num_workers_per_server` / `batch_size` | 同名 | 枚举/整数范围 | `4` / `512` / `8` / `64` |
| `output_folder` | `output_folder` | 绝对路径（SecDirCheck 要求） | `./multimodal_output` |
| `merge_type` | `merge_type` | `replace` / `append` | `replace` |
| `image_parser` | `image_parser` | `mineru` / `vlm` | `mineru` |
| `prompt_path` / `vlm_result_name` / `device` / `timeout` | 同名 | 字符串/路径/整数 | `None` / `tmp` / `npu:0` / `300` |
| `max_wait` | `max_wait` | 整数 `1～86400`（MinerU 任务级总超时；单次 `timeout` 不约束任务总时长） | `1800` |

**契约守护**：SDK 自测中对 `dataclasses.fields(MultimodalConfig)` 与 ConfigManager 校验器字段集合做差集断言，字段增删即触发失败，从测试侧守住映射一致性。

### 3.3 多模态全流程编排逻辑（后端侧）

#### 3.3.1 全链路状态机

```mermaid
stateDiagram-v2
    [*] --> 上传落盘: /upload_file（白名单/SecDirCheck/压缩包递归解压）
    上传落盘 --> 类型判定: _check_multimodal_needed
    类型判定 --> 文档分支: pdf/pptx/docx/xls/xlsx 且 multimodal.enabled
    类型判定 --> 图片分支: jpg/jpeg/png 且 multimodal.enabled
    类型判定 --> 音频分支: mp3/wav/aac/acc 且 audio.enabled
    类型判定 --> 视频分支: mp4/avi/mov/mkv/flv/wmv/webm
    类型判定 --> 常规分支: txt/md/csv 等

    文档分支 --> 解析: MultimodalPrepare.extract，per-file 临时目录
    图片分支 --> 解析: MinerU 优先，失败降级 VLM
    音频分支 --> 转写: ASR 分片转写与清洗，落盘 md
    视频分支 --> 转写: 抽帧分段转文档，信号量限流
    解析 --> 失败降级: 无有效产物则走常规 Loader
    常规分支 --> 切分预览
    转写 --> 切分预览: _load_and_split_documents 判定 converted_md
    失败降级 --> 切分预览
    切分预览 --> 两阶段确认: 前端逐文件确认或取消
    两阶段确认 --> 入库: _ingest_file 嵌入与构图
    入库 --> 检索: graph/normal/fusion_query
    检索 --> 呈现: 回答加引用片段与图谱子图
    呈现 --> [*]
```

#### 3.3.2 各分支编排要点

| 分支 | 编排要点 | 容错与降级 |
| --- | --- | --- |
| **文档**（pdf/pptx/docx/xls/xlsx） | 每次上传使用独享临时目录 `output_folder/parse_{uuid8}` 隔离并发；`extract()` 内完成解析→Caption→校验→合并；按 `{stem}.md` 文件名匹配输出（未命中按 mtime 取最新）；产物拷回持久目录后清理临时目录 | 解析异常或无产物降级常规 Loader 路径；`finally` 保证临时目录清理，防 `SecDirCheck` 文件数超限 |
| **图片** | 走 `image_parser` 配置分流：MinerU 直出 md；VLM 多轮（init_prompt → fine_prompt）描述经清洗（HTML 表格转 Markdown、剥离思维链）后写 `{stem}.md` | MinerU 失败降级 VLM，VLM 失败降级 `ImageLoader` base64 入库，三级降级保证不丢文件 |
| **音频** | `AudioLoader + AudioTextLLM` ASR 转写，每批 `chat()` 后立即清洗标签污染，落盘 `{stem}.md` 复用常规切分入库 | 转写为空或超限返回 400 明确报错，提示检查音频服务配置 |
| **视频** | 视频服务并发信号量限流（默认上限拒绝新任务并提示稍后重试），分段抽帧后产出多模态 Document 列表直出（跳过后端 Loader） | 服务超时返回 502 提示重试；无有效内容返回 400 |

#### 3.3.3 信息抽取与入库（知识库侧）

- 切分后的片段经 `_ingest_file()` 批量嵌入（**8 文本/批**，规避 embedding 响应体积超限）后 `knowledge_db.add_file()` 单次入库（文档索引、向量、元数据一次写入）。
- 图谱侧 `pipeline.build_graph(triple_instructions=...)` 执行实体/事件三元组抽取（指令由自定义 Prompt 面板驱动，`applied_prompts` 为空时回退 SDK 默认模板），结果入 `GraphStore`（NetworkX / OpenGauss）。
- 多模态产物以 **`{stem}.md` 入库名** 统一记录（`MD_INGEST_EXTENSIONS` 覆盖 pdf/pptx/docx/xls/xlsx/图片/音频），文件查重以入库记录为准；Excel 同时查询原文件名，兼容历史及本地 Loader 降级入库记录。

### 3.4 Demo 前后端交互流程（前端侧）

#### 3.4.1 配置链路（多模态面板）

```mermaid
sequenceDiagram
    participant U as 用户
    participant WEB as web.py 端口5051
    participant API as dify_graph_jianghuai.py 端口8039
    participant CM as ConfigManager

    U->>WEB: 展开「多模态解析」面板
    WEB->>API: POST /get_config
    API->>CM: load_runtime_config
    CM-->>API: multimodal 全量配置
    API-->>WEB: 回显表单
    U->>WEB: 修改配置并保存
    WEB->>API: POST /update_config section=multimodal
    API->>CM: 校验并落盘，输出配置生效日志
    API-->>WEB: 成功提示
    U->>WEB: 点连接测试按钮
    WEB->>API: POST /test_mineru 或 /test_vlm 或 /test_audio
    API-->>WEB: 成功或失败消息
    WEB-->>U: 中文提示
```

#### 3.4.2 数据链路（上传与入库）

| 步骤 | 前端动作 | 后端接口 | 关键语义 |
| --- | --- | --- | --- |
| 1 上传 | 文件选择（受支持扩展名过滤）→ 上传 | `POST /upload_file` | 压缩包递归解压（GBK 文件名修复、内容去重）；落盘并查重校验 |
| 2 解析 | ≤5 文件走预览模式（进度动画 + 保活 + 连接重试） | 同一请求内完成解析 | 文档/图片/音频/视频分支分流；`task_progress` 进度回传 |
| 3 预览 | 逐文件展示切分片段 | `GET /task_progress/{id}` | 「文件已解析 · N 个片段」，可确认或取消 |
| 4 确认 | 逐文件或全部确认入库 | `POST /confirm_ingest` / `POST /cancel_ingest` | 支持 file_names 过滤；返回 remaining_files |
| 5 完成 | 入库完成提示并清除 pending 态 | — | 入库名 `{stem}.md` 同步查重记录 |

#### 3.4.3 呈现链路（检索与问答）

| 检索模式 | 前端入口 | 后端接口 | 呈现内容 |
| --- | --- | --- | --- |
| 图检索 | 查询 Tab 模式选择 | `POST /graph_query` | 回答 + 图谱子图节点 + 文本片段（score） |
| 向量检索 | 查询 Tab 模式选择 | `POST /normal_query` | 回答 + 相似片段（score） |
| 混合检索 | 查询 Tab 模式选择 | `POST /fusion_query` | 回答 + 图与向量融合片段 |
| 子图谱浏览 | 子图谱 Tab 查看图谱 | `POST /get_file_subgraph` | 节点/边可视化（异步渲染，大图静态布局） |

**多模态证据呈现**：查询返回片段若来源于多模态转换 `.md`（元数据带 `converted_md=true` / 原文件类型标记），片段标题展示「[多模态] 原文件：xxx.pdf」角标，使图片、音频、视频内容被检索引用的事实可直接观测。

### 3.5 数据结构与存储变更说明

| 存储对象 | 现状 | 变更 | 兼容性 |
| --- | --- | --- | --- |
| 文档索引（knowledge_db） | 记录入库文件名与路径 | 新增可空字段：`source_type`（pdf/pptx/docx/image/audio/video）、`converted_md` 标记、`multimodal_meta`（JSON：原文件、caption 数、校验统计） | 新字段可空，旧记录缺省为常规类型 |
| 向量库（Milvus） | chunk 集合按知识库维度固定 | 不变；embedding 明细元数据附带来源标记 | 维度检查机制（`_check_vector_dim_mismatch`）保持 |
| 图谱库（NetworkX/OpenGauss） | 三元组节点/边 | 不变；节点属性可附带 `evidence_source` 引用多模态片段 id | 图结构无 Schema 变更 |
| 配置（ConfigManager 落盘 JSON） | `multimodal` section 全量字段 | `image_parser` 等字段显式文档化；新增字段统一走字段映射表 | 存量配置经 `deep_merge` 兼容，缺字段补默认值 |
| 中间产物目录 | `output_folder` 共享目录 + per-file 临时目录 | 维持现状；补充清理策略文档（成功入库后按需归档/清理临时产物） | 无破坏 |

**变更原则**：存储层全部向后兼容，不迁移存量数据；新字段只增不改，缺省即旧行为。

### 3.6 模块调用链路与时序（文档类上传端到端）

```mermaid
sequenceDiagram
    participant WEB as 前端 web.py
    participant API as dify_graph_jianghuai.py
    participant MM as multimodal SDK
    participant SVC as 外部服务
    participant GN as GraphRAGPipeline

    WEB->>API: POST /upload_file pdf文件
    API->>MM: _check_multimodal_needed 判定通过
    API->>MM: 由 ConfigManager 构造 MultimodalConfig
    API->>MM: MultimodalPrepare.extract 异步线程执行
    MM->>SVC: DocumentParser.parse 调 MinerU
    SVC-->>MM: markdown 与图片
    MM->>SVC: ImageCaptioner.caption 调 VLM 多轮
    SVC-->>MM: captions
    MM->>MM: CaptionVerifier.verify 相似度过滤
    MM-->>API: 合并描述后的 md 落盘
    API->>API: 匹配原文件名对应的 md，拷贝持久化，清理临时目录
    API->>API: _load_and_split_documents 判定 converted_md
    API-->>WEB: 返回预览片段
    WEB->>API: POST /confirm_ingest
    API->>API: _ingest_file 嵌入与构图
    API->>GN: build_graph 三元组抽取
    API-->>WEB: 入库完成
    WEB->>API: POST /graph_query 图表语义问题
    API->>GN: retrieve_graph 命中多模态片段
    API->>SVC: 精排与回答生成
    API-->>WEB: 回答与带角标的片段，以及子图
```

---

## 4. 安全、性能与可观测性设计

### 4.1 安全设计

| 面 | 措施 | 现状基础 |
| --- | --- | --- |
| 上传安全 | 扩展名白名单、`SecDirCheck` 单文件 ≤100MB / 目录 ≤10000 文件、压缩包递归解压路径穿越防护（`_safe_extract_zip`）、内容 md5 去重 | 已有 |
| 传输安全 | 前后端跨域 CORS 白名单；VLM/LLM/嵌入服务 Token 透传（`Authorization: Bearer`，仅配置了 token 时携带） | 已有 |
| 隐私边界 | 全部外部服务（MinerU/VLM/ASR/Embedding）为内网自有部署，文件不出内网；解析中间产物仅落服务器本地目录 | 已有 |
| 配置安全 | token 字段以 password 输入框录入；`update_config` 校验字段枚举，杜绝注入非法键 | 已有 |
| 供应链 | 多模态模块依赖清单显式化（`mx_rag.utils.file_check`、`mx_rag.graphrag.prompts.multimodal_prompt` 等）纳入 SDK 发布物料 | 已有 |

### 4.2 性能设计

| 环节 | 性能基线（建议） | 手段 |
| --- | --- | --- |
| 文档解析 | 单 PDF 解析 P95 ≤ 60s（受 MinerU 服务容量约束） | 后端 `asyncio.to_thread` 避免阻塞事件循环；per-file 临时目录支持并发解析 |
| 图片描述 | 单图 VLM 描述 ≤ 10s | 多 VLM Server 分组并行、批量推理、指数退避重试 |
| 校验 | 千张图校验 ≤ 5min | 嵌入模型本地 NPU 推理（`device=npu:0`）或服务化接口 |
| 入库 | 单文件入库 P95 ≤ 3min | embedding 8 文本/批；`knowledge_db.add_file` 单次批量调用 |
| 检索 | 查询 P95 ≤ 10s | 三路检索现网基线；维度检查仅 2 次轻量 RPC |
| 并发上传 | 视频并发有上限；文档并发受临时目录与 MinerU 容量约束 | 视频信号量限流；文档解析失败即降级，不排队积压 |

### 4.3 可观测性设计

| 观测面 | 现状 | 本期增强 |
| --- | --- | --- |
| 日志 | loguru 双通道（stdout + `app.log` 轮转 7 天）；配置生效日志（`[多模态解析配置生效]` 等） | 新增链路追踪日志：每个上传任务生成 `trace_id`，贯穿解析→切分→入库→检索，日志行统一携带，支持按 trace_id 一键检索全链路 |
| 进度 | `task_progress` 接口 + 前端进度条/动画 | 多模态环节细分进度阶段（解析中/描述生成中/校验中/切分中/入库中） |
| 指标 | 无结构化指标 | 落地 `multimodal_stats` 汇总日志（每任务：文件类型、解析耗时、图片数、caption 数、校验保留率、chunk 数、入库结果）按日聚合 |
| 告警 | 依赖人工查日志 | 明确「异常观测清单」（见 4.4）供值班人员接入告警 |
| 回溯 | 错误仅在日志 | 失败任务的结构化错误上下文（文件、阶段、异常、trace_id）落盘，支持前端查看失败详情 |

### 4.4 异常观测清单

| 观测项 | 特征日志/信号 | 处置 |
| --- | --- | --- |
| MinerU 不可达 | `ParserServiceError` / 解析失败降级 warning | 检查 8382 服务；面板「测试后端连接」验证 |
| VLM 不可达 | `VLMServiceError` / 描述为空 | 检查 VLM 服务与 token；观察空描述入库比例 |
| 嵌入超限 | `tei get response failed` | 检查 embedding 服务与维度配置 |
| 维度不匹配 | 查询 400 中文提示 / `_milvus_dim_error_message` | 恢复原 embedding 配置或删除知识库重建 |
| 视频服务超时 | `VideoServiceTimeoutError` → 502 | 检查视频服务与并发信号量 |
| 音频转写失败 | 400「音频解析未产生有效转写文本」 | 检查 ASR 服务与 `audio.enabled` |

---

## 5. 现存优化空间

以下列出当前实现中可继续优化的方面，作为后续版本迭代的输入：

| 序号 | 优化点 | 现状 | 改进方向 |
| --- | --- | --- | --- |
| 1 | 上传链路耗时 | 多模态解析期间依赖前端 20s 保活与连接级重试，长文件上传体验一般 | 后续迭代落地「上传即返回 + 轮询任务状态」，将解析耗时与 HTTP 连接解耦 |
| 2 | 配置契约一致性 | ConfigManager 与 MultimodalConfig 各持一份字段语义，字段增改需两处同步 | 以字段映射表为唯一契约，SDK 自测对字段集合做差集断言，变更即触发失败 |
| 3 | 描述质量把控 | 依赖 CaptionVerifier 相似度过滤低质量描述，过滤效果与阈值算法相关 | 观测校验保留率指标，按语料类型调优 filter_type 与多轮精炼参数 |
| 4 | 嵌入链路健壮性 | 已做 8 文本/批与响应超限放大、向量维度预检查，超长文本有 450 字符护栏 | 将护栏长度配置化，适配更长上下文的嵌入模型 |
| 5 | 中间产物管理 | per-file 临时目录随任务清理，共享 output_folder 受 SecDirCheck 文件数上限约束 | 补充成功入库后的产物归档与定期清理策略 |
| 6 | 存量配置兼容 | 旧配置经 `deep_merge` 自动补默认字段 | 校验异常中文提示 + 一键恢复默认 |
| 7 | 新能力放量控制 | 新链路对存量知识库的影响范围缺少显式控制 | 以配置开关与知识库白名单控制放量范围，缺省保持原行为 |
| 8 | SDK 导出兼容 | 导出清单扩展对下游导入的兼容性 | 导出项只增不改，配套导入兼容自测 |
| 9 | 音视频外部依赖 | 音频依赖 `av`/`soundfile`/`pydub` 等第三方库，缺失时该分支不可用 | 依赖清单纳入 SDK 发布物料与部署检查单，缺失时该分支报错明确且不影响主链路 |

**改进边界说明**：为保持改动可控，以下约束在当前版本内被接受——多模态解析耗时受外部服务容量影响，算法精度指标由既有评估体系持续观测，上传任务化等较大交互改造推迟到后续迭代实施。

---

## 术语与缩略语定义

| 术语/缩略语 | 全称/定义 |
| --- | --- |
| **RAG SDK** | `mx_rag/` 包，本项目对外提供的检索增强生成软件开发套件 |
| **多模态模块** | `mx_rag/graphrag/multimodal/`，提供文档解析、图片描述生成、描述质量校验、VLM 推理的 SDK 组件集合 |
| **MultimodalPrepare** | 多模态抽取器，对外编排入口，`extract(file_list)` 串起解析→Caption→校验→合并全流程 |
| **MultimodalConfig** | 多模态配置数据类，承载 MinerU/VLM/校验/输出目录等全部配置字段 |
| **MinerU** | 文档解析引擎（服务化，需用户配置服务地址），PDF/Word/PPTX/XLS/XLSX → Markdown + 图片 |
| **VLM** | 视觉语言模型（如 qwen3-vl-8b），图片语义描述生成；服务模式走 OpenAI 兼容 `/v1/chat/completions` |
| **Caption** | 图片语义描述文本，由 VLM 生成、经校验过滤后合并进 Markdown |
| **ASR** | 自动语音识别（Qwen3-ASR-1.7B 等），音频文件转写为文本 |
| **ConfigManager** | `mx_rag/graphrag/config_manager.py`，运行时配置中心，统一校验、保存、热更新与恢复默认 |
| **SecDirCheck** | SDK 目录安全校验工具，单文件 ≤100MB、目录内文件数 ≤10000 |
| **converted_md** | 由多模态解析/转写生成的 `.md` 文件（原文件为 pdf/pptx/docx/图片/音频），切分参数归属「通用文档」组 |
| **两阶段上传** | 上传→解析预览→逐文件确认/取消→入库 的交互流程 |
| **三路检索** | `/graph_query`（图检索）、`/normal_query`（向量检索）、`/fusion_query`（混合检索） |
