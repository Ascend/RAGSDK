# RAGSDK 技术文档

> **文档版本**：v1.0  
> **编写日期**：2026-07-09  
> **适用分支**：jianghuai  
> **项目版本**：mx_rag 0.0.1 / RAGSDK 26.0.0  
> **目标读者**：后端开发、技术评审、架构师、新成员上手

---

## 一、项目总览

### 1.1 项目定位与核心功能

RAGSDK（Retrieval-Augmented Generation SDK）是面向昇腾 NPU 硬件的知识增强检索增强生成工具包，解决大语言模型在专业领域知识不足的问题。核心能力包括：**多模态文档解析**（PDF/DOCX/PPTX/XLSX/JPG/视频）、**知识图谱构建**（三元组抽取 + 实体关系图）、**向量化存储与检索**（Milvus + BM25 混合召回）、**重排序与 LLM 问答**，以及**图谱可视化检索**（PPR 概率游走）。

### 1.2 技术栈总览

| 维度 | 技术选型 |
|------|---------|
| **主开发语言** | Python 3.10-3.11 |
| **Web 框架** | FastAPI + Uvicorn |
| **向量数据库** | Milvus Lite（本地文件 `milvus.db`） / Milvus Server |
| **关系数据库** | SQLite（知识库元数据） / OpenGauss（可选） |
| **图数据库** | NetworkX（内存图） / OpenGauss 图引擎（可选） |
| **Embedding 服务** | TEI（Text Embeddings Inference）远程推理 / 本地 SentenceTransformer + NPU 加速 |
| **Reranker 服务** | TEI 远程推理 / 本地 BGE-Reranker + NPU 加速 |
| **LLM 服务** | OpenAI 兼容 API（Llama3-8B-Chinese-Chat 等） |
| **VLM 服务** | Qwen2.5-VL-7B-Instruct（图片/视频描述） |
| **文档解析** | MinerU（PDF/DOCX/PPTX/XLSX 解析服务） + PaddleOCR |
| **视频解析** | 外部视频分段采样服务（POST /video_summarize） |
| **NPU 加速** | 昇腾 CANN 8.1-9.0，支持 Atlas 300I Duo / 800I A2 / 800I A3 |
| **构建工具** | setuptools + CMake（C++ NPU 算子） |
| **HTTP 客户端** | urllib3（自研 `RequestUtils`） + httpx（视频服务异步调用） |

### 1.3 仓库目录结构

```
youzhen_ragsdk/
├── dify_graph_jianghuai.py    # 主应用入口（FastAPI 服务，含多模态+视频解析）
├── dify_graph_new.py          # 精简版应用入口（仅基础图谱 RAG）
├── requirements.txt           # Python 依赖声明
├── setup.py                   # 包构建脚本
├── README.md                  # 项目说明
├── CONTRIBUTING.md            # 贡献指南
├── LICENSE.md                 # Mulan PSL v2 许可证
│
├── mx_rag/                    # 核心 SDK 包
│   ├── __init__.py            # 包初始化（环境变量、版本）
│   ├── version.py             # 版本号 __version__ = '0.0.1'
│   ├── embedding/             # Embedding 模块（本地/远程/CLIP）
│   ├── knowledge/             # 知识库管理模块
│   ├── graphrag/              # 知识图谱 RAG 模块
│   │   ├── graphs/            # 图存储后端（NetworkX/OpenGauss）
│   │   ├── vector_stores/     # 向量存储包装器
│   │   └── multimodal/        # 多模态解析子模块（MinerU+VLM）
│   ├── document/              # 文档加载与切分模块
│   │   ├── loader/            # 各格式加载器（PDF/DOCX/Excel/PPT/MD/Image）
│   │   └── splitter/          # 文本切分器（MarkdownTextSplitter）
│   ├── retrievers/            # 检索器模块（Dense/BM25/FullText/MultiQuery）
│   ├── storage/               # 存储模块
│   │   ├── vectorstore/       # 向量存储（MilvusDB/OpenGaussDB/MindFAISS）
│   │   └── document_store/    # 文档存储（MilvusDocstore/OpenGaussDocstore/SQLite）
│   ├── reranker/              # 重排序模块
│   ├── llm/                   # LLM 客户端模块（Text2Text/Img2Text/Text2Img）
│   ├── chain/                 # 编排链模块
│   ├── utils/                 # 工具模块（HTTP/TLS/安全校验/枚举）
│   ├── cache/                 # 缓存模块（语义缓存）
│   ├── compress/              # Prompt 压缩模块
│   ├── evaluate/              # RAGAS 评估模块
│   ├── summary/               # 文档摘要模块
│   └── tools/                 # 微调工具模块
│
├── docs/                      # 文档目录
│   ├── 视频解析功能技术方案.md
│   ├── zh/                    # 中文用户文档（API 参考、安装指南等）
│   └── technical_documentation.md  # 本文档
│
├── tests/                     # 测试套件
│   ├── python/                # 单元测试（pytest + mock）
│   ├── presmoke/              # 集成/冒烟测试
│   ├── fake_package/          # Mock 依赖包
│   └── data/                  # 测试数据文件
│
├── build/                     # 构建与打包脚本
│   ├── build.sh               # CI 构建脚本（wheel + C++ 算子）
│   ├── package.sh             # .run 安装包打包
│   ├── install.sh             # 安装脚本（~596 行，含安全校验）
│   └── run_presmoke.sh        # 冒烟测试运行器
│
├── script/                    # 运维脚本
│   ├── set_env.sh             # 环境变量设置
│   └── uninstall.sh           # 卸载脚本
│
├── ops/                       # C++ NPU 算子
│   ├── CMakeLists.txt         # CMake 构建配置
│   ├── adapter/               # NPU 适配层
│   ├── models/                # 模型实现
│   ├── operations/            # 算子实现
│   └── transformer_adapter/   # Python Transformer 适配器
│
└── example/                   # 示例
    └── mineru-accelerate/     # MinerU 加速 Docker 镜像
```

### 1.4 快速运行指南

#### 环境准备

```bash
# Python 3.10-3.11
# 安装依赖
pip install -r requirements.txt

# 或通过 .run 安装包（生产环境）
bash build/install.sh --install --install-path /opt/mxRag --platform 910B

# 设置环境变量
source script/set_env.sh
```

#### 启动服务

```bash
# 生产版（支持多模态 + 视频解析）
python dify_graph_jianghuai.py
# 服务运行于 http://0.0.0.0:8035

# 精简版（仅基础图谱 RAG）
python dify_graph_new.py
# 服务运行于 http://0.0.0.0:8035
```

#### 健康验证

```bash
# 1. 上传文档
curl -X POST http://localhost:8035/upload_file -F "file=@test.pdf"

# 2. 查询验证
curl -X POST http://localhost:8035/query \
  -H "Content-Type: application/json" \
  -d '{"query":"你的问题","retrieval_setting":{"top_k":5,"score_threshold":0.6,"subgraph_depth":3}}'

# 3. 查看 API 文档
open http://localhost:8035/docs
```

---

## 二、全局架构设计

### 2.1 整体架构分层说明

```mermaid
graph TD
    subgraph 接入层["接入层 (FastAPI)"]
        A1["/upload_file"]
        A2["/query"]
        A3["/graph_retrieval"]
        A4["/vector_retrieval"]
        A5["/dify/delete_graph"]
    end

    subgraph 业务层["业务层"]
        B1["多模态解析分支<br/>文档 / 图片 / 视频"]
        B2["GraphRAG Pipeline<br/>图谱构建 + 检索"]
        B3["KnowledgeDB<br/>知识库管理"]
        B4["Hybrid Retrieval<br/>Dense + BM25"]
    end

    subgraph 领域层["领域层"]
        C1["LLMRelationExtractor<br/>三元组抽取"]
        C2["GraphMerger<br/>图谱合并"]
        C3["GraphRAGModel<br/>图谱检索推理"]
        C4["Embedding<br/>向量化"]
        C5["Reranker<br/>重排序"]
    end

    subgraph 数据层["数据层"]
        D1["MilvusDB<br/>向量存储"]
        D2["MilvusDocstore<br/>文档块存储"]
        D3["NetworkXGraph<br/>图存储"]
        D4["SQLite<br/>元数据"]
    end

    subgraph 基础设施层["基础设施层"]
        E1["TEIEmbedding<br/>Embedding 服务"]
        E2["Text2TextLLM<br/>LLM 服务"]
        E3["TEIReranker<br/>Reranker 服务"]
        E4["VLMInferenceEngine<br/>VLM 服务"]
        E5["外部视频服务<br/>/video_summarize"]
        E6["MinerU Parser<br/>文档解析服务"]
    end

    接入层 --> 业务层
    业务层 --> 领域层
    领域层 --> 数据层
    数据层 --> 基础设施层
```

| 层次 | 核心职责 | 边界约定 |
|------|---------|---------|
| **接入层** | HTTP 接口定义、参数校验、响应格式化 | 不含业务逻辑，仅做请求分发与错误码映射 |
| **业务层** | 多模态文件路由、知识库 CRUD、图谱编排 | 协调领域层组件，不直接操作存储 |
| **领域层** | 关系抽取、图谱合并、检索推理、向量化、重排序 | 纯业务逻辑，可独立测试，无 I/O 直接依赖 |
| **数据层** | 向量/文档/图/元数据存储 | 提供统一抽象接口，隐藏后端差异 |
| **基础设施层** | 外部服务通信（Embedding/LLM/Reranker/VLM/视频/文档解析） | 通过远程协议连接，支持重试与降级 |

### 2.2 系统架构图

```mermaid
graph TD
    Client["客户端<br/>(浏览器/Postman)"] -->|HTTP| FastAPI["FastAPI 服务<br/>dify_graph_jianghuai.py"]

    FastAPI -->|多模态路由| Router{"文件类型路由"}
    Router -->|"PDF/DOCX/PPTX/XLSX"| Multimodal["MultimodalPrepare<br/>MinerU + VLM"]
    Router -->|"JPG/PNG"| ImageVLM["_process_image_to_md<br/>VLM 多轮推理"]
    Router -->|"MP4/AVI/MOV"| VideoSvc["_call_video_service<br/>外部视频服务"]
    Router -->|"TXT/MD"| DirectLoad["直接加载"]

    Multimodal --> LoaderMng["LoaderMng<br/>加载器管理"]
    ImageVLM --> LoaderMng
    DirectLoad --> LoaderMng
    VideoSvc -->|跳过 Loader| DocDirect["直接构造 Document"]

    LoaderMng --> Loader["各格式 Loader<br/>PDF/DOCX/Excel/PPT/MD"]
    Loader --> Splitter["MarkdownTextSplitter<br/>/ CharacterTextSplitter"]
    Splitter --> DocList["Document 列表"]

    DocDirect --> DocList

    DocList --> KnowledgeDB["KnowledgeDB"]
    KnowledgeDB --> ChunkStore["MilvusDocstore<br/>(文档块存储)"]
    KnowledgeDB --> VectorStore["MilvusDB<br/>(向量存储)"]
    KnowledgeDB --> KnowledgeStore["KnowledgeStore<br/>(SQLite 元数据)"]

    DocList --> GraphRAG["GraphRAGPipeline"]
    GraphRAG --> RelationExtract["LLMRelationExtractor<br/>三元组抽取"]
    RelationExtract --> GraphMerger["GraphMerger<br/>图谱合并"]
    GraphMerger --> NetworkX["NetworkXGraph"]
    GraphRAG --> Conceptualize["GraphConceptualizer"]
    Conceptualize --> ConceptCluster["ConceptCluster"]
    GraphRAG --> NodeEmbed["节点/三元组/块<br/>Embedding 存储"]

    FastAPI -->|查询| Query{"查询接口"}
    Query --> RetrieveGraph["retrieve_graph<br/>图谱检索"]
    Query --> RetrievePPR["retrieve_graph_with_ppr<br/>PPR 检索"]
    Query --> RetrieveVector["retrieve_similarity_docs<br/>向量检索"]

    RetrieveGraph --> Reranker["TEIReranker<br/>重排序"]
    RetrievePPR --> Reranker
    RetrieveVector --> Reranker
    Reranker --> LLM["Text2TextLLM<br/>答案生成"]
```

### 2.3 模块依赖总览

```mermaid
graph LR
    APP["dify_graph_jianghuai.py<br/>(应用入口)"] --> GRAPH["graphrag/<br/>(图谱 RAG)"]
    APP --> KNOW["knowledge/<br/>(知识库管理)"]
    APP --> DOC["document/<br/>(文档加载/切分)"]
    APP --> MM["graphrag/multimodal/<br/>(多模态解析)"]

    GRAPH --> EMB["embedding/<br/>(向量化)"]
    GRAPH --> STOR["storage/<br/>(存储)"]
    GRAPH --> LLM["llm/<br/>(LLM 客户端)"]
    GRAPH --> RERANK["reranker/<br/>(重排序)"]
    GRAPH --> DOC

    KNOW --> DOC
    KNOW --> STOR
    KNOW --> EMB

    DOC --> LLM

    RETRIEVER["retrievers/<br/>(检索器)"] --> STOR
    CHAIN["chain/<br/>(编排链)"] --> RETRIEVER
    CHAIN --> RERANK
    CHAIN --> LLM

    STOR --> UTILS["utils/<br/>(工具)"]
    LLM --> UTILS
    EMB --> UTILS
    RERANK --> UTILS
```

**依赖方向规则**：
- 上层依赖下层，下层不依赖上层
- `utils/` 为全局基础，被所有模块依赖
- `storage/` 为数据层，被 `knowledge/`、`retrievers/`、`graphrag/` 共用
- `embedding/`、`llm/`、`reranker/` 为基础设施客户端，被上层业务模块调用

### 2.4 核心数据模型总览

```mermaid
graph TD
    UploadFile["UploadFile<br/>(用户上传文件)"] -->|解析| Doc["langchain Document<br/>page_content + metadata"]
    Doc -->|切分| DocList["Document 列表<br/>(文本块)"]
    DocList -->|向量化| ChunkVec["向量 + 文本块"]
    ChunkVec -->|存储| Milvus["MilvusDB (向量)<br/>+ MilvusDocstore (文本)"]

    DocList -->|三元组抽取| Relations["Relations 列表<br/>头实体/关系/尾实体"]
    Relations -->|合并| Graph["NetworkXGraph<br/>节点 + 边"]
    Graph -->|Embedding| NodeVec["节点/三元组向量"]

    Query["用户查询"] -->|Embedding| QueryVec["查询向量"]
    QueryVec -->|检索| Milvus
    NodeVec -->|图谱检索| Graph
    Graph -->|子图构建| Context["检索上下文"]
    Context -->|LLM| Answer["生成答案"]
```

**核心数据结构**：

| 数据结构 | 所属模块 | 关键字段 | 流转方向 |
|----------|---------|---------|---------|
| `langchain.Document` | document | `page_content: str`, `metadata: dict` | Loader → Splitter → KnowledgeDB → GraphRAG |
| `MxDocument` | storage | `page_content`, `metadata`, `document_name` | KnowledgeDB → MilvusDocstore |
| `SegmentResult` | dify_graph (视频) | `segment_index`, `start_time`, `end_time`, `description` | 视频服务 → Document |
| `VideoSummaryResult` | dify_graph (视频) | `video_id`, `segments`, `total_duration` | 视频服务 → Document 列表 |
| `KnowledgeModel` | knowledge (ORM) | `knowledge_name`, `user_id`, `role` | KnowledgeStore → SQLite |
| `DocumentModel` | knowledge (ORM) | `knowledge_name`, `doc_name`, `file_path` | KnowledgeStore → SQLite |
| `ChunkModel` | storage (ORM) | `chunk_id`, `document_id`, `chunk_content`, `chunk_metadata` | MilvusDocstore / OpenGauss |

---

## 三、核心启动与初始化流程

### 3.1 程序入口与启动步骤

入口文件 `dify_graph_jianghuai.py` 在模块加载时执行以下初始化：

1. **环境变量设置**（第 42-60 行）：`upload_file_dir`、日志配置（loguru 文件轮转 + 控制台输出）
2. **CONFIG 字典定义**（第 67-122 行）：包含 LLM、Embedding、Reranker、OpenGauss、Milvus、多模态、视频服务等全部配置
3. **全局 Prompt 模板**（第 124-255 行）：`TRIPLE_PROMPTS`（三元组抽取提示词）、`query_entity_exact_prompt`、`TEXT_RAG_TEMPLATE`
4. **FastAPI 应用创建 + CORS 中间件**（第 258-268 行）
5. **工具函数定义**（第 270-562 行）：Embedding/Reranker/向量存储/知识库/加载器/GraphRAG Pipeline 初始化函数
6. **`pipeline = init_global_pipeline()`**（第 450 行）：模块级单例，创建 LLM + Embedding + GraphRAGPipeline

### 3.2 初始化链路

`init_global_pipeline()` 函数（第 419-450 行）执行完整初始化链路：

```python
def init_global_pipeline():
    # 1. 创建 LLM 客户端
    llm = Text2TextLLM(
        base_url=CONFIG["llm"]["base_url"],        # http://192.168.9.146:2025/v1/chat/completions
        model_name=CONFIG["llm"]["model_name"],      # Llama3-8B-Chinese-Chat
        llm_config=LLMParameterConfig(
            max_tokens=8192, temperature=0.01, top_p=0.9
        ),
        client_param=ClientParam(timeout=180, use_http=True),
        token=CONFIG["token"]
    )
    # 2. 创建 Embedding 客户端
    embedding_model = get_embedding()  # TEIEmbedding → http://192.168.9.146:9123/v1/embeddings
    # 3. 创建工作目录
    if not os.path.lexists(CONFIG["work_dir"]):
        os.makedirs(CONFIG["work_dir"])
    # 4. 创建 GraphRAGPipeline（注入 5 个向量存储 + 1 个文档存储）
    pipeline = GraphRAGPipeline(
        os.path.abspath(CONFIG["work_dir"]), llm, embedding_model, get_embedding_dim(),
        graph_name=CONFIG["graph_name"],
        node_vector_store=get_graph_node_vector_store(),
        triples_vector_store=get_graph_triple_vector_store(),
        chunks_vector_store=get_graph_chunk_vector_store(),
        chunks_store=get_graph_node_chunk_store(),
        concept_vector_store=get_graph_concept_vector_store(),
    )
    return pipeline
```

**向量存储集合命名规则**（基于 `knowledge_name` 环境变量，默认 `test_md`）：

| 集合名 | 用途 |
|--------|------|
| `test_md_chunk` | 文档块存储（MilvusDocstore） |
| `test_md_chunk_vector` | 文档块向量（MilvusDB） |
| `test_md_graph_node_vector` | 图节点向量 |
| `test_md_graph_triple_vector` | 三元组向量 |
| `test_md_graph_chunk_vector` | 图块向量 |
| `test_md_graph_node_chunk` | 图节点关联块存储（MilvusDocstore） |
| `test_md_graph_concept_vector` | 概念向量 |

### 3.3 启动时序图

```mermaid
sequenceDiagram
    participant OS as 操作系统
    participant PY as Python 解释器
    participant CFG as CONFIG
    participant LLM as Text2TextLLM
    participant EMB as TEIEmbedding
    participant PIPE as GraphRAGPipeline
    participant MILVUS as MilvusDB
    participant DOC as MilvusDocstore
    participant UV as Uvicorn

    OS->>PY: python dify_graph_jianghuai.py
    PY->>PY: 模块级代码执行
    PY->>PY: 设置 upload_file_dir / 日志
    PY->>CFG: 定义 CONFIG 字典
    PY->>PY: 定义 TRIPLE_PROMPTS / TEXT_RAG_TEMPLATE
    PY->>PY: 创建 FastAPI app + CORS

    PY->>LLM: Text2TextLLM.__init__(base_url, model_name, config)
    LLM->>LLM: 创建 HTTP 客户端

    PY->>EMB: TEIEmbedding.__init__(url, model_name)
    EMB->>EMB: 创建 Embedding 客户端

    PY->>PIPE: GraphRAGPipeline.__init__(work_dir, llm, emb, dim, stores...)
    PIPE->>PIPE: 加载图谱文件（如存在）
    PIPE->>MILVUS: 连接/创建 6 个向量集合
    MILVUS-->>PIPE: 集合就绪
    PIPE->>DOC: 连接/创建 2 个文档存储集合
    DOC-->>PIPE: 存储就绪

    PY->>UV: uvicorn.run(app, host="0.0.0.0", port=8035)
    UV->>UV: 启动 HTTP 服务器
    UV-->>OS: 服务就绪，监听 8035 端口
```

---

## 四、分模块详细文档

### 4.1 `mx_rag/embedding` - Embedding 模块

#### 模块职责

提供文本、图片、稀疏向量的 Embedding 能力，支持本地模型推理（含 NPU 加速）和远程服务调用两种模式。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `TextEmbedding` | `local/text_embedding.py` | 本地 Transformer 模型 Embedding，支持 NPU 加速 |
| `ImageEmbedding` | `local/img_embedding.py` | 本地 Chinese-CLIP 图文 Embedding |
| `SparseEmbedding` | `local/sparse_embedding.py` | 本地稀疏向量 Embedding（BGE-M3） |
| `TEIEmbedding` | `service/tei_embedding.py` | 远程 TEI 服务 Embedding |
| `CLIPEmbedding` | `service/clip_embedding.py` | 远程 CLIP 服务 Embedding |
| `EmbeddingFactory` | `embedding_factory.py` | 工厂类，按类型字符串创建实例 |

#### 对外接口

```python
# TextEmbedding / TEIEmbedding 共同接口（继承 langchain Embeddings）
def embed_documents(texts: List[str], batch_size: int = 32) -> List[List[float]]
def embed_query(text: str) -> List[float]

# ImageEmbedding 特有
def embed_images(images: Union[List[str], List[Image]], batch_size: int = 32) -> List[List[float]]

# EmbeddingFactory
@classmethod
def create_embedding(**kwargs) -> Optional[Embeddings]
# kwargs["embedding_type"] ∈ {"local_text_embedding", "local_images_embedding", "tei_embedding"}
```

#### 内部实现逻辑

- **TEIEmbedding**（本项目使用）：通过 `RequestUtils` 向 TEI 服务发送 HTTP POST，支持 `/embed`、`/embeddings`、`/embed_sparse` 三种端点。自动探测端点类型（首次请求检测响应格式）。
- **TextEmbedding**（本地模式）：加载 HuggingFace `AutoModel` + `AutoTokenizer`，CLS pooling + L2 归一化，支持 `torch_npu` NPU 加速。
- **安全校验**：模型路径经 `SecDirCheck` 验证（10GB 限制），模型文件经 `safetensors_check` 校验。

#### 异常与容错

- 远程调用失败记录日志并返回空结果
- `EmbeddingFactory.create_embedding` 异常返回 `None`（不抛出）
- 模型路径校验失败抛出 `ValueError`

---

### 4.2 `mx_rag/knowledge` - 知识库管理模块

#### 模块职责

管理知识库的完整生命周期：文档注册、向量化入库、文档删除、多用户权限。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `KnowledgeStore` | `knowledge.py` | SQLite 元数据存储（知识库/文档 CRUD） |
| `KnowledgeDB` | `knowledge.py` | 知识库主类，协调元数据/文档块/向量三层存储 |
| `KnowledgeBase` | `base_knowledge.py` | 抽象基类，定义白名单路径校验 |
| `upload_files` | `handler.py` | 批量文件上传编排函数 |

#### 对外接口

```python
# KnowledgeDB
def add_file(file: Path, texts: List[str], embed_func: dict, metadatas: Optional[List[dict]])
    # embed_func: {"dense": embed_documents_func, "sparse": embed_sparse_func}
def delete_file(doc_name: str)
def delete_all()
def check_document_exist(doc_name: str) -> bool

# KnowledgeStore
def add_knowledge(knowledge_name: str, user_id: str, role: str = 'admin') -> int
def add_doc_info(knowledge_name: str, doc_name: str, file_path: str, user_id: str) -> int
def check_document_exist(knowledge_name: str, doc_name: str, user_id: str) -> bool
```

#### 内部实现逻辑

`add_file` 的完整流程：

1. 计算 Embedding（dense 和/或 sparse）
2. 创建 `MxDocument` 列表（`page_content` + `metadata` + `document_name`）
3. 调用 `chunk_store.add()` 存储文档块
4. 调用 `vector_store.add()` 存储向量
5. 调用 `knowledge_store.add_doc_info()` 注册文档元数据
6. 任何步骤失败则回滚已存储的块（`chunk_store.delete`）

#### 异常与容错

- `KnowledgeError` 自定义异常
- SQLite 操作全部 try/except + rollback
- 磁盘空间检查（`FREE_SPACE_LIMIT = 200MB`）
- 文件数量上限（`max_file_count = 1000`）
- 可选 `Lock` 参数支持并发访问

---

### 4.3 `mx_rag/document` - 文档加载与切分模块

#### 模块职责

支持多种文档格式的加载（PDF/DOCX/Excel/PPT/Markdown/图片），并将加载后的文档切分为适合 Embedding 的文本块。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `LoaderMng` | `doc_loader_mng.py` | 加载器/切分器注册管理（注册表模式） |
| `PdfLoader` | `loader/pdf_loader.py` | PDF 加载（PyMuPDF + PaddleOCR） |
| `DocxLoader` | `loader/docx_loader.py` | DOCX 加载（python-docx） |
| `ExcelLoader` | `loader/excel_loader.py` | Excel 加载（openpyxl/xlrd） |
| `PowerPointLoader` | `loader/ppt_loader.py` | PPT 加载（python-pptx + PaddleOCR） |
| `MarkdownLoader` | `loader/md_loader.py` | Markdown 加载（unstructured） |
| `ImageLoader` | `loader/image_loader.py` | 图片加载（base64 编码，无切分） |
| `MarkdownTextSplitter` | `splitter/md_splitter.py` | Markdown 文本切分（保护块提取） |
| `BaseLoader` | `loader/base_loader.py` | 基类，提供安全校验（zip bomb 检测等） |

#### 对外接口

```python
# LoaderMng
def register_loader(loader_class: BaseLoader, file_types: List[str], loader_params: Dict = None)
def register_splitter(splitter_class: TextSplitter, file_types: List[str], splitter_params: Dict = None)
def get_loader(file_suffix: str) -> LoaderInfo
def get_splitter(file_suffix: str) -> SplitterInfo

# PdfLoader（代表各 Loader 的共同接口）
def __init__(self, file_path: str, vlm: Img2TextLLM = None, lang: Lang = Lang.CH, enable_ocr: bool = False)
def load() -> List[Document]    # 继承自 langchain BaseLoader
def load_and_split(splitter: TextSplitter) -> List[Document]
```

#### 内部实现逻辑

**PdfLoader 加载流程**：
1. 安全校验（文件大小 ≤100MB、页数 ≤1000、路径合法性）
2. 使用 `PyMuPDF` (fitz) 解析 PDF
3. 逐页提取文本，检测表格（PyMuPDF 内置表格提取）
4. 提取嵌入图片，调用 VLM (`Img2TextLLM`) 生成描述
5. 输出 `Document` 列表，`metadata["type"]` = `"text"` 或 `"image"`

**MarkdownTextSplitter 切分流程**：
1. 先按 Markdown 标题层级切分（`MarkdownHeaderTextSplitter`）
2. 对每个段落使用 `ProtectedBlockExtractor` 提取保护块（表格、代码块、图片、链接）
3. 保护块保持完整，非保护文本按 `chunk_size` + `chunk_overlap` 切分
4. `ProtectedBlockExtractor` 使用有状态解析器（非正则），逐字符扫描识别边界

#### 异常与容错

- `BaseLoader._is_zip_bomb()`：zip bomb 检测（文件数、解压大小、磁盘空间）
- 图片大小校验：`MAX_IMAGE_PIXELS = 4096*4096`，`MAX_BASE64_SIZE = 2MB`
- 路径穿越保护：`os.path.commonpath` 检查图片路径
- 安全限制：`MAX_SIZE = 100MB`，`MAX_PAGE_NUM = 1000`，`MAX_WORD_NUM = 500000`

---

### 4.4 `mx_rag/graphrag` - 知识图谱 RAG 模块

#### 模块职责

知识图谱的全生命周期管理：文档导入 → 三元组抽取 → 图谱合并 → 概念聚类 → 向量化存储 → 图谱检索 → 答案生成。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `GraphRAGPipeline` | `graphrag_pipeline.py` | 图谱 RAG 主编排器 |
| `GraphRAGModel` | `graph_rag_model.py` | 图谱检索推理模型 |
| `LLMRelationExtractor` | `relation_extraction.py` | 基于 LLM 的三元组抽取 |
| `GraphMerger` | `graph_merger.py` | 三元组合并入图 |
| `GraphConceptualizer` | `graph_conceptualizer.py` | 概念抽取（LLM 驱动） |
| `ConceptCluster` | `concept_clustering.py` | 概念聚类（HDBSCAN/连通分量） |
| `GraphEvaluator` | `graph_evaluator.py` | 图谱质量评估（Precision/Recall/F1） |
| `NetworkxGraph` | `graphs/networkx_graph.py` | NetworkX 图存储后端 |
| `VectorStoreWrapper` | `vector_stores/vector_store_wrapper.py` | 向量存储包装器（L2 归一化） |
| `MultimodalPrepare` | `multimodal/extractor.py` | 多模态文档解析编排 |
| `VLMInferenceEngine` | `multimodal/vlm_inference.py` | VLM 推理引擎（远程/本地双模式） |

#### 对外接口

```python
# GraphRAGPipeline
def __init__(self, work_dir, llm, embedding_model, dim, graph_name, node_vector_store, triples_vector_store, chunks_vector_store, chunks_store, concept_vector_store, ...)
def build_graph(lang: Lang, triple_instructions: dict, batch_size: int, max_workers: int)
def retrieve_graph(question: str, **kwargs) -> List[str]
def retrieve_graph_with_ppr(question: str, **kwargs) -> dict  # 返回 {nodes, links, chunks}
def retrieve_graph_new(question: str, **kwargs) -> dict
def as_retriever(**kwargs) -> BaseRetriever
def delete_graph()

# GraphRAGModel
def generate(questions: List[str], max_triples=150) -> List[str]
def generate_new(questions: List[str]) -> (entities, entity_to_nodes, triples)
def retrieve(query: str, top_k=5) -> List[str]
def get_contexts_for_nodes(nodes: List[str], n: int) -> List[str]
```

#### `build_graph` 完整流程

```mermaid
flowchart TD
    A["build_graph() 被调用"] --> B["LLMRelationExtractor.query(docs)"]
    B --> C["ThreadPoolExecutor 并行抽取三元组<br/>(entity_relation / event_entity / event_relation)"]
    C --> D["JSON 修复管道<br/>直接解析 → 修复函数 → json_repair 库 → LLM 修复"]
    D --> E["GraphMerger.merge(relations, lang)"]
    E --> F["添加实体节点 + 边<br/>添加事件节点 + 边<br/>添加 text_conclude 关联边"]
    F --> G{"conceptualize?"}
    G -->|Yes| H["GraphConceptualizer.conceptualize()<br/>LLM 概念抽取"]
    H --> I["ConceptCluster.find_clusters()<br/>聚类合并"]
    G -->|No| J["init_vector_db(batch_size)"]
    I --> J
    J --> K["embed_to_vector_db(node_names, node_vector_store)"]
    J --> L["embed_to_vector_db(triple_names, triples_vector_store)"]
    J --> M["embed_to_vector_db(texts, chunks_vector_store)"]
    K --> N["save_graph() 保存到 JSON"]
    L --> N
    M --> N
```

#### `retrieve_graph` 检索流程

```mermaid
flowchart TD
    A["retrieve_graph(question)"] --> B["GraphRAGModel.__init__(stores)"]
    B --> C["构建节点/三元组/块 Embedding 数据库"]
    C --> D["RAGModel.generate_new([question])"]
    D --> E["LLM 实体抽取 (query_to_triples)"]
    E --> F["向量检索 top_k 三元组 + 全文检索"]
    F --> G["遍历三元组，收集实体节点"]
    G --> H["构建 n 阶邻居子图 (get_contexts_for_nodes)"]
    H --> I["收集 raw_text 节点"]
    I --> J["Reranker 重排序"]
    J --> K["返回 raw_text_nodes 列表"]
```

#### `GraphMerger` 三元组合并逻辑

1. **实体关系**（`entity_relation`）：在图中添加 `头实体 → 尾实体` 边，关系类型记录在边属性
2. **事件-实体关系**（`event_entity`）：添加事件节点（类型 `event`），关联事件与实体节点
3. **事件关系**（`event_relation`）：在事件节点间添加边（在之前/在之后/同时/因为/结果）
4. **`text_conclude` 关联**：每个实体/事件/三元组节点与原始文本块（`raw_text` 类型节点）建立关联边，用于检索时回溯原始上下文

#### 异常与容错

- `GraphRAGError` 自定义异常
- LLM 调用重试（`_call_llm_with_retry`，最多 3 次）
- JSON 修复管道：4 级降级（直接解析 → 修复函数 → json_repair 库 → LLM 修复）
- `FREE_SPACE_LIMIT = 5GB` 磁盘空间检查
- 空图检查：`retrieve_graph` 前检查 `graph.number_of_nodes() == 0`

---

### 4.5 `mx_rag/retrievers` - 检索器模块

#### 模块职责

提供多种检索策略：稠密向量检索、BM25 关键词检索、全文检索、多查询检索。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `Retriever` | `retriever.py` | 稠密向量检索（继承 LangChain `BaseRetriever`） |
| `BMRetriever` | `bm_retriever.py` | BM25 关键词检索（LLM 关键词提取） |
| `FullTextRetriever` | `full_text_retriever.py` | 全文检索（MilvusDocstore / OpenGaussDocstore） |
| `MultiQueryRetriever` | `multi_query_retriever.py` | 多查询检索（LLM 生成 3 个替代查询） |

#### 对外接口

```python
# Retriever
def __init__(self, vector_store: VectorStore, document_store: Docstore, embed_func, k=4, score_threshold=0.0, filter_dict=None)
def _get_relevant_documents(query: str) -> List[Document]

# FullTextRetriever
def __init__(self, document_store: Docstore, k=4)
def invoke(query: str) -> List[Document]
```

#### 内部实现逻辑

- **Retriever**：`embed_func(query)` → `vector_store.search_with_threshold()` → `document_store.search(ids)` → 返回文档列表
- **BMRetriever**：LLM 关键词提取 → BM25 算法排序 → 返回 top_k 文档
- **MultiQueryRetriever**：LLM 生成 3 个替代查询 → 每个查询独立检索 → 去重合并

---

### 4.6 `mx_rag/storage` - 存储模块

#### 模块职责

提供向量存储和文档存储的统一抽象接口，支持 Milvus、OpenGauss、MindFAISS（NPU）等后端。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `VectorStore` | `vectorstore/vectorstore.py` | 向量存储抽象基类 |
| `MilvusDB` | `vectorstore/milvus.py` | Milvus 向量存储实现 |
| `OpenGaussDB` | `vectorstore/opengauss.py` | OpenGauss 向量存储实现 |
| `MindFAISS` | `vectorstore/mindfaiss.py` | NPU FAISS 向量存储实现 |
| `Docstore` | `document_store/base_storage.py` | 文档存储抽象基类 |
| `MilvusDocstore` | `document_store/milvus_storage.py` | Milvus 文档存储实现 |
| `SQLiteDocstore` | `document_store/sqlite_storage.py` | SQLite 文档存储实现 |
| `VectorStorageFactory` | `vectorstore/vector_storage_factory.py` | 向量存储工厂 |

#### 对外接口

```python
# VectorStore（抽象接口）
def add(texts: List[str], embeddings: List[List[float]], **kwargs) -> List[str]  # 返回 ID 列表
def search(embeddings, top_k, **kwargs) -> Tuple[ids, scores]
def delete(ids: List[str])
def get_all_ids() -> List[str]
def update(ids, texts, embeddings)

# Docstore（抽象接口）
def add(documents: List[MxDocument], document_id: str)
def search(chunk_id: str) -> MxDocument
def delete(document_id: str)
def get_all_chunk_id() -> List[str]
def full_text_search(query: str, top_k: int, filter_dict=None) -> List[str]

# SearchMode 枚举
class SearchMode(Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
```

#### 内部实现逻辑

- **MilvusDB**：基于 `pymilvus.MilvusClient`，支持稠密/稀疏/混合检索三种模式。集合名格式 `{knowledge_name}_chunk_vector`。
- **MilvusDocstore**：基于 Milvus 存储原始文本块，支持全文检索。集合名格式 `{knowledge_name}_chunk`。
- **OpenGaussDB**：基于 PostgreSQL 向量扩展，支持 IVFFLAT 索引。

---

### 4.7 `mx_rag/reranker` - 重排序模块

#### 模块职责

对检索结果进行重排序，提升相关性排序质量。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `Reranker` | `reranker.py` | 重排序抽象基类 |
| `LocalReranker` | `local/local_reranker.py` | 本地 BGE-Reranker |
| `TEIReranker` | `service/tei_reranker.py` | 远程 TEI 服务重排序 |
| `MixRetrieveReranker` | `local/mix_retrieve_reranker.py` | BM25 + 稠密混合检索重排序 |

#### 对外接口

```python
# Reranker（抽象接口）
def rerank(query: str, texts: List[str], batch_size: int = 32) -> np.ndarray  # 返回分数数组
def rerank_top_k(objs: List, scores: np.ndarray) -> List  # 排序并返回 top_k

# TEIReranker（本项目使用）
def __init__(self, url: str, client_param=ClientParam(), model_name: str = "")
def rerank(query: str, texts: List[str], batch_size: int = 32) -> np.ndarray
```

#### MixRetrieveReranker 混合检索

- BM25 分数 + 稠密向量分数通过 sigmoid 加权融合
- 权重可配置（默认 BM25:0.5, Dense:0.5）

---

### 4.8 `mx_rag/llm` - LLM 客户端模块

#### 模块职责

封装与各类 LLM 的交互：文本生成、图片理解、图片生成。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `Text2TextLLM` | `text2text.py` | 文本生成 LLM 客户端（OpenAI 兼容） |
| `Img2TextLLM` | `img2text.py` | 图片理解 VLM 客户端 |
| `Text2ImgMultiModel` | `text2img.py` | 文本生成图片模型 |
| `LLMParameterConfig` | `llm_parameter.py` | LLM 参数配置 |

#### 对外接口

```python
# Text2TextLLM
def chat(query: str, sys_messages=None, role="user", llm_config=None) -> str
def chat_streamly(query: str, ...) -> Iterator[str]

# Img2TextLLM
def chat(image_url: dict, sys_messages=None, role="user", llm_config=None, prompt=None) -> str
```

#### 内部实现逻辑

- **Text2TextLLM**：继承 LangChain `LLM`，通过 `RequestUtils` 发送 OpenAI 兼容的 HTTP 请求。支持同步 `chat()` 和流式 `chat_streamly()`（SSE）。响应中自动剥离 `<think>` 标签。
- **Img2TextLLM**：发送 base64 编码图片到 VLM 服务，支持自定义 prompt（默认包含详细图片描述提示词）。

---

### 4.9 `mx_rag/utils` - 工具模块

#### 模块职责

提供全局通用工具：参数校验、HTTP 通信、文件安全检查、TLS 配置、常量定义。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `@validate_params` | `common.py` | 参数校验装饰器（类型/范围/格式） |
| `ClientParam` | `client_param.py` | HTTP 客户端参数（TLS/超时/响应限制） |
| `RequestUtils` | `url.py` | HTTP 工具类（urllib3，支持 TLS/SSE） |
| `SecFileCheck` / `SecDirCheck` | `file_check.py` | 文件/目录安全校验 |
| `Lang` | `common.py` | 语言枚举（EN/CH） |

#### 关键常量

```python
FILE_COUNT_MAX = 8000          # 文件数量上限
MAX_TOP_K = 10000              # 检索 top_k 上限
TEXT_MAX_LEN = 1_000_000       # 文本最大长度（字符）
MAX_URL_LENGTH = 128           # URL 最大长度
MAX_BATCH_SIZE = 1024          # 批处理大小上限
MAX_IMAGE_PIXELS = 4096*4096   # 图片像素上限
MAX_BASE64_SIZE = 2 * 1024 * 1024  # Base64 大小上限
DB_FILE_LIMIT = 100 * 1024 * 1024 * 1024  # 数据库文件大小上限
```

---

### 4.10 `mx_rag/chain` - 编排链模块

#### 模块职责

高层编排链，组合检索 → 重排序 → LLM 生成，提供开箱即用的 RAG 问答接口。

#### 核心组件

| 类名 | 文件 | 作用 |
|------|------|------|
| `Chain` | `base.py` | 编排链抽象基类 |
| `SingleText2TextChain` | `single_text_to_text.py` | 标准 RAG 问答链 |
| `GraphRagText2TextChain` | 同上（继承） | 图谱 RAG 问答链 |
| `ParallelText2TextChain` | `parallel_text_to_text.py` | 并行预填充 RAG 链 |

#### 对外接口

```python
# SingleText2TextChain
def __init__(self, llm: Text2TextLLM, retriever: BaseRetriever, reranker=None, prompt=DEFAULT_RAG_PROMPT, ...)
def query(text: str, llm_config=None) -> Union[Dict, Iterator[Dict]]
# 返回 {"query": ..., "result": ..., "source_documents": [...]}
```

---

## 五、核心业务链路详解

### 5.1 链路一：解析 PDF/DOCX/PPTX/XLSX 文档

#### 场景说明

适用于常规文档类文件的解析入库。支持 PDF、DOCX、PPTX、XLSX 四种格式，通过 MinerU 多模态解析服务提取文档中的文本、表格和图片，经 VLM 图片描述后生成富文本 Markdown，再经 Loader + Splitter 切分入库。

#### 完整调用步骤

**步骤 1：文件上传与校验**（`upload_file` 第 948-975 行）

```
用户 POST /upload_file (multipart/form-data)
  → 文件扩展名白名单校验（ALLOWED_EXTENSIONS）
  → 流式写入磁盘（视频用 _save_upload_file_stream，文档用 file.file.read()）
  → 文件大小校验（文档 ≤50MB）
```

**步骤 2：多模态路由判断**（第 1030-1060 行）

```python
if _check_multimodal_needed(file_path):    # 文件扩展名在 multimodal_exts 中
    if _is_video_file(file_path):           # → 视频分支（见 5.3）
        ...
    elif _is_image_file(file_path):         # → 图片分支（见 5.2）
        ...
    else:
        # ── 文档分支（本节） ──
        multimodal_config = _get_multimodal_config()
        multimodal_prepare = MultimodalPrepare(multimodal_config)
        multimodal_prepare.extract([file_path])  # 调用 MinerU + VLM
```

**步骤 3：MultimodalPrepare 多模态解析**

`MultimodalPrepare.extract()` 内部流程：

```mermaid
sequenceDiagram
    participant MP as MultimodalPrepare
    participant Parser as DocumentParser<br/>(MinerU 服务)
    participant VLM as VLMInferenceEngine<br/>(VLM 服务)
    participant MERGE as CaptionMerger

    MP->>Parser: extract([file_path])
    Parser->>Parser: POST http://192.168.9.146:8382/parse
    Parser-->>MP: ZIP 响应（markdown + 图片）

    MP->>MP: 解压 ZIP，提取 markdown 和图片文件
    MP->>VLM: 对每张图片运行 VLM 多轮推理
    Note over VLM: Round 1: init_prompt 生成初步描述<br/>Round 2+: fine_prompt 精炼
    VLM-->>MP: 图片描述文本

    MP->>MERGE: 将图片描述以 ![](描述) 格式写入 markdown
    MERGE-->>MP: 富文本 Markdown 文件
    MP-->>MP: 输出到 output_folder
```

**步骤 4：Loader + Splitter 切分**（第 1081-1101 行）

```python
# 获取 Loader（根据扩展名注册表）
loader_mng = get_loader_mng()
loader_info = loader_mng.get_loader(file_obj.suffix)  # → PdfLoader / DocxLoader / ...
splitter_info = loader_mng.get_splitter(file_obj.suffix)  # → CharacterTextSplitter

# 加载并切分
loader = loader_info.loader_class(file_path=file_obj.as_posix(), **loader_info.loader_params)
splitter = splitter_info.splitter_class(**splitter_info.splitter_params)
docs = loader.load_and_split(splitter)
```

**步骤 5：入知识库**（第 1120-1140 行）

```python
texts = [doc.page_content for doc in docs if doc.page_content]
meta_data = [{**doc.metadata, "type": doc.metadata.get("type", "text")} for doc in docs if doc.page_content]

# 存入 MilvusDocstore + MilvusDB + SQLite
knowledge_db.add_file(file_obj, texts, {"dense": emb.embed_documents}, meta_data)
```

**步骤 6：构建知识图谱**（第 1132-1140 行）

```python
pipeline.docs = docs
pipeline.build_graph(
    lang=Lang.CH,
    triple_instructions=TRIPLE_PROMPTS,  # entity_relation + event_entity + event_relation
    batch_size=8,
    max_workers=5,
)
```

`build_graph` 内部：
1. `LLMRelationExtractor.query(docs)` — 并行抽取三元组
2. `GraphMerger.merge(relations, lang)` — 合并入 NetworkX 图
3. `init_vector_db()` — 节点/三元组/块 Embedding 存入 Milvus
4. `save_graph()` — 保存图到 `data/dify_graph.json`

#### 链路时序图

```mermaid
sequenceDiagram
    participant Client as 客户端
    participant API as FastAPI /upload_file
    participant MM as MultimodalPrepare
    participant MinerU as MinerU Parser 服务
    participant VLM as VLM 服务
    participant Loader as Loader + Splitter
    participant KB as KnowledgeDB
    participant Emb as TEIEmbedding
    participant Milvus as MilvusDB
    participant Pipeline as GraphRAGPipeline
    participant LLM as Text2TextLLM
    participant Graph as NetworkXGraph

    Client->>API: POST /upload_file (PDF 文件)
    API->>API: 扩展名校验 + 大小校验 + 保存到磁盘

    API->>MM: extract([file_path])
    MM->>MinerU: POST /parse (文件)
    MinerU-->>MM: ZIP (markdown + 图片)
    MM->>VLM: 图片多轮描述推理
    VLM-->>MM: 图片描述
    MM-->>API: 富文本 Markdown 文件路径

    API->>Loader: PdfLoader.load_and_split(CharacterTextSplitter)
    Loader-->>API: Document 列表 (文本块)

    API->>KB: add_file(file_obj, texts, embed_func, meta_data)
    KB->>Emb: embed_documents(texts)
    Emb-->>KB: 向量列表
    KB->>Milvus: add(块存储) + add(向量存储)
    Milvus-->>KB: OK
    KB-->>API: OK

    API->>Pipeline: build_graph(TRIPLE_PROMPTS, batch_size=8, max_workers=5)
    Pipeline->>LLM: 并行抽取三元组 (entity/event)
    LLM-->>Pipeline: Relations 列表
    Pipeline->>Graph: merge_relations_into_graph()
    Pipeline->>Emb: embed(node_names, triple_names, texts)
    Emb-->>Pipeline: 向量
    Pipeline->>Milvus: 存储节点/三元组/块向量
    Pipeline->>Graph: save_graph() → dify_graph.json

    API-->>Client: {"info": "upload file:test.pdf successfully"}
```

#### 关键节点数据形态

| 节点 | 输入 | 输出 |
|------|------|------|
| MultimodalPrepare.extract | `[file_path]` (字符串列表) | Markdown 文件路径 |
| Loader.load_and_split | 文件路径 + Splitter | `List[Document]`（每块含 `page_content` + `metadata`） |
| knowledge_db.add_file | `file_obj`, `texts[]`, `embed_func`, `meta_data[]` | 向量写入 Milvus |
| LLMRelationExtractor.query | `List[Document]` | `List[dict]`（三元组列表：`{头实体, 关系, 尾实体}`） |
| GraphMerger.merge | Relations 列表 | NetworkX 图节点+边 |
| build_graph (最终) | - | `dify_graph.json` (节点: 766, 边: 1813) |

---

### 5.2 链路二：解析 JPG/PNG 图片

#### 场景说明

适用于独立图片文件的解析入库。通过 VLM（Vision-Language Model）对图片进行多轮推理生成精确描述，将描述以 Markdown 图片语法写入 `.md` 文件，再经 MarkdownTextSplitter 切分入库。

#### 完整调用步骤

**步骤 1：文件上传与校验**（同文档链路）

**步骤 2：图片分支路由**（第 1043-1050 行）

```python
elif _is_image_file(file_path):  # .jpg / .jpeg / .png
    md_path = await _process_image_to_md(file_path)
    if md_path:
        file_path = md_path           # 切换到生成的 .md 文件
        file_obj = Path(file_path)
    else:
        logger.warning("fallback to ImageLoader (base64)")
```

**步骤 3：`_process_image_to_md` 核心逻辑**（第 539-602 行）

```python
async def _process_image_to_md(file_path):
    multimodal_config = _get_multimodal_config()
    from mx_rag.graphrag.multimodal.vlm_inference import VLMInferenceEngine
    from mx_rag.graphrag.prompts.multimodal_prompt import (
        MULTIMODAL_INIT_PROMPT_CN, MULTIMODAL_FINE_PROMPT_CN,
    )

    engine = VLMInferenceEngine(multimodal_config)
    loop_count = len(multimodal_config.vlm_servers)  # VLM 服务数量

    # 第 1 轮：init_prompt 生成初步描述
    batch = [[MULTIMODAL_INIT_PROMPT_CN, file_path]]
    descriptions = await engine.run(batch, idx=0)
    text = descriptions[0] if descriptions else ""

    # 第 2~N 轮：fine_prompt 精炼
    for i in range(1, loop_count):
        fine_batch = [[text + MULTIMODAL_FINE_PROMPT_CN, file_path]]
        fine_results = await engine.run(fine_batch, idx=i)
        if fine_results and fine_results[0]:
            text = fine_results[0]

    # 清洗描述文本
    cleaned_text = text.replace("\r\n", " ").replace("\n", " ").strip()
    while "  " in cleaned_text:
        cleaned_text = cleaned_text.replace("  ", " ")

    # 写入 .md 文件（![](描述) 格式）
    md_path = os.path.splitext(file_path)[0] + ".md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"![]({cleaned_text})\n")
    return md_path
```

**步骤 4-6：Loader + Splitter + 入知识库 + 图谱构建**（同文档链路）

Markdown 文件经 `MarkdownTextSplitter` 切分后，`page_content` 中的 `![](描述)` 被识别为保护块，保持完整不被切碎。

#### VLMInferenceEngine 多轮推理流程

```mermaid
sequenceDiagram
    participant Caller as _process_image_to_md
    participant Engine as VLMInferenceEngine
    participant VLM1 as VLM 服务 1
    participant VLM2 as VLM 服务 2

    Caller->>Engine: run([[MULTIMODAL_INIT_PROMPT_CN, image_path]], idx=0)
    Engine->>VLM1: POST /v1/chat/completions<br/>(image_base64 + init_prompt)
    VLM1-->>Engine: 初步描述
    Engine-->>Caller: [description]

    Caller->>Caller: text = description
    Caller->>Engine: run([[text + FINE_PROMPT, image_path]], idx=1)
    Engine->>VLM2: POST /v1/chat/completions<br/>(image_base64 + fine_prompt)
    VLM2-->>Engine: 精炼描述
    Engine-->>Caller: [refined_description]
```

#### 链路时序图

```mermaid
sequenceDiagram
    participant Client as 客户端
    participant API as FastAPI /upload_file
    participant VLM as VLMInferenceEngine
    participant VLM_Svc as VLM 服务
    participant Loader as MarkdownLoader + MarkdownTextSplitter
    participant KB as KnowledgeDB
    participant Pipeline as GraphRAGPipeline

    Client->>API: POST /upload_file (JPG 文件)
    API->>API: 扩展名校验 + 保存到磁盘

    API->>VLM: _process_image_to_md(file_path)
    loop VLM 多轮推理（每轮一个 VLM 服务）
        VLM->>VLM_Svc: POST /v1/chat/completions (image + prompt)
        VLM_Svc-->>VLM: 图片描述文本
    end
    VLM-->>API: md_path（生成的 .md 文件路径）

    API->>Loader: MarkdownLoader(md_path).load_and_split(MarkdownTextSplitter)
    Loader-->>API: Document 列表

    API->>KB: add_file(file_obj, texts, embed_func, meta_data)
    API->>Pipeline: build_graph()

    API-->>Client: {"info": "upload file:test.jpg successfully"}
```

#### 关键节点数据形态

| 节点 | 输入 | 输出 |
|------|------|------|
| VLM 第 1 轮 | `[MULTIMODAL_INIT_PROMPT_CN, image_path]` | 初步描述（中文） |
| VLM 第 2 轮 | `[text + MULTIMODAL_FINE_PROMPT_CN, image_path]` | 精炼描述 |
| 清洗 | 原始描述文本 | 合并换行/空格后的单行描述 |
| 写入 .md | 清洗后描述 | `![](描述)` 格式的 Markdown 文件 |
| Loader.load_and_split | `.md` 文件 | `List[Document]`（`page_content` 含 `![](描述)`） |
| metadata | - | `{"source": "file.md", "type": "text"}` |

---

### 5.3 链路三：解析 MP4/AVI/MOV 视频

#### 场景说明

适用于视频文件的解析入库。通过外部视频处理服务对视频进行分段采样 + VLM 语义理解，返回结构化的 `VideoSummaryResult`（含多个 `SegmentResult`），**跳过 Loader/Splitter 直接构造 Document 列表**，入知识库后构建图谱。

**关键设计决策**：视频服务内置语义切分能力，每个 `SegmentResult` 已是语义完整片段，无需再经 Loader/Splitter 切分。

#### 完整调用步骤

**步骤 1：流式写入大文件**（第 792-825 行）

```python
async def _save_upload_file_stream(file: UploadFile, dest_path: str) -> int:
    """流式写入上传文件，1MB 分块，支持 >1GB 文件，上限 2GB"""
    total_size = 0
    try:
        with open(dest_path, "wb") as f:
            while True:
                chunk = await file.read(VIDEO_CHUNK_SIZE)  # 1MB
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > VIDEO_MAX_FILE_SIZE:        # 2GB
                    raise ValueError(...)
                f.write(chunk)
        os.chmod(dest_path, 0o644)  # NFS 跨机可读
    except Exception:
        if os.path.exists(dest_path):
            os.remove(dest_path)    # 清理部分文件
        raise
    return total_size
```

**步骤 2：并发控制**（第 975-982 行）

```python
if _video_upload_semaphore.locked():
    return JSONResponse(status_code=429, ...)  # 并发超限拒绝
async with _video_upload_semaphore:            # 信号量控制
    docs = await _process_video_to_documents(file_path, file_size)
```

**步骤 3：调用外部视频服务**（第 834-908 行）

```python
async def _call_video_service(file_path, file_size, config) -> Optional[VideoSummaryResult]:
    timeout = _calc_video_timeout(file_size, config)  # 动态超时
    remote_video_path = _map_video_path(file_path, config)  # 路径映射

    request_body = {
        "video_path": remote_video_path,
        "segment_interval": config.segment_interval,
        "sample_fps": config.sample_fps,
    }

    for attempt in range(config.max_retries + 1):  # 最多重试 2 次
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            response = await client.post(
                f"{config.service_url}/video_summarize",
                json=request_body,
            )
            response.raise_for_status()
            result_data = response.json()
            return VideoSummaryResult.from_dict(result_data)
```

**步骤 4：构造 Document 列表**（第 746-790 行）

```python
def _video_result_to_documents(result: VideoSummaryResult) -> List[Document]:
    docs = []
    for seg in result.segments:
        page_content = seg.description.strip()
        if not page_content:
            continue  # 跳过空描述

        metadata = {
            "source": result.video_path,
            "type": "video",
            "video_id": result.video_id,
            "video_path": result.video_path,
            "total_segments": result.total_segments,
            "total_duration": result.total_duration,
            "processing_time": result.processing_time,
            "segment_index": seg.segment_index,
            "start_time": seg.start_time,
            "end_time": seg.end_time,
            "start_time_str": _format_timestamp(seg.start_time),
            "end_time_str": _format_timestamp(seg.end_time),
            "sample_count": seg.sample_count,
            "dedup_count": seg.dedup_count,
        }
        docs.append(Document(page_content=page_content, metadata=metadata))
    return docs
```

**步骤 5-6：跳过 Loader/Splitter，直接入知识库 + 图谱构建**（同文档链路）

```python
# 视频分支直接使用 docs，跳过 Loader/Splitter
logger.info(f"video-to-documents completed, {len(docs)} segments from: {file_path}")

# ── 以下与文档/图片完全一致 ──
texts = [doc.page_content for doc in docs if doc.page_content]
meta_data = [{**doc.metadata, "type": "video" if doc.metadata.get("type") == "video" else "text"} for doc in docs]
knowledge_db.add_file(file_obj, texts, {"dense": emb.embed_documents}, meta_data)
pipeline.docs = docs
pipeline.build_graph(lang=Lang.CH, triple_instructions=TRIPLE_PROMPTS, batch_size=8, max_workers=5)
```

#### 数据结构定义

```python
@dataclass
class SegmentResult:
    segment_index: int        # 片段序号
    start_time: float         # 开始时间（秒）
    end_time: float           # 结束时间（秒）
    description: str          # 片段语义描述（核心内容）
    sample_count: int         # 采样帧数
    dedup_count: int          # 去重帧数

@dataclass
class VideoSummaryResult:
    video_id: str
    video_path: str
    total_segments: int
    total_duration: float
    segments: List[SegmentResult]
    processing_time: float

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoSummaryResult":
        # 注意：视频服务返回时间字段为 "16.64s" 字符串，需 _parse_duration 转换
        # 同时按 SegmentResult 已知字段过滤，避免外部服务额外字段触发 TypeError
```

#### 链路时序图

```mermaid
sequenceDiagram
    participant Client as 客户端
    participant API as FastAPI /upload_file
    participant Disk as 146 本地磁盘
    participant NFS as NFS 共享存储
    participant Sem as asyncio.Semaphore
    participant SVC as 视频服务 (144)
    participant KB as KnowledgeDB
    participant Emb as TEIEmbedding
    participant Milvus as MilvusDB
    participant Pipeline as GraphRAGPipeline
    participant LLM as Text2TextLLM

    Client->>API: POST /upload_file (MP4 文件)
    API->>Disk: _save_upload_file_stream (1MB 分块流式写入)
    Disk->>NFS: NFS 共享（146 /home/data/files ↔ 144 /home/yym）

    API->>Sem: _video_upload_semaphore.locked()?
    alt 并发超限
        Sem-->>Client: 429 Too Many Requests
    else 并发允许
        API->>Sem: async with semaphore
        API->>SVC: POST /video_summarize<br/>{"video_path": "/home/yym/test.mp4", ...}
        Note over SVC: 分段采样 → VLM 语义理解 → 分段总结
        SVC-->>API: VideoSummaryResult (9 segments)
        API->>API: _video_result_to_documents → 9 个 Document
        API->>Sem: 释放信号量
    end

    API->>KB: add_file(file_obj, texts, embed_func, meta_data)
    KB->>Emb: embed_documents(texts)
    Emb-->>KB: 向量列表
    KB->>Milvus: 存储

    API->>Pipeline: build_graph(TRIPLE_PROMPTS)
    Pipeline->>LLM: 并行三元组抽取
    LLM-->>Pipeline: Relations
    Pipeline->>Pipeline: merge + save graph

    API-->>Client: {"info": "upload file:test.mp4 successfully"}
```

#### 关键节点数据形态

| 节点 | 输入 | 输出 |
|------|------|------|
| _save_upload_file_stream | UploadFile 流 | 磁盘文件 (1MB 分块) |
| _call_video_service | `file_path`, `file_size`, `VideoServiceConfig` | `VideoSummaryResult` |
| VideoSummaryResult.from_dict | JSON dict (时间字段为 "16.64s" 字符串) | `VideoSummaryResult` (时间已转为 float) |
| _video_result_to_documents | `VideoSummaryResult` | `List[Document]`（9 个片段，`page_content` = 描述，`metadata` = 视频元信息） |
| Document metadata | - | `{source, type:"video", video_id, segment_index, start_time, end_time, ...}` |

#### 视频链路与文档/图片的关键差异

| 维度 | 文档/图片 | 视频 |
|------|----------|------|
| 文件大小上限 | 50MB | 2GB（流式写入） |
| 写入方式 | `file.file.read()` 一次性 | `_save_upload_file_stream` 1MB 分块 |
| 解析方式 | MinerU + VLM / VLM 多轮推理 | 外部视频服务（`/video_summarize`） |
| Loader/Splitter | 必经 | **跳过**，直接构造 Document |
| 并发控制 | 无 | `asyncio.Semaphore`（默认 3） |
| 超时策略 | 无 | 动态超时：`base + file_size_mb * per_mb`，最大 1 小时 |
| 路径映射 | 无 | `path_mapping`（本地路径 → 视频服务可访问路径） |
| 重试机制 | 无 | 超时重试 2 次，服务不可达/数据异常不重试 |

---

### 5.4 查询接口

#### `/query` 查询流程

```mermaid
sequenceDiagram
    participant Client as 客户端
    participant API as /query
    participant Pipeline as GraphRAGPipeline
    participant Model as GraphRAGModel
    participant NodeVS as node_vector_store
    participant TripleVS as triples_vector_store
    participant ChunkStore as chunks_store
    participant Reranker as TEIReranker
    participant LLM as Text2TextLLM

    Client->>API: POST /query {"query": "问题", "retrieval_setting": {...}}
    API->>Pipeline: retrieve_graph(question, entity_extract_prompt)

    Pipeline->>Model: GraphRAGModel(stores, reranker, params)
    Model->>Model: 初始化节点/三元组/块 Embedding 数据库

    Model->>Model: generate_new([question])
    Model->>LLM: LLM 实体抽取
    LLM-->>Model: 实体列表
    Model->>TripleVS: 向量检索 top_k 三元组
    TripleVS-->>Model: 相关三元组
    Model->>NodeVS: 检索相关节点
    Model->>Model: 构建子图 (get_contexts_for_nodes)
    Model->>ChunkStore: 收集 raw_text 节点关联的文本块
    Model-->>Pipeline: raw_text_nodes

    Pipeline-->>API: raw_text_nodes

    API->>Reranker: rerank(query, raw_text_nodes)
    Reranker-->>API: scores (过滤 score_threshold)

    API->>LLM: chat(TEXT_RAG_TEMPLATE.format(context, question))
    Note over LLM: 最多重试 3 次
    LLM-->>API: answer

    API-->>Client: {"answer": "...", "raw_text_nodes": [...]}
```

#### `/graph_retrieval` PPR 查询

- 使用 `retrieve_graph_with_ppr()`（Personalized PageRank 变体）
- 返回完整子图：`{nodes, links, chunks}`
- PPR 算法基于 `NetworkxGraph.ppr(personalization_dict, alpha=0.5)`

#### `/vector_retrieval` 向量查询

- 使用 `retrieve_similarity_docs()`：稠密向量检索 + BM25 全文检索 → 去重合并
- 不调用 LLM，纯检索
- 返回 `{records: [{content, score, title, metadata}, ...]}`

---

## 附录

### A. 外部服务依赖清单

| 服务 | 地址 | 协议 | 用途 |
|------|------|------|------|
| LLM | `http://192.168.9.146:2025/v1/chat/completions` | OpenAI 兼容 | 三元组抽取/答案生成 |
| Embedding | `http://192.168.9.146:9123/v1/embeddings` | TEI REST | 文本向量化 |
| Reranker | `http://192.168.9.146:9124/v1/rerank` | TEI REST | 检索重排序 |
| VLM | `http://192.168.9.146:9999/v1/chat/completions` | OpenAI 兼容 | 图片描述 |
| MinerU Parser | `http://192.168.9.146:8382` | REST | 文档解析 |
| 视频服务 | `http://192.168.9.144:8001/video_summarize` | REST | 视频分段采样与总结 |

### B. 错误码规范

| 状态码 | 场景 |
|--------|------|
| 200 | 全流程成功 |
| 400 | 文件格式不支持 / 文件大小超限 / 解析结果为空 |
| 429 | 视频并发上传超限 |
| 500 | 文件写入失败 / 内部异常 |
| 502 | 视频/外部服务不可达或返回异常数据 |
| 504 | 视频服务超时 |

### C. 测试覆盖

- **单元测试**（`tests/python/`）：覆盖全部 16 个子模块，使用 `unittest.TestCase` + `unittest.mock`
- **冒烟测试**（`tests/presmoke/`）：端到端集成测试（Embedding 服务启动 → 知识库构建 → 检索验证）
- **CI 流程**：`build/build.sh` 构建 wheel + C++ 算子 → `build/run_presmoke.sh` 运行冒烟测试
- **覆盖率**：`pytest --cov --cov-report=html`，排除 `libs/`、`evaluate/`、`train_data_generator.py`

### D. 安全加固要点

- 文件路径校验：无符号链接、无 `..`、最大 1024 字符
- 文件权限：SQLite 数据库 `chmod 0o600`，上传文件 `chmod 0o644`
- TLS 默认启用：`ClientParam(use_http=False)` 默认 HTTPS + CRL 验证
- 输入长度限制：`TEXT_MAX_LEN = 1MB`，`MAX_FILE_SIZE = 100MB`，`MAX_URL_LENGTH = 128`
- Zip bomb 检测：`BaseLoader._is_zip_bomb()`
- 路径穿越保护：`os.path.commonpath` 检查图片路径
- 日志防注入：`LOGURU_FORMAT` 环境变量配置

---

> **待补充/待确认**：
> 1. OpenGauss 图引擎后端的详细实现未在本项目代码中完整体现（仅在 `storage/vectorstore/opengauss.py` 中有向量存储实现）
> 2. `MindFAISS` NPU FAISS 加速的详细调优参数需结合 CANN 版本确认
> 3. 生产环境的负载均衡与高可用方案未在代码中体现，待补充部署架构文档
