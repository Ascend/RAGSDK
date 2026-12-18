# 空图谱三元组检索降级（RFC）

## 文档元信息

| 项目 | 内容 |
| --- | --- |
| **标题** | 空图谱三元组检索降级 |
| **版本 (Version)** | v0.1 |
| **状态 (Status)** | Approved（2026-12-07 评审通过） |
| **作者 (Authors)** | liaoqiwang |
| **创建日期 (Created)** | 2026-12-07 |
| **更新日期 (Updated)** | 2026-12-07 |
| **关联 Issue** | 待创建（本 RFC 评审通过后创建） |
| **关联 PR** | [#219](https://gitcode.com/Ascend/RAGSDK/pull/219) |
| **目标分支** | `fix/empty-triples-degradation` |

---

## 摘要（Abstract）

`GraphRAGModel` 在首次图谱检索时惰性构建三元组全文库与向量库。当前 `_build_triple_chunk_database()` 在图中没有可用三元组（`triple_names` 为空）时，仍会调用 `Docstore.add([])`；`MilvusDocstore.add` 的参数校验要求 `0 < len(documents) <= 1000 * 1000`，于是抛出 `ValueError`，经 `/graph_query`、`/fusion_query` 表现为 HTTP 500。

本方案要求：当图中没有可用三元组时，清理可能残留的旧三元组数据并**提前返回空结果**，检索链路按「无图谱召回」正常降级，而不是抛异常。同时在采集三元组时补齐字段缺失防御。

---

## 1. 背景与动机

### 1.1 问题现象

2026-12-07 演示环境 `/graph_query` 返回 500：

```text
ValueError: The parameter 'documents' of function 'add' is invalid,
param must be List[MxDocument] and length range in (0, 1000 * 1000]
```

调用链：

```text
/graph_query
  → GraphRAGPipeline.retrieve_graph_with_ppr
    → GraphRAGModel.generate_retrieval_normalize_ppr
      → query_to_triples_by_semantic
        → _build_triple_embedding_database
          → _build_triple_chunk_database
            → Docstore.add([], document_id=0)   # ValueError
```

当时图谱文件有 31 个节点、0 条边（图谱未构建完成），但 `retrieve_graph_with_ppr` 只校验了 `number_of_nodes() != 0`，于是继续执行三元组检索并崩溃。

### 1.2 触发条件

| 条件 | 说明 |
| --- | --- |
| 图中有节点、没有非 `text_conclude` 边 | 关系抽取全部失败、旧数据只有文本节点、或边被删除后仅剩节点 |
| 三元组全文库残留旧数据 | `get_ntotal()` 与当前 `len(triple_names)` 不一致，进入重建分支 |
| 历史图数据边属性缺少 `relation` 字段 | `_collect_triple_names` 直接 `data['relation']` 会抛 `KeyError` |

### 1.3 动机

- **可用性**：没有三元组是合法业务状态（图谱尚未构建、或文档本身无可抽取关系），不应表现为服务端错误。
- **一致性**：图谱从「有边」变为「无边」时，旧三元组全文库/向量库必须被清理，否则会召回已经不存在的三元组。
- **调用方安全**：`_build_triple_chunk_database` 是多个检索入口共用的底层方法，只在路由层 catch 异常会遗漏其他调用方。

---

## 2. 目标与非目标

### 2.1 目标

1. 图中没有可用三元组时，`_build_triple_chunk_database()` 不调用空列表 `add`。
2. 图从有边变为无边时，清理残留的三元组全文库与向量库，避免陈旧召回。
3. `query_to_triples_by_semantic()` / `query_to_triples_by_bm25()` 在空三元组时返回空结果，不访问空索引。
4. `/graph_query` 在空图三元组场景下返回 200 与空召回，而不是 500。
5. 补齐 `_collect_triple_names()` 对缺失/空 `relation` 字段的防御。
6. 增加单元测试覆盖空三元组、陈旧三元组清理、字段缺失三种情况。

### 2.2 非目标

1. 修改 `/graph_query` 的响应结构（不新增 `warning` 字段，前端无感）。
2. 改变 `MilvusDocstore.add()` 的空列表校验契约（空列表本身仍是非法输入）。
3. 图谱构建阶段的告警（由《图谱部分抽取失败告警 RFC》负责）。
4. 关系抽取质量优化。

---

## 3. 用例

### 3.1 功能用例

| 编号 | 场景 | 期望 |
| --- | --- | --- |
| F1 | 图中 31 节点、0 边，首次 `/graph_query` | 200，空 chunks，日志提示无三元组 |
| F2 | 图中曾有边，三元组库有旧数据；边被删光后再检索 | 旧三元组被清理，返回空结果 |
| F3 | 图中边属性缺少 `relation` | 跳过该边，不抛 `KeyError` |
| F4 | 图中存在正常三元组 | 行为与现状一致，正常召回 |
| F5 | `text_conclude` 边占多数、无业务三元组 | 视为空三元组，正常降级 |
| F6 | `/fusion_query` 在空三元组时 | 图谱部分为空，文本向量结果仍正常返回 |

### 3.2 性能用例

- 空三元组时提前返回，避免一次无意义的 `clear + save` 与 Milvus 写入异常路径。
- 正常图（数千条边）构建耗时不变。

### 3.3 安全与隐私

- 日志只输出三元组数量与知识库规模，不输出三元组正文。
- 清理操作只作用于当前知识库对应的三元组 collection，不跨知识库。

### 3.4 DFX（可观测性）

- 空三元组时记录 `WARNING`：`knowledge graph has no usable triples, skip triple chunk/vector database`。
- 清理陈旧数据时记录 `INFO`：清理条数。
- 保留现有 `semantic_triple_element` / `bm25_triple_element` 日志，空结果时无该日志属预期。

---

## 4. 总体方案

### 4.1 核心修改

#### 4.1.1 `_collect_triple_names()`

```python
def _collect_triple_names(self) -> None:
    if self.triple_names:
        return
    self.edges = self.graph.get_edges()
    for u, v, data in self.edges:
        relation = data.get("relation")
        if not relation or relation == "text_conclude":
            continue
        if not str(u).strip() or not str(v).strip():
            continue
        self.triple_names.append(str(u) + " " + str(relation) + " " + str(v))
        self.head_nodes.append(u)
        self.tail_nodes.append(v)
        self.relations.append(relation)
```

#### 4.1.2 `_build_triple_chunk_database()`

```python
def _build_triple_chunk_database(self) -> None:
    self._collect_triple_names()

    get_ntotal = getattr(self.triples_chunks_store, "get_ntotal", None)
    total = get_ntotal() if callable(get_ntotal) else None
    if total == len(self.triple_names):
        return

    # 先清理陈旧数据，再判断是否为空
    document_ids = self.triples_chunks_store.get_all_document_id()
    for document_id in document_ids:
        self.triples_chunks_store.delete(document_id)

    if not self.triple_names:
        logger.warning(
            "No usable triples in graph (nodes=%s, edges=%s), skip triple chunk database",
            self.graph.number_of_nodes(), self.graph.number_of_edges(),
        )
        return

    logger.info("Building triple chunk to database...")
    self.triples_chunks_store.add([...], document_id=0)
```

#### 4.1.3 `_build_triple_embedding_database()`

```python
def _build_triple_embedding_database(self) -> None:
    if self._triple_database_initialized:
        return

    self._build_triple_chunk_database()

    if not self.triple_names:
        if self.triples_vector_store.ntotal() != 0:
            logger.info("Clearing stale triple embedding database...")
            self.triples_vector_store.clear()
            self.triples_vector_store.save()
        self._triple_database_initialized = True
        return

    if self.triples_vector_store.ntotal() != len(self.triple_names):
        logger.info("Building triple embedding database...")
        self._embed_to_vector_db(self.triple_names, self.triples_vector_store)
    self._triple_database_initialized = True
```

#### 4.1.4 查询入口防御

```python
def query_to_triples_by_semantic(self, query, top_k=5):
    self._build_triple_embedding_database()
    if not self.triple_names:
        return [[], [], []], []
    ...

def query_to_triples_by_bm25(self, query, top_k=5):
    self._build_triple_chunk_database()
    if not self.triple_names:
        return [[], [], []], []
    ...
```

#### 4.1.5 PPR 入口短路

即使查询入口返回空三元组，`get_chunks_by_ppr()` 仍会构建空子图、写出 `ppr_subgraph.json` 并执行一次空图 PageRank。为避免无意义 I/O 和依赖空图库行为，增加短路：

```python
def get_chunks_by_ppr(self, top_k, triple_elements, distance, n):
    head_nodes, _, tail_nodes = triple_elements
    node_names = list(set(head_nodes + tail_nodes))
    if not node_names:
        return [], []
    ...
```

该保护同时覆盖 `generate_retrieval()`、`generate_retrieval_bm25_pass_ppr()`、`generate_retrieval_normalize_ppr()` 等所有经过 PPR 的入口。

### 4.2 降级后的检索行为

- `generate_retrieval_normalize_ppr()` 得到空的三元组元素与空距离列表，`get_chunks_by_ppr()` 返回空 chunks。
- `/graph_query` 得到空 `graph_items`，`_rerank_sources` 返回空列表，`_query_response` 返回空 `chunks/sources/citations` 与模型对空上下文的回答。
- `/fusion_query` 的文本向量召回不受影响，仍可返回结果。
- 不再出现 500。

### 4.3 与 Pipeline 增量建库的关系

`GraphRAGPipeline._init_vector_db()` 使用 manifest 做增量同步，删除边后不会主动移除 manifest 中的旧三元组；而 `GraphRAGModel` 侧以 `get_ntotal()` 与当前 `triple_names` 数量比较，不一致时全量清理重建。两条路径的差异是现状，本 RFC 只在 `GraphRAGModel` 侧补齐空集边界，不改变 `_init_vector_db` 的增量策略。

---

## 5. 备选技术选型对比

| 方案 | 做法 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- | --- |
| A. 路由层捕获 `ValueError` | `/graph_query` try/except 返回空结果 | 改动最小 | 根因未除，其他调用方仍崩；异常路径开销大 | 不采用 |
| B. 放宽 `Docstore.add` 校验 | 允许空列表 | 一处修改全局生效 | 改变 SDK 契约，掩盖调用方错误，且空列表写 Milvus 无意义 | 不采用 |
| C. 数据源提前返回 | 三元组为空时不构建库，查询入口返回空 | 根因修复，所有调用方受益；语义清晰 | 需同时处理全文库与向量库残留 | **推荐** |
| D. 检索前检查边数 | `retrieve_graph_with_ppr` 在 `number_of_edges()==0` 时直接返回空 | 简单 | 无法覆盖「有边但全是 text_conclude」及陈旧三元组库场景 | 作为补充不单独采用 |

选择 **C**，并在查询入口增加空集防御。

---

## 6. 详细设计

### 6.1 数据流

```text
query_to_triples_by_semantic
  └─ _build_triple_embedding_database
       ├─ _build_triple_chunk_database
       │    ├─ _collect_triple_names
       │    ├─ total == len ? return
       │    ├─ 清理陈旧文档
       │    └─ 空三元组 ? warning + return : add(...)
       ├─ 空三元组 ? 清理陈旧向量 + return
       └─ 向量数量不一致 ? _embed_to_vector_db : return
```

### 6.2 异常与边界

| 情况 | 行为 |
| --- | --- |
| `triples_chunks_store.get_ntotal` 不存在 | `total=None`，按数量不一致处理，清理后重建 |
| `get_all_document_id()` 返回空 | 不执行删除 |
| 清理过程中 Milvus 异常 | 向上抛出，由路由现有异常处理返回 500；本 RFC 不吞掉存储故障 |
| `_triple_database_initialized` 已为 True 但图后续变化 | 现有机制依赖 Pipeline 重建/rag_model 缓存键变化；本 RFC 不改变 |
| 图节点/边全为空 | `retrieve_graph_with_ppr` 已有 `Empty graph` 校验，本方案不重复处理 |

### 6.3 数据模型

不新增持久化结构，不修改 collection schema。仅改变空集时的写入行为与清理行为。

### 6.4 日志

| 级别 | 内容 |
| --- | --- |
| WARNING | 空三元组跳过构建，附带节点/边数量 |
| INFO | 清理陈旧三元组文档/向量条数 |
| INFO | 正常构建三元组数量（现有日志） |

---

## 7. 编程模型与 API

### 7.1 对外 API

无变更。`/graph_query`、`/fusion_query` 请求与响应结构保持不变。

### 7.2 行为示例

空三元组场景：

```json
{
  "answer": "根据已知信息无法回答该问题。",
  "answer_markdown": "...",
  "chunks": [],
  "sources": [],
  "citations": []
}
```

### 7.3 编程约定

- 任何批量写入三元组库前必须先判断集合非空。
- 空集不是错误，调用方应按「无召回」处理。
- 清理残留数据与写入新数据必须在同一逻辑分支内完成，避免只清不写或只写不清。

---

## 8. 编程手册

- **排查 500**：看到 `parameter 'documents' ... length range in (0, 1000 * 1000]`，先确认图谱是否 0 边，再看是否有旧 Pipeline 缓存（参见《图谱变更后 Pipeline 缓存失效 RFC》）。
- **确认降级生效**：日志出现 `No usable triples in graph`，接口返回 200 且 `chunks` 为空。
- **确认陈旧数据清理**：图谱边删除后，`<kb>_graph_triples_chunk` 与 `<kb>_graph_triple_vector` 的条数应为 0。

---

## 9. 风险与迁移

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| 清理陈旧三元组时误删正常数据 | 检索召回下降 | 仅在 `total != len(triple_names)` 时进入清理；清理后立即按当前图重建 |
| 空集判断遗漏 `text_conclude` | 仍可能进入空 add | `_collect_triple_names` 统一过滤，查询入口再判空 |
| 并发首次检索重复构建 | 重复清理/写入 | 现状已有该风险；后续可加模型级初始化锁，本 RFC 不扩大范围 |
| 存储故障被误判为「空三元组」 | 返回空结果而非报错 | 仅对「数量为 0」做降级；Milvus 异常继续向上抛出 |

**迁移**：无数据迁移。升级后首次检索会自动清理空图对应的陈旧三元组库。

---

## 10. 现有技术

- `MilvusDocstore.get_ntotal()`：按 collection 统计行数，失败回退到 `get_all_chunk_id()`。
- `VectorStoreWrapper.ntotal()/clear()/save()`：节点、三元组、概念向量库的统一封装。
- `GraphRAGPipeline.retrieve_graph_with_ppr()`：已有空图（0 节点）校验。
- 本方案复用上述能力，不新增依赖。

---

## 11. 未解决问题

1. `_triple_database_initialized` 是否需要改为线程安全（并发首次检索）。
2. `GraphRAGPipeline._init_vector_db()` 的 manifest 增量同步在删边场景下是否会残留 manifest 项，是否需要独立的清理策略。
3. 是否需要在 `/graph_query` 响应中增加可选 `warning` 字段，让前端显式提示「图谱无召回，建议重建」。

以上问题不影响本次 500 修复，评审时确认范围。

---

## 12. 测试计划

| 层级 | 用例 |
| --- | --- |
| 单元测试 | 构造 0 边图 + mock store，调用 `_build_triple_chunk_database`，断言不调用 `add` 且返回 |
| 单元测试 | mock 陈旧文档/向量，断言清理被调用 |
| 单元测试 | 边属性缺少 `relation`，断言跳过且不抛异常 |
| 单元测试 | 正常三元组，断言 `add` 被调用且数量正确 |
| 集成测试 | `/graph_query` 在 0 边图上返回 200、空 chunks |
| 回归测试 | 正常图谱检索召回不变 |

---

## 13. 参考资料

- `mx_rag/graphrag/graph_rag_model.py`
- `mx_rag/storage/document_store/milvus_storage.py`
- `mx_rag/graphrag/vector_stores/vector_store_wrapper.py`
- `mx_rag/graphrag/graphrag_pipeline.py`
- `jianghuai_app/routes/retrieval.py`

## 14. 术语表

| 术语 | 说明 |
| --- | --- |
| 三元组 | 图中一条非 `text_conclude` 边，表示为 `head relation tail` |
| 三元组全文库 | `triples_chunks_store`，用于 BM25 检索三元组 |
| 三元组向量库 | `triples_vector_store`，用于语义检索三元组 |
| `text_conclude` | 文本块与实体之间的包含关系边，不参与三元组检索 |

## 15. 文档更新计划

- 合入后更新图谱检索排障说明，补充「空三元组降级」条目。
- PR 描述中回填关联 Issue 与本 RFC 链接。
