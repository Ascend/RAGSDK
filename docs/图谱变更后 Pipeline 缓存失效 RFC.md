# 图谱变更后 Pipeline 缓存失效（RFC）

## 文档元信息

| 项目 | 内容 |
| --- | --- |
| **标题** | 图谱变更后 Pipeline 缓存失效 |
| **版本 (Version)** | v0.2 |
| **状态 (Status)** | Approved（2026-12-07 评审通过；v0.2 补充缓存代际防护） |
| **作者 (Authors)** | liaoqiwang |
| **创建日期 (Created)** | 2026-12-07 |
| **更新日期 (Updated)** | 2026-12-09 |
| **关联 Issue** | [#138](https://gitcode.com/Ascend/RAGSDK/issues/138) |
| **关联 PR** | [#218](https://gitcode.com/Ascend/RAGSDK/pull/218) |
| **目标分支** | `fix/graph-pipeline-cache-invalidation` |

---

## 摘要（Abstract）

`jianghuai_app/pipelines.py` 按 `knowledge_name` 缓存 `GraphRAGPipeline`，而 `GraphRAGPipeline` 在构造时通过 `_setup_graph()` 把图谱文件一次性加载进内存。入库建图、按文件删图、子图合并/删除等操作都会改写同一个图谱文件，但目前只有「删除知识库」「更新配置」会清理缓存，其余变更点不会失效缓存。

结果是：缓存中的 Pipeline 继续持有创建时的旧图快照，后续检索读到 0 边旧图，表现为永远 0 召回，甚至在空三元组上触发 500。本方案在缓存项中加入**图文件指纹校验**：`get_pipeline()` 每次取用时比对图谱文件的 `mtime/size/inode`，文件发生变化即重建 Pipeline；同时在关键变更点保留显式失效作为即时保障。方案不改变任何对外接口。

---

## 1. 背景与动机

### 1.1 问题现象

2026-12-07 演示环境（`123.56.68.209`）出现以下序列：

1. 通过 `/update_config` 更新 `max_tokens`，该接口调用 `clear_pipeline_cache()`，缓存被清空。
2. 入库流程创建 Pipeline A 并执行 `build_graph()`，建图耗时较长。
3. 建图尚未完成时，前端子图谱页面调用 `get_file_subgraph`，创建了 Pipeline B 并写入缓存；B 从当时尚未更新的图谱文件加载到 0 条边。
4. 建图完成后 Pipeline A 保存了 4087 条边，但缓存中仍是 Pipeline B。
5. 后续 `/graph_query` 复用 Pipeline B，三元组为空，`_build_triple_chunk_database()` 对空列表调用 `Docstore.add()`，抛出 `ValueError`，接口 500。

重启后端后检索恢复正常，说明根因不是图谱数据本身，而是**内存缓存与磁盘图谱不一致**。

### 1.2 现状机制

| 组件 | 现状 |
| --- | --- |
| `jianghuai_app/pipelines.py::get_pipeline` | `_pipeline_cache[knowledge_name]` 命中即返回，永不校验图谱文件是否变化 |
| `GraphRAGPipeline.__init__` | 调用 `_setup_graph()`，由 `NetworkxGraph(path=graph_save_path)` 加载图文件到内存 |
| `GraphRAGPipeline._get_rag_model` | 缓存键已包含 `(node_count, edge_count)`，同一 Pipeline 实例内的图变化可以被感知 |
| `remove_pipeline_cache` / `clear_pipeline_cache` | 仅 `delete_knowledge_base`、`/update_config` 等少数路径调用 |
| 图谱变更路径 | `build_graph`、`delete_file`、`delete_graph`、`merge_subgraphs`、`delete_subgraph`、`delete_merged_subgraph` 均会写图谱文件，但不失效 `jianghuai_app` 缓存 |

### 1.3 动机

- **正确性**：图谱是检索的唯一事实来源，缓存实例必须与磁盘图文件保持一致；否则「入库成功」与「检索可用」之间没有保证。
- **可复现性**：当前故障依赖「建图期间有并发请求」这一时序，线上难以定位，日志只表现为检索空结果。
- **收敛变更点**：图谱写入路径已有 6 处以上，逐个补 `remove_pipeline_cache` 容易遗漏，需要集中式兜底。

### 1.4 触发条件与边界（重要）

先明确两个不同的问题：

| 现象 | 是否正常 | 是否本 RFC 范围 |
| --- | --- | --- |
| 图谱正在构建，此时检索返回空或旧结果 | **正常**：图谱尚未保存，检索不应假设有数据 | **否**，不保证构建中可读 |
| 图谱构建完成、文件已有边，检索仍永远 0 召回，重启后恢复 | **异常**：缓存实例未收敛到新图 | **是** |

本 RFC 要解决的是第二行。它需要同时满足以下两个条件：

1. **缓存被清空或替换**发生在入库 Pipeline 已经创建、`build_graph` 尚未保存完成的窗口内；
2. 该窗口内**有另一个请求重新填充缓存**（检索、子图浏览等）。

实际可能触发的路径：

| 路径 | 说明 | 现实可能性 |
| --- | --- | --- |
| 上传在后台进行时修改/重置/导入配置 | `update_config`、`reset_config`、`import_config` 都会 `clear_pipeline_cache()`，且不参与 `_ingest_lock`；随后用户切到检索/子图页 | **高**，演示环境正是这条路径 |
| 上传期间另一个标签页、用户或脚本访问检索/子图 | 缓存为空时这些请求会从磁盘旧图创建并缓存 Pipeline | 中 |
| 后端运行期间外部脚本直接改写图文件 | 缓存不会感知文件变化，直到重启 | 中 |
| 未来多 worker / 多副本部署 | 各进程缓存独立 | 当前为单进程，未触发 |
| 同进程合并/删除后节点数、边数恰好不变 | `_get_rag_model` 缓存键只看节点/边数量，可能复用旧 `GraphRAGModel` | 低，但不需要并发 |

反之，**单用户顺序操作**（上传并等待完成 → 再检索）不会触发：入库使用的就是缓存中的同一个 Pipeline，构建完成后该实例持有新图。因此该问题不是「每次构建中检索都会中招」，而是一个特定并发时序导致的缓存陈旧。

---

## 2. 目标与非目标

### 2.1 目标

1. 同一进程内，任意代码路径保存图谱文件后，下一次 `get_pipeline()` 返回的实例必须能读到新图。
2. 不修改 `/graph_query`、`/normal_query`、`/fusion_query` 等对外接口契约。
3. 图谱未变化时不重建 Pipeline，避免重复图加载与向量库初始化开销。
4. 关键变更点（建图完成、删图、合并、子图删除）显式失效缓存，缩短不一致窗口。
5. 补充可复现的单元/集成测试，覆盖「缓存已存在 → 图谱文件更新 → 再次取用」场景。

### 2.2 非目标

1. 多进程/多副本之间的一致性（当前演示部署为单进程 uvicorn；多副本需要共享缓存或文件监听，另行设计）。
2. 图文件写入的原子性、读写并发控制（如建图写入过程中被检索读到半成品）。
3. 图文件内容级哈希校验（仅在指纹无法区分时作为后续增强）。
4. 修改 `mx_rag` SDK 的公开 API。
5. **保证图谱构建过程中的检索结果**：构建中返回空或旧图属预期行为，本方案只保证构建完成/图谱保存后缓存收敛。

---

## 3. 用例

### 3.1 功能用例

| 编号 | 场景 | 期望 |
| --- | --- | --- |
| F1 | 缓存为空，执行入库建图，随后 `/graph_query` | 取到新 Pipeline，图包含新边 |
| F2 | 缓存已有 Pipeline，`build_graph` 保存新图 | 下一次 `get_pipeline` 重建，rag_model 基于新图 |
| F3 | `delete_file` 删除文件关联节点/边并保存 | 下一次检索不再召回已删除内容 |
| F4 | `merge_subgraphs` 合并到目标知识库并保存 | 目标知识库检索包含合并结果 |
| F5 | `delete_subgraph` / `delete_merged_subgraph` 后检索 | 不召回已删除子图 |
| F6 | `delete_graph` 后检索 | 返回空图错误/降级，而不是旧图结果 |
| F7 | 图谱文件未变化，连续多次检索 | 复用同一 Pipeline，不重复加载 |

### 3.2 性能用例

- `get_pipeline()` 额外开销：一次 `os.stat()`，目标 < 0.1 ms（本地 SSD）。
- 图未变化时：零重建，检索延迟不增加。
- 图变化后首次请求：允许一次 Pipeline 重建（加载图 + 初始化节点/概念库），耗时与进程启动后首次检索相当。

### 3.3 安全与隐私

- 只对图谱文件执行 `stat`，不读取内容，不新增敏感信息落盘。
- 日志只记录 `knowledge_name`、文件指纹变化和节点/边数量，不输出图内容。

### 3.4 DFX（可观测性）

- 缓存失效时记录 `INFO`：知识库名、旧/新指纹、重建原因（`mtime/size/inode` 变化或显式失效）。
- 重建失败时记录 `ERROR` 并移除坏缓存，避免后续请求反复命中异常实例。
- 保留现有检索日志（`raw_chunks` / `reranker chunks`），便于确认新图生效。

---

## 4. 总体方案

### 4.1 方案概述

将 `_pipeline_cache` 的值从裸 `GraphRAGPipeline` 改为带指纹的缓存项：

```python
@dataclass
class _CachedPipeline:
    pipeline: GraphRAGPipeline
    signature: Optional[Tuple[int, int, int]]  # (st_mtime_ns, st_size, st_ino)
```

`get_pipeline()` 流程：

```text
pipeline = _cached_pipeline(knowledge_name)   # 指纹一致则直接返回
if pipeline:
    return pipeline
with _pipeline_lock(knowledge_name):          # 每知识库一把锁，互不阻塞
    pipeline = _cached_pipeline(knowledge_name)   # double-check
    if pipeline:
        return pipeline
    graph_path = _graph_save_path(knowledge_name)
    old_signature = cache[knowledge_name].signature if exists else None
    for _ in range(2):
        signature_before = _signature_from_path(graph_path)
        try:
            pipeline = init_global_pipeline(knowledge_name)
        except Exception:
            cache.pop(knowledge_name, None)
            raise
        signature_after = _graph_signature(pipeline)
        if not networkx or signature_before == signature_after:
            break
        # 构造期间图谱被写入：本实例可能只加载到旧内容，重试
        log warning
    else:
        # 两次构造期间图谱都在变化：返回实例但不入缓存
        cache.pop(knowledge_name, None)
        return pipeline
    # 仅当构造期间 cache_generation 未变化时才写入，否则重试
    cache[knowledge_name] = _CachedPipeline(pipeline, signature_after)
    return pipeline
```

**为什么要在构造前后各采样一次指纹（TOCTOU）**：如果只在 `init_global_pipeline` 返回后采样，可能得到「实例加载了旧图、指纹却是写入后的新文件」的组合。该条目在后续请求看来永远是一致的，从而永久陈旧，恰好抵消本方案。双采样要求「构造前 == 构造后」才允许入缓存；构造期间发生变化则重试，持续变化则不入缓存，交由下一次请求重新加载。

**写者刷新**：批量入库时，写者自身保存图谱后指纹必然变化。若直接 `remove_pipeline_cache`，同一批 N 个文件会触发 N-1 次整图重建。因此入库路径保存后调用 `refresh_pipeline_cache(knowledge_name, pipeline)`：

```text
with cache_lock:
    entry = cache.get(knowledge_name)
    if entry is None: return                    # 没有缓存，无需处理
    if entry.pipeline is pipeline:              # 缓存仍是本次写者实例
        entry.signature = _graph_signature(pipeline)   # 只同步指纹，后续文件继续复用
    else:                                       # 构建期间被并发请求替换过，持有旧图
        cache.pop(knowledge_name, None)
```

显式删除（`remove_pipeline_cache`）仍用于图被清空/结构性删除、且当前实例无法继续复用的情况。

`_graph_signature(pipeline)` 仅对 NetworkX 图读取 `(st_mtime_ns, st_size, st_ino)`；文件不存在或其他图类型返回 `None`，不读取图内容。

### 4.2 显式失效点

指纹校验是兜底，以下变更点显式处理缓存，让下一次请求立刻看到新图：

| 位置 | 变更 |
| --- | --- |
| `jianghuai_app/ingestion_service.py::_ingest_file` | 首次 `build_graph` 与重试 `build_graph` 全部结束后调用 `refresh_pipeline_cache(knowledge_name, pipeline)`（缓存仍是本次写者实例时只同步指纹） |
| `jianghuai_app/routes/deletion.py::delete_graph` | 图谱与向量集合清理完成后在 `finally` 中 `remove_pipeline_cache(knowledge_name)` |
| `jianghuai_app/routes/deletion.py::delete_file` | `_remove_file_from_graph(...)` + `graph.save(...)` + 向量重建全部结束后在 `finally` 中 `remove_pipeline_cache(knowledge_name)` |
| `jianghuai_app/routes/graph_management.py::merge_subgraphs` | 目标图 `save_graph` + 向量重建之后 |
| `jianghuai_app/routes/graph_management.py::delete_subgraph` | `graph.save(...)` + 向量重建之后 |
| `jianghuai_app/routes/graph_management.py::delete_merged_subgraph` | `graph.save(...)` + 向量重建之后 |
| `jianghuai_app/routes/knowledge_management.py::delete_knowledge_base` | 已有，保持 |

说明：`merge_subgraphs` 的源知识库未被修改，不需要失效；快照文件 `*_subgraph.json` 不是主图，不需要失效。

删除路径的失效必须放在向量集合清理/重建**之后**：若提前失效，删除过程中的并发请求会用半清理状态的存储重建 Pipeline。用 `finally` 保证图谱已改写但后续步骤抛错时，也不会把旧实例留在缓存里。

### 4.3 并发处理

FastAPI 的同步路由在线程池中执行，可能出现两个请求同时发现指纹变化。锁分为两层：

- **每知识库重建锁**（`_pipeline_locks[knowledge_name]`）：保护「检查—构造—写缓存」临界区。锁内只做一次 `init_global_pipeline`，避免同一知识库重复加载图；一个知识库的冷启动不会阻塞其他知识库，也不会阻塞 `clear_pipeline_cache()` 等只需要全局字典锁的操作。
- **全局缓存字典锁**（`_pipeline_cache_lock`）：只保护 `_pipeline_cache` 的读写（包括检查指纹、写入/移除条目），不覆盖耗时的 Pipeline 构造，避免全局串行化。

`clear_pipeline_cache()` 在字典锁内清空缓存并递增 `_pipeline_cache_generation`。构造前记录代际，写回时再次比较；若配置更新在构造期间清过缓存，则丢弃旧配置实例并重试，避免图谱指纹未变化时热更新静默失效。

---

## 5. 备选技术选型对比

| 方案 | 做法 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- | --- |
| A. 全量显式失效 | 每个变更点调用 `remove_pipeline_cache` | 实现最小、无额外开销 | 依赖调用方自觉，未来新增变更点易遗漏；建图期间并发创建缓存仍可能插入旧实例 | 作为辅助手段 |
| B. 图文件指纹校验 | `get_pipeline` 比对 `mtime/size/inode` | 集中兜底，覆盖所有当前/未来写入者与跨进程写入；单次 stat 开销可忽略 | 极端情况下同时间戳同大小同 inode 的改写无法识别 | **推荐主方案** |
| C. 每次请求重建 Pipeline | 不缓存 | 绝对正确 | 每次加载图、初始化节点/概念库，检索延迟显著增加 | 不采用 |
| D. 图文件内容哈希 | 每次读取并 hash 文件 | 精确 | 大图每次请求 O(file size)，不可接受 | 后续增强 |
| E. 图内版本号 | 写图时递增版本，缓存比对版本 | 语义清晰 | 需要所有写入者协作；跨进程文件修改仍不可见 | 不采用 |

选择 **B + A**：指纹校验保证最终一致，显式失效保证变更后第一次请求立即生效。

---

## 6. 详细设计

### 6.1 数据结构

缓存项包含 `pipeline` 与 `signature`；全局字典锁保护缓存和 `_pipeline_cache_generation`，每知识库重建锁及其 guard 保护构造过程，均不新增持久化状态。

### 6.2 函数签名

| 函数 | 职责 |
| --- | --- |
| `_signature_from_path(path)` / `_graph_signature(pipeline)` | 生成图文件指纹 |
| `_cached_pipeline(knowledge_name)` | 返回指纹一致的实例，否则返回 `None` |
| `_pipeline_lock(knowledge_name)` / `_graph_save_path(knowledge_name)` | 提供知识库锁与图文件路径 |
| `get_pipeline(knowledge_name)` | 构造前后双采样并校验缓存代际 |
| `refresh_pipeline_cache(knowledge_name, pipeline)` | 同步写者指纹或移除其他旧实例 |
| `remove_pipeline_cache(knowledge_name)` / `clear_pipeline_cache()` | 显式移除单项；清空全部并递增代际 |

### 6.3 异常与边界

| 情况 | 行为 |
| --- | --- |
| 图谱文件不存在 | 指纹为 `None`；缓存项指纹也为 `None` 时复用（空图实例），否则重建 |
| `os.stat` 抛 `OSError` | 视为 `None`，按文件不存在处理 |
| `init_global_pipeline` 抛异常 | 先 `pop` 缓存再抛出，避免坏实例残留 |
| 构造期间调用 `clear_pipeline_cache()` | 代际不一致，丢弃旧配置构造结果并重试，不写回缓存 |
| 构造期间图谱文件变化 | 重试构造；最多 2 次，仍变化则返回实例但不入缓存，下一次请求重新加载 |
| `graph_type == "opengauss"` | 跳过指纹校验，保持现有行为；AGE 图的数据一致性由数据库自身保证 |
| 图文件被外部进程改写 | 下一次 `get_pipeline` 检测到指纹变化并重建 |
| 写者保存图谱后缓存仍是自身实例 | `refresh_pipeline_cache` 只更新指纹，不触发重建 |
| 写者保存图谱后缓存已被其他实例替换 | `refresh_pipeline_cache` 移除该条目，避免旧实例继续服务 |

### 6.4 与现有 `_get_rag_model` 缓存的关系

`GraphRAGPipeline._get_rag_model()` 的缓存键已包含 `(number_of_nodes, number_of_edges)`。本方案重建 Pipeline 后，`_rag_model_cache` 随新实例为空，首次检索会重新构建 `GraphRAGModel`，其 `_initialize_databases()` 会比较节点/概念向量库的 `ntotal()` 与当前图节点数，未变化时不会重复 embedding。因此重建成本主要是图文件加载，不会放大成全量重嵌入。

### 6.5 不修改的部分

- `mx_rag/graphrag/graphrag_pipeline.py` 不感知 Demo 层缓存。
- `GraphRAGPipeline` 现有 `delete_file` / `delete_graph` 内部的 `_clear_rag_model_cache()` 保持不变。
- 检索路由和前端无需改动。

---

## 7. 编程模型与 API

### 7.1 对外 API

无新增 HTTP 接口，无请求/响应字段变更。

### 7.2 调用示例

入库保存后调用 `refresh_pipeline_cache(knowledge_name, pipeline)`；结构性删除后调用 `remove_pipeline_cache(knowledge_name)`；检索仍统一通过 `get_pipeline(knowledge_name)` 获取实例。

### 7.3 新增图谱变更路径的约定

1. 修改 `pipeline.graph` 后必须调用 `graph.save(graph_save_path)`。
2. 保存后建议处理缓存：写者实例仍可复用时调用 `refresh_pipeline_cache(knowledge_name, pipeline)`；图被清空或实例无法复用时调用 `remove_pipeline_cache(knowledge_name)`。即使遗漏，下一次 `get_pipeline` 也会通过指纹发现变化。
3. 只修改内存图而不保存的变更，对其他请求不可见，不应作为正式变更路径。

---

## 8. 编程手册

- **排查「检索结果像旧数据」**：先看后端日志是否有 `Pipeline cache invalidated`；若没有，确认图谱文件是否真的被保存（`mtime` 是否变化）。
- **确认重建生效**：重建日志会打印知识库名与新图的节点/边数量，可与 `data/dify_graph_<kb>.json` 对照。
- **性能观测**：`get_pipeline` 的 stat 开销可忽略；若观察到频繁重建，说明有路径在反复保存图谱文件，应检查该路径是否做了无意义的 `save`。

---

## 9. 风险与迁移

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| `mtime` 精度不足 | 极端情况下漏判一次变更 | 同时比较 `size`、`inode`；后续可加内容哈希或版本号 |
| 建图写入过程中被检索读到半成品 | 解析失败或空图 | 现有入库/删除路径已有 `_ingest_lock`；检索侧读锁作为后续增强，本 RFC 不扩大范围 |
| 频繁重建导致检索抖动 | 延迟升高 | 只有图谱文件真正变化才重建；变更后首次请求重建是预期行为 |
| 多进程部署 | 各进程缓存独立，指纹可感知文件变化但仍各自重建 | 单进程部署下无问题；多副本场景另立方案 |
| 误以为要保证构建中可检索 | 方案预期被误解 | 已在 1.4 与 2.2 明确：构建中空结果属预期，只保证完成后收敛 |
| 单用户顺序操作未触发，误判方案无效 | 无法在简单流程复现 | 验证需构造「建图中清缓存 + 并发读」时序，测试计划已覆盖 |
| 重建期间并发请求 | 重复加载图 | 每知识库重建锁 + double-check；全局锁只保护缓存字典 |
| 批量入库反复重建 | 每文件重建整图 Pipeline | 写者保存后 `refresh_pipeline_cache` 同步自身指纹 |
| 构造期间图谱被并发写入 | 「旧图 + 新指纹」永久陈旧 | 构造前后双采样，变化则重试；持续变化不入缓存 |
| 构造期间配置热更新清空缓存 | 旧配置实例重新写回 | 清空时递增代际，写回前校验，变化则重试 |

**迁移**：无数据迁移，无配置变更。升级后首次请求自动重建缓存；回滚只需恢复旧 `pipelines.py`。

---

## 10. 现有技术

- `GraphRAGPipeline._graph_cache_version()`：同一实例内按节点/边数量区分 rag_model 缓存。
- `GraphRAGPipeline._clear_rag_model_cache()`：图变更后清理实例内 rag_model。
- `remove_pipeline_cache` / `clear_pipeline_cache`：Demo 层已有显式失效原语。
- 本方案复用上述机制，不引入新的存储或依赖。

---

## 11. 未解决问题

1. 图文件写入的原子性（临时文件 + `os.replace`）是否需要在 SDK 层统一改造，避免检索读到半成品。
2. 多进程/多副本部署下的缓存一致性策略。
3. 是否需要在 `get_pipeline` 中增加内容哈希作为指纹的最终兜底。

以上问题不影响本 RFC 在单进程演示环境的落地，评审通过前需确认是否纳入本次范围。

---

## 12. 测试计划

| 层级 | 用例 |
| --- | --- |
| 单元测试 | 临时目录创建图文件 → `get_pipeline` → 修改文件 → 再次 `get_pipeline` 返回不同实例；未修改时返回同一实例 |
| 单元测试 | 删除图文件后 `get_pipeline` 重建为空图实例 |
| 单元测试 | `init_global_pipeline` 抛异常时缓存不残留 |
| 单元测试 | 并发请求同一知识库只构造一次；不同知识库的重建互不阻塞 |
| 单元测试 | 构造期间图谱变化：第一次构造被重试用第二次结果入缓存；持续变化时不入缓存 |
| 单元测试 | 首次构造期间清空缓存：重试并缓存新实例，旧配置实例不得写回 |
| 单元测试 | `refresh_pipeline_cache` 在缓存仍为写者实例时只刷新指纹；被其他实例替换时移除 |
| 单元测试 | 入库路径使用 `refresh_pipeline_cache`；删除路径的失效位于向量重建之后且由 `finally` 保证 |
| 集成测试 | mock `build_graph` 保存图 → 先调用 `get_file_subgraph` 预热缓存 → 再 `get_pipeline`，断言新实例边数正确 |
| 回归测试 | `delete_file` / `delete_subgraph` / `merge_subgraphs` 后检索不再命中已删除内容 |
| 手工验证 | 演示环境复现「建图中并发访问子图谱 → 建图完成后检索」，确认不再 0 召回 |

---

## 13. 参考资料

- `jianghuai_app/pipelines.py`
- `jianghuai_app/ingestion_service.py`
- `jianghuai_app/routes/deletion.py`
- `jianghuai_app/routes/graph_management.py`
- `jianghuai_app/routes/knowledge_management.py`
- `mx_rag/graphrag/graphrag_pipeline.py`
- `mx_rag/graphrag/networkx_graph.py`

## 14. 术语表

| 术语 | 说明 |
| --- | --- |
| Pipeline | `GraphRAGPipeline` 实例，持有图、LLM、Embedding 与各类存储 |
| 图文件指纹 | `(st_mtime_ns, st_size, st_ino)`，用于判断图谱文件是否被改写 |
| 显式失效 | 调用 `remove_pipeline_cache` 立即移除缓存项 |
| rag_model 缓存 | `GraphRAGPipeline._rag_model_cache`，按检索参数与图规模缓存 `GraphRAGModel` |

## 15. 文档更新计划

- 本 RFC 评审通过后：更新 `docs/` 下相关部署/排障说明，补充「缓存失效」排障条目。
- 代码合入后：在 PR 描述中回填关联 Issue 与本 RFC 链接。
