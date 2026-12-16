# 检索与图谱抽取失败显式降级及部分失败告警（RFC）

## 文档元信息

| 项目 | 内容 |
| --- | --- |
| **标题** | 检索与图谱抽取失败显式降级及部分失败告警 |
| **版本 (Version)** | v0.2 |
| **状态 (Status)** | Approved（v0.1 于 2026-12-07 评审通过；v0.2 整合方案于 2026-12-09 确认） |
| **作者 (Authors)** | liaoqiwang |
| **创建日期 (Created)** | 2026-12-07 |
| **更新日期 (Updated)** | 2026-12-09 |
| **关联 Issue** | [#140](https://gitcode.com/Ascend/RAGSDK/issues/140)；[#147](https://gitcode.com/Ascend/RAGSDK/issues/147) |
| **关联 PR** | [#217](https://gitcode.com/Ascend/RAGSDK/pull/217)（独立整合并取代 [#213](https://gitcode.com/Ascend/RAGSDK/pull/213)） |
| **目标分支** | `fix/graph-partial-extraction-warning` |

---

## 摘要（Abstract）

图谱入库的阶段告警函数 `_graph_build_warning()` 目前只覆盖两种极端情况：

1. 关系抽取全部失败（`remaining_failed >= input_chunks`）；
2. 最终图中 0 条边。

当只有部分片段抽取失败时（例如 31 个片段失败 12 个，剩余 19 个成功建图），函数返回 `None`，前端展示「入库完成」，用户无法感知图谱不完整。本方案增加部分失败分支，返回包含失败数、成功数与截断次数的告警，并通过 `graph_warning` 透出链路让前端展示为部分成功。

v0.2 将原前置 PR #213 的检索与图谱降级能力整合到同一独立 PR：Reranker 未配置时按召回顺序降级；结构化 LLM 输出截断时显式终止无效重试；普通问答保持原有 `......` 截断标记，避免隐式破坏返回契约。

---

## 1. 背景与动机

### 1.1 现状

`jianghuai_app/ingestion_service.py::_graph_build_warning()`：

```python
if remaining_failed >= input_chunks:
    return "知识图谱关系抽取全部失败..."
if int(graph_metrics.get("final_graph_edge_count") or 0) == 0:
    return "知识图谱未抽取到任何关系..."
return None
```

部分失败时：

- `metrics["remaining_failed_chunk_count"]` 记录了失败数；
- 图谱仍有边，检索接口可用；
- 但告警为 `None`，`info` 为 `upload file:xxx successfully`；
- 前端只显示成功，用户不会意识到部分内容没有进入图谱。

### 1.2 触发条件

| 条件 | 示例 |
| --- | --- |
| LLM 对部分片段返回空 content / 超时 / 解析失败 | 31 个片段中 12 个失败 |
| 首次抽取失败、重试后仍失败 | `remaining_failed_chunk_count=12` |
| 部分失败但最终边数大于 0 | `final_graph_edge_count=2500` |

### 1.3 动机

- **避免静默降级**：图谱不完整会直接影响召回率，但接口仍返回成功，属于「成功但质量下降」的静默故障。
- **可定位**：告警需要给出失败比例、截断次数，帮助用户判断是 `max_tokens`、Prompt 还是模型服务问题。
- **低成本**：现有 `graph_warning` 已能从后端透出到前端「部分成功」提示，只需补齐判定分支。

---

## 2. 目标与非目标

### 2.1 目标

1. `0 < remaining_failed < input_chunks` 时返回可读告警。
2. 告警包含：失败片段数 / 输入片段数、成功片段数、LLM 截断次数（若有）、处理建议。
3. 保留现有「全部失败」「0 条边」分支的优先级与文案。
4. 前端 `web.py` 现有 `graph_partial` 展示逻辑无需修改即可显示新告警。
5. 扩展 `tests/python/graphrag/test_graph_build_warning.py` 覆盖部分失败场景。

### 2.2 非目标

1. 自动调整 `max_tokens` 或改变图谱构建的首次 + 重试一次策略。
2. 图谱质量评估或失败片段的自动补偿。
3. 修改 `/upload` 或入库接口的响应结构。
4. 将部分失败标记为整个文件入库失败。

---

## 3. 用例

### 3.1 功能用例

| 编号 | 场景 | 期望 |
| --- | --- | --- |
| F1 | 31 个片段，重试后仍失败 12 个，图有边 | 返回部分失败告警，包含 `12/31` |
| F2 | 31 个片段全部失败 | 仍返回「全部失败」文案，不被部分失败分支覆盖 |
| F3 | 31 个片段，0 失败，图有边 | 返回 `None` |
| F4 | 31 个片段，0 失败，图 0 边 | 仍返回「未抽取到任何关系」 |
| F5 | 部分失败且发生 LLM 截断 | 告警包含截断次数 |
| F6 | 首次失败 12 个，重试成功 0 个 | 告警按最终失败数计算 |
| F7 | 首次失败 12 个，重试成功 10 个 | 告警按最终失败数 2 计算 |

### 3.2 性能用例

- 纯字符串计算，无额外 I/O 或模型调用，开销可忽略。

### 3.3 安全与隐私

- 告警只包含数量与模型参数提示，不输出文档内容、Prompt 或密钥。

### 3.4 DFX（可观测性）

- `metrics["graph_warning"]` 继续写入，`logger.warning` 继续输出。
- 前端「部分成功」列表继续通过 `metrics.graph_warning` 识别。
- 建议在指标中补充 `graph_failed_ratio`（可选，非必需）。

---

## 4. 总体方案

### 4.1 判定顺序

```text
input_chunks <= 0                      → None
remaining_failed >= input_chunks       → 全部失败告警
final_graph_edge_count == 0            → 0 条边告警
remaining_failed > 0                   → 部分失败告警（新增）
其他                                    → None
```

`final_graph_edge_count` 取重试后图谱的最终状态：`retry_metrics` 存在该字段时优先使用，缺失时回退首轮 `graph_metrics`。否则「首轮 0 边、重试后已有边」会被误报为 0 条边。

保持「全部失败」「0 条边」优先，避免部分失败文案掩盖更严重的问题。

### 4.2 告警文案

```text
知识图谱关系抽取部分失败（12/31 个片段，成功 19 个，其中 98 次 LLM 调用因 max_tokens 截断）；
图谱已构建但不完整，可能影响检索召回；请检查 LLM max_tokens、抽取 Prompt 与模型服务，
必要时重新入库
```

没有截断时省略截断子句。

### 4.3 函数签名

保持向后兼容：

```python
def _graph_build_warning(
    graph_metrics: dict,
    remaining_failed: int,
    retry_metrics: Optional[dict] = None,
) -> Optional[str]:
```

- `graph_metrics`：首次 `build_graph` 的 `perf_metrics`。
- `remaining_failed`：重试后的最终失败数。
- `retry_metrics`：可选，重试阶段的 `perf_metrics`；用于累计截断次数，并提供重试后的 `final_graph_edge_count`。

调用点：

```python
graph_warning = _graph_build_warning(
    metrics.get("graph_build") or {},
    metrics["remaining_failed_chunk_count"],
    metrics.get("retry_graph_build"),
)
```

### 4.4 截断次数计算

```python
truncated = 0
for m in (graph_metrics, retry_metrics):
    extraction = (m or {}).get("relation_extraction") or {}
    truncated += int(extraction.get("primary_llm_truncated_responses") or 0)
```

- 首次与重试的截断次数分别统计，相加后展示。
- 若某次没有该字段，按 0 处理。

### 4.5 截断异常的触发方式

`mx_rag/llm/text2text.py::chat()` 仅在显式传入 `raise_on_truncation=True` 时抛出
`LLMResponseTruncatedError`；`response_format` 不再隐式开启该行为。`relation_extraction.py`
的抽取调用始终传入该开关，因此结构化抽取仍会在截断时失败并计入
`primary_llm_truncated_responses`。内部 `_call_llm_with_retry()` 以 `None` 表示不可重试的截断，
`extract_info_retry()` 和 joint 抽取收到该状态后立即终止，不再进入外层重试或 legacy 降级。

普通问答未开启该开关时继续返回已生成的部分内容，并保留既有 `......` 尾部标记；
非流式和流式接口均保持该行为，调用方仍可识别截断结果。

### 4.6 前端展示

`web.py` 将包含 `graph_warning` 的文件归入「部分成功」，并使用「图谱构建不完整」作为统一摘要，
具体告警保留全部失败、0 条边或部分失败的原始原因和处理建议。

---

## 5. 备选技术选型对比

| 方案 | 做法 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- | --- |
| A. 任何失败都告警 | `remaining_failed > 0` 即返回 | 不漏报，实现简单 | 大语料下单片段失败也会提示，可能显得嘈杂 | **推荐** |
| B. 失败比例阈值 | 超过 10% 才告警 | 减少提示噪音 | 小语料少量失败仍会静默；阈值需配置 | 不采用 |
| C. 仅记录日志不提示用户 | 后端 logger.warning | 无 UI 噪音 | 用户不可见，仍属静默 | 不采用 |
| D. 部分失败直接标记入库失败 | 返回 error_info | 强提示 | 文本向量与部分图谱已入库，标记失败会导致重复处理与状态不一致 | 不采用 |

选择 **A**：图谱不完整属于需要用户知晓的质量问题，任何失败都应可见；若后续出现噪音问题，可通过环境变量增加阈值，不改变本 RFC 的默认行为。

---

## 6. 详细设计

### 6.1 输入指标

| 字段 | 来源 | 用途 |
| --- | --- | --- |
| `input_chunk_count` | `build_graph` 开始时写入 | 分母 |
| `relation_extraction.primary_llm_truncated_responses` | 抽取器指标 | 截断次数 |
| `final_graph_edge_count` | 建图结束指标 | 0 边判断（重试指标存在时优先） |
| `retry_graph_build.final_graph_edge_count` | 重试阶段 `perf_metrics` | 重试后的 0 边判断 |
| `remaining_failed_chunk_count` | 重试后的 `len(failed_docs)` | 最终失败数 |
| `retry_graph_build` | 重试阶段 `perf_metrics` | 重试截断次数 |

### 6.2 边界

| 情况 | 行为 |
| --- | --- |
| `input_chunk_count` 缺失或为 0 | 返回 `None`，不产生误导性比例 |
| `remaining_failed` 大于 `input_chunks`（异常数据） | 走「全部失败」分支，文案按实际值展示 |
| `retry_metrics` 为 `None` | 只统计首次截断 |
| `retry_metrics` 缺少 `final_graph_edge_count` | 回退首轮 `graph_metrics` 的边数 |
| 首轮 0 边、重试后有边 | 使用重试边数，不误报 0 条边 |
| 图谱 0 边且部分失败 | 走「0 条边」分支，提示更严重的问题 |

### 6.3 数据模型

不新增持久化字段。`metrics["graph_warning"]` 已随入库结果返回并写入日志。

### 6.4 日志示例

```text
[WARNING] [xxx.pdf] 知识图谱关系抽取部分失败（12/31 个片段，成功 19 个，其中 98 次 LLM 调用因 max_tokens 截断）；...
```

---

## 7. 编程模型与 API

### 7.1 对外 API

入库接口不新增响应字段，`info` 会追加可读告警，`metrics.graph_warning` 透出具体原因。
`Text2TextLLM.chat()` 与 `chat_streamly()` 新增可选参数 `raise_on_truncation=False`，
默认保持原有返回字符串和 `......` 截断标记；显式开启后抛出新增的
`LLMResponseTruncatedError`，该异常由 `mx_rag.llm` 导出。

### 7.2 调用示例

```python
graph_warning = _graph_build_warning(
    metrics.get("graph_build") or {},
    metrics["remaining_failed_chunk_count"],
    metrics.get("retry_graph_build"),
)
if graph_warning:
    metrics["graph_warning"] = graph_warning
    logger.warning(f"[{filename}] {graph_warning}")
```

### 7.3 编程约定

- 新增更严重的判定分支时必须放在部分失败分支之前。
- 告警文案必须包含可操作建议（`max_tokens` / Prompt / 模型服务 / 重新入库）。

---

## 8. 编程手册

- **判断是否部分失败**：查看入库日志 `remaining_failed_chunk_count` 与 `graph_warning`。
- **确认前端展示**：上传结果中该文件应出现在「部分成功」提示列表，并附带告警文案。
- **处理建议**：先检查 `primary_llm_truncated_responses`；若大于 0，优先增大 `max_tokens`（推理模型建议 ≥ 8192，演示环境当前 32768），再重新入库。

---

## 9. 风险与迁移

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| 告警过多 | 用户忽略提示 | 文案明确失败比例；后续可增加阈值配置 |
| 重试指标缺失 | 截断次数偏少 | 仅作为提示信息，不影响主判定 |
| 前端把 `graph_warning` 当作失败 | 误报入库失败 | 现有前端逻辑将其归入「部分成功」，已确认 |
| 失败数统计口径变化 | 与旧日志不可比 | 保持 `remaining_failed_chunk_count` 语义不变，仅新增判定 |

**迁移**：无数据/配置迁移，回滚仅需恢复 `_graph_build_warning`。

---

## 10. 现有技术

- `_graph_build_warning()`：现有全部失败/0 边告警。
- `web.py::graph_partial`：前端部分成功提示。
- `tests/python/graphrag/test_graph_build_warning.py`：现有告警单测。
- 本方案扩展上述实现与测试。

---

## 11. 未解决问题

1. 是否需要为部分失败增加可配置阈值（如仅当失败比例超过 N% 才提示）。
2. 是否需要在知识库维度汇总「最近一次入库的图谱完整度」指标。
3. 失败片段已写入 `*_failed_chunks.jsonl`，是否提供一键重试入口（当前需重新入库）。

以上问题不影响本次告警补齐，评审时确认范围。

---

## 12. 测试计划

在 `tests/python/graphrag/test_graph_build_warning.py` 增加：

| 用例 | 断言 |
| --- | --- |
| 31 个片段失败 12 个，图有边 | 返回非空，包含 `12/31`、`19`、`max_tokens` |
| 部分失败 + 首次截断 98 次 | 告警包含 `98` |
| 首次截断 + 重试截断 | 告警包含两者之和 |
| 0 失败、有边 | 返回 `None` |
| 全部失败 | 仍包含「全部失败」 |
| 0 边 + 部分失败 | 仍包含「0 条边」 |
| 首轮 0 边、重试后有边 | 返回 `None`，不误报 |
| 重试后 0 边 | 仍包含「0 条边」 |
| 重试指标缺少边数 | 回退首轮边数判断 |
| `response_format` + 截断、未开 `raise_on_truncation` | 不抛异常，返回部分内容及 `......` 标记 |
| 非流式/流式普通问答截断 | 保留原有 `......` 尾部标记 |
| legacy 抽取截断 | 只调用 1 次，不进入内层或外层重试 |
| joint 抽取截断 | 只调用 1 次，不降级到 legacy |
| `input_chunk_count=0` | 返回 `None` |

集成验证：手工制造部分抽取失败（例如临时调小 `max_tokens`），确认前端显示「部分成功」且文案正确。

---

## 13. 参考资料

- `jianghuai_app/ingestion_service.py`
- `web.py`（`graph_partial` 展示逻辑）
- `tests/python/graphrag/test_graph_build_warning.py`
- `mx_rag/graphrag/graph_rag_model.py`
- `mx_rag/graphrag/graphrag_pipeline.py`

## 14. 术语表

| 术语 | 说明 |
| --- | --- |
| 部分失败 | 关系抽取有成功片段也有失败片段，最终图谱非空 |
| `remaining_failed_chunk_count` | 首次 + 重试后仍失败的片段数 |
| `primary_llm_truncated_responses` | 主 LLM 因 `max_tokens` 截断返回空的次数 |
| `graph_warning` | 入库 metrics 中的图谱告警字段，前端据此展示部分成功 |

## 15. 文档更新计划

- 合入后更新图谱入库排障说明，补充「部分失败」判定与处理建议。
- PR 描述中回填关联 Issue 与本 RFC 链接。
