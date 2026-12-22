<!--
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

RAGSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-->

# 文档入库真实片段与批次进度优化（RFC）

## 文档元信息

| 项目 | 内容 |
| --- | --- |
| **版本 (Version)** | v0.1 |
| **状态 (Status)** | Approved（2026-12-11 用户批准开始实现） |
| **作者 (Authors)** | liaoqiwang |
| **创建日期 (Created)** | 2026-12-11 |
| **更新日期 (Updated)** | 2026-12-11 |
| **关联 Issue** | [#150](https://gitcode.com/Ascend/RAGSDK/issues/150) |
| **关联 PR** | [#229](https://gitcode.com/Ascend/RAGSDK/pull/229) |
| **目标分支** | `poc_release-v26.3.0_multimodal-rag` |
| **工作分支** | `fix/ingest-real-progress-events` |

## 摘要（Abstract）

长文档入库时，第二阶段进度会长期停在 2%，直到整个文件结束才跳变。后端只有文件级百分比，前端又只按完整文件数汇总，已有的阶段文字没有转化为工作进度。

本方案在真实工作完成点增加可选事件：文本向量按成功 embedding batch 上报，关系抽取按已结算片段上报，图向量按成功写入 batch 上报。应用层把事件映射为单调的文件内比例，前端再按各批次文件数加权。方案不按时间模拟增长，不解析日志或 tqdm，不改变入库结果、并行度、重试策略和 checkpoint 语义。

## 1. 背景与动机

### 1.1 现状与根因

- `jianghuai_app/ingest.py` 初始化 `percent=0.02`；`_progress_step()` 默认只更新阶段与消息，只有 `_progress_file_done()` 按文件数推进。
- `jianghuai_app/ingestion_service.py` 的文本向量、关系抽取、建图阶段调用均未提供阶段内完成量。
- `web.py` 第二阶段只汇总 `completed_files / total_files`，忽略后端 `percent`，所以单文件完成前始终只有 2%。
- 实际长任务包含大量片段和 embedding batch，现有文件级粒度无法反映这些真实工作。

### 1.2 动机

让用户区分“任务正常运行”与“任务卡住”，同时给出可追溯的真实计数，而不是视觉上更平滑但没有工作依据的假进度。

## 2. 目标与非目标

### 2.1 目标

1. 单文件任务在文本向量、关系抽取、节点/三元组向量阶段展示真实百分比及 `已处理/总数`。
2. 成功和失败片段都在本轮实际结算时计数；失败文件仍按现有“已结束文件”口径统计。
3. 首轮和失败片段外层重试使用独立区间，百分比单调、不回退、不超过运行中上限。
4. 多文件、多批次按文件数加权；文件计数文案继续使用整数。
5. 保持现有接口返回结构、checkpoint 成功记录语义、多 TEI 并行和失败处理契约。

### 2.2 非目标

- 不优化抽取速度、embedding batch 大小、并发度或重试次数。
- 不改造第一阶段解析进度、任务持久化、多进程进度共享或 Pipeline 缓存。
- 不把图向量部分失败或最终剩余失败片段改成新的文件失败语义。
- 不展示剩余时间预测，不制造定时进度，不处理 PR #218。

## 3. 用例与质量要求

### 3.1 功能用例

| 编号 | 场景 | 期望 |
| --- | --- | --- |
| F1 | 单文件、多片段、多 embedding batch | 进度和阶段计数随真实完成事件增长，不再长期停留 2% |
| F2 | joint、standard、表格混合抽取 | 每个输入片段每轮 settled 恰好一次，成功回调仍只含成功记录 |
| F3 | 首轮存在失败片段并触发第二轮 | 第二轮只以 failed_docs 为总数，从预留区间继续，不回退 |
| F4 | 节点或三元组无新增向量 | 发送 `0/0`，该子阶段直接完成，不等待不存在的 batch |
| F5 | 多文件及连续多个前端批次 | 总进度按文件数加权，整数已处理数不受浮点进度影响 |
| F6 | 轮询 404、完成后 DELETE、warning/error | 使用最后快照；终态不被旧 running 快照覆盖 |
| F7 | 旧调用方、旧前端记录、无 progress_id | 默认行为及旧 mock 调用形式保持兼容 |

### 3.2 性能

新增工作仅为每片段或每 batch 的整数累计、字典更新和现有锁内短临界区；不增加模型请求、向量请求、文件读写或 `add_file()` 次数。多 TEI 网络 batch 继续并行，进度锁不覆盖网络调用。

### 3.3 安全与隐私

进度记录只新增阶段完成数和总数，不写入原文、关系记录、向量、模型凭据或文件内容。事件回调为进程内可选参数，不新增 HTTP endpoint、环境变量或三方依赖。

### 3.4 DFX

`/task_progress` 保留原字段并附加 `stage_completed/stage_total`，便于页面与测试使用同一事实来源。应用层 observer 异常只记录告警，不得把进度故障扩大为入库失败；SDK 原有回调异常传播不变。

## 4. 总体方案

### 4.1 三层事件与聚合

```text
TEI / MultiTEI 成功 batch
RelationExtractor 每片段 settled
GraphRAGPipeline 建图阶段与图向量成功 batch
                    ↓
ingestion_service 按首轮/重试区间映射文件内比例
                    ↓
ingest.py 在 RLock 内计算整个任务 percent
                    ↓
web.py 按批次 total_files 加权 effective_completed
```

### 4.2 单文件阶段区间

| 工作事件 | 文件内区间 |
| --- | --- |
| 文本向量 batch | 2%～10% |
| 首轮关系抽取 | 10%～55% |
| 首轮图谱保存/合并 | 55%～65% |
| 首轮节点向量 | 65%～70% |
| 首轮三元组向量 | 70%～75% |
| 失败片段重试抽取 | 75%～85% |
| 重试图谱保存/合并 | 85%～90% |
| 重试节点向量 | 90%～94% |
| 重试三元组向量 | 94%～98% |
| 文件及任务终态 | 沿用现有 98% / 100% 结算 |

阶段权重仅表示工作阶段，不是耗时或剩余时间预测。没有重试时直接越过预留区间；每阶段按 `completed/total` 在区间内推进，`0/0` 映射到该子阶段终点。

### 4.3 并发、失败与单调性

- 文本多 TEI 按实际完成的 `batch_len` 累计，不能用乱序 `batch_start` 作为完成数；局部锁只保护计数与快照更新。
- 全局候选值为 `(completed_files + file_fraction) / total_files`，在 `_TASK_PROGRESS_LOCK` 内与历史值取最大并封顶 0.98；总数为 0 时不除法。
- 失败 batch 不报完成。文本 embedding 异常仍使文件失败；图向量 add 失败仍保留当前部分成功与日志语义。
- 文件结束清空当前文件和阶段计数；最终仍有 failed_docs 时保持现有文件成功及 metrics 语义。

## 5. 备选技术选型对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| 定时器按时间递增 | 改动少、视觉平滑 | 与真实工作无关，可能长期 99% 或提前完成 | 不采用 |
| 解析日志/tqdm | 不改 SDK | 格式脆弱、重复计数、难覆盖失败和重试 | 不采用 |
| 仅按三个大阶段估算 | 改动较小 | 长抽取和向量阶段仍会卡住，计数不真实 | 不采用 |
| 复用 checkpoint 成功回调作为全部进度 | 改动较少 | 失败片段不计数，且会混淆持久化与观测语义 | 不采用 |
| 独立可选真实事件回调 | 成功失败均可观测，兼容旧调用方 | 需要透传少量事件参数 | **采用** |

## 6. 详细设计

### 6.1 功能与数据模型

`GET /task_progress/{id}` 的现有字段不变，只附加：

- `stage_completed`：当前阶段已结算片段数或已成功写入的文本/向量数。
- `stage_total`：当前阶段总数；未知或为空时使用 0，并由阶段状态区分。

前端新增内部 `effective_completed` 浮点汇总值，只用于进度条。现有 `completed_files` 始终是已结束文件整数，失败数和处理中数量不变。

### 6.2 编程模型与 API

```python
embed_documents(texts, batch_size=32, on_batch_complete=None)
# on_batch_complete(batch_start, batch_len, total_texts)

extractor.query(docs, on_document_complete=None, on_document_settled=None)
# on_document_settled()：每个片段本轮成功或失败后恰好一次

pipeline.build_graph(..., on_stage_progress=None)
# stage: relation_extraction / graph_materialized / node_vector / triple_vector
# completed, total：该阶段实际完成量与总量
```

所有参数均为尾部可选参数。未传 observer 或 `progress_id=None` 时保持旧调用形式，不强迫旧 fake/mock 接收新 keyword。`on_document_complete` 继续专供成功记录及 checkpoint，复用 checkpoint 的片段只形成进度基线，不重复 `checkpoint.add`。

### 6.3 调用示例

```python
def on_batch(start, batch_len, total):
    progress.add_completed(batch_len, total)

embeddings = embedding.embed_documents(
    texts, batch_size=8, on_batch_complete=on_batch,
)
```

应用层 observer 自捕获异常。SDK 不普遍吞掉 `on_document_complete` 异常，避免改变 checkpoint 持久化失败的处理方式。

### 6.4 编程手册与调用方迁移

现有 SDK 和页面调用方无需修改。需要细粒度进度的调用方可选传入回调；回调应快速、幂等地处理累计值，多 TEI 场景不得按 batch 起点推断完成数。无新增配置、命令或数据迁移。

## 7. 风险与迁移

| 风险 | 控制 |
| --- | --- |
| 多线程乱序导致进度回退 | 按 batch_len 原子累计，全局 percent 取历史最大值 |
| 重试重复计数或超过 100% | 两轮独立分母与固定区间，运行中 cap 0.98 |
| checkpoint 重复写入 | settled 与成功回调分离，复用只上报基线 |
| 旧 mock 签名不兼容 | 无 observer 时保留原调用形式 |
| 进度异常影响业务 | 仅应用层 observer 捕获并记录 |
| 终态仍显示 running | 最终响应状态覆盖旧快照，同轮汇总使用终态快照 |
| PR 超过 1000 行 | 复用测试 helper，控制 RFC 和 fixture 重复，最终检查 numstat |

无需数据迁移；回退代码后，新增进度字段自然消失，旧前端忽略未知字段。

## 8. 现有技术与复用点

- 复用 `TEIEmbedding` 和 `MultiTEIEmbedding` 已有 batch 循环与结果校验。
- 复用 `LLMRelationExtractor` 的 future 收集线程，不在 worker 中新增并发回调。
- 复用 `_sync_vector_store_incremental()` 的 batch 循环和 manifest 增量逻辑。
- 复用 `_TASK_PROGRESS_LOCK`、现有轮询、`last_progress`、DELETE 和清理生命周期。
- 复用现有 AST 抽取、轻量 fake、`patch.dict` 和 mock HTTP 测试模式。

## 9. 未解决问题

RFC 通过前已确认：

1. 目标分支为 `poc_release-v26.3.0_multimodal-rag`，不包含其他修复分支提交。
2. 采用独立 settled 回调，失败片段也在实际结算时计数，而非 query 返回后统一补记。
3. 首轮预留重试区间，不根据未来是否重试动态倒退。
4. 第二阶段浮点量不进入文件计数文案，第一阶段解析进度不变。

无阻塞实现的未解决问题。

## 10. 验证计划

- TEI：非整除 batch、失败响应、无回调；MultiTEI 乱序完成与累计计数。
- 抽取：joint、standard、table+prose 的成功/失败 settled 次数及原成功回调语义。
- Pipeline：无 observer 旧调用、checkpoint 基线、建图事件、向量空增量和 add 失败。
- 应用层：单文件增长、多文件公式、重试单调、并发 batch、observer 异常隔离。
- 前端：多批次加权、旧记录回退、404/DELETE 快照、error 终态、整数文案。
- 端到端：用 Chrome DevTools MCP 提交单文件和多文件任务，检查轮询、页面、控制台及 `/confirm_ingest` 响应兼容性。

## 11. 参考资料、术语与文档更新

- 关联 Issue：[#150](https://gitcode.com/Ascend/RAGSDK/issues/150)；关联 PR 创建后回填。
- `settled`：一个片段在本轮抽取中已得到最终成功或失败结果，不代表一定成功。
- `effective_completed`：前端只用于进度条的浮点有效完成量，不是实际文件完成数。
- 本 RFC 随实现 PR 提交；无需额外用户配置文档，PR 验证段记录实际测试命令和结果。
