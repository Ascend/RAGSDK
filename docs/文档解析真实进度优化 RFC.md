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

# 文档解析真实进度优化（第二阶段，RFC）

## 文档元信息

| 项目 | 内容 |
| --- | --- |
| **版本 (Version)** | v0.1 |
| **状态 (Status)** | Approved（2026-12-11 用户批准开始实现） |
| **作者 (Authors)** | liaoqiwang |
| **创建日期 (Created)** | 2026-12-11 |
| **更新日期 (Updated)** | 2026-12-11 |
| **关联 Issue** | [#153](https://gitcode.com/Ascend/RAGSDK/issues/153) |
| **关联 PR** | [#232](https://gitcode.com/Ascend/RAGSDK/pull/232) |
| **目标分支** | `poc_release-v26.3.0_multimodal-rag` |
| **工作分支** | `fix/parse-real-progress-events` |

## 摘要（Abstract）

PR #229 已用真实片段、batch 和向量事件修复第二阶段入库进度，但第一阶段解析仍长期停在 2%。实测含 46 张图片的 PDF：MinerU 约 30 秒、图片描述数分钟，期间 `/task_progress` 始终为 `stage=保存文件`、`percent=0.02`，直到文件解析完成才跳变。

本方案在解析链路真实完成点增加可选事件：MinerU 提交、轮询状态与完成/失败，图片描述逐图完成，以及文件结算。应用层按文件内分数聚合并原子维护单调百分比。方案不按时间模拟增长、不解析日志、不伪造 MinerU 数值进度，不修改前端，不依赖 PR #229。

## 1. 背景与根因

- `jianghuai_app/ingest.py::_progress_init` 固定 `percent=0.02`；解析阶段各 `_progress_step` 只更新阶段和文案。
- `mx_rag/graphrag/multimodal/parser.py::_parse_one_file` 轮询只读取 `status/error`，没有可上报事件；代码中不存在可复用的数值进度字段。
- `_process_mineru_batch_to_markdown_stream` 要等 MinerU 下载、caption、合并、复制全部结束才 yield 一个文件，因此 MinerU 完成后也无法先进入下一阶段。
- `ImageCaptioner.caption` 默认 `batch_size` 为 64，46 张图片只有 1 批；只在 batch 级统计仍会一次跳变。
- `web.py::_render_parse_progress` 直接信任后端 `percent`，因此只能显示 0.02。

## 2. 目标与非目标

### 2.1 目标

1. MinerU 提交、等待、完成/失败展示真实阶段和已等待时间，不伪造文件内百分比。
2. 图片描述按实际完成图片数推进，显示轮次与计数。
3. 单文件、多文件和并发解析下百分比单调、不回退；文件计数保持整数语义。
4. 无 `progress_id`、旧调用方和旧 mock 行为完全不变。
5. 不修改 `web.py`，不与 PR #229 的文件和提交产生依赖。

### 2.2 非目标

- 不覆盖 MinerU batch 失败后的 fallback、压缩包内文件、独立图片、音频 ASR 和长视频的细粒度进度。
- 不改造文本切分和向量阶段（属 #229）。
- 不优化解析速度、并发度、caption batch 大小或模型参数。
- 不展示剩余时间预测。

## 3. 用例

| 编号 | 场景 | 期望 |
| --- | --- | --- |
| F1 | 单文件 PDF，多图 caption | 阶段依次为保存、MinerU、图片描述、切分；百分比持续增长 |
| F2 | MinerU 长时间等待 | 显示已等待秒数，百分比不伪造增长 |
| F3 | 多文件并发、乱序完成 | 总进度按文件加权，任意顺序不回退 |
| F4 | 无图片或 VLM 失败 | 直接进入切分，文件仍按既有语义成功/失败 |
| F5 | session/manual/auto 三种模式 | 解析区间分别为 2%–98%、2%–98%、2%–5% |
| F6 | 无 progress_id、旧 mock | 不传新回调，结果与现状一致 |

## 4. 总体方案

```text
DocumentParser 提交/轮询/失败事件
ImageCaptioner 逐图完成事件
            ↓
_process_mineru_batch_to_markdown_stream 附加文件上下文
            ↓
ParseProgressTracker 维护文件内分数与任务级百分比
            ↓
/_task_progress 现有 percent/stage/current_file/message 字段
```

### 4.1 文件内分数

| 真实事件 | 文件内分数 |
| --- | --- |
| MinerU 提交 | 0.05 |
| MinerU 完成 | 0.50 |
| 图片描述开始 | 0.55 |
| 图片描述逐图完成 | 0.55 + 0.35 × done/total |
| 图片描述结束 | 0.90 |
| 文件结算（成功/失败/跳过） | 1.0 |

### 4.2 任务级百分比

```text
active: {file_path: fraction}
finished: set(file_key)
units = len(finished) + sum(active.values())
candidate = low + (high - low) * min(units, total_files) / total_files
percent = min(max(记录当前值, candidate), 0.99)
```

- `total_files` 每次事件实时读取（压缩包会动态增加），为 0 时不更新、不除零。
- session/manual：`low=0.02, high=0.98`；auto：`low=0.02, high=0.05`，为 #229 的第二阶段区间预留。
- 百分比在 `_TASK_PROGRESS_LOCK` 内原子更新并取历史最大值，与 `_progress_file_done` 并发时不回退。
- 记录已处于 `complete/error` 时忽略迟到事件。

## 5. 编程模型

```python
DocumentParser(config, on_event=None)
# on_event({"type": "mineru_submitted|mineru_status|mineru_failed",
#           "input_file": str, "task_id": str, "elapsed": float, "error": str})

ImageCaptioner(config, on_progress=None)
# on_progress(done, total, round_index, round_total)

VLMInferenceEngine(config, on_item_complete=None)
# on_item_complete()：每张图片完成后恰好一次
```

- 全部为构造器尾部可选参数；未传入时保持旧构造和调用形式。
- SDK 内对回调异常捕获并记录，进度回调不得导致解析失败。
- 回调只做内存字典更新，不执行 I/O、不 await、不访问事件循环，可在 MinerU 工作线程和 producer 线程中安全调用。
- 计数文案放在 `message`（如 `生成图片描述：a.pdf（第 1/2 轮，23/46）`），不放入 `stage`，避免前端追加文件计数后重复。
- `current_file` 仅保存文件 basename，完整路径只作为内部聚合键，避免 `/task_progress` 暴露服务器目录。
- `caption_done` 使用 `status=success|skipped|failed` 区分正常完成、探测失败跳过和推理异常；跳过与异常仍结算文件内进度，但不展示「完成」文案。

## 6. 备选方案

| 方案 | 结论 |
| --- | --- |
| 前端按时间或 CSS 动画模拟 | 不采用，与真实工作无关 |
| 解析日志/tqdm | 不采用，格式脆弱且并发难聚合 |
| 仅按文件完成数 | 不采用，单文件仍长期不动 |
| MinerU API 数值进度 | 当前代码无证据，不采用；仅上报真实状态 |
| 构造器注入可选回调 + 应用层聚合 | **采用** |

## 7. 风险与兼容

| 风险 | 控制 |
| --- | --- |
| 并发写入导致回退 | 锁内原子取 max |
| 压缩包改变分母 | 实时读取 total，分子 clamp，百分比单调 |
| 重复/迟到事件 | active 赋值幂等，finished 去重，终态忽略 |
| 旧 mock 不接受新参数 | 无 progress_id 时不传任何新参数 |
| fallback 期间无细粒度事件 | 停留最后事件值，文件结算时推进，文档中说明 |
| 回调异常影响解析 | SDK 和应用层均自捕获 |

无需数据迁移；新增字段为零，回退代码后行为恢复。

## 8. 验证计划

- 单文件事件序列单调并落在区间；多文件乱序、重复事件幂等；`total=0`；auto/manual/session 区间；外部进度抬高后不回退；回调异常隔离；终态忽略迟到事件。
- MinerU 成功/失败事件顺序；不传回调结果不变；回调抛异常不影响解析。
- 单轮/多轮 caption 回调次数；probe 计数；首轮失败发送 `skipped` 结束事件，推理异常发送 `failed` 结束事件。
- 浏览器上传含图片 PDF，核对阶段、计数、百分比和终态；回归 #229 第二阶段进度。

## 9. 参考资料

- 关联 Issue：[#153](https://gitcode.com/Ascend/RAGSDK/issues/153)
- 第一阶段相关代码：`jianghuai_app/routes/upload.py`、`jianghuai_app/multimodal_processing.py`、`mx_rag/graphrag/multimodal/parser.py`、`captioner.py`、`vlm_inference.py`。
- 第二阶段 RFC：`docs/文档入库真实进度优化 RFC.md`（#229，独立 PR，不构成依赖）。
