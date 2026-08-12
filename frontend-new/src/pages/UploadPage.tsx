import { useRef, useState } from 'react';
import {
  Upload,
  Button,
  message,
  Modal,
  List,
  Tag,
  Progress,
  Alert,
  Space,
  Checkbox,
  Empty,
  Collapse,
} from 'antd';
import { InboxOutlined, CloudUploadOutlined, ReloadOutlined } from '@ant-design/icons';
import type { UploadFile } from 'antd';
import { useApp } from '../context/AppContext';
import {
  asyncUpload,
  asyncUploadStatus,
  type AsyncUploadFileStatus,
  type AsyncUploadStatus,
  uploadFile,
  checkFilesExist,
  confirmIngest,
  cancelIngest,
  chunkInit,
  chunkUpload,
  chunkMerge,
  errMsg,
  type CheckFileResult,
} from '../api/client';
import MarkdownContent from '../components/MarkdownContent';

const { Dragger } = Upload;

// 分片大小：超过该阈值的文件走分片上传，否则直接整传
const CHUNK_SIZE = 8 * 1024 * 1024; // 8MB

// 由 文件名+大小 生成确定性且文件系统安全的 upload_id（支持跨刷新断点续传）
const uploadIdFor = (file: File) => btoa(encodeURIComponent(`${file.name}\u0000${file.size}`));

interface QueueItem {
  id: string;
  name: string;
  size: number;
  status: 'pending' | 'uploading' | 'success' | 'error' | 'skipped';
  percent: number;
  error?: string;
  file: File;
}

interface ManualFile {
  filename: string;
  info?: string;
  error_info?: string;
  skipped?: boolean;
  chunks?: { page_content: string; metadata?: Record<string, unknown> }[];
}

interface ManualResult {
  task_id: string;
  info: string;
  files: ManualFile[];
}

let uid = 0;

export default function UploadPage() {
  const { knowledgeName } = useApp();
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [dupModal, setDupModal] = useState<{ list: { name: string; dup: boolean }[] } | null>(null);
  const [forceNames, setForceNames] = useState<Record<string, boolean>>({});
  const [manualResult, setManualResult] = useState<ManualResult | null>(null);
  const [manualSelected, setManualSelected] = useState<string[]>([]);
  const queueRef = useRef<QueueItem[]>([]);

  const getRealFiles = (): File[] =>
    fileList.flatMap((f) => (f.originFileObj ? [f.originFileObj as File] : []));

  const setQ = (value: QueueItem[] | ((prev: QueueItem[]) => QueueItem[])) => {
    setQueue((prev) => {
      const next = typeof value === 'function' ? (value as (p: QueueItem[]) => QueueItem[])(prev) : value;
      queueRef.current = next;
      return next;
    });
  };

  const patchItem = (id: string, patch: Partial<QueueItem>) => {
    setQ((prev) => prev.map((it) => (it.id === id ? { ...it, ...patch } : it)));
  };

  const startUpload = async () => {
    const realFiles = getRealFiles();
    if (!realFiles.length) {
      message.warning('请先选择文件');
      return;
    }

    // 1. 重复文件检测
    setUploading(true);
    let duplicates: { name: string; dup: boolean }[] = [];
    try {
      const res = await checkFilesExist(
        knowledgeName,
        realFiles.map((f) => ({ filename: f.name, size: f.size })),
      );
      const map = new Map(res.files.map((f: CheckFileResult) => [f.filename, f.is_duplicate]));
      duplicates = realFiles.map((f) => ({ name: f.name, dup: !!map.get(f.name) }));
    } catch (e) {
      message.warning(`重复检测失败（继续上传）：${errMsg(e)}`);
      duplicates = realFiles.map((f) => ({ name: f.name, dup: false }));
    }
    if (duplicates.some((d) => d.dup)) {
      setDupModal({ list: duplicates });
      setForceNames(Object.fromEntries(duplicates.filter((d) => d.dup).map((d) => [d.name, true])));
      setUploading(false);
      return;
    }
    await doUpload(realFiles, []);
    setUploading(false);
  };

  // 分片上传单文件：断点续传 + 秒传；后端不支持 /chunk 时自动回退整传
  const chunkedUploadOne = async (
    file: File,
    mode: 'auto' | 'manual',
    force: string[],
    onProgress?: (percent: number, loaded: number, total: number) => void,
  ) => {
    const uploadId = uploadIdFor(file);
    const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
    const init = await chunkInit(uploadId, file.name, file.size, totalChunks);

    if (!init.instant) {
      const done = new Set<number>(init.uploaded || []);
      let uploadedBytes = 0;
      for (let i = 0; i < totalChunks; i++) {
        const start = i * CHUNK_SIZE;
        const chunkBytes = Math.min(CHUNK_SIZE, file.size - start);
        if (done.has(i)) {
          uploadedBytes += chunkBytes;
          continue;
        }
        const blob = file.slice(start, start + chunkBytes);
        await chunkUpload(uploadId, i, blob, (p) => {
          const loaded = uploadedBytes + (p / 100) * chunkBytes;
          onProgress?.(Math.round((loaded / file.size) * 100), loaded, file.size);
        });
        uploadedBytes += chunkBytes;
      }
    }

    return chunkMerge({
      upload_id: uploadId,
      filename: file.name,
      size: file.size,
      total_chunks: totalChunks,
      knowledge_name: knowledgeName,
      force_reprocess: force,
      ingest_mode: mode,
    });
  };

  // 统一入口：大文件走分片（后端无 /chunk 时回退整传），小文件直接整传
  const uploadOne = async (
    file: File,
    mode: 'auto' | 'manual',
    force: string[],
    onProgress?: (percent: number, loaded: number, total: number) => void,
  ) => {
    if (file.size > CHUNK_SIZE) {
      try {
        return await chunkedUploadOne(file, mode, force, onProgress);
      } catch {
        // 后端尚未启用 /chunk 端点，回退到原 /upload_file（保持功能可用）
        return await uploadFile([file], knowledgeName, mode, force, onProgress);
      }
    }
    return await uploadFile([file], knowledgeName, mode, force, onProgress);
  };

  // 轮询后台异步任务，直至完成或出错。后台解析/入库期间浏览器连接已释放，
  // 避免跨 VPN 长时间占用活跃连接被隧道重置（Socket error 10053）。
  const pollUntilDone = async (
    taskId: string,
    onFiles?: (files: AsyncUploadFileStatus[]) => void,
  ): Promise<AsyncUploadStatus> => {
    const poll = async () => {
      const st = await asyncUploadStatus(taskId);
      onFiles?.(st.files);
      if (st.status === 'done') return st;
      if (st.status === 'error') throw new Error(st.error || '后台处理失败');
      await new Promise((r) => setTimeout(r, 2500));
      return poll();
    };
    return poll();
  };

  const doUpload = async (realFiles: File[], force: string[]) => {
    const items: QueueItem[] = realFiles.map((f) => ({
      id: `q${++uid}`,
      name: f.name,
      size: f.size,
      status: 'pending',
      percent: 0,
      file: f,
    }));
    setQ(items);

    // 与原 Streamlit 行为一致：>5 个文件自动入库，≤5 个先预览切分片段再逐文件确认入库
    const mode: 'auto' | 'manual' = realFiles.length > 5 ? 'auto' : 'manual';

    // 上传阶段：一次 POST 全部文件，秒级返回 task_id；解析/入库在后台执行
    let taskId: string;
    try {
      items.forEach((it) => patchItem(it.id, { status: 'uploading', percent: 2 }));
      taskId = await asyncUpload(
        realFiles,
        knowledgeName,
        mode,
        force,
        (percent) => items.forEach((it) => patchItem(it.id, { percent })),
      );
    } catch (e) {
      items.forEach((it) => patchItem(it.id, { status: 'error', error: errMsg(e) }));
      message.error(`上传失败：${errMsg(e)}`);
      return;
    }

    try {
      // 解析/入库在后台执行，前端轮询进度
      const st = await pollUntilDone(taskId, (files) => {
        files.forEach((f) => {
          const it = queueRef.current.find((q) => q.name === f.filename);
          if (it && it.status !== 'error') {
            if (f.status === 'error') {
              patchItem(it.id, { status: 'error', error: f.error_info || '解析失败' });
            } else if (f.status === 'parsed') {
              patchItem(it.id, { percent: 90 });
            }
          }
        });
      });

      // 终态：标记各文件成功/失败
      st.files.forEach((f) => {
        const it = queueRef.current.find((q) => q.name === f.filename);
        if (it && f.status === 'error' && it.status !== 'error') {
          patchItem(it.id, { status: 'error', error: f.error_info || '解析失败' });
        }
      });

      if (mode === 'manual') {
        const res = st.result;
        if (!res || !Array.isArray(res.files)) {
          throw new Error('后端未返回手动预览结果，请确认后端支持 manual 模式');
        }
        const manual: ManualResult = {
          task_id: st.task_id,
          info: res.info || '',
          files: res.files,
        };
        items.forEach((it) => {
          if (it.status !== 'error') patchItem(it.id, { status: 'success', percent: 100 });
        });
        setManualResult(manual);
        setManualSelected(
          manual.files.filter((f) => !f.error_info && !f.skipped).map((f) => f.filename),
        );
        message.success('解析完成，请确认入库');
      } else {
        items.forEach((it) => {
          if (it.status !== 'error') patchItem(it.id, { status: 'success', percent: 100 });
        });
        const failed = queueRef.current.some((it) => it.status === 'error');
        if (!failed) message.success('全部文件处理完成');
        else message.warning('部分文件处理失败，请查看队列');
      }
    } catch (e) {
      items.forEach((it) => {
        if (it.status !== 'error') patchItem(it.id, { status: 'error', error: errMsg(e) });
      });
      message.error(`处理失败：${errMsg(e)}`);
    }
  };

  const confirmManual = async () => {
    if (!manualResult) return;
    try {
      await confirmIngest(manualResult.task_id, manualSelected.length ? manualSelected : undefined);
      message.success('已确认入库');
      setManualResult(null);
      setFileList([]);
      setQueue([]);
    } catch (e) {
      message.error(`确认失败：${errMsg(e)}`);
    }
  };

  // 单个文件确认入库（与“全部确认”共用后端 confirm_ingest，仅传该文件名）
  const confirmOne = async (fname: string) => {
    if (!manualResult) return;
    try {
      await confirmIngest(manualResult.task_id, [fname]);
      message.success(`「${fname}」已入库`);
      setManualResult((prev) =>
        prev ? { ...prev, files: prev.files.filter((f) => f.filename !== fname) } : prev,
      );
      setManualSelected((prev) => prev.filter((n) => n !== fname));
    } catch (e) {
      message.error(`「${fname}」确认失败：${errMsg(e)}`);
    }
  };

  // 单个文件取消入库
  const cancelOne = async (fname: string) => {
    if (!manualResult) return;
    try {
      await cancelIngest(manualResult.task_id, [fname]);
      message.info(`「${fname}」已取消`);
      setManualResult((prev) =>
        prev ? { ...prev, files: prev.files.filter((f) => f.filename !== fname) } : prev,
      );
      setManualSelected((prev) => prev.filter((n) => n !== fname));
    } catch (e) {
      message.warning(`「${fname}」取消失败：${errMsg(e)}`);
    }
  };

  const cancelManual = async () => {
    if (!manualResult) return;
    try {
      await cancelIngest(manualResult.task_id);
      message.info('已取消入库');
    } catch (e) {
      message.warning(`取消失败：${errMsg(e)}`);
    }
    setManualResult(null);
    setQueue([]);
    setFileList([]);
  };

  const doUploadConfirmed = async () => {
    if (!dupModal) return;
    const realFiles = getRealFiles();
    setDupModal(null);
    setUploading(true);
    const force = Object.keys(forceNames).filter((k) => forceNames[k]);
    await doUpload(realFiles, force);
    setUploading(false);
  };

  return (
    <div>
      <h2 className="page-title">文件上传</h2>
      <p className="page-desc">
        支持大文件上传，展示真实传输进度；自动检测重复文件，可选择强制重新处理。当前知识库：{knowledgeName}
      </p>

      <div className="card">
        <Dragger
          multiple
          beforeUpload={() => false}
          fileList={fileList}
          onChange={({ fileList: fl }) => setFileList(fl)}
          disabled={uploading}
        >
          <p className="ant-upload-drag-icon">
            <InboxOutlined />
          </p>
          <p className="ant-upload-text">点击或拖拽文件到此处上传</p>
          <p className="ant-upload-hint">支持文档、图片、音频、视频等（单文件非视频上限 50MB，视频上限 2GB）</p>
        </Dragger>

        <Space style={{ marginTop: 16 }} wrap>
          <Button
            type="primary"
            icon={<CloudUploadOutlined />}
            loading={uploading}
            disabled={!fileList.length}
            onClick={startUpload}
          >
            开始上传
          </Button>
          <Button
            icon={<ReloadOutlined />}
            disabled={uploading}
            onClick={() => {
              setFileList([]);
              setQueue([]);
            }}
          >
            清空
          </Button>
        </Space>
      </div>

      {queue.length > 0 && (
        <div className="card">
          <h4 style={{ marginTop: 0 }}>上传队列</h4>
          {queue.map((it) => (
            <div className="upload-item" key={it.id}>
              <span className="name" title={it.name}>
                {it.name}
              </span>
              <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>
                {(it.size / 1024 / 1024).toFixed(2)} MB
              </span>
              <div style={{ flex: 1 }}>
                <Progress
                  percent={it.percent}
                  size="small"
                  status={
                    it.status === 'error' ? 'exception' : it.status === 'success' ? 'success' : 'active'
                  }
                />
              </div>
              {it.status === 'success' && <Tag color="success">成功</Tag>}
              {it.status === 'error' && (
                <Tag color="error" title={it.error}>
                  失败
                </Tag>
              )}
              {it.status === 'uploading' && <Tag color="processing">上传中</Tag>}
            </div>
          ))}
        </div>
      )}

      <Modal
        title="检测到重复文件"
        open={!!dupModal}
        onOk={doUploadConfirmed}
        onCancel={() => setDupModal(null)}
        okText="开始上传（选中项强制重新处理）"
        cancelText="取消"
      >
        <Alert
          type="warning"
          showIcon
          message="以下文件已存在于当前知识库。勾选表示强制重新处理；不勾选则跳过入库。"
          style={{ marginBottom: 12 }}
        />
        {dupModal?.list.map((d) => (
          <div key={d.name} style={{ padding: '4px 0' }}>
            <Checkbox
              checked={!!forceNames[d.name]}
              disabled={!d.dup}
              onChange={(e) => setForceNames((p) => ({ ...p, [d.name]: e.target.checked }))}
            >
              {d.name}
              {d.dup ? <Tag color="orange" style={{ marginLeft: 8 }}>已存在</Tag> : <Tag>新文件</Tag>}
            </Checkbox>
          </div>
        ))}
      </Modal>

      <Modal
        title="解析完成，请确认入库"
        open={!!manualResult}
        width={760}
        onOk={confirmManual}
        onCancel={cancelManual}
        okText="全部确认入库"
        cancelText="全部取消（不入库）"
      >
        <Alert message={manualResult?.info} type="info" showIcon style={{ marginBottom: 12 }} />
        <Alert
          type="warning"
          showIcon
          message="请先查看各文件切分片段，再逐个确认入库或取消入库；也可直接全部确认/全部取消。"
          style={{ marginBottom: 12 }}
        />
        <List
          size="small"
          dataSource={manualResult?.files || []}
          renderItem={(f) => (
            <List.Item
              style={{ display: 'block' }}
              actions={[
                <Button key="ok" size="small" type="primary" disabled={!!f.error_info || f.skipped}
                  onClick={() => confirmOne(f.filename)}>
                  确认入库
                </Button>,
                <Button key="no" size="small" disabled={!!f.error_info || f.skipped}
                  onClick={() => cancelOne(f.filename)}>
                  取消
                </Button>,
              ]}
            >
              <List.Item.Meta
                title={
                  <Space>
                    <span>{f.filename}</span>
                    {f.error_info ? (
                      <Tag color="error">{f.error_info}</Tag>
                    ) : f.skipped ? (
                      <Tag color="orange">已存在跳过</Tag>
                    ) : (
                      <Tag color="green">{f.chunks?.length || 0} 个片段</Tag>
                    )}
                  </Space>
                }
              />
              {!f.error_info && !f.skipped && f.chunks?.length ? (
                <Collapse
                  ghost
                  size="small"
                  style={{ marginTop: 4 }}
                  items={f.chunks.map((c, i) => ({
                    key: String(i),
                    label: `片段 ${i + 1}`,
                    children: (
                      <div>
                        <MarkdownContent content={c.page_content} />
                        {c.metadata && Object.keys(c.metadata).length > 0 && (
                          <div style={{ color: 'var(--text-secondary)', fontSize: 12, marginTop: 4 }}>
                            metadata: {JSON.stringify(c.metadata)}
                          </div>
                        )}
                      </div>
                    ),
                  }))}
                />
              ) : null}
            </List.Item>
          )}
          locale={{ emptyText: <Empty description="已全部处理完毕" /> }}
        />
      </Modal>
    </div>
  );
}
