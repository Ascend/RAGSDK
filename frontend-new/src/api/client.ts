// 后端接口封装层：对应 dify_graph_jianghuai.py 全部 REST 接口
import axios, { AxiosInstance } from 'axios';

// 默认后端地址：优先取「当前页面所在主机 + 8039 端口」。
// 这样在服务器(5052)托管、用户浏览器远程访问时，默认即指向服务器自身，
// 而非写死 127.0.0.1（那会指向用户本地机器，导致后端请求失败/挂起）。
function defaultBackend(): string {
  try {
    if (typeof window !== 'undefined' && window.location?.hostname) {
      return `http://${window.location.hostname}:8039`;
    }
  } catch {
    /* 非浏览器环境回退 */
  }
  return 'http://127.0.0.1:8039';
}

const DEFAULT_BACKEND = defaultBackend();

function getBackend(): string {
  try {
    return localStorage.getItem('rag_backend_url') || DEFAULT_BACKEND;
  } catch {
    return DEFAULT_BACKEND;
  }
}

export function setBackend(url: string) {
  localStorage.setItem('rag_backend_url', url.replace(/\/+$/, ''));
}

export { getBackend };

export const client: AxiosInstance = axios.create({
  baseURL: getBackend(),
  timeout: 0, // 上传/解析耗时较长，不设超时
});

// 提取后端错误信息
export function errMsg(e: unknown): string {
  if (axios.isAxiosError(e)) {
    const data = e.response?.data as any;
    if (data?.error) return data.error;
    if (data?.error_info) return data.error_info;
    if (data?.message) return data.message;
    return e.message;
  }
  return String(e);
}

// ---------- 类型定义 ----------
export interface CheckFileResult {
  filename: string;
  size: number;
  disk_exists: boolean;
  disk_size_match: boolean;
  db_exists: boolean;
  is_duplicate: boolean;
}

export interface SubgraphNode {
  name: string;
  attributes?: Record<string, unknown>;
}
export interface SubgraphLink {
  source: string;
  target: string;
  relation?: string;
}
export interface SubgraphData {
  nodes: SubgraphNode[];
  links: SubgraphLink[];
  meta?: { file_name: string; node_count: number; edge_count: number };
}

export interface KnowledgeBase {
  knowledge_id: string;
  knowledge_name: string;
  create_time: string;
  document_count: number;
}

export interface SubgraphItem {
  file_name: string;
  node_count: number;
  edge_count: number;
}

export interface QAChunk {
  page_content: string;
  metadata?: Record<string, unknown>;
}

// ---------- 上传 / 入库 ----------
export const uploadFile = (
  files: File[],
  knowledge_name: string,
  ingest_mode: 'auto' | 'manual',
  force_reprocess?: string[],
  onProgress?: (percent: number, loaded: number, total: number) => void,
) => {
  const form = new FormData();
  files.forEach((f) => form.append('files', f));
  form.append('knowledge_name', knowledge_name);
  form.append('ingest_mode', ingest_mode);
  if (force_reprocess && force_reprocess.length) {
    form.append('force_reprocess', force_reprocess.join(','));
  }
  return client.post('/upload_file', form, {
    onUploadProgress: (e) => {
      if (e.total) onProgress?.(Math.round((e.loaded / e.total) * 100), e.loaded, e.total);
    },
  }).then((r) => r.data);
};

export const confirmIngest = (task_id: string, file_names?: string[]) =>
  client.post('/confirm_ingest', { task_id, file_names }).then((r) => r.data);

export const cancelIngest = (task_id: string, file_names?: string[]) =>
  client.post('/cancel_ingest', { task_id, file_names }).then((r) => r.data);

// ---------- 异步上传（后台解析，避免长连接占用 VPN 隧道） ----------

export interface ManualFile {
  filename: string;
  info?: string;
  error_info?: string;
  skipped?: boolean;
  chunks?: { page_content: string; metadata?: Record<string, unknown> }[];
}

export interface AsyncUploadFileStatus {
  filename: string;
  status: 'pending' | 'parsed' | 'error';
  error_info?: string | null;
}
export interface AsyncUploadStatus {
  task_id: string;
  status: 'parsing' | 'ingesting' | 'done' | 'error';
  ingest_mode: 'auto' | 'manual';
  knowledge_name: string;
  files: AsyncUploadFileStatus[];
  result?: {
    mode?: 'auto' | 'manual';
    info?: string;
    files?: ManualFile[];
    details?: unknown[];
  } | null;
  error?: string | null;
}

export const asyncUpload = (
  files: File[],
  knowledge_name: string,
  ingest_mode: 'auto' | 'manual',
  force_reprocess?: string[],
  onProgress?: (percent: number, loaded: number, total: number) => void,
) => {
  const form = new FormData();
  files.forEach((f) => form.append('files', f));
  form.append('knowledge_name', knowledge_name);
  form.append('ingest_mode', ingest_mode);
  if (force_reprocess && force_reprocess.length) {
    form.append('force_reprocess', force_reprocess.join(','));
  }
  return client
    .post<{ task_id: string }>('/async_upload', form, {
      onUploadProgress: (e) => {
        if (e.total) onProgress?.(Math.round((e.loaded / e.total) * 100), e.loaded, e.total);
      },
    })
    .then((r) => r.data.task_id);
};

export const asyncUploadStatus = (task_id: string) =>
  client.get<AsyncUploadStatus>(`/async_upload_status/${task_id}`).then((r) => r.data);

export const checkFilesExist = (knowledge_name: string, files: { filename: string; size: number }[]) =>
  client.post('/check_files_exist', { knowledge_name, files }).then((r) => r.data as { files: CheckFileResult[] });

// ---------- 分片上传（断点续传 / 秒传） ----------
export interface ChunkInitResult {
  upload_id: string;
  instant: boolean; // true 表示后端已有完整文件，可直接 merge（秒传）
  uploaded: number[];
  total_chunks: number;
}

export const chunkInit = (upload_id: string, filename: string, size: number, total_chunks: number) =>
  client
    .post('/chunk/init', { upload_id, filename, size, total_chunks })
    .then((r) => r.data as ChunkInitResult);

export const chunkUpload = (
  upload_id: string,
  index: number,
  blob: Blob,
  onProgress?: (percent: number, loaded: number, total: number) => void,
) => {
  const form = new FormData();
  form.append('upload_id', upload_id);
  form.append('index', String(index));
  form.append('file', blob);
  return client
    .post('/chunk/upload', form, {
      onUploadProgress: (e) => {
        if (e.total) onProgress?.(Math.round((e.loaded / e.total) * 100), e.loaded, e.total);
      },
    })
    .then((r) => r.data);
};

export const chunkMerge = (params: {
  upload_id: string;
  filename: string;
  size: number;
  total_chunks: number;
  knowledge_name: string;
  force_reprocess?: string[];
  ingest_mode: 'auto' | 'manual';
}) =>
  client
    .post('/chunk/merge', {
      upload_id: params.upload_id,
      filename: params.filename,
      size: params.size,
      total_chunks: params.total_chunks,
      knowledge_name: params.knowledge_name,
      force_reprocess: params.force_reprocess?.length ? params.force_reprocess.join(',') : undefined,
      ingest_mode: params.ingest_mode,
    })
    .then((r) => r.data);

// ---------- 文件 ----------
export const listFiles = (knowledge_name: string) =>
  client.post('/list_files', { knowledge_name }).then((r) => r.data as string[]);

export const queryFileContent = (file_name: string, knowledge_name: string) =>
  client.post('/query_file_content', { file_name, knowledge_name }).then((r) => r.data as QAChunk[]);

export const deleteFile = (knowledge_name: string, file_name: string) =>
  client.delete('/delete_file', { params: { knowledge_name, file_name } }).then((r) => r.data);

// ---------- 问答 ----------
export type QueryMode = 'graph_query' | 'normal_query' | 'fusion_query';

export const runQuery = (
  mode: QueryMode,
  query: string,
  knowledge_name: string,
  retrieval_setting: Record<string, unknown>,
) =>
  client.post(`/${mode}`, { query, knowledge_name, retrieval_setting }).then((r) => r.data as { answer: string; chunks: QAChunk[] });

// ---------- 子图谱 / 合并 ----------
export const getFileSubgraph = (file_name: string, knowledge_name: string) =>
  client.post('/get_file_subgraph', { file_name, knowledge_name }).then((r) => r.data as SubgraphData);

export const listSubgraphs = (knowledge_name: string) =>
  client.post('/list_subgraphs', { knowledge_name }).then((r) => r.data as { subgraphs: SubgraphItem[] });

export const mergeSubgraphs = (p: {
  source_knowledge_name: string;
  file_names: string[];
  target_knowledge_name: string;
  alignment_strategy: string;
  merged_graph_name: string;
}) => client.post('/merge_subgraphs', p).then((r) => r.data);

export const deleteSubgraph = (knowledge_name: string, file_names: string[]) =>
  client.post('/delete_subgraph', { knowledge_name, file_names }).then((r) => r.data);

export const listMergedGraphs = (knowledge_name: string) =>
  client.post('/list_merged_graphs', { knowledge_name }).then((r) => r.data as { merged_graphs: { name: string }[] });

export const deleteMergedSubgraph = (knowledge_name: string, file_name: string, merged_graph_name?: string) =>
  client.post('/delete_merged_subgraph', { knowledge_name, file_name, merged_graph_name }).then((r) => r.data);

// ---------- 知识库 ----------
export const listKnowledgeBases = () =>
  client.post('/list_knowledge_bases').then((r) => r.data as { knowledge_bases: KnowledgeBase[] });

export const createKnowledgeBase = (knowledge_name: string) =>
  client.post('/create_knowledge_base', { knowledge_name }).then((r) => r.data);

export const deleteKnowledgeBase = (knowledge_name: string) =>
  client.delete('/delete_knowledge_base', { params: { knowledge_name } }).then((r) => r.data);

export const deleteGraph = (knowledge_name: string) =>
  client.delete('/delete_graph', { params: { knowledge_name } }).then((r) => r.data);

// ---------- 服务配置 ----------
export const getConfig = () => client.post('/get_config', {}, { timeout: 20000 }).then((r) => r.data);

export const updateConfig = (section: string, data: unknown) =>
  client.post('/update_config', { section, data }).then((r) => r.data);

export const resetConfig = (section?: string) =>
  client.post('/reset_config', null, { params: section ? { section } : {} }).then((r) => r.data);

export const getChunkConfig = () => client.post('/get_chunk_config', {}, { timeout: 20000 }).then((r) => r.data);

export const updateChunkConfig = (splitters: unknown) =>
  client.post('/update_chunk_config', { splitters }).then((r) => r.data);

export const resetChunkConfig = () => client.post('/reset_chunk_config').then((r) => r.data);

export const getPrompts = () => client.post('/get_prompts', {}, { timeout: 20000 }).then((r) => r.data);

export const updatePrompts = (data: { extraction?: Record<string, string>; retrieval?: Record<string, string> }) =>
  client.post('/update_prompts', data).then((r) => r.data);

export const resetPrompts = () => client.post('/reset_prompts').then((r) => r.data);

// ---------- 连通性测试 ----------
export const testQueryLlm = (service_url: string, model_name: string, token?: string) =>
  client.post('/test_query_llm', { service_url, model_name, token }).then((r) => r.data);

// ---------- 模型列表自动拉取（与 web.py _resolve_models_url/_fetch_models 一致） ----------
export async function fetchModels(raw: string): Promise<string[]> {
  const baseUrl = (raw || '').trim();
  if (!baseUrl) return [];
  let url = baseUrl;
  if (!/^https?:\/\//i.test(url)) url = 'http://' + url;
  url = url.replace(/\/+$/, '');

  let modelsUrl = url + '/v1/models';
  if (url.endsWith('/v1/models')) {
    modelsUrl = url;
  } else {
    let done = false;
    for (const seg of ['/chat/completions', '/embeddings', '/rerank', '/completions']) {
      const idx = url.indexOf(seg);
      if (idx !== -1 && url.slice(0, idx).endsWith('/v1')) {
        modelsUrl = url.slice(0, idx) + '/models';
        done = true;
        break;
      }
    }
    if (!done) {
      if (url.endsWith('/v1')) modelsUrl = url + '/models';
      else {
        const m = url.match(/(\/v1)(\/.*)?$/);
        if (m && m.index != null) modelsUrl = url.slice(0, m.index + 3) + '/models';
      }
    }
  }

  const res = await client.get(modelsUrl, { timeout: 8000 });
  const items = res.data && (Array.isArray(res.data) ? res.data : res.data.data);
  if (!Array.isArray(items)) return [];
  return items
    .map((it: any) => (typeof it === 'string' ? it : it?.id ?? it?.model ?? it?.name))
    .filter((n: any) => n);
}

export const testLlm = (base_url: string, model_name: string, token?: string) =>
  client.post('/test_llm', { base_url, model_name, token }).then((r) => r.data);

export const testReranker = (url: string, model_name: string, token?: string) =>
  client.post('/test_reranker', { url, model_name, token }).then((r) => r.data);

export const testEmbedding = (url: string, model_name: string, token?: string) =>
  client.post('/test_embedding', { url, model_name, token }).then((r) => r.data);

export const testVlm = (service_url: string, model_name: string, token?: string) =>
  client.post('/test_vlm', { service_url, model_name, token }).then((r) => r.data);

export const testAudio = (service_url: string, model_name: string, token?: string) =>
  client.post('/test_audio', { service_url, model_name, token }).then((r) => r.data);

export const testMineru = (service_url: string) =>
  client.post('/test_mineru', { service_url }).then((r) => r.data);
