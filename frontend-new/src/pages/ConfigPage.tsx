import { useEffect, useState } from 'react';
import {
  Tabs,
  Form,
  Input,
  InputNumber,
  Button,
  Space,
  Switch,
  Card,
  message,
  Divider,
  Popconfirm,
} from 'antd';
import { PlusOutlined, DeleteOutlined, SaveOutlined, ReloadOutlined, ApiOutlined } from '@ant-design/icons';
import {
  getConfig,
  updateConfig,
  resetConfig,
  getChunkConfig,
  updateChunkConfig,
  resetChunkConfig,
  getPrompts,
  updatePrompts,
  resetPrompts,
  testQueryLlm,
  testLlm,
  testReranker,
  testEmbedding,
  testVlm,
  testMineru,
  testAudio,
  fetchModels,
  errMsg,
} from '../api/client';

interface LlmInstance {
  base_url: string;
  model_name: string;
  token: string;
  max_tokens: number;
  temperature: number;
  top_p: number;
  timeout: number;
}

async function doTest(fn: () => Promise<unknown>) {
  try {
    const res = await fn();
    const msg = (res as any)?.message || '连接成功';
    message.success(msg);
  } catch (e) {
    message.error(`连接失败：${errMsg(e)}`);
  }
}

// 「↻拉取模型」按钮：调用 /v1/models 拉取模型名并填充到模型名称框
function FetchModelButton({
  url,
  onFetched,
  size = 'middle',
}: {
  url: string;
  onFetched: (model: string) => void;
  size?: 'small' | 'middle';
}) {
  const [loading, setLoading] = useState(false);
  const run = async () => {
    if (!url.trim()) {
      message.warning('请先填写服务URL');
      return;
    }
    setLoading(true);
    try {
      const models = await fetchModels(url);
      if (models.length) {
        onFetched(models[0]);
        message.success(`拉取成功，共 ${models.length} 个模型，已填充首个`);
      } else {
        message.error('未拉取到模型列表，请检查服务URL（自动调用 /v1/models）');
      }
    } catch {
      message.error('未拉取到模型列表，请检查服务URL是否可达');
    } finally {
      setLoading(false);
    }
  };
  return (
    <Button size={size} icon={<ReloadOutlined />} loading={loading} onClick={run} title="输入服务URL后点击，自动拉取并填充模型名称">
      拉取
    </Button>
  );
}

export default function ConfigPage() {
  const [cfg, setCfg] = useState<Record<string, any>>({});
  const [llms, setLlms] = useState<LlmInstance[]>([]);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const c = await getConfig();
      setCfg(c || {});
      const arr: LlmInstance[] = c?.llm || [];
      setLlms(arr.length ? arr : [
        { base_url: '', model_name: '', token: '', max_tokens: 8192, temperature: 0.01, top_p: 0.9, timeout: 180 },
      ]);
    } catch (e) {
      message.error(`加载配置失败：${errMsg(e)}`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const saveSection = async (section: string, data: unknown) => {
    try {
      await updateConfig(section, data);
      message.success('配置已保存并生效');
      load();
    } catch (e) {
      message.error(`保存失败：${errMsg(e)}`);
    }
  };

  const doReset = async (section?: string) => {
    try {
      await resetConfig(section);
      message.success('已恢复默认');
      load();
    } catch (e) {
      message.error(`恢复失败：${errMsg(e)}`);
    }
  };

  const patchLlms = (i: number, k: keyof LlmInstance, v: unknown) => {
    setLlms((prev) => prev.map((it, idx) => (idx === i ? { ...it, [k]: v } : it)));
  };

  return (
    <div>
      <h2 className="page-title">服务配置</h2>
      <p className="page-desc">配置图谱抽取模型、检索问答模型、向量/排序、多模态解析、分块与提示词等。</p>

      <Tabs
        items={[
          {
            key: 'llm',
            label: '抽取图谱模型 (LLM)',
            children: (
              <Card loading={loading}>
                {llms.map((l, i) => (
                  <div key={i} style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 16, marginBottom: 16 }}>
                    <Space align="baseline" style={{ width: '100%', flexWrap: 'wrap' }} size={[12, 12]}>
                      <span>实例 #{i + 1}</span>
                      <Input
                        placeholder="服务URL"
                        style={{ width: 320 }}
                        value={l.base_url}
                        onChange={(e) => patchLlms(i, 'base_url', e.target.value)}
                      />
                      <Input
                        placeholder="模型名称"
                        style={{ width: 220 }}
                        value={l.model_name}
                        onChange={(e) => patchLlms(i, 'model_name', e.target.value)}
                      />
                      <FetchModelButton
                        url={l.base_url}
                        onFetched={(m) => patchLlms(i, 'model_name', m)}
                      />
                      <Input.Password
                        placeholder="Token（留空使用全局）"
                        style={{ width: 200 }}
                        value={l.token}
                        onChange={(e) => patchLlms(i, 'token', e.target.value)}
                      />
                      <InputNumber placeholder="max_tokens" min={1} max={131072} value={l.max_tokens}
                        onChange={(v) => patchLlms(i, 'max_tokens', v ?? 8192)} />
                      <InputNumber placeholder="temperature" min={0} max={2} step={0.01} value={l.temperature}
                        onChange={(v) => patchLlms(i, 'temperature', v ?? 0.01)} />
                      <InputNumber placeholder="top_p" min={0} max={1} step={0.05} value={l.top_p}
                        onChange={(v) => patchLlms(i, 'top_p', v ?? 0.9)} />
                      <InputNumber placeholder="timeout(s)" min={1} max={3600} value={l.timeout}
                        onChange={(v) => patchLlms(i, 'timeout', v ?? 180)} />
                      <Button icon={<ApiOutlined />} onClick={() =>
                        doTest(() => testLlm(l.base_url, l.model_name, l.token))}>
                        测试
                      </Button>
                      {llms.length > 1 && (
                        <Button danger icon={<DeleteOutlined />} onClick={() => setLlms((p) => p.filter((_, idx) => idx !== i))} />
                      )}
                    </Space>
                  </div>
                ))}
                <Button icon={<PlusOutlined />} onClick={() =>
                  setLlms((p) => [...p, { base_url: '', model_name: '', token: '', max_tokens: 8192, temperature: 0.01, top_p: 0.9, timeout: 180 }])}>
                  添加实例
                </Button>
                <Divider />
                <Space>
                  <Button type="primary" icon={<SaveOutlined />} onClick={() => saveSection('llm', llms)}>保存配置</Button>
                  <Popconfirm title="恢复默认？" onConfirm={() => doReset('llm')}>
                    <Button icon={<ReloadOutlined />}>恢复默认</Button>
                  </Popconfirm>
                </Space>
              </Card>
            ),
          },
          {
            key: 'query_llm',
            label: '检索问答模型',
            children: <QueryLlmForm cfg={cfg} onSaved={load} />,
          },
          {
            key: 'emb',
            label: 'Reranker / Embedding',
            children: <EmbForm cfg={cfg} onSaved={load} />,
          },
          {
            key: 'multimodal',
            label: '多模态解析',
            children: <MultimodalForm cfg={cfg} onSaved={load} />,
          },
          {
            key: 'audio',
            label: '音频解析 (ASR)',
            children: <AudioForm cfg={cfg} onSaved={load} />,
          },
          {
            key: 'chunk',
            label: '分块配置',
            children: <ChunkForm onSaved={load} />,
          },
          {
            key: 'prompts',
            label: '提示词配置',
            children: <PromptsForm onSaved={load} />,
          },
        ]}
      />
    </div>
  );
}

function QueryLlmForm({ cfg, onSaved }: { cfg: Record<string, any>; onSaved: () => void }) {
  const qc = cfg.query_llm || {};
  const [enabled, setEnabled] = useState<boolean>(!!qc.enabled);
  const [url, setUrl] = useState(qc.service_url || '');
  const [model, setModel] = useState(qc.model_name || '');
  const [token, setToken] = useState(qc.token || '');

  useEffect(() => {
    setEnabled(!!qc.enabled);
    setUrl(qc.service_url || '');
    setModel(qc.model_name || '');
    setToken(qc.token || '');
  }, [qc]);

  return (
    <Card>
      <Form layout="vertical">
        <Form.Item label="启用检索问答模型">
          <Switch checked={enabled} onChange={setEnabled} />
        </Form.Item>
        <Form.Item label="服务URL"><Input value={url} onChange={(e) => setUrl(e.target.value)} /></Form.Item>
        <Form.Item label="模型名称">
          <div style={{ display: 'flex', gap: 8 }}>
            <Input value={model} onChange={(e) => setModel(e.target.value)} />
            <FetchModelButton url={url} onFetched={setModel} />
          </div>
        </Form.Item>
        <Form.Item label="Token（留空使用全局）"><Input.Password value={token} onChange={(e) => setToken(e.target.value)} /></Form.Item>
        <Space>
          <Button icon={<ApiOutlined />} onClick={() => doTest(() => testQueryLlm(url, model, token))}>测试</Button>
          <Button type="primary" icon={<SaveOutlined />} onClick={async () => {
            try { await updateConfig('query_llm', { enabled, service_url: url, model_name: model, token }); message.success('已保存'); onSaved(); }
            catch (e) { message.error(`保存失败：${errMsg(e)}`); }
          }}>保存</Button>
          <Popconfirm title="恢复默认？" onConfirm={async () => {
            try { await resetConfig('query_llm'); message.success('已恢复'); onSaved(); } catch (e) { message.error(String(e)); }
          }}>
            <Button icon={<ReloadOutlined />}>恢复默认</Button>
          </Popconfirm>
        </Space>
      </Form>
    </Card>
  );
}

function EmbForm({ cfg, onSaved }: { cfg: Record<string, any>; onSaved: () => void }) {
  const rr = cfg.reranker || {};
  const emb = cfg.embedding || {};
  const [rrUrl, setRrUrl] = useState(rr.url || '');
  const [rrModel, setRrModel] = useState(rr.model_name || '');
  const [rrToken, setRrToken] = useState(rr.token || '');
  const [embUrl, setEmbUrl] = useState(emb.url || '');
  const [embModel, setEmbModel] = useState(emb.model_name || '');
  const [embToken, setEmbToken] = useState(emb.token || '');

  useEffect(() => {
    setRrUrl(rr.url || ''); setRrModel(rr.model_name || ''); setRrToken(rr.token || '');
    setEmbUrl(emb.url || ''); setEmbModel(emb.model_name || ''); setEmbToken(emb.token || '');
  }, [rr, emb]);

  return (
    <Card>
      <Divider orientation="left">Reranker</Divider>
      <Space wrap size={[12, 12]}>
        <Input placeholder="服务URL" style={{ width: 320 }} value={rrUrl} onChange={(e) => setRrUrl(e.target.value)} />
        <div style={{ display: 'flex', gap: 8 }}>
          <Input placeholder="模型名称" style={{ width: 220 }} value={rrModel} onChange={(e) => setRrModel(e.target.value)} />
          <FetchModelButton url={rrUrl} onFetched={setRrModel} />
        </div>
        <Input.Password placeholder="Token" style={{ width: 200 }} value={rrToken} onChange={(e) => setRrToken(e.target.value)} />
        <Button icon={<ApiOutlined />} onClick={() => doTest(() => testReranker(rrUrl, rrModel, rrToken))}>测试</Button>
      </Space>
      <Divider orientation="left">Embedding</Divider>
      <Space wrap size={[12, 12]}>
        <Input placeholder="服务URL" style={{ width: 320 }} value={embUrl} onChange={(e) => setEmbUrl(e.target.value)} />
        <div style={{ display: 'flex', gap: 8 }}>
          <Input placeholder="模型名称" style={{ width: 220 }} value={embModel} onChange={(e) => setEmbModel(e.target.value)} />
          <FetchModelButton url={embUrl} onFetched={setEmbModel} />
        </div>
        <Input.Password placeholder="Token" style={{ width: 200 }} value={embToken} onChange={(e) => setEmbToken(e.target.value)} />
        <Button icon={<ApiOutlined />} onClick={() => doTest(() => testEmbedding(embUrl, embModel, embToken))}>测试</Button>
      </Space>
      <Divider />
      <Space>
        <Button type="primary" icon={<SaveOutlined />} onClick={async () => {
          try {
            await updateConfig('reranker', { url: rrUrl, model_name: rrModel, token: rrToken });
            await updateConfig('embedding', { url: embUrl, model_name: embModel, token: embToken });
            message.success('已保存'); onSaved();
          } catch (e) { message.error(`保存失败：${errMsg(e)}`); }
        }}>保存</Button>
        <Popconfirm title="恢复默认？" onConfirm={async () => {
          try { await resetConfig('reranker'); await resetConfig('embedding'); message.success('已恢复'); onSaved(); }
          catch (e) { message.error(String(e)); }
        }}>
          <Button icon={<ReloadOutlined />}>恢复默认</Button>
        </Popconfirm>
      </Space>
    </Card>
  );
}

function MultimodalForm({ cfg, onSaved }: { cfg: Record<string, any>; onSaved: () => void }) {
  const mm = cfg.multimodal || {};
  const [parserUrl, setParserUrl] = useState(mm.parser_server || '');
  const [vlmUrl, setVlmUrl] = useState(mm.vlm_servers?.[0]?.[0] || '');
  const [vlmModel, setVlmModel] = useState(mm.vlm_model_name || '');
  const [vlmToken, setVlmToken] = useState(mm.vlm_token || '');

  useEffect(() => {
    setParserUrl(mm.parser_server || '');
    setVlmUrl(mm.vlm_servers?.[0]?.[0] || '');
    setVlmModel(mm.vlm_model_name || '');
    setVlmToken(mm.vlm_token || '');
  }, [mm]);

  return (
    <Card>
      <Divider orientation="left">MinerU 文档解析</Divider>
      <Space wrap size={[12, 12]}>
        <Input placeholder="MinerU 服务URL" style={{ width: 420 }} value={parserUrl} onChange={(e) => setParserUrl(e.target.value)} />
        <Button icon={<ApiOutlined />} onClick={() => doTest(() => testMineru(parserUrl))}>测试</Button>
      </Space>
      <Divider orientation="left">VLM 推理</Divider>
      <Space wrap size={[12, 12]}>
        <Input placeholder="VLM 服务URL" style={{ width: 340 }} value={vlmUrl} onChange={(e) => setVlmUrl(e.target.value)} />
        <div style={{ display: 'flex', gap: 8 }}>
          <Input placeholder="VLM 模型名称" style={{ width: 220 }} value={vlmModel} onChange={(e) => setVlmModel(e.target.value)} />
          <FetchModelButton url={vlmUrl} onFetched={setVlmModel} />
        </div>
        <Input.Password placeholder="Token" style={{ width: 200 }} value={vlmToken} onChange={(e) => setVlmToken(e.target.value)} />
        <Button icon={<ApiOutlined />} onClick={() => doTest(() => testVlm(vlmUrl, vlmModel, vlmToken))}>测试</Button>
      </Space>
      <Divider />
      <Space>
        <Button type="primary" icon={<SaveOutlined />} onClick={async () => {
          try {
            await updateConfig('multimodal', {
              parser_server: parserUrl,
              vlm_servers: vlmUrl ? [[vlmUrl]] : (mm.vlm_servers || []),
              vlm_model_name: vlmModel,
              vlm_token: vlmToken,
            });
            message.success('已保存'); onSaved();
          } catch (e) { message.error(`保存失败：${errMsg(e)}`); }
        }}>保存</Button>
        <Popconfirm title="恢复默认？" onConfirm={async () => {
          try { await resetConfig('multimodal'); message.success('已恢复'); onSaved(); }
          catch (e) { message.error(String(e)); }
        }}>
          <Button icon={<ReloadOutlined />}>恢复默认</Button>
        </Popconfirm>
      </Space>
    </Card>
  );
}

function AudioForm({ cfg, onSaved }: { cfg: Record<string, any>; onSaved: () => void }) {
  const ac = cfg.audio || {};
  const [enabled, setEnabled] = useState<boolean>(ac.enabled !== false);
  const [url, setUrl] = useState(ac.service_url || '');
  const [model, setModel] = useState(ac.model_name || '');
  const [token, setToken] = useState(ac.token || '');

  useEffect(() => {
    setEnabled(ac.enabled !== false);
    setUrl(ac.service_url || ''); setModel(ac.model_name || ''); setToken(ac.token || '');
  }, [ac]);

  return (
    <Card>
      <Form layout="vertical">
        <Form.Item label="启用音频解析"><Switch checked={enabled} onChange={setEnabled} /></Form.Item>
        <Form.Item label="服务URL"><Input value={url} onChange={(e) => setUrl(e.target.value)} /></Form.Item>
        <Form.Item label="模型名称">
          <div style={{ display: 'flex', gap: 8 }}>
            <Input value={model} onChange={(e) => setModel(e.target.value)} />
            <FetchModelButton url={url} onFetched={setModel} />
          </div>
        </Form.Item>
        <Form.Item label="Token"><Input.Password value={token} onChange={(e) => setToken(e.target.value)} /></Form.Item>
        <Space>
          <Button icon={<ApiOutlined />} onClick={() => doTest(() => testAudio(url, model, token))}>测试</Button>
          <Button type="primary" icon={<SaveOutlined />} onClick={async () => {
            try {
              await updateConfig('audio', { enabled, service_url: url, model_name: model, token });
              message.success('已保存'); onSaved();
            } catch (e) { message.error(`保存失败：${errMsg(e)}`); }
          }}>保存</Button>
          <Popconfirm title="恢复默认？" onConfirm={async () => {
            try { await resetConfig('audio'); message.success('已恢复'); onSaved(); }
            catch (e) { message.error(String(e)); }
          }}>
            <Button icon={<ReloadOutlined />}>恢复默认</Button>
          </Popconfirm>
        </Space>
      </Form>
    </Card>
  );
}

function ChunkForm({ onSaved }: { onSaved: () => void }) {
  const [json, setJson] = useState('{}');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    (async () => {
      try { const c = await getChunkConfig(); setJson(JSON.stringify(c.splitters ?? {}, null, 2)); }
      catch { /* ignore */ }
    })();
  }, []);

  const save = async () => {
    try {
      const parsed = JSON.parse(json || '{}');
      setLoading(true);
      await updateChunkConfig(parsed);
      message.success('分块配置已保存'); onSaved();
    } catch (e) {
      message.error(`保存失败（请检查 JSON）：${errMsg(e)}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card>
      <p>以 JSON 格式编辑分块器配置（splitters）。</p>
      <Input.TextArea value={json} onChange={(e) => setJson(e.target.value)} rows={14} style={{ fontFamily: 'monospace' }} />
      <Space style={{ marginTop: 16 }}>
        <Button type="primary" icon={<SaveOutlined />} loading={loading} onClick={save}>保存</Button>
        <Button icon={<ReloadOutlined />} onClick={async () => {
          try { await resetChunkConfig(); message.success('已恢复默认'); onSaved(); }
          catch (e) { message.error(String(e)); }
        }}>恢复默认</Button>
      </Space>
    </Card>
  );
}

function PromptsForm({ onSaved }: { onSaved: () => void }) {
  const [extraction, setExtraction] = useState('{}');
  const [retrieval, setRetrieval] = useState('{}');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    (async () => {
      try {
        const c = await getPrompts();
        setExtraction(JSON.stringify(c.extraction ?? {}, null, 2));
        setRetrieval(JSON.stringify(c.retrieval ?? {}, null, 2));
      } catch { /* ignore */ }
    })();
  }, []);

  const save = async () => {
    try {
      setLoading(true);
      await updatePrompts({ extraction: JSON.parse(extraction || '{}'), retrieval: JSON.parse(retrieval || '{}') });
      message.success('提示词已保存'); onSaved();
    } catch (e) {
      message.error(`保存失败（请检查 JSON）：${errMsg(e)}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card>
      <p>以 JSON 格式编辑提示词。</p>
      <h4>extraction（图谱抽取提示词）</h4>
      <Input.TextArea value={extraction} onChange={(e) => setExtraction(e.target.value)} rows={10} style={{ fontFamily: 'monospace' }} />
      <h4>retrieval（检索问答提示词）</h4>
      <Input.TextArea value={retrieval} onChange={(e) => setRetrieval(e.target.value)} rows={10} style={{ fontFamily: 'monospace' }} />
      <Space style={{ marginTop: 16 }}>
        <Button type="primary" icon={<SaveOutlined />} loading={loading} onClick={save}>保存</Button>
        <Button icon={<ReloadOutlined />} onClick={async () => {
          try { await resetPrompts(); message.success('已恢复默认'); onSaved(); }
          catch (e) { message.error(String(e)); }
        }}>恢复默认</Button>
      </Space>
    </Card>
  );
}
