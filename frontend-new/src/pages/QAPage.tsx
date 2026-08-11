import { useState } from 'react';
import { Input, Select, Slider, Button, Space, Tag, List, Alert, Spin, Card, message } from 'antd';
import { SearchOutlined, MessageOutlined, FileTextOutlined } from '@ant-design/icons';
import { useApp } from '../context/AppContext';
import { runQuery, errMsg, type QueryMode } from '../api/client';

interface Chunk {
  text?: string;
  content?: string;
  score?: number;
}

function normalizeChunk(item: unknown): Chunk {
  if (Array.isArray(item) && item.length >= 2) {
    return { text: String(item[0]), score: Number(item[1]) };
  }
  if (item && typeof item === 'object') {
    const o = item as Record<string, unknown>;
    return { text: String(o.text ?? o.content ?? ''), score: Number(o.score ?? 0) };
  }
  return { text: String(item ?? '') };
}

const MODES: { value: QueryMode; label: string }[] = [
  { value: 'graph_query', label: '图谱检索 (graph_query)' },
  { value: 'normal_query', label: '普通检索 (normal_query)' },
  { value: 'fusion_query', label: '融合检索 (fusion_query)' },
];

export default function QAPage() {
  const { knowledgeName } = useApp();
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<QueryMode>('graph_query');
  const [topK, setTopK] = useState(5);
  const [scoreThreshold, setScoreThreshold] = useState(0.5);
  const [subgraphDepth, setSubgraphDepth] = useState(3);
  const [loading, setLoading] = useState(false);
  const [answer, setAnswer] = useState('');
  const [chunks, setChunks] = useState<Chunk[]>([]);

  const ask = async () => {
    if (!query.trim()) {
      message.warning('请输入查询问题');
      return;
    }
    setLoading(true);
    setAnswer('');
    setChunks([]);
    try {
      const res = await runQuery(mode, query.trim(), knowledgeName, {
        top_k: topK,
        score_threshold: scoreThreshold,
        subgraph_depth: subgraphDepth,
      });
      setAnswer(res.answer || '');
      const rawChunks: unknown[] = Array.isArray(res.chunks) ? res.chunks : [];
      setChunks(rawChunks.map(normalizeChunk));
    } catch (e) {
      message.error(`查询失败：${errMsg(e)}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="page-title">知识问答</h2>
      <p className="page-desc">基于当前知识库进行检索问答，支持图谱检索、普通检索与融合检索。当前知识库：{knowledgeName}</p>

      <div className="card">
        <Space.Compact style={{ width: '100%' }}>
          <Input
            size="large"
            placeholder="请输入查询问题，如：某文档中提到了哪些技术方案？"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onPressEnter={ask}
            disabled={loading}
          />
          <Select
            size="large"
            style={{ width: 240 }}
            value={mode}
            onChange={setMode}
            options={MODES}
            disabled={loading}
          />
          <Button size="large" type="primary" icon={<SearchOutlined />} loading={loading} onClick={ask}>
            执行查询
          </Button>
        </Space.Compact>

        <div style={{ marginTop: 20 }}>
          <Card size="small" title="高级检索参数">
            <div style={{ display: 'grid', gap: 12 }}>
              <div>
                <span>召回数量（top_k）：{topK}</span>
                <Slider min={1} max={20} value={topK} onChange={setTopK} disabled={loading} />
              </div>
              <div>
                <span>分数阈值（score_threshold）：{scoreThreshold.toFixed(2)}</span>
                <Slider
                  min={0}
                  max={1}
                  step={0.05}
                  value={scoreThreshold}
                  onChange={setScoreThreshold}
                  disabled={loading}
                />
              </div>
              <div>
                <span>子图深度（subgraph_depth，仅图谱/融合）：{subgraphDepth}</span>
                <Slider min={1} max={6} value={subgraphDepth} onChange={setSubgraphDepth} disabled={loading} />
              </div>
            </div>
          </Card>
        </div>
      </div>

      <Spin spinning={loading} tip="正在检索...">
        <div className="card">
          <h4 style={{ marginTop: 0 }}>
            <MessageOutlined /> 回答
          </h4>
          {answer ? (
            <div className="qa-block">{answer}</div>
          ) : loading ? null : (
            <Alert type="info" showIcon message="尚未执行查询或模型未返回有效回答。" />
          )}
        </div>

        <div className="card">
          <h4 style={{ marginTop: 0 }}>
            <FileTextOutlined /> 检索片段 {chunks.length ? <Tag>{chunks.length} 个片段</Tag> : null}
          </h4>
          <List
            dataSource={chunks}
            locale={{ emptyText: '未检索到相关片段。' }}
            renderItem={(c, i) => (
              <List.Item>
                <List.Item.Meta
                  title={<span>片段 {i + 1}　<Tag color="blue">score: {(c.score ?? 0).toFixed(4)}</Tag></span>}
                  description={<div style={{ whiteSpace: 'pre-wrap' }}>{c.text}</div>}
                />
              </List.Item>
            )}
          />
        </div>
      </Spin>
    </div>
  );
}
