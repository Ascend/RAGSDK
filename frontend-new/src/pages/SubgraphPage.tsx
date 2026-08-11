import { useEffect, useState } from 'react';
import {
  Select,
  Card,
  Row,
  Col,
  Empty,
  Spin,
  Button,
  Space,
  Tag,
  Collapse,
  message,
  Alert,
} from 'antd';
import { ReloadOutlined, EyeOutlined, EyeInvisibleOutlined } from '@ant-design/icons';
import { useApp } from '../context/AppContext';
import {
  listSubgraphs,
  getFileSubgraph,
  queryFileContent,
  errMsg,
  type SubgraphData,
  type SubgraphItem,
  type QAChunk,
} from '../api/client';
import GraphView from '../components/GraphView';

export default function SubgraphPage() {
  const { knowledgeName } = useApp();
  const [files, setFiles] = useState<SubgraphItem[]>([]);
  const [selected, setSelected] = useState<string | undefined>();
  const [graph, setGraph] = useState<SubgraphData | null>(null);
  const [chunks, setChunks] = useState<QAChunk[]>([]);
  const [chunksLoading, setChunksLoading] = useState(false);
  const [graphLoading, setGraphLoading] = useState(false);
  const [listLoading, setListLoading] = useState(false);
  const [showGraph, setShowGraph] = useState(false);

  const loadFiles = async () => {
    setListLoading(true);
    try {
      const res = await listSubgraphs(knowledgeName);
      const subs = res.subgraphs || [];
      setFiles(subs);
      if (!subs.some((f) => f.file_name === selected)) setSelected(undefined);
    } catch (e) {
      message.error(`加载失败：${errMsg(e)}`);
    } finally {
      setListLoading(false);
    }
  };

  useEffect(() => {
    loadFiles();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [knowledgeName]);

  // 选中文件：加载文档切分片段 + 子图谱数据（图谱默认不渲染，点击「查看图谱」后才渲染）
  const selectFile = async (name: string) => {
    setSelected(name);
    setGraph(null);
    setChunks([]);
    setShowGraph(false);

    setChunksLoading(true);
    try {
      const c = await queryFileContent(name, knowledgeName);
      setChunks(Array.isArray(c) ? c : []);
    } catch {
      setChunks([]);
    } finally {
      setChunksLoading(false);
    }

    setGraphLoading(true);
    try {
      const res = await getFileSubgraph(name, knowledgeName);
      setGraph(res);
    } catch {
      setGraph(null);
      message.error('加载子图谱数据失败（该文件可能暂无图谱）');
    } finally {
      setGraphLoading(false);
    }
  };

  return (
    <div>
      <h2 className="page-title">子图谱浏览</h2>
      <p className="page-desc">选择已解析文档查看其切分片段与子图谱；点击「查看图谱」才渲染图谱，避免切换卡顿。</p>

      <div className="card" style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
        <span>选择文档：</span>
        <Select
          style={{ minWidth: 320 }}
          placeholder="请选择已入库文档"
          value={selected}
          onChange={selectFile}
          loading={listLoading}
          options={files.map((f) => ({
            value: f.file_name,
            label: `${f.file_name}（${f.node_count} 节点 / ${f.edge_count} 边）`,
          }))}
        />
        <Button icon={<ReloadOutlined />} onClick={loadFiles}>
          刷新
        </Button>
      </div>

      {selected ? (
        <Row gutter={16}>
          {/* 左：文档切分片段 */}
          <Col xs={24} lg={9}>
            <Card title={`文档切分片段（${chunks.length}）`} loading={chunksLoading}>
              {chunks.length ? (
                <Collapse
                  items={chunks.map((c, i) => ({
                    key: String(i),
                    label: `片段 ${i + 1}`,
                    children: (
                      <div>
                        <pre className="qa-block" style={{ margin: 0 }}>{c.page_content}</pre>
                        {c.metadata && Object.keys(c.metadata).length > 0 && (
                          <div style={{ color: 'var(--text-secondary)', fontSize: 12, marginTop: 4 }}>
                            metadata: {JSON.stringify(c.metadata)}
                          </div>
                        )}
                      </div>
                    ),
                  }))}
                />
              ) : (
                <Empty description="该文件暂无切分片段" />
              )}
            </Card>
          </Col>

          {/* 右：子图谱（默认不渲染，点击查看/收起控制） */}
          <Col xs={24} lg={15}>
            <Card
              title={
                <Space>
                  <span>子图谱</span>
                  {graph && (
                    <Tag color="blue">
                      {graph.meta?.node_count ?? graph.nodes.length} 节点 /{' '}
                      {graph.meta?.edge_count ?? graph.links.length} 边
                    </Tag>
                  )}
                </Space>
              }
              extra={
                graph?.nodes?.length ? (
                  showGraph ? (
                    <Button size="small" icon={<EyeInvisibleOutlined />} onClick={() => setShowGraph(false)}>
                      收起图谱
                    </Button>
                  ) : (
                    <Button size="small" type="primary" icon={<EyeOutlined />} onClick={() => setShowGraph(true)}>
                      查看图谱
                    </Button>
                  )
                ) : null
              }
            >
              <Spin spinning={graphLoading}>
                {graph && graph.nodes.length > 0 ? (
                  showGraph ? (
                    <>
                      <GraphView
                        nodes={graph.nodes}
                        links={graph.links}
                        height="62vh"
                        loading={graphLoading}
                      />
                      {graph.nodes.length > 800 && (
                        <Alert
                          type="warning"
                          showIcon
                          style={{ marginTop: 12 }}
                          message={`图谱节点较多（${graph.nodes.length}），已按 LOD 只展示前 800 个节点以保障流畅。`}
                        />
                      )}
                    </>
                  ) : (
                    <Empty description="点击右上角「查看图谱」渲染该文档子图谱" />
                  )
                ) : (
                  <Empty description="该文件暂无子图谱数据" />
                )}
              </Spin>
            </Card>
          </Col>
        </Row>
      ) : (
        <Card>
          <Empty description="请先选择一个文档" />
        </Card>
      )}
    </div>
  );
}
