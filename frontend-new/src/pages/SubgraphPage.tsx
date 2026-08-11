import { useEffect, useState } from 'react';
import { Select, Card, Statistic, Row, Col, Empty, Spin, Button, Space, Tag, message, Alert } from 'antd';
import { ReloadOutlined } from '@ant-design/icons';
import { useApp } from '../context/AppContext';
import { listSubgraphs, getFileSubgraph, errMsg, type SubgraphData, type SubgraphItem } from '../api/client';
import GraphView from '../components/GraphView';

export default function SubgraphPage() {
  const { knowledgeName } = useApp();
  const [files, setFiles] = useState<SubgraphItem[]>([]);
  const [selected, setSelected] = useState<string | undefined>();
  const [graph, setGraph] = useState<SubgraphData | null>(null);
  const [loading, setLoading] = useState(false);
  const [listLoading, setListLoading] = useState(false);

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

  const loadGraph = async (name: string) => {
    setSelected(name);
    setGraph(null);
    setLoading(true);
    try {
      const res = await getFileSubgraph(name, knowledgeName);
      setGraph(res);
    } catch (e) {
      message.error(`加载子图谱失败：${errMsg(e)}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="page-title">子图谱浏览</h2>
      <p className="page-desc">选择已解析文档查看其子图谱，支持缩放、拖拽与节点选中。</p>

      <div className="card" style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
        <span>选择文档：</span>
        <Select
          style={{ minWidth: 320 }}
          placeholder="请选择已入库文档"
          value={selected}
          onChange={loadGraph}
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

      {selected && graph && (
        <div className="stat-grid">
          <div className="stat-card">
            <div className="num">{graph.meta?.node_count ?? graph.nodes.length}</div>
            <div className="label">节点数</div>
          </div>
          <div className="stat-card">
            <div className="num">{graph.meta?.edge_count ?? graph.links.length}</div>
            <div className="label">边数</div>
          </div>
          <div className="stat-card">
            <div className="num">{selected}</div>
            <div className="label">文档</div>
          </div>
        </div>
      )}

      {selected ? (
        <Spin spinning={loading}>
          <GraphView
            nodes={graph?.nodes || []}
            links={graph?.links || []}
            height="70vh"
            loading={loading}
          />
          {graph && graph.nodes.length > 800 && (
            <Alert
              type="warning"
              showIcon
              message={`图谱节点较多（${graph.nodes.length}），已按 LOD 只展示前 800 个节点以保障流畅。`}
            />
          )}
        </Spin>
      ) : (
        <Card>
          <Empty description="请先选择一个文档以查看其子图谱" />
        </Card>
      )}
    </div>
  );
}
