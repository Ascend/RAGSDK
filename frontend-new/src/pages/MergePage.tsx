import { useEffect, useState } from 'react';
import {
  Card,
  Select,
  Button,
  Space,
  Input,
  Table,
  Modal,
  Tag,
  message,
  Popconfirm,
  Empty,
  Alert,
} from 'antd';
import { MergeCellsOutlined, DeleteOutlined, PlusOutlined } from '@ant-design/icons';
import { useApp } from '../context/AppContext';
import {
  listSubgraphs,
  mergeSubgraphs,
  deleteSubgraph,
  listMergedGraphs,
  deleteMergedSubgraph,
  listKnowledgeBases,
  errMsg,
} from '../api/client';

interface SubgraphItem {
  file_name: string;
  node_count: number;
  edge_count: number;
}

interface MergedGraph {
  name: string;
}

export default function MergePage() {
  const { knowledgeName } = useApp();
  const [subgraphs, setSubgraphs] = useState<SubgraphItem[]>([]);
  const [kbs, setKbs] = useState<string[]>(['test']);
  const [selectedFiles, setSelectedFiles] = useState<string[]>([]);
  const [targetKb, setTargetKb] = useState<string>(knowledgeName);
  const [strategy, setStrategy] = useState('exact');
  const [mergedName, setMergedName] = useState('merged_graph');
  const [merging, setMerging] = useState(false);
  const [mergedGraphs, setMergedGraphs] = useState<MergedGraph[]>([]);
  const [delMerged, setDelMerged] = useState<{ name: string; files: SubgraphItem[] } | null>(null);

  const loadAll = async () => {
    try {
      const [subRes, kbRes, mgRes] = await Promise.all([
        listSubgraphs(knowledgeName),
        listKnowledgeBases(),
        listMergedGraphs(knowledgeName),
      ]);
      setSubgraphs(subRes.subgraphs || []);
      const names = kbRes.knowledge_bases.map((k) => k.knowledge_name);
      setKbs(names.length ? names : ['test']);
      setMergedGraphs(mgRes.merged_graphs || []);
    } catch (e) {
      message.error(`加载失败：${errMsg(e)}`);
    }
  };

  useEffect(() => {
    loadAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [knowledgeName]);

  const doMerge = async () => {
    if (!selectedFiles.length) {
      message.warning('请选择要合并的子图谱');
      return;
    }
    setMerging(true);
    try {
      const res = await mergeSubgraphs({
        source_knowledge_name: knowledgeName,
        file_names: selectedFiles,
        target_knowledge_name: targetKb,
        alignment_strategy: strategy,
        merged_graph_name: mergedName,
      });
      message.success(`合并完成${res.message ? `：${res.message}` : ''}`);
      loadAll();
    } catch (e) {
      message.error(`合并失败：${errMsg(e)}`);
    } finally {
      setMerging(false);
    }
  };

  const doDelete = async (files: string[]) => {
    try {
      await deleteSubgraph(knowledgeName, files);
      message.success('已删除子图谱');
      loadAll();
    } catch (e) {
      message.error(`删除失败：${errMsg(e)}`);
    }
  };

  const confirmDeleteMerged = async () => {
    if (!delMerged) return;
    const names = delMerged.files.map((f) => f.file_name);
    try {
      await deleteMergedSubgraph(knowledgeName, names.join(','), delMerged.name);
      message.success('已从合并图谱删除');
      setDelMerged(null);
      loadAll();
    } catch (e) {
      message.error(`删除失败：${errMsg(e)}`);
    }
  };

  const columns = [
    { title: '文档', dataIndex: 'file_name' },
    { title: '节点数', dataIndex: 'node_count', width: 100 },
    { title: '边数', dataIndex: 'edge_count', width: 100 },
    {
      title: '操作',
      width: 120,
      render: (_: unknown, r: SubgraphItem) => (
        <Popconfirm title="确认删除该子图谱？" onConfirm={() => doDelete([r.file_name])}>
          <Button size="small" danger icon={<DeleteOutlined />}>
            删除
          </Button>
        </Popconfirm>
      ),
    },
  ];

  return (
    <div>
      <h2 className="page-title">图谱合并管理</h2>
      <p className="page-desc">将多个文档子图谱按实体对齐策略合并到目标知识库，或从合并图谱中移除子图谱。</p>

      <div className="card">
        <h4 style={{ marginTop: 0 }}>合并子图谱</h4>
        <Space wrap style={{ marginBottom: 12 }}>
          <Select
            mode="multiple"
            style={{ minWidth: 360 }}
            placeholder="选择要合并的文档子图谱"
            value={selectedFiles}
            onChange={setSelectedFiles}
            options={subgraphs.map((s) => ({
              value: s.file_name,
              label: `${s.file_name}（${s.node_count} 节点）`,
            }))}
          />
          <span>目标知识库：</span>
          <Select style={{ width: 160 }} value={targetKb} onChange={setTargetKb} options={kbs.map((k) => ({ value: k, label: k }))} />
          <span>对齐策略：</span>
          <Select
            style={{ width: 140 }}
            value={strategy}
            onChange={setStrategy}
            options={[
              { value: 'exact', label: '精确匹配' },
              { value: 'fuzzy', label: '模糊匹配' },
            ]}
          />
          <span>合并图谱名：</span>
          <Input style={{ width: 180 }} value={mergedName} onChange={(e) => setMergedName(e.target.value)} />
        </Space>
        <div>
          <Button type="primary" icon={<MergeCellsOutlined />} loading={merging} onClick={doMerge}>
            开始合并
          </Button>
        </div>
      </div>

      <div className="card">
        <h4 style={{ marginTop: 0 }}>知识库子图谱列表</h4>
        {subgraphs.length ? (
          <Table
            rowKey="file_name"
            size="small"
            columns={columns}
            dataSource={subgraphs}
            rowSelection={{
              selectedRowKeys: selectedFiles,
              onChange: (keys) => setSelectedFiles(keys as string[]),
            }}
            pagination={{ pageSize: 10 }}
          />
        ) : (
          <Empty description="暂无子图谱" />
        )}
      </div>

      <div className="card">
        <h4 style={{ marginTop: 0 }}>合并图谱</h4>
        {mergedGraphs.length ? (
          <Space wrap>
            {mergedGraphs.map((g) => (
              <Tag
                key={g.name}
                color="blue"
                style={{ padding: '4px 12px', cursor: 'pointer' }}
                onClick={async () => {
                  try {
                    const sub = await listSubgraphs(knowledgeName);
                    const files = (sub.subgraphs || []).filter((f) => f.file_name.includes(g.name));
                    setDelMerged({ name: g.name, files });
                  } catch {
                    /* ignore */
                  }
                }}
              >
                {g.name} <PlusOutlined />
              </Tag>
            ))}
          </Space>
        ) : (
          <Alert type="info" showIcon message="当前知识库暂无合并图谱。" />
        )}
      </div>

      <Modal
        title={`从合并图谱「${delMerged?.name}」中删除子图谱`}
        open={!!delMerged}
        onOk={confirmDeleteMerged}
        onCancel={() => setDelMerged(null)}
        okText="删除"
        okButtonProps={{ danger: true }}
      >
        {delMerged?.files.length ? (
          delMerged.files.map((f) => <div key={f.file_name} style={{ padding: 4 }}>{f.file_name}</div>)
        ) : (
          <Empty description="未找到归属该合并图谱的子图谱（可能已删除或命名不一致）" />
        )}
      </Modal>
    </div>
  );
}
