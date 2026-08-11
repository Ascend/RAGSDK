import { useEffect, useState } from 'react';
import {
  Card,
  Table,
  Button,
  Space,
  Input,
  Modal,
  Tag,
  message,
  Popconfirm,
  Typography,
  List,
  Empty,
} from 'antd';
import { PlusOutlined, DeleteOutlined, FileTextOutlined, EyeOutlined, ApartmentOutlined } from '@ant-design/icons';
import { useApp } from '../context/AppContext';
import {
  listKnowledgeBases,
  createKnowledgeBase,
  deleteKnowledgeBase,
  deleteGraph,
  listFiles,
  deleteFile,
  queryFileContent,
  errMsg,
  type KnowledgeBase,
} from '../api/client';

export default function KnowledgeBasePage() {
  const { knowledgeName, setKnowledgeName } = useApp();
  const [kbs, setKbs] = useState<KnowledgeBase[]>([]);
  const [files, setFiles] = useState<string[]>([]);
  const [createOpen, setCreateOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [viewOpen, setViewOpen] = useState(false);
  const [viewContent, setViewContent] = useState<{ text: string }[]>([]);
  const [loading, setLoading] = useState(false);

  const loadKbs = async () => {
    try {
      const res = await listKnowledgeBases();
      setKbs(res.knowledge_bases || []);
    } catch (e) {
      message.error(`加载知识库失败：${errMsg(e)}`);
    }
  };

  const loadFiles = async () => {
    try {
      const res = await listFiles(knowledgeName);
      setFiles(Array.isArray(res) ? res : []);
    } catch (e) {
      message.error(`加载文件列表失败：${errMsg(e)}`);
    }
  };

  useEffect(() => {
    loadKbs();
    loadFiles();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [knowledgeName]);

  const doCreate = async () => {
    if (!newName.trim()) {
      message.warning('请输入知识库名称');
      return;
    }
    try {
      await createKnowledgeBase(newName.trim());
      message.success('创建成功');
      setCreateOpen(false);
      setNewName('');
      setKnowledgeName(newName.trim());
      loadKbs();
    } catch (e) {
      message.error(`创建失败：${errMsg(e)}`);
    }
  };

  const doDeleteKb = async (name: string) => {
    try {
      await deleteKnowledgeBase(name);
      message.success('已删除知识库');
      if (name === knowledgeName) setKnowledgeName('test');
      loadKbs();
    } catch (e) {
      message.error(`删除失败：${errMsg(e)}`);
    }
  };

  const doDeleteFile = async (name: string) => {
    try {
      await deleteFile(knowledgeName, name);
      message.success('已删除文件');
      loadFiles();
    } catch (e) {
      message.error(`删除失败：${errMsg(e)}`);
    }
  };

  const doDeleteGraph = async () => {
    try {
      await deleteGraph(knowledgeName);
      message.success('图谱已删除');
    } catch (e) {
      message.error(`删除失败：${errMsg(e)}`);
    }
  };

  const doView = async (name: string) => {
    setLoading(true);
    try {
      const chunks = await queryFileContent(name, knowledgeName);
      setViewContent(chunks.map((c) => ({ text: c.page_content })));
      setViewOpen(true);
    } catch (e) {
      message.error(`加载内容失败：${errMsg(e)}`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h2 className="page-title">知识库管理</h2>
      <p className="page-desc">管理知识库与文档文件，查看文件内容，删除文件或知识图谱。</p>

      <div className="card">
        <Space style={{ width: '100%', justifyContent: 'space-between', marginBottom: 12 }}>
          <h4 style={{ margin: 0 }}>知识库列表</h4>
          <Button type="primary" icon={<PlusOutlined />} onClick={() => setCreateOpen(true)}>
            新建知识库
          </Button>
        </Space>
        <Table
          rowKey="knowledge_id"
          size="small"
          pagination={false}
          dataSource={kbs}
          onRow={(r) => ({
            onClick: () => setKnowledgeName(r.knowledge_name),
            style: { cursor: 'pointer', background: r.knowledge_name === knowledgeName ? 'rgba(22,104,220,0.06)' : undefined },
          })}
          columns={[
            { title: '知识库名称', dataIndex: 'knowledge_name', render: (v: string) => (
              <Space>{v}{v === knowledgeName && <Tag color="blue">当前</Tag>}</Space>
            ) },
            { title: 'ID', dataIndex: 'knowledge_id' },
            { title: '文档数', dataIndex: 'document_count', width: 100 },
            { title: '创建时间', dataIndex: 'create_time', width: 180 },
            {
              title: '操作', width: 160,
              render: (_: unknown, r: KnowledgeBase) => (
                <Popconfirm title={`确认删除知识库「${r.knowledge_name}」？`} onConfirm={() => doDeleteKb(r.knowledge_name)}>
                  <Button size="small" danger icon={<DeleteOutlined />}>删除</Button>
                </Popconfirm>
              ),
            },
          ]}
        />
      </div>

      <div className="card">
        <Space style={{ width: '100%', justifyContent: 'space-between', marginBottom: 12 }}>
          <h4 style={{ margin: 0 }}>当前知识库文件（{knowledgeName}）</h4>
          <Popconfirm title="删除整个知识图谱？" onConfirm={doDeleteGraph}>
            <Button danger icon={<ApartmentOutlined />}>删除图谱</Button>
          </Popconfirm>
        </Space>
        {files.length ? (
          <Table
            rowKey="name"
            size="small"
            pagination={{ pageSize: 15 }}
            dataSource={files.map((f) => ({ name: f }))}
            columns={[
              { title: '文件名', dataIndex: 'name', render: (v: string) => <Space><FileTextOutlined />{v}</Space> },
              {
                title: '操作', width: 180,
                render: (_: unknown, r: { name: string }) => (
                  <Space>
                    <Button size="small" icon={<EyeOutlined />} onClick={() => doView(r.name)}>查看内容</Button>
                    <Popconfirm title="删除该文件？" onConfirm={() => doDeleteFile(r.name)}>
                      <Button size="small" danger icon={<DeleteOutlined />}>删除</Button>
                    </Popconfirm>
                  </Space>
                ),
              },
            ]}
          />
        ) : (
          <Empty description="当前知识库暂无文件" />
        )}
      </div>

      <Modal title="新建知识库" open={createOpen} onOk={doCreate} onCancel={() => setCreateOpen(false)} okText="创建">
        <Input placeholder="请输入知识库名称" value={newName} onChange={(e) => setNewName(e.target.value)} onPressEnter={doCreate} />
      </Modal>

      <Modal title="文件内容" open={viewOpen} footer={null} onCancel={() => setViewOpen(false)} width={720}>
        <List
          size="small"
          loading={loading}
          dataSource={viewContent}
          renderItem={(c, i) => (
            <List.Item>
              <Typography.Paragraph style={{ whiteSpace: 'pre-wrap' }}>片段 {i + 1}：{c.text}</Typography.Paragraph>
            </List.Item>
          )}
        />
      </Modal>
    </div>
  );
}
