import { useEffect, useState } from 'react';
import { Layout, Menu, Button, Select, Space, Tooltip } from 'antd';
import {
  CloudUploadOutlined,
  MessageOutlined,
  ShareAltOutlined,
  MergeCellsOutlined,
  SettingOutlined,
  DatabaseOutlined,
  MoonOutlined,
  SunOutlined,
  ApiOutlined,
  ReloadOutlined,
} from '@ant-design/icons';
import { useLocation, useNavigate } from 'react-router-dom';
import { useApp } from '../context/AppContext';
import { listKnowledgeBases } from '../api/client';

const { Sider, Header, Content } = Layout;

const MENU = [
  { key: '/upload', icon: <CloudUploadOutlined />, label: '文件上传' },
  { key: '/qa', icon: <MessageOutlined />, label: '知识问答' },
  { key: '/subgraph', icon: <ShareAltOutlined />, label: '子图谱浏览' },
  { key: '/merge', icon: <MergeCellsOutlined />, label: '图谱合并管理' },
  { key: '/knowledge', icon: <DatabaseOutlined />, label: '知识库管理' },
  { key: '/config', icon: <SettingOutlined />, label: '服务配置' },
];

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const { knowledgeName, setKnowledgeName, darkMode, toggleDarkMode, backendUrl, setBackendUrl } = useApp();
  const navigate = useNavigate();
  const location = useLocation();
  const [kbs, setKbs] = useState<string[]>(['test']);

  const loadKbs = async () => {
    try {
      const res = await listKnowledgeBases();
      const names = res.knowledge_bases.map((k) => k.knowledge_name);
      setKbs(names.length ? names : ['test']);
      if (!names.includes(knowledgeName) && names.length) setKnowledgeName(names[0]);
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    loadKbs();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleBackend = () => {
    const val = window.prompt('后端服务地址（如 http://127.0.0.1:8039）：', backendUrl);
    if (val && val.trim()) setBackendUrl(val.trim());
  };

  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Sider theme="dark" width={220} breakpoint="lg" collapsedWidth={64}>
        <div className="brand">
          <ShareAltOutlined style={{ fontSize: 20 }} />
          <span className="brand-text">多模态RAG平台</span>
        </div>
        <Menu
          theme="dark"
          mode="inline"
          selectedKeys={[location.pathname]}
          items={MENU}
          onClick={(e) => navigate(e.key)}
        />
      </Sider>
      <Layout>
        <Header className="topbar">
          <Space size="middle">
            <span style={{ fontWeight: 500 }}>当前知识库</span>
            <Select
              size="small"
              style={{ width: 180 }}
              value={knowledgeName}
              options={kbs.map((k) => ({ label: k, value: k }))}
              onChange={setKnowledgeName}
              showSearch
              filterOption={(input, opt) =>
                (opt?.value as string).toLowerCase().includes(input.toLowerCase())
              }
            />
            <Tooltip title="刷新知识库列表">
              <Button size="small" icon={<ReloadOutlined />} onClick={loadKbs} />
            </Tooltip>
          </Space>
          <Space size="middle">
            <Tooltip title="后端服务地址">
              <Button size="small" icon={<ApiOutlined />} onClick={handleBackend} />
            </Tooltip>
            <Button
              size="small"
              icon={darkMode ? <SunOutlined /> : <MoonOutlined />}
              onClick={toggleDarkMode}
            />
          </Space>
        </Header>
        <Content className="content">{children}</Content>
      </Layout>
    </Layout>
  );
}
