import { lazy, Suspense } from 'react';
import { Routes, Route } from 'react-router-dom';
import { Spin } from 'antd';
import AppLayout from './layouts/AppLayout';

// 路由级代码分割：各页面独立打包，按需加载，减小首屏体积
const UploadPage = lazy(() => import('./pages/UploadPage'));
const QAPage = lazy(() => import('./pages/QAPage'));
const SubgraphPage = lazy(() => import('./pages/SubgraphPage'));
const MergePage = lazy(() => import('./pages/MergePage'));
const ConfigPage = lazy(() => import('./pages/ConfigPage'));
const KnowledgeBasePage = lazy(() => import('./pages/KnowledgeBasePage'));

export default function App() {
  return (
    <AppLayout>
      <Suspense
        fallback={
          <div style={{ display: 'flex', justifyContent: 'center', padding: 80 }}>
            <Spin size="large" />
          </div>
        }
      >
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/qa" element={<QAPage />} />
          <Route path="/subgraph" element={<SubgraphPage />} />
          <Route path="/merge" element={<MergePage />} />
          <Route path="/config" element={<ConfigPage />} />
          <Route path="/knowledge" element={<KnowledgeBasePage />} />
        </Routes>
      </Suspense>
    </AppLayout>
  );
}
