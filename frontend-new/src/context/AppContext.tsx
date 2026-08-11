import { createContext, useContext, useEffect, useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import { theme as antdTheme } from 'antd';
import { getBackend, setBackend as persistBackend } from '../api/client';

interface AppState {
  knowledgeName: string;
  setKnowledgeName: (name: string) => void;
  darkMode: boolean;
  toggleDarkMode: () => void;
  backendUrl: string;
  setBackendUrl: (url: string) => void;
}

const AppContext = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [knowledgeName, setKnowledgeName] = useState<string>('test');
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem('rag_dark') === '1';
    } catch {
      return false;
    }
  });
  const [backendUrl, setBackendUrlState] = useState<string>(getBackend());

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', darkMode ? 'dark' : 'light');
  }, [darkMode]);

  const toggleDarkMode = () => {
    setDarkMode((d) => {
      const next = !d;
      try {
        localStorage.setItem('rag_dark', next ? '1' : '0');
      } catch {
        /* ignore */
      }
      return next;
    });
  };

  const setBackendUrl = (url: string) => {
    persistBackend(url);
    setBackendUrlState(url);
    // 触发 axios 重新读取 baseURL：改为动态更新
    window.location.reload();
  };

  const value = useMemo<AppState>(
    () => ({ knowledgeName, setKnowledgeName, darkMode, toggleDarkMode, backendUrl, setBackendUrl }),
    [knowledgeName, darkMode, backendUrl],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppState {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used within AppProvider');
  return ctx;
}
