import { useEffect, useRef, useState } from 'react';
import { Graph } from '@antv/g6';
import { Spin } from 'antd';
import type { SubgraphNode, SubgraphLink } from '../api/client';

interface Props {
  nodes: SubgraphNode[];
  links: SubgraphLink[];
  height?: number | string;
  loading?: boolean;
}

// ============ 图谱配色（与原始 Streamlit 界面一致） ============
const NODE_STYLES: Record<string, { fill: string; stroke: string; shape: string; size: number }> = {
  entity: { fill: '#3b82f6', stroke: '#1d4ed8', shape: 'circle', size: 18 },
  event: { fill: '#f59e0b', stroke: '#b45309', shape: 'diamond', size: 16 },
  raw_text: { fill: '#94a3b8', stroke: '#64748b', shape: 'rect', size: 12 },
  default: { fill: '#64748b', stroke: '#475569', shape: 'circle', size: 16 },
};

const EDGE_COLORS: Record<string, string> = {
  spatial: '#10b981',
  temporal: '#8b5cf6',
  belong: '#06b6d4',
  event: '#f59e0b',
  text: '#94a3b8',
  default: '#64748b',
};

const RELATION_KEYWORDS: Record<string, string[]> = {
  spatial: ['位于', '坐落', '地处', '地址', '所在'],
  temporal: ['成立', '发生', '创建', 'before', 'after', '同时', '时间'],
  belong: ['隶属', '属于', '子公司', '控股', '下属', '包含'],
  event: ['participate', '导致', 'because', '结果', '参与'],
  text: ['text_conclude'],
};

const NODE_LABEL_MAP: Record<string, string> = { entity: '实体', event: '事件', raw_text: '文本块' };
const EDGE_LABEL_MAP: Record<string, string> = {
  spatial: '空间关系', temporal: '时间关系', belong: '归属关系', event: '事件关系', text: '文本关系',
};

function truncate(text: string, maxLen = 10): string {
  const s = String(text).trim();
  if (s.length <= maxLen) return s;
  return s.slice(0, maxLen) + '…';
}

function escapeHtml(s: unknown): string {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function classifyRelation(relation?: string): string {
  const r = String(relation || '').toLowerCase();
  for (const [cat, kws] of Object.entries(RELATION_KEYWORDS)) {
    if (kws.some((kw) => r.includes(kw.toLowerCase()))) return cat;
  }
  return 'default';
}

function nodeType(attrs?: Record<string, unknown>): string {
  const t = attrs?.type;
  return typeof t === 'string' && NODE_STYLES[t] ? t : 'default';
}

// LOD：节点过多时只展示前 maxNodes 个，避免首帧卡顿
function lod(nodes: SubgraphNode[], links: SubgraphLink[], maxNodes = 600) {
  if (nodes.length <= maxNodes) return { nodes, links };
  const keep = new Set(nodes.slice(0, maxNodes).map((n) => n.name));
  const n = nodes.filter((x) => keep.has(x.name));
  const l = links.filter((e) => keep.has(e.source) && keep.has(e.target));
  return { nodes: n, links: l };
}

export default function GraphView({ nodes, links, height = '70vh', loading }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const graphRef = useRef<Graph | null>(null);
  const [rendering, setRendering] = useState(false);

  useEffect(() => {
    if (!containerRef.current || loading) return;
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const labelFill = isDark ? '#e6e6e6' : '#0f172a';
    const { nodes: vn, links: ve } = lod(nodes, links);
    if (!vn.length) return;

    const data = {
      nodes: vn.map((n) => {
        const t = nodeType(n.attributes);
        const st = NODE_STYLES[t];
        const full = n.name || '';
        const label =
          t === 'raw_text'
            ? `文本块: ${truncate(full, 5)}`
            : truncate(full, 10);
        return {
          id: full || `n_${Math.random().toString(36).slice(2, 8)}`,
          // 完整名称与属性存进 data，供 hover tooltip 展示完整信息
          data: { full, type: t, attrs: n.attributes || {} },
          style: {
            shape: st.shape as 'circle' | 'diamond' | 'rect',
            size: st.size,
            fill: st.fill,
            stroke: st.stroke,
            lineWidth: 1.5,
            labelText: label,
            labelFill,
            labelFontSize: 10,
            labelPlacement: 'bottom' as const,
          },
        };
      }),
      edges: ve.map((e, i) => {
        const cat = classifyRelation(e.relation);
        // 边很多时省略边 label，显著降低渲染开销（信息仍可在 hover tooltip 查看）
        const hideEdgeLabel = ve.length > 400;
        return {
          id: `e${i}`,
          source: e.source,
          target: e.target,
          data: { relation: e.relation || '', category: cat },
          style: {
            stroke: EDGE_COLORS[cat],
            endArrow: true,
            lineWidth: 1,
            labelText: hideEdgeLabel ? '' : (e.relation ? truncate(e.relation, 6) : ''),
            labelFill: EDGE_COLORS[cat],
            labelFontSize: 9,
          },
        };
      }),
    };

    // hover tooltip：节点展示完整名称 + 属性，边展示关系与分类（与 pyvis 行为一致）
    const tooltipGetContent = (_event: any, items: any[]) => {
      const item = items?.[0];
      if (!item) return '';
      // 边：data 含 source/target
      if (item.source !== undefined && item.target !== undefined) {
        const rel = item.data?.relation ?? '';
        const cat = item.data?.category ?? classifyRelation(rel);
        return (
          '<div style="font-size:12px;line-height:1.5;">' +
          `关系: ${escapeHtml(rel || '-')}<br/>分类: ${EDGE_LABEL_MAP[cat] || cat}` +
          '</div>'
        );
      }
      // 节点：完整名称 + 全部属性
      const d = item.data || {};
      const full = d.full ?? item.id ?? '';
      const type = d.type ?? 'entity';
      const attrs = d.attrs ?? {};
      let html = `<div style="font-size:12px;line-height:1.5;max-width:300px;word-break:break-word;">`;
      html += `<div style="font-weight:600;margin-bottom:4px;">[${escapeHtml(type)}] ${escapeHtml(full)}</div>`;
      for (const [k, v] of Object.entries(attrs)) {
        let val = String(v ?? '');
        if (k === 'file_id' && val.length > 80) val = val.slice(0, 80) + '…';
        html += `<div><span style="opacity:.65">${escapeHtml(k)}:</span> ${escapeHtml(val)}</div>`;
      }
      html += '</div>';
      return html;
    };

    setRendering(true);
    const graph = new Graph({
      container: containerRef.current,
      autoResize: true,
      data,
      layout: {
        // d3-force + preventOverlap：节点互相排斥、碰撞检测防重叠，
        // 避免 fruchterman 在大图上出现的密集/扁平/重叠，视觉更舒展
        type: 'd3-force',
        preventOverlap: true,
        nodeSize: 32,
        nodeSpacing: 40,
        linkDistance: 90,
        nodeStrength: -60,
        edgeStrength: 0.4,
        collideStrength: 0.9,
        collideIterations: 4,
        centerStrength: 0.15,
        // 一次完成全部迭代（animate:false），不产生可见的节点移动动画/抖动
        maxIteration: vn.length > 300 ? 150 : 300,
        animate: false,
      },
      behaviors: [
        'drag-canvas',
        { type: 'zoom-canvas', minZoom: 0.05, maxZoom: 4 },
        'drag-element',
        'click-select',
      ],
      plugins: [
        {
          type: 'tooltip',
          trigger: 'hover',
          getContent: tooltipGetContent,
        },
      ],
    });

    graphRef.current = graph;
    // 布局完成（afterlayout）后 fitView 居中并隐藏渲染指示；另加兜底定时器，
    // 避免极端情况下 afterlayout 未触发导致「正在渲染图谱…」常驻
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      try {
        graph.fitView();
      } catch {
        /* ignore */
      }
      setRendering(false);
    };
    const onLayoutDone = () => finish();
    graph.on('afterlayout', onLayoutDone);
    const fallback = window.setTimeout(finish, 3000);
    graph.render().catch(() => {
      /* render 由 afterlayout 兜底 */
    });

    return () => {
      window.clearTimeout(fallback);
      graph.destroy();
      graphRef.current = null;
      setRendering(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodes, links, loading]);

  return (
    <div>
      <div style={{ position: 'relative', width: '100%', height }}>
        <div ref={containerRef} style={{ width: '100%', height: '100%' }} className="graph-container" />
        {rendering && (
          <div className="graph-rendering">
            <Spin /> 正在渲染图谱…
          </div>
        )}
      </div>
      <div className="graph-legend">
        {Object.keys(NODE_LABEL_MAP).map((t) => {
          const st = NODE_STYLES[t];
          return (
            <span key={t} className="legend-item">
              <span
                className="legend-node"
                style={{ background: st.fill, border: `1px solid ${st.stroke}`, borderRadius: st.shape === 'circle' ? '50%' : st.shape === 'diamond' ? 2 : 2 }}
              />
              {NODE_LABEL_MAP[t]}
            </span>
          );
        })}
        <span className="legend-sep">|</span>
        {Object.keys(EDGE_LABEL_MAP).map((c) => (
          <span key={c} className="legend-item">
            <span className="legend-edge" style={{ background: EDGE_COLORS[c] }} />
            {EDGE_LABEL_MAP[c]}
          </span>
        ))}
      </div>
    </div>
  );
}
