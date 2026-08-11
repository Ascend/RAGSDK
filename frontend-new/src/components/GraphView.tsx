import { useEffect, useRef } from 'react';
import { Graph } from '@antv/g6';
import type { SubgraphNode, SubgraphLink } from '../api/client';

interface Props {
  nodes: SubgraphNode[];
  links: SubgraphLink[];
  height?: number | string;
  loading?: boolean;
}

// LOD：节点过多时只展示前 maxNodes 个，避免首帧卡顿
function lod(nodes: SubgraphNode[], links: SubgraphLink[], maxNodes = 800) {
  if (nodes.length <= maxNodes) return { nodes, links };
  const keep = new Set(nodes.slice(0, maxNodes).map((n) => n.name));
  const n = nodes.filter((x) => keep.has(x.name));
  const l = links.filter((e) => keep.has(e.source) && keep.has(e.target));
  return { nodes: n, links: l };
}

export default function GraphView({ nodes, links, height = '70vh', loading }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const graphRef = useRef<Graph | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const { nodes: vn, links: ve } = lod(nodes, links);
    const data = {
      nodes: vn.map((n) => ({
        id: n.name,
        style: { labelText: n.name, size: 24, fill: '#5b8ff9' },
      })),
      edges: ve.map((e, i) => ({
        id: `e${i}`,
        source: e.source,
        target: e.target,
        style: { labelText: e.relation || '', endArrow: true },
      })),
    };

    const graph = new Graph({
      container: containerRef.current,
      autoResize: true,
      data,
      node: {
        style: {
          labelText: (d: any) => d.id,
          labelPlacement: 'bottom',
          labelFontSize: 11,
        },
      },
      edge: {
        style: {
          stroke: '#c9cdd4',
          endArrow: true,
          labelFontSize: 10,
          labelFill: '#8a8f98',
        },
      },
      layout: {
        type: 'force',
        preventOverlap: true,
        linkDistance: 100,
      },
      behaviors: ['drag-canvas', 'zoom-canvas', 'drag-element', 'click-select'],
    });

    graphRef.current = graph;
    graph.render();
    return () => {
      graph.destroy();
      graphRef.current = null;
    };
  }, [nodes, links]);

  return <div ref={containerRef} style={{ width: '100%', height }} className="graph-container" />;
}
