import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

interface Props {
  content: string;
  className?: string;
}

/**
 * 渲染文档切分片段的 Markdown 内容。
 * 与 web.py 一致：表格渲染为真正的 HTML 表格并自适应（横向可滚动、不溢出），
 * 长文本自动换行，代码块可换行。
 */
export default function MarkdownContent({ content, className }: Props) {
  return (
    <div className={`md-content${className ? ` ${className}` : ''}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ node, ...props }) => <a {...props} target="_blank" rel="noreferrer" />,
        }}
      >
        {content || ''}
      </ReactMarkdown>
    </div>
  );
}
