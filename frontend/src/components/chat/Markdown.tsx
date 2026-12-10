import { Check, Copy } from "lucide-react";
import { memo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";

export function CopyButton({ getText, label = "Copiar" }: { getText: () => string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={async () => {
        await navigator.clipboard.writeText(getText());
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
      }}
      className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-xs text-muted hover:bg-surface-2 hover:text-text"
      aria-label={copied ? "Copiado" : label}
    >
      {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
      {copied ? "Copiado" : label}
    </button>
  );
}

function CodeBlock({ children, className }: { children?: React.ReactNode; className?: string }) {
  const ref = useRef<HTMLPreElement>(null);
  // rehype-highlight coloca "hljs language-xxx" no <code> filho
  const child = (Array.isArray(children) ? children[0] : children) as React.ReactElement<{ className?: string }> | undefined;
  const lang = /language-(\w+)/.exec(child?.props?.className ?? className ?? "")?.[1];
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-surface-2">
      <div className="flex items-center justify-between border-b border-line px-3 py-1">
        <span className="text-xs text-muted">{lang ?? "código"}</span>
        <CopyButton getText={() => ref.current?.innerText ?? ""} label="Copiar código" />
      </div>
      <pre ref={ref} className="!m-0">
        {children}
      </pre>
    </div>
  );
}

export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      rehypePlugins={[[rehypeHighlight, { detect: true, ignoreMissing: true }]]}
      components={{
        pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
        a: ({ href, children }) => (
          <a href={href} target="_blank" rel="noopener noreferrer">
            {children}
          </a>
        ),
      }}
    >
      {text}
    </ReactMarkdown>
  );
});
