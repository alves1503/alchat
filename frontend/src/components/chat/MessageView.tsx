import { AlertTriangle, BookOpen, ChevronRight, CircleStop } from "lucide-react";
import { useState } from "react";
import { BitAvatar } from "@/components/chat/BitAvatar";
import { CopyButton, Markdown } from "@/components/chat/Markdown";
import { Tooltip } from "@/components/ui/tooltip";
import { cn, formatMs } from "@/lib/utils";
import type { ChatMessage, Source } from "@/types/api";

export interface UIMessage extends Omit<ChatMessage, "id"> {
  id: number | string;
  streaming?: boolean;
}

function Thinking({ text, streaming }: { text: string; streaming?: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mb-3 overflow-hidden rounded-lg border border-line bg-surface">
      <button type="button" onClick={() => setOpen((o) => !o)} className="flex w-full items-center gap-1.5 px-3 py-2 text-left text-sm text-muted hover:bg-surface-2" aria-expanded={open}>
        <ChevronRight className={cn("size-4 transition-transform", open && "rotate-90")} />
        {streaming ? "Raciocinando…" : "Raciocínio do modelo"}
        <span className="ml-auto hidden text-xs sm:inline">não é reenviado no histórico</span>
      </button>
      {open ? <div className="whitespace-pre-wrap border-t border-line px-3 py-2 text-sm text-muted">{text}</div> : null}
    </div>
  );
}

function Sources({ sources }: { sources: Source[] }) {
  return (
    <div className="mt-3 space-y-1.5">
      <div className="flex items-center gap-1.5 text-xs font-medium text-muted">
        <BookOpen className="size-3.5" /> Fontes recuperadas do RAG
      </div>
      <ol className="space-y-1">
        {sources.map((s, i) => (
          <li key={`${s.document_id}-${s.chunk_index}`} className="text-xs text-muted">
            <Tooltip content={<span className="line-clamp-6 whitespace-pre-wrap">{s.text}</span>}>
              <span className="cursor-help underline decoration-dotted underline-offset-2">
                [{i + 1}] {s.filename}, trecho {s.chunk_index + 1}
              </span>
            </Tooltip>{" "}
            <span className="tabular-nums">similaridade {s.score.toFixed(2)}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** Linha de telemetria: as medições REAIS daquela geração. Campos ausentes não são exibidos. */
function Telemetry({ m }: { m: UIMessage }) {
  const items: { label: string; value: string; help: string }[] = [];
  if (m.completion_tokens != null) items.push({ label: "tokens", value: String(m.completion_tokens), help: "Tokens gerados nesta resposta." });
  if (m.meta?.tokens_per_second != null) items.push({ label: "tok/s", value: m.meta.tokens_per_second.toFixed(1), help: "Velocidade de decodificação (após o primeiro token)." });
  if (m.meta?.ttft_ms != null) items.push({ label: "1º token", value: formatMs(m.meta.ttft_ms), help: "Time to first token: inclui o processamento do prompt (prefill)." });
  if (m.latency_ms != null) items.push({ label: "total", value: formatMs(m.latency_ms), help: "Tempo total da geração." });
  if (m.prompt_tokens != null) items.push({ label: "prompt", value: String(m.prompt_tokens), help: "Tokens enviados ao modelo (system + histórico + pergunta)." });
  if (!items.length) return null;
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
      {items.map((it) => (
        <Tooltip key={it.label} content={it.help}>
          <span className="cursor-default tabular-nums">
            <span className="text-text/80">{it.value}</span> {it.label}
          </span>
        </Tooltip>
      ))}
      {m.model_key ? <span>{m.model_key}</span> : null}
    </div>
  );
}

export function MessageView({ m }: { m: UIMessage }) {
  if (m.role === "user") {
    return (
      <div className="flex justify-end pl-10">
        <div className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md border border-line bg-surface-2 px-4 py-2.5">{m.content}</div>
      </div>
    );
  }
  const empty = !m.content && m.streaming;
  return (
    <div className="group grid grid-cols-[28px_minmax(0,1fr)] gap-x-3">
      <BitAvatar className="size-7" busy={m.streaming} />
      <div className="min-w-0 pt-0.5">
        {m.thinking ? <Thinking text={m.thinking} streaming={m.streaming && !m.content} /> : null}
        <div className={cn("prose-chat", m.streaming && "caret")}>
          {empty ? <span className="text-muted">Gerando…</span> : <Markdown text={m.content} />}
        </div>
        {m.status === "interrupted" && !m.streaming ? (
          <p className="mt-2 flex items-center gap-1.5 text-xs text-muted">
            <CircleStop className="size-3.5" /> Geração interrompida — o texto acima é parcial.
          </p>
        ) : null}
        {m.status === "error" ? (
          <p className="mt-2 flex items-center gap-1.5 text-sm text-danger">
            <AlertTriangle className="size-4" /> {m.meta?.error || "A geração falhou."}
          </p>
        ) : null}
        {m.meta?.sources?.length ? <Sources sources={m.meta.sources} /> : null}
        {!m.streaming && m.content ? (
          <div className="-ml-1.5 mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1">
            <CopyButton getText={() => m.content} label="Copiar resposta" />
            <Telemetry m={m} />
          </div>
        ) : null}
      </div>
    </div>
  );
}
