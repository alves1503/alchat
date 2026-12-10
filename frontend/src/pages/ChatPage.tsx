import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, BookOpen, Loader2, SlidersHorizontal, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { type UIMessage, MessageView } from "@/components/chat/MessageView";
import { ParamsPanel } from "@/components/chat/ParamsPanel";
import { ErrorBanner } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { cn } from "@/lib/utils";
import { api, ApiError, errorMessage } from "@/services/api";
import { streamChat } from "@/services/sse";
import { useSettings } from "@/stores/settings";
import type { ConversationDetail, ModelStatus } from "@/types/api";

const PAGE = 40;

function Composer({ onSend, onStop, streaming, disabled }: { onSend: (t: string) => void; onStop: () => void; streaming: boolean; disabled: boolean }) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [text]);
  const submit = () => {
    const t = text.trim();
    if (!t || streaming || disabled) return;
    onSend(t);
    setText("");
  };
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
      className="flex items-end gap-2 rounded-2xl border border-line-strong bg-surface p-2 focus-within:border-accent"
    >
      <textarea
        ref={ref}
        rows={1}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit();
          }
        }}
        placeholder={disabled ? "Carregue um modelo para conversar" : "Mensagem para o modelo (Shift+Enter quebra a linha)"}
        className="max-h-56 min-h-9 flex-1 resize-none bg-transparent px-2 py-1.5 outline-none placeholder:text-muted"
        aria-label="Mensagem"
        maxLength={32000}
      />
      {streaming ? (
        <Button type="button" size="icon" variant="secondary" onClick={onStop} aria-label="Parar geração" className="rounded-xl">
          <Square className="fill-current" />
        </Button>
      ) : (
        <Button type="submit" size="icon" variant="primary" disabled={!text.trim() || disabled} aria-label="Enviar" className="rounded-xl">
          <ArrowUp />
        </Button>
      )}
    </form>
  );
}

function NoModel({ status }: { status: ModelStatus | undefined }) {
  const qc = useQueryClient();
  const load = useMutation({
    mutationFn: () => api.post<ModelStatus>("/models/load", { key: "qwen3-0.6b" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["model-status"] }),
  });
  if (status?.status === "loading") {
    return (
      <p className="flex items-center gap-2 text-sm text-muted">
        <Loader2 className="size-4 animate-spin" /> Carregando {status.loading_model_key}… ({Math.round(status.loading_elapsed_s ?? 0)} s)
      </p>
    );
  }
  return (
    <div className="space-y-3">
      <p className="text-sm text-muted">Nenhum modelo está carregado. O Qwen3 0.6B roda em CPU; o primeiro carregamento baixa ~1,5 GB.</p>
      <Button variant="primary" onClick={() => load.mutate()} disabled={load.isPending}>
        Carregar Qwen3 0.6B
      </Button>
      <ErrorBanner error={status?.status === "error" ? status.error : load.error ? errorMessage(load.error) : null} />
    </div>
  );
}

export function ChatPage() {
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const settings = useSettings();
  const wide = useMediaQuery("(min-width: 1280px)");
  const [panelOpen, setPanelOpen] = useState(false);
  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [streaming, setStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const createdRef = useRef<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);

  const { data: status } = useQuery({
    queryKey: ["model-status"],
    queryFn: () => api.get<ModelStatus>("/models/status"),
    refetchInterval: (q) => (q.state.data?.status === "loading" ? 1500 : 10000),
  });
  const modelReady = status?.status === "loaded";
  const modelMax = (status?.info?.details?.max_position_embeddings as number | undefined) ?? null;

  // Carrega a conversa ao trocar de rota (exceto a que acabamos de criar via stream).
  useEffect(() => {
    setError(null);
    if (!conversationId) {
      if (!streaming) setMessages([]);
      setHasMore(false);
      return;
    }
    if (createdRef.current === conversationId) {
      createdRef.current = null;
      return;
    }
    let cancelled = false;
    setLoadingHistory(true);
    api
      .get<ConversationDetail>(`/conversations/${conversationId}?limit=${PAGE}`)
      .then((c) => {
        if (cancelled) return;
        setMessages(c.messages);
        setHasMore(c.has_more);
        stickRef.current = true;
      })
      .catch((e) => !cancelled && setError(e instanceof ApiError && e.status === 404 ? "Esta conversa não existe mais." : errorMessage(e)))
      .finally(() => !cancelled && setLoadingHistory(false));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conversationId]);

  // Ao sair da página durante a geração, aborta (o backend salva a resposta parcial).
  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    if (stickRef.current) bottomRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  const loadOlder = async () => {
    const first = messages.find((m) => typeof m.id === "number");
    if (!conversationId || !first) return;
    const el = scrollRef.current;
    const prevHeight = el?.scrollHeight ?? 0;
    stickRef.current = false;
    const c = await api.get<ConversationDetail>(`/conversations/${conversationId}?limit=${PAGE}&before_id=${first.id}`);
    setMessages((m) => [...c.messages, ...m]);
    setHasMore(c.has_more);
    requestAnimationFrame(() => el && (el.scrollTop = el.scrollHeight - prevHeight));
  };

  const updateLast = useCallback((fn: (m: UIMessage) => UIMessage) => {
    setMessages((ms) => (ms.length ? [...ms.slice(0, -1), fn(ms[ms.length - 1])] : ms));
  }, []);

  const send = async (text: string) => {
    setError(null);
    stickRef.current = true;
    const now = new Date().toISOString();
    const base = { thinking: null, model_key: status?.model_key ?? null, prompt_tokens: null, completion_tokens: null, latency_ms: null, meta: {}, created_at: now };
    setMessages((ms) => [
      ...ms,
      { ...base, id: `u-${now}`, role: "user", content: text, status: "complete" },
      { ...base, id: `a-${now}`, role: "assistant", content: "", status: "streaming", streaming: true },
    ]);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setStreaming(true);
    let newConversation: string | null = null;
    try {
      await streamChat(
        {
          conversation_id: conversationId ?? null,
          content: text,
          params: settings.params,
          system_prompt: settings.systemPrompt.trim() || null,
          use_rag: settings.useRag,
          rag_top_k: settings.ragTopK,
          rag_score_threshold: settings.ragThreshold,
        },
        {
          onMeta: (m) => {
            if (!conversationId) newConversation = m.conversation_id;
            updateLast((a) => ({ ...a, id: m.assistant_message_id, meta: { ...a.meta, sources: m.sources }, model_key: m.model_key, prompt_tokens: m.prompt_tokens }));
            qc.invalidateQueries({ queryKey: ["conversations"] });
          },
          onToken: (t) => updateLast((a) => ({ ...a, content: a.content + t })),
          onThinking: (t) => updateLast((a) => ({ ...a, thinking: (a.thinking ?? "") + t })),
          onDone: (d) =>
            updateLast((a) => ({
              ...a,
              streaming: false,
              status: d.status,
              completion_tokens: d.usage.completion_tokens,
              prompt_tokens: d.usage.prompt_tokens ?? a.prompt_tokens,
              latency_ms: d.latency_ms,
              meta: { ...a.meta, ttft_ms: d.ttft_ms, tokens_per_second: d.tokens_per_second, finish_reason: d.usage.finish_reason },
            })),
          onError: (msg) => updateLast((a) => ({ ...a, streaming: false, status: "error", meta: { ...a.meta, error: msg } })),
        },
        ctrl.signal,
      );
    } catch (e) {
      if (ctrl.signal.aborted) {
        updateLast((a) => ({ ...a, streaming: false, status: "interrupted" }));
      } else {
        // A requisição falhou antes do stream (ex.: modelo não carregado): remove a resposta vazia.
        setMessages((ms) => ms.slice(0, -1));
        setError(errorMessage(e));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      qc.invalidateQueries({ queryKey: ["conversations"] });
      if (newConversation) {
        createdRef.current = newConversation;
        navigate(`/c/${newConversation}`, { replace: true });
      }
    }
  };

  const panel = <ParamsPanel modelMaxContext={modelMax} />;

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center justify-end gap-2 px-4 pt-3">
          {settings.useRag ? (
            <span className="flex items-center gap-1 text-xs text-muted">
              <BookOpen className="size-3.5" /> RAG ativo
            </span>
          ) : null}
          <Button size="sm" variant={panelOpen ? "secondary" : "ghost"} onClick={() => setPanelOpen((o) => !o)} aria-expanded={panelOpen}>
            <SlidersHorizontal /> Parâmetros
          </Button>
        </div>

        <div
          ref={scrollRef}
          className="min-h-0 flex-1 overflow-y-auto"
          onScroll={(e) => {
            const el = e.currentTarget;
            stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          <div className="mx-auto w-full max-w-3xl px-4 py-6">
            {hasMore ? (
              <div className="mb-6 text-center">
                <Button size="sm" variant="ghost" onClick={loadOlder}>
                  Carregar mensagens anteriores
                </Button>
              </div>
            ) : null}
            {loadingHistory ? <p className="text-sm text-muted">Carregando conversa…</p> : null}

            {!messages.length && !loadingHistory ? (
              <div className="mt-[12vh] space-y-4">
                <h1 className="text-2xl font-semibold tracking-tight">O que vamos investigar hoje?</h1>
                {modelReady ? (
                  <p className="max-w-[60ch] text-muted">
                    Você está conversando com <span className="text-text">{status?.model_key}</span>, executado localmente em CPU. Cada resposta mostra suas próprias medições:
                    tokens, velocidade e tempo até o primeiro token.
                  </p>
                ) : (
                  <NoModel status={status} />
                )}
              </div>
            ) : null}

            <div className="space-y-8">
              {messages.map((m) => (
                <MessageView key={m.id} m={m} />
              ))}
            </div>
            <ErrorBanner error={error} className="mt-6" />
            <div ref={bottomRef} />
          </div>
        </div>

        <div className="mx-auto w-full max-w-3xl px-4 pb-4">
          <Composer onSend={send} onStop={() => abortRef.current?.abort()} streaming={streaming} disabled={!modelReady} />
          <p className="mt-1.5 text-center text-xs text-muted">Modelos pequenos erram com frequência. Verifique informações importantes.</p>
        </div>
      </div>

      {wide ? (
        <aside className={cn("w-80 shrink-0 overflow-y-auto border-l border-line bg-surface p-4", !panelOpen && "hidden")} aria-label="Parâmetros de geração">
          <h2 className="mb-4 text-sm font-semibold">Parâmetros de geração</h2>
          {panel}
        </aside>
      ) : (
        <Dialog open={panelOpen} onOpenChange={setPanelOpen}>
          <DialogContent title="Parâmetros de geração" description="Valem para as próximas mensagens.">
            {panel}
          </DialogContent>
        </Dialog>
      )}
    </div>
  );
}
