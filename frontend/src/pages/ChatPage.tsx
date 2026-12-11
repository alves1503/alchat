import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, Binary, BookOpen, Braces, Brain, Library, Loader2, SlidersHorizontal, Square, Thermometer } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { type UIMessage, MessageView } from "@/components/chat/MessageView";
import { ParamsPanel } from "@/components/chat/ParamsPanel";
import { ErrorBanner } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Tooltip } from "@/components/ui/tooltip";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { cn } from "@/lib/utils";
import { api, ApiError, errorMessage } from "@/services/api";
import { streamChat } from "@/services/sse";
import { updateSettings, useSettings } from "@/stores/settings";
import type { Conversation, ConversationDetail, ModelStatus, Page } from "@/types/api";

// O robô 3D (three.js) só é baixado quando a tela vazia aparece.
const BitGreeter = lazy(() => import("@/components/chat/BitGreeter"));

const PAGE = 40;
const STAGE = "h-[240px] sm:h-[280px]";

const STARTERS = [
  { icon: Binary, text: "Explique o que é um token, com um exemplo", bit: "Tokens são os pedacinhos de texto que eu leio e escrevo." },
  { icon: Thermometer, text: "Como a temperature muda as suas respostas?", bit: "Temperature alta me deixa criativo. Alta demais, confuso." },
  { icon: Library, text: "Qual a diferença entre RAG e fine-tuning?", bit: "Um coloca documentos no prompt. O outro muda meus pesos." },
  { icon: Braces, text: "Mostre como inverter uma string em Python", bit: "Código curto eu consigo. Revise antes de usar!" },
];

function ToggleChip({ pressed, onToggle, icon, label, help }: { pressed: boolean; onToggle: () => void; icon: React.ReactNode; label: string; help: string }) {
  return (
    <Tooltip content={help}>
      <button
        type="button"
        aria-pressed={pressed}
        onClick={onToggle}
        className={cn(
          "inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition-colors [&_svg]:size-3.5",
          pressed ? "border-accent/30 bg-accent-soft text-accent" : "border-line text-muted hover:bg-surface-2 hover:text-text",
        )}
      >
        {icon}
        {label}
      </button>
    </Tooltip>
  );
}

function Composer({ onSend, onStop, streaming, disabled }: { onSend: (t: string) => void; onStop: () => void; streaming: boolean; disabled: boolean }) {
  const settings = useSettings();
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
      data-bit-composer
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
      onClick={(e) => e.target === e.currentTarget && ref.current?.focus()}
      className="rounded-2xl border border-line-strong bg-surface shadow-[0_1px_2px_rgb(0_0_0/0.04),0_10px_28px_-14px_rgb(0_0_0/0.16)] transition-[border-color,box-shadow] focus-within:border-accent focus-within:ring-4 focus-within:ring-accent/10"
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
        placeholder={disabled ? "Carregue um modelo para conversar" : "Pergunte algo ao modelo (Shift+Enter quebra a linha)"}
        className="block max-h-56 min-h-11 w-full resize-none bg-transparent px-4 pb-1 pt-3 leading-relaxed outline-none placeholder:text-muted"
        aria-label="Mensagem"
        maxLength={32000}
      />
      <div className="flex items-center gap-1.5 px-2.5 pb-2.5 pt-1">
        <ToggleChip
          pressed={settings.useRag}
          onToggle={() => updateSettings({ useRag: !settings.useRag })}
          icon={<BookOpen />}
          label="Documentos"
          help="Busca trechos nos documentos indexados (RAG) e os coloca no prompt. Não altera o modelo."
        />
        <ToggleChip
          pressed={settings.params.enable_thinking}
          onToggle={() => updateSettings({ params: { ...settings.params, enable_thinking: !settings.params.enable_thinking } })}
          icon={<Brain />}
          label="Raciocínio"
          help="O modelo escreve um raciocínio antes de responder. Ajuda em lógica, mas multiplica o tempo em CPU."
        />
        <div className="ml-auto">
          {streaming ? (
            <Button type="button" size="icon" variant="secondary" onClick={onStop} aria-label="Parar geração" className="size-8 rounded-lg">
              <Square className="!size-3.5 fill-current" />
            </Button>
          ) : (
            <Button type="submit" size="icon" variant="primary" disabled={!text.trim() || disabled} aria-label="Enviar" className="size-8 rounded-lg">
              <ArrowUp />
            </Button>
          )}
        </div>
      </div>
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
      <p className="mt-3 flex items-center justify-center gap-2 text-sm text-muted">
        <Loader2 className="size-4 animate-spin" /> Carregando {status.loading_model_key}… ({Math.round(status.loading_elapsed_s ?? 0)} s)
      </p>
    );
  }
  return (
    <div className="mx-auto mt-3 max-w-[52ch] space-y-4">
      <p className="text-muted">Nenhum modelo está carregado. O Qwen3 0.6B roda em CPU; o primeiro carregamento baixa ~1,5 GB.</p>
      <Button variant="primary" size="lg" onClick={() => load.mutate()} disabled={load.isPending} data-bit-load data-bit-say="Clique e eu ganho um cérebro de 0,6 bilhão de parâmetros!">
        {load.isPending ? <Loader2 className="animate-spin" /> : null}
        Carregar Qwen3 0.6B
      </Button>
      <ErrorBanner className="text-left" error={status?.status === "error" ? status.error : load.error ? errorMessage(load.error) : null} />
    </div>
  );
}

function StarterPrompts({ onPick }: { onPick: (t: string) => void }) {
  return (
    <div className="mt-8 grid gap-2 sm:grid-cols-2" data-bit-starters>
      {STARTERS.map(({ icon: Icon, text, bit }) => (
        <button
          key={text}
          type="button"
          onClick={() => onPick(text)}
          data-bit-say={bit}
          className="group flex items-start gap-3 rounded-xl border border-line bg-surface px-3.5 py-3 text-left text-sm leading-snug text-text/90 transition-colors hover:border-accent/40 hover:bg-accent-soft/50 hover:text-text"
        >
          <Icon className="mt-px size-4 shrink-0 text-muted transition-colors group-hover:text-accent" />
          <span>{text}</span>
        </button>
      ))}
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
  // Mesma chave da primeira página da barra lateral: reaproveita o cache, sem requisição extra.
  const { data: recent } = useQuery({
    queryKey: ["conversations", 30],
    queryFn: () => api.get<Page<Conversation>>("/conversations?page=1&page_size=30"),
  });
  const title = conversationId ? recent?.items.find((c) => c.id === conversationId)?.title : null;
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
  const empty = !messages.length && !loadingHistory;

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Altura h-14 no desktop: alinha com a linha da marca na barra lateral. */}
        <header className="flex h-12 shrink-0 items-center gap-3 px-4 sm:px-6 md:h-14">
          <h1 className={cn("min-w-0 flex-1 truncate text-sm", title ? "font-medium" : "text-muted")}>{conversationId ? (title ?? "") : "Nova conversa"}</h1>
          <Button
            size="sm"
            variant={panelOpen ? "secondary" : "ghost"}
            onClick={() => setPanelOpen((o) => !o)}
            aria-expanded={panelOpen}
            data-bit-say="Temperature, top-p, seed… os botões do meu cérebro."
          >
            <SlidersHorizontal /> Parâmetros
          </Button>
        </header>

        <div
          ref={scrollRef}
          className="min-h-0 flex-1 overflow-y-auto"
          onScroll={(e) => {
            const el = e.currentTarget;
            stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          {empty ? (
            <div className="mx-auto flex min-h-full w-full max-w-3xl flex-col justify-center px-4 pb-8 sm:px-6">
              <Suspense fallback={<div className={STAGE} />}>
                <BitGreeter status={status} className={STAGE} />
              </Suspense>
              <div className="text-center">
                <h2 className="text-[26px] font-semibold leading-tight tracking-tight sm:text-[30px]">O que vamos investigar hoje?</h2>
                {modelReady ? (
                  <p className="mx-auto mt-2.5 max-w-[56ch] text-muted">
                    Você está conversando com <span className="font-medium text-text">{status?.model_key}</span>, executado localmente em CPU. Cada resposta mostra suas
                    próprias medições: tokens, velocidade e tempo até o primeiro token.
                  </p>
                ) : (
                  <NoModel status={status} />
                )}
              </div>
              {modelReady ? <StarterPrompts onPick={send} /> : null}
              <ErrorBanner error={error} className="mt-6" />
            </div>
          ) : (
            <div className="mx-auto w-full max-w-3xl px-4 py-6 sm:px-6">
              {hasMore ? (
                <div className="mb-6 text-center">
                  <Button size="sm" variant="ghost" onClick={loadOlder}>
                    Carregar mensagens anteriores
                  </Button>
                </div>
              ) : null}
              {loadingHistory ? (
                <p className="flex items-center gap-2 text-sm text-muted">
                  <Loader2 className="size-4 animate-spin" /> Carregando conversa…
                </p>
              ) : null}
              <div className="space-y-8">
                {messages.map((m) => (
                  <MessageView key={m.id} m={m} />
                ))}
              </div>
              <ErrorBanner error={error} className="mt-6" />
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        <div className="mx-auto w-full max-w-3xl px-4 pb-3 sm:px-6 sm:pb-4">
          <Composer onSend={send} onStop={() => abortRef.current?.abort()} streaming={streaming} disabled={!modelReady} />
          <p className="mt-2 text-center text-xs text-muted">Modelos pequenos erram com frequência. Verifique informações importantes.</p>
        </div>
      </div>

      {wide ? (
        <aside className={cn("w-80 shrink-0 overflow-y-auto border-l border-line bg-surface", !panelOpen && "hidden")} aria-label="Parâmetros de geração">
          <div className="flex h-14 items-center border-b border-line px-5">
            <h2 className="text-sm font-semibold">Parâmetros de geração</h2>
          </div>
          <div className="p-5">{panel}</div>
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
