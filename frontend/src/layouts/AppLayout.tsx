import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Boxes,
  Database,
  FileSearch,
  FlaskConical,
  Gauge,
  Menu,
  MessageSquare,
  MoreHorizontal,
  Pencil,
  Plus,
  Settings,
  SquareStack,
  Trash2,
  X,
} from "lucide-react";
import { useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate, useParams } from "react-router-dom";
import { SettingsDialog } from "@/components/common/SettingsDialog";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { api, errorMessage } from "@/services/api";
import type { Conversation, ModelStatus, Page } from "@/types/api";
import { cn } from "@/lib/utils";

// `bit` é o comentário do robô da tela inicial quando o item recebe o mouse ou o foco.
const NAV = [
  { to: "/", label: "Chat", icon: MessageSquare, end: true, bit: "É aqui que a gente conversa." },
  { to: "/models", label: "Modelos", icon: Boxes, bit: "Lá você escolhe qual cérebro eu uso." },
  { to: "/datasets", label: "Datasets", icon: Database, bit: "Exemplos de perguntas e respostas para me treinar." },
  { to: "/training", label: "Treino", icon: FlaskConical, bit: "Onde eu aprendo coisas novas com LoRA." },
  { to: "/evaluations", label: "Avaliação", icon: SquareStack, bit: "Compara o modelo base com o ajustado, lado a lado." },
  { to: "/rag", label: "Documentos (RAG)", icon: FileSearch, bit: "Envie PDFs e eu consulto antes de responder." },
  { to: "/dashboard", label: "Painel", icon: Gauge, bit: "Minhas medições: tokens por segundo, RAM e CPU." },
];

export function BrandMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("size-7 shrink-0", className)} aria-hidden="true">
      <rect width="32" height="32" rx="9" fill="var(--accent)" />
      <path d="M9.5 22 16 9.5 22.5 22" stroke="var(--accent-text)" strokeWidth="3" fill="none" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="16" cy="18.4" r="1.7" fill="var(--accent-text)" />
    </svg>
  );
}

function Brand() {
  return (
    <span className="flex items-center gap-2.5">
      <BrandMark />
      <span className="text-[15px] font-semibold tracking-tight">ALCHAT</span>
    </span>
  );
}

function ModelPill() {
  const { data } = useQuery({
    queryKey: ["model-status"],
    queryFn: () => api.get<ModelStatus>("/models/status"),
    refetchInterval: (q) => (q.state.data?.status === "loading" ? 1500 : 10000),
  });
  const status = data?.status ?? "unloaded";
  const dot = { loaded: "bg-ok", loading: "bg-warning animate-pulse", error: "bg-danger", unloaded: "bg-line-strong" }[status];
  const label =
    status === "loaded" ? data?.model_key : status === "loading" ? `Carregando ${data?.loading_model_key}…` : status === "error" ? "Erro ao carregar" : "Nenhum modelo";
  const caption = status === "loaded" ? "Modelo ativo" : status === "loading" ? "Aguarde" : "Gerenciar modelos";
  return (
    <NavLink
      to="/models"
      className="flex min-w-0 items-center gap-2.5 rounded-lg px-2 py-1.5 hover:bg-surface-2"
      title="Gerenciar modelos"
      data-bit-say={status === "loaded" ? "Esse é o cérebro que estou usando agora." : "Clique aqui para escolher meu cérebro."}
    >
      <span className="relative grid size-7 shrink-0 place-items-center rounded-md border border-line bg-surface-2">
        <Boxes className="size-3.5 text-muted" />
        <span className={cn("absolute -right-0.5 -top-0.5 size-2.5 rounded-full ring-2 ring-surface", dot)} aria-hidden />
      </span>
      <span className="min-w-0 leading-tight">
        <span className="block truncate text-sm font-medium">{label}</span>
        <span className="block truncate text-xs text-muted">{caption}</span>
      </span>
    </NavLink>
  );
}

function ConversationItem({ conv, active, onNavigate }: { conv: Conversation; active: boolean; onNavigate: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [renaming, setRenaming] = useState(false);
  const [title, setTitle] = useState(conv.title);
  const [confirm, setConfirm] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const rename = useMutation({
    mutationFn: (t: string) => api.patch(`/conversations/${conv.id}`, { title: t }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["conversations"] }),
    onError: (e) => setError(errorMessage(e)),
  });
  const remove = useMutation({
    mutationFn: () => api.del(`/conversations/${conv.id}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["conversations"] });
      setConfirm(false);
      if (active) navigate("/");
    },
    onError: (e) => setError(errorMessage(e)),
  });

  if (renaming) {
    return (
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (title.trim()) rename.mutate(title.trim());
          setRenaming(false);
        }}
      >
        <Input autoFocus value={title} onChange={(e) => setTitle(e.target.value)} onBlur={() => setRenaming(false)} className="h-8" aria-label="Novo título" maxLength={200} />
      </form>
    );
  }
  return (
    <div className={cn("group relative flex h-8 items-center rounded-lg", active ? "bg-surface-2" : "hover:bg-surface-2")}>
      {active ? <span className="absolute inset-y-1.5 left-0 w-0.5 rounded-full bg-accent" aria-hidden /> : null}
      <NavLink
        to={`/c/${conv.id}`}
        onClick={onNavigate}
        className={cn("min-w-0 flex-1 truncate px-2.5 text-sm leading-8", active ? "font-medium text-text" : "text-text/85")}
        title={conv.title}
        aria-current={active ? "page" : undefined}
      >
        {conv.title}
      </NavLink>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button
            className="mr-1 grid size-6 place-items-center rounded-md text-muted opacity-100 hover:bg-line hover:text-text md:opacity-0 md:group-hover:opacity-100 md:focus-visible:opacity-100 data-[state=open]:opacity-100"
            aria-label={`Ações da conversa ${conv.title}`}
          >
            <MoreHorizontal className="size-4" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem onSelect={() => setRenaming(true)}>
            <Pencil /> Renomear
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => setConfirm(true)} className="text-danger">
            <Trash2 /> Excluir
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent title="Excluir conversa?" description={`"${conv.title}" e todas as suas mensagens serão apagadas permanentemente.`}>
          {error ? <p className="mb-3 text-sm text-danger">{error}</p> : null}
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => setConfirm(false)}>
              Manter
            </Button>
            <Button variant="danger" onClick={() => remove.mutate()} disabled={remove.isPending}>
              Excluir conversa
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

function Sidebar({ onNavigate, onClose }: { onNavigate: () => void; onClose?: () => void }) {
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [pageSize, setPageSize] = useState(30);
  const { data, isLoading, error } = useQuery({
    queryKey: ["conversations", pageSize],
    queryFn: () => api.get<Page<Conversation>>(`/conversations?page=1&page_size=${pageSize}`),
  });

  return (
    <div className="flex h-full flex-col">
      {/* Mesma altura do cabeçalho do chat (h-14): as duas colunas compartilham a mesma linha horizontal. */}
      <div className="flex h-14 shrink-0 items-center justify-between px-4">
        <Brand />
        {onClose ? (
          <Button size="iconSm" variant="ghost" onClick={onClose} aria-label="Fechar menu">
            <X />
          </Button>
        ) : null}
      </div>

      <div className="px-3">
        <Button
          variant="outline"
          className="w-full justify-start gap-2.5 bg-surface px-2.5"
          onClick={() => {
            navigate("/");
            onNavigate();
          }}
          data-bit-say="Página em branco. Adoro!"
        >
          <Plus /> Nova conversa
        </Button>
      </div>

      <nav className="mt-3 space-y-0.5 px-3" aria-label="Seções">
        {NAV.map(({ to, label, icon: Icon, end, bit }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={onNavigate}
            data-bit-say={bit}
            className={({ isActive }) =>
              cn(
                "flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-sm transition-colors",
                isActive && !conversationId ? "bg-accent-soft font-medium text-accent" : "text-text/85 hover:bg-surface-2 hover:text-text",
              )
            }
          >
            <Icon className="size-4 shrink-0" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="mx-3 mt-4 flex min-h-0 flex-1 flex-col border-t border-line pt-4">
        <h2 className="mb-1.5 px-2.5 text-xs font-medium text-muted">Conversas</h2>
        <div className="-mx-1 min-h-0 flex-1 overflow-y-auto px-1 pb-2">
          {isLoading ? <p className="px-2.5 text-sm text-muted">Carregando…</p> : null}
          {error ? <p className="px-2.5 text-sm text-danger">{errorMessage(error)}</p> : null}
          {data && data.items.length === 0 ? <p className="px-2.5 text-sm text-muted">Suas conversas aparecerão aqui.</p> : null}
          <div className="space-y-px">
            {data?.items.map((c) => (
              <ConversationItem key={c.id} conv={c} active={c.id === conversationId} onNavigate={onNavigate} />
            ))}
          </div>
          {data && data.total > data.items.length ? (
            <button className="mt-1 h-8 px-2.5 text-sm text-accent hover:underline" onClick={() => setPageSize((n) => Math.min(n + 30, 100))}>
              Mostrar mais ({data.total - data.items.length})
            </button>
          ) : null}
        </div>
      </div>

      <div className="mx-3 flex items-center gap-1 border-t border-line py-3">
        <div className="min-w-0 flex-1">
          <ModelPill />
        </div>
        <Button size="icon" variant="ghost" onClick={() => setSettingsOpen(true)} aria-label="Configurações" data-bit-say="Tema e chave de administrador ficam aqui.">
          <Settings />
        </Button>
      </div>
      <SettingsDialog open={settingsOpen} onOpenChange={setSettingsOpen} />
    </div>
  );
}

export function AppLayout() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const isChat = location.pathname === "/" || location.pathname.startsWith("/c/");
  return (
    <div className="flex h-full">
      <aside className="hidden w-72 shrink-0 border-r border-line bg-surface md:block">
        <Sidebar onNavigate={() => undefined} />
      </aside>

      {mobileOpen ? (
        <div className="fixed inset-0 z-40 md:hidden">
          <div className="anim-overlay absolute inset-0 bg-black/45" data-state="open" onClick={() => setMobileOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-[85vw] max-w-80 animate-[slide-in_200ms_ease-out] border-r border-line bg-surface shadow-2xl">
            <Sidebar onNavigate={() => setMobileOpen(false)} onClose={() => setMobileOpen(false)} />
          </aside>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-surface px-2 md:hidden">
          <Button size="icon" variant="ghost" onClick={() => setMobileOpen(true)} aria-label="Abrir menu">
            <Menu />
          </Button>
          <Brand />
        </div>
        <main className={cn("min-h-0 flex-1", isChat ? "overflow-hidden" : "overflow-y-auto")}>
          <Outlet />
        </main>
      </div>
    </div>
  );
}
