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

const NAV = [
  { to: "/", label: "Chat", icon: MessageSquare, end: true },
  { to: "/models", label: "Modelos", icon: Boxes },
  { to: "/datasets", label: "Datasets", icon: Database },
  { to: "/training", label: "Treino", icon: FlaskConical },
  { to: "/evaluations", label: "Avaliação", icon: SquareStack },
  { to: "/rag", label: "Documentos (RAG)", icon: FileSearch },
  { to: "/dashboard", label: "Painel", icon: Gauge },
];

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
  return (
    <NavLink to="/models" className="flex min-w-0 items-center gap-2 rounded-lg px-2 py-1.5 text-sm hover:bg-surface-2" title="Gerenciar modelos">
      <span className={cn("size-2 shrink-0 rounded-full", dot)} aria-hidden />
      <span className="truncate">{label}</span>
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
        className="px-1"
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
    <div className={cn("group flex items-center rounded-lg", active ? "bg-surface-2" : "hover:bg-surface-2")}>
      <NavLink to={`/c/${conv.id}`} onClick={onNavigate} className="min-w-0 flex-1 truncate px-2.5 py-1.5 text-sm" title={conv.title}>
        {conv.title}
      </NavLink>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button
            className="mr-1 rounded-md p-1 text-muted opacity-100 hover:text-text md:opacity-0 md:group-hover:opacity-100 md:focus-visible:opacity-100 data-[state=open]:opacity-100"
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

function Sidebar({ onNavigate }: { onNavigate: () => void }) {
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [pageSize, setPageSize] = useState(30);
  const { data, isLoading, error } = useQuery({
    queryKey: ["conversations", pageSize],
    queryFn: () => api.get<Page<Conversation>>(`/conversations?page=1&page_size=${pageSize}`),
  });

  return (
    <div className="flex h-full flex-col gap-3 p-3">
      <div className="flex items-center justify-between px-1">
        <span className="text-[15px] font-semibold tracking-tight">ALCHAT</span>
        <Button
          size="sm"
          variant="outline"
          onClick={() => {
            navigate("/");
            onNavigate();
          }}
        >
          <Plus /> Nova conversa
        </Button>
      </div>

      <nav className="space-y-0.5" aria-label="Seções">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={onNavigate}
            className={({ isActive }) =>
              cn("flex items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-sm", isActive && !conversationId ? "bg-accent-soft font-medium text-accent" : "text-text hover:bg-surface-2")
            }
          >
            <Icon className="size-4 shrink-0" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="min-h-0 flex-1 overflow-y-auto border-t border-line pt-3">
        <div className="mb-1 px-2.5 text-xs font-medium text-muted">Conversas</div>
        {isLoading ? <p className="px-2.5 text-sm text-muted">Carregando…</p> : null}
        {error ? <p className="px-2.5 text-sm text-danger">{errorMessage(error)}</p> : null}
        {data && data.items.length === 0 ? <p className="px-2.5 text-sm text-muted">Suas conversas aparecerão aqui.</p> : null}
        <div className="space-y-0.5">
          {data?.items.map((c) => (
            <ConversationItem key={c.id} conv={c} active={c.id === conversationId} onNavigate={onNavigate} />
          ))}
        </div>
        {data && data.total > data.items.length ? (
          <button className="mt-1 px-2.5 py-1 text-sm text-accent hover:underline" onClick={() => setPageSize((n) => Math.min(n + 30, 100))}>
            Mostrar mais ({data.total - data.items.length})
          </button>
        ) : null}
      </div>

      <div className="flex items-center gap-1 border-t border-line pt-3">
        <div className="min-w-0 flex-1">
          <ModelPill />
        </div>
        <Button size="icon" variant="ghost" onClick={() => setSettingsOpen(true)} aria-label="Configurações">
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
          <div className="absolute inset-0 bg-black/40" onClick={() => setMobileOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-[85vw] max-w-80 border-r border-line bg-surface">
            <button className="absolute right-2 top-2 rounded-md p-1.5 text-muted" onClick={() => setMobileOpen(false)} aria-label="Fechar menu">
              <X className="size-4" />
            </button>
            <Sidebar onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center gap-2 border-b border-line px-3 py-2 md:hidden">
          <Button size="icon" variant="ghost" onClick={() => setMobileOpen(true)} aria-label="Abrir menu">
            <Menu />
          </Button>
          <span className="font-semibold">ALCHAT</span>
        </div>
        <main className={cn("min-h-0 flex-1", isChat ? "overflow-hidden" : "overflow-y-auto")}>
          <Outlet />
        </main>
      </div>
    </div>
  );
}
