import { AlertTriangle, CheckCircle2, CircleDashed, Info, Loader2, XCircle } from "lucide-react";
import type * as React from "react";
import { Badge } from "@/components/ui/badge";
import { Tooltip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

export function PageHeader({ title, description, actions }: { title: string; description?: string; actions?: React.ReactNode }) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-3 border-b border-line pb-4">
      <div className="min-w-0">
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {description ? <p className="mt-1 max-w-[70ch] text-sm text-muted">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </header>
  );
}

export function ErrorBanner({ error, className }: { error: string | null | undefined; className?: string }) {
  if (!error) return null;
  return (
    <div role="alert" className={cn("flex items-start gap-2 rounded-lg bg-danger-soft px-3 py-2 text-sm text-danger", className)}>
      <AlertTriangle className="mt-0.5 size-4 shrink-0" />
      <span className="min-w-0 break-words">{error}</span>
    </div>
  );
}

export function Note({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={cn("flex items-start gap-2 rounded-lg border border-line bg-surface-2 px-3 py-2 text-sm text-muted", className)}>
      <Info className="mt-0.5 size-4 shrink-0" />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function EmptyState({ icon, title, children }: { icon: React.ReactNode; title: string; children?: React.ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-line-strong px-6 py-12 text-center">
      <div className="text-muted [&_svg]:size-6">{icon}</div>
      <p className="font-medium">{title}</p>
      {children ? <div className="max-w-md text-sm text-muted">{children}</div> : null}
    </div>
  );
}

const STATUS: Record<string, { label: string; tone: "neutral" | "accent" | "ok" | "warning" | "danger"; icon: React.ReactNode }> = {
  queued: { label: "Na fila", tone: "neutral", icon: <CircleDashed className="size-3" /> },
  running: { label: "Executando", tone: "accent", icon: <Loader2 className="size-3 animate-spin" /> },
  processing: { label: "Processando", tone: "accent", icon: <Loader2 className="size-3 animate-spin" /> },
  loading: { label: "Carregando", tone: "accent", icon: <Loader2 className="size-3 animate-spin" /> },
  cancelling: { label: "Cancelando", tone: "warning", icon: <Loader2 className="size-3 animate-spin" /> },
  completed: { label: "Concluído", tone: "ok", icon: <CheckCircle2 className="size-3" /> },
  indexed: { label: "Indexado", tone: "ok", icon: <CheckCircle2 className="size-3" /> },
  loaded: { label: "Carregado", tone: "ok", icon: <CheckCircle2 className="size-3" /> },
  failed: { label: "Falhou", tone: "danger", icon: <XCircle className="size-3" /> },
  error: { label: "Erro", tone: "danger", icon: <XCircle className="size-3" /> },
  cancelled: { label: "Cancelado", tone: "neutral", icon: <XCircle className="size-3" /> },
  unloaded: { label: "Descarregado", tone: "neutral", icon: <CircleDashed className="size-3" /> },
};

export function StatusBadge({ status }: { status: string }) {
  const s = STATUS[status] ?? { label: status, tone: "neutral" as const, icon: null };
  return (
    <Badge tone={s.tone}>
      {s.icon}
      {s.label}
    </Badge>
  );
}

/** Rótulo de campo com explicação acessível (tooltip + texto para leitores de tela). */
export function FieldLabel({ htmlFor, label, help, value }: { htmlFor?: string; label: string; help?: string; value?: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <label htmlFor={htmlFor} className="flex items-center gap-1.5 text-sm font-medium">
        {label}
        {help ? (
          <Tooltip content={help}>
            <button type="button" className="text-muted hover:text-text" aria-label={`O que é ${label}?`}>
              <Info className="size-3.5" />
            </button>
          </Tooltip>
        ) : null}
      </label>
      {value !== undefined ? <span className="text-sm tabular-nums text-muted">{value}</span> : null}
    </div>
  );
}

export function Stat({ label, value, hint }: { label: string; value: React.ReactNode; hint?: string }) {
  return (
    <div className="min-w-0">
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-0.5 truncate text-lg font-semibold tabular-nums">{value}</div>
      {hint ? <div className="text-xs text-muted">{hint}</div> : null}
    </div>
  );
}

export function Panel({ title, actions, children, className }: { title?: string; actions?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <section className={cn("rounded-xl border border-line bg-surface", className)}>
      {title ? (
        <div className="flex items-center justify-between gap-2 border-b border-line px-4 py-2.5">
          <h2 className="text-sm font-semibold">{title}</h2>
          {actions}
        </div>
      ) : null}
      <div className="p-4">{children}</div>
    </section>
  );
}
