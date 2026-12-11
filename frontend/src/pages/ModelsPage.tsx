import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderSearch, Power, PowerOff } from "lucide-react";
import { useState } from "react";
import { ErrorBanner, Note, PageHeader, Panel, Stat, StatusBadge } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api, errorMessage } from "@/services/api";
import type { ModelStatus, RegisteredModel } from "@/types/api";
import { formatBytes, formatDate } from "@/lib/utils";

interface ModelsResponse {
  models: RegisteredModel[];
  status: ModelStatus;
}

const PARAM_LABELS: Record<string, string> = {
  parameters_total: "Parâmetros",
  layers: "Camadas",
  attention_heads_q: "Cabeças Q",
  attention_heads_kv: "Cabeças KV",
  context_length: "Contexto máximo",
  vocab_size: "Vocabulário",
  precision: "Precisão",
  lora_r: "LoRA r",
  lora_alpha: "LoRA alpha",
};

export function ModelsPage() {
  const qc = useQueryClient();
  const [error, setError] = useState<string | null>(null);
  const [scanMsg, setScanMsg] = useState<string | null>(null);
  const { data, isLoading } = useQuery({
    queryKey: ["models"],
    queryFn: () => api.get<ModelsResponse>("/models"),
    refetchInterval: (q) => (q.state.data?.status.status === "loading" ? 1500 : 15000),
  });
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["models"] });
    qc.invalidateQueries({ queryKey: ["model-status"] });
  };
  const load = useMutation({ mutationFn: (key: string) => api.post("/models/load", { key }), onSuccess: refresh, onError: (e) => setError(errorMessage(e)) });
  const unload = useMutation({ mutationFn: () => api.post("/models/unload"), onSuccess: refresh, onError: (e) => setError(errorMessage(e)) });
  const scan = useMutation({
    mutationFn: () => api.post<RegisteredModel[]>("/models/adapters/scan"),
    onSuccess: (r) => {
      setScanMsg(`${r.length} adaptador(es) encontrado(s) em training/adapters.`);
      refresh();
    },
    onError: (e) => setError(errorMessage(e)),
  });

  const st = data?.status;
  const info = st?.info;
  const details = (info?.details ?? {}) as Record<string, unknown>;

  return (
    <div className="mx-auto w-full max-w-5xl space-y-6 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <PageHeader
        title="Modelos"
        description="Apenas um modelo fica carregado por vez para caber na RAM. Os pesos originais nunca são alterados: adaptadores LoRA são aplicados só em memória."
        actions={
          <Button variant="outline" onClick={() => scan.mutate()} disabled={scan.isPending}>
            <FolderSearch /> Procurar adaptadores
          </Button>
        }
      />
      <ErrorBanner error={error} />
      {scanMsg ? <Note>{scanMsg}</Note> : null}

      <Panel title="Modelo ativo">
        {!st ? (
          <p className="text-sm text-muted">Consultando…</p>
        ) : (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <StatusBadge status={st.status} />
              <span className="font-medium">{st.model_key ?? st.loading_model_key ?? "Nenhum"}</span>
              {st.provider ? <Badge>{st.provider}</Badge> : null}
              {st.status === "loading" ? <span className="text-sm text-muted">{Math.round(st.loading_elapsed_s ?? 0)} s</span> : null}
            </div>
            <ErrorBanner error={st.status === "error" ? st.error : null} />
            {info ? (
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <Stat label="Memória dos pesos" value={formatBytes(info.memory_bytes)} hint="sem KV cache/ativações" />
                <Stat label="Tempo de carga" value={info.load_seconds != null ? `${info.load_seconds} s` : "—"} />
                <Stat label="Precisão" value={String(details.dtype ?? details.quantization ?? "—")} />
                <Stat label="Threads de CPU" value={String(details.torch_threads ?? "—")} />
                {details.num_parameters ? <Stat label="Parâmetros" value={`${(Number(details.num_parameters) / 1e6).toFixed(0)} M`} /> : null}
                {details.num_hidden_layers ? <Stat label="Camadas" value={String(details.num_hidden_layers)} /> : null}
                {details.num_attention_heads ? <Stat label="Cabeças Q / KV" value={`${details.num_attention_heads} / ${details.num_key_value_heads}`} hint="GQA: KV compartilhado" /> : null}
                {details.max_position_embeddings ? <Stat label="Posições máximas" value={String(details.max_position_embeddings)} /> : null}
              </div>
            ) : null}
            {st.status === "loaded" ? (
              <Button variant="outline" onClick={() => unload.mutate()} disabled={unload.isPending || st.generating}>
                <PowerOff /> Descarregar
              </Button>
            ) : null}
          </div>
        )}
      </Panel>

      {isLoading ? <p className="text-sm text-muted">Carregando catálogo…</p> : null}
      <div className="space-y-3">
        {data?.models.map((m) => {
          const params = Object.entries(m.parameters).filter(([k]) => k in PARAM_LABELS && m.parameters[k] != null);
          const isLoading = st?.status === "loading" && st.loading_model_key === m.key;
          return (
            <section key={m.key} className="rounded-xl border border-line bg-surface p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="font-semibold">{m.display_name}</h2>
                    {m.is_active ? <StatusBadge status="loaded" /> : null}
                    <Badge tone={m.kind === "adapter" ? "accent" : "neutral"}>{m.kind === "adapter" ? "adaptador LoRA" : "modelo base"}</Badge>
                    <Badge>{m.provider}</Badge>
                  </div>
                  {m.description ? <p className="text-sm text-muted">{m.description}</p> : null}
                  <dl className="grid grid-cols-[auto_1fr] gap-x-3 text-sm">
                    <dt className="text-muted">Origem</dt>
                    <dd className="break-all">{m.source}</dd>
                    <dt className="text-muted">Versão</dt>
                    <dd>{m.revision ?? "—"}</dd>
                    <dt className="text-muted">Licença</dt>
                    <dd>{m.license ?? "—"}</dd>
                    <dt className="text-muted">Registrado</dt>
                    <dd>{formatDate(m.created_at)}</dd>
                  </dl>
                </div>
                <Button variant={m.is_active ? "secondary" : "primary"} onClick={() => load.mutate(m.key)} disabled={m.is_active || st?.status === "loading"}>
                  <Power /> {isLoading ? "Carregando…" : m.is_active ? "Em uso" : "Carregar"}
                </Button>
              </div>
              {params.length ? (
                <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 border-t border-line pt-3 text-sm">
                  {params.map(([k, v]) => (
                    <span key={k}>
                      <span className="text-muted">{PARAM_LABELS[k]}</span> {String(v)}
                    </span>
                  ))}
                </div>
              ) : null}
              {m.provider === "ollama" ? (
                <p className="mt-3 text-xs text-muted">Requer o serviço Ollama: docker compose --profile ollama up -d. O primeiro carregamento baixa ~520 MB.</p>
              ) : null}
            </section>
          );
        })}
      </div>
    </div>
  );
}
