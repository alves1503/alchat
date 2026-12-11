import { useQuery } from "@tanstack/react-query";
import { CircleAlert, CircleCheck } from "lucide-react";
import { Link } from "react-router-dom";
import { LineChart } from "@/components/charts/LineChart";
import { ErrorBanner, Note, PageHeader, Panel, Stat, StatGrid, StatusBadge } from "@/components/common";
import { formatBytes, formatDate, formatDuration, formatMs, formatNumber } from "@/lib/utils";
import { api, errorMessage } from "@/services/api";
import type { Health, Metrics } from "@/types/api";

const SERVICE_LABELS: Record<string, string> = {
  mysql: "MySQL",
  redis: "Redis",
  qdrant: "Qdrant",
  worker: "Worker (RQ)",
  ollama: "Ollama",
};

export function DashboardPage() {
  const metrics = useQuery({ queryKey: ["metrics"], queryFn: () => api.get<Metrics>("/system/metrics"), refetchInterval: 10000 });
  const health = useQuery({ queryKey: ["health"], queryFn: () => api.get<Health>("/system/health"), refetchInterval: 15000 });
  const m = metrics.data;
  // O histórico vem do mais recente para o mais antigo; o gráfico lê da esquerda (antigo) para a direita.
  const history = [...(m?.inference.history ?? [])].reverse().filter((r) => r.status === "ok");
  const tpsPoints = history.flatMap((r, i) => (r.tokens_per_second != null ? [{ x: i + 1, y: r.tokens_per_second }] : []));
  const ttftPoints = history.flatMap((r, i) => (r.ttft_ms != null ? [{ x: i + 1, y: r.ttft_ms / 1000 }] : []));
  const totalPoints = history.flatMap((r, i) => (r.latency_ms != null ? [{ x: i + 1, y: r.latency_ms / 1000 }] : []));

  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <PageHeader
        title="Painel"
        description="Medições reais desta máquina e deste processo. O que não é possível medir aparece como indisponível, com o motivo."
      />
      <ErrorBanner error={metrics.error ? errorMessage(metrics.error) : null} />

      {m ? (
        <>
          <StatGrid className="grid-cols-2 md:grid-cols-4">
            <Stat label="Modelo carregado" value={m.model.model_key ?? "nenhum"} hint={m.model.status} />
            <Stat label="Pesos em memória" value={formatBytes(m.model.info?.memory_bytes)} hint={m.model.info ? String(m.model.info.details.dtype ?? "") : undefined} />
            <Stat label="RAM disponível" value={formatBytes(m.system.ram_available_bytes)} hint={`de ${formatBytes(m.system.ram_total_bytes)} (${m.system.scope})`} />
            <Stat label="CPU" value={`${formatNumber(m.system.cpu_percent, 0)}%`} hint={`${m.system.cpu_count} vCPUs visíveis`} />
            <Stat label="Respostas geradas" value={m.inference.count} hint={m.inference.errors ? `${m.inference.errors} com erro` : "nenhum erro"} />
            <Stat label="Tokens/s (média)" value={formatNumber(m.inference.avg_tokens_per_second, 2)} />
            <Stat label="1º token (média)" value={formatMs(m.inference.avg_ttft_ms)} />
            <Stat label="Backend no ar há" value={formatDuration(m.uptime_s)} hint={`RSS ${formatBytes(m.system.backend_rss_bytes)}`} />
          </StatGrid>

          <div className="grid gap-4 lg:grid-cols-2">
            <Panel title="Velocidade de geração por resposta">
              {tpsPoints.length ? (
                <LineChart title="Tokens por segundo em cada resposta" series={[{ name: "tokens/s", color: "var(--series-1)", points: tpsPoints, markers: true }]} xLabel="resposta (mais antiga → mais recente)" yLabel="tokens/s" formatX={(v) => `#${v}`} />
              ) : (
                <p className="text-sm text-muted">Nenhuma resposta registrada ainda. Converse no chat para gerar dados.</p>
              )}
            </Panel>
            <Panel title="Latência por resposta">
              {totalPoints.length ? (
                <LineChart
                  title="Tempo até o primeiro token e tempo total, em segundos"
                  series={[
                    { name: "total", color: "var(--series-1)", points: totalPoints, markers: true },
                    { name: "1º token", color: "var(--series-2)", points: ttftPoints, markers: true },
                  ]}
                  xLabel="resposta (mais antiga → mais recente)"
                  yLabel="segundos"
                  formatX={(v) => `#${v}`}
                  formatY={(v) => `${v.toFixed(1)} s`}
                />
              ) : (
                <p className="text-sm text-muted">Sem dados ainda.</p>
              )}
            </Panel>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Panel title="Serviços">
              <ErrorBanner error={health.error ? errorMessage(health.error) : null} />
              <ul className="divide-y divide-line text-sm">
                {Object.entries(health.data?.services ?? {}).map(([name, s]) => {
                  const optional = health.data?.optional.includes(name);
                  return (
                    <li key={name} className="flex items-start gap-2 py-2">
                      {s.ok ? <CircleCheck className="mt-0.5 size-4 text-ok" aria-label="ok" /> : <CircleAlert className={optional ? "mt-0.5 size-4 text-muted" : "mt-0.5 size-4 text-danger"} aria-label="indisponível" />}
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="font-medium">{SERVICE_LABELS[name] ?? name}</span>
                          {optional ? <span className="text-xs text-muted">opcional</span> : null}
                          {s.latency_ms != null ? <span className="ml-auto text-xs tabular-nums text-muted">{formatMs(s.latency_ms)}</span> : null}
                        </div>
                        <div className="truncate text-xs text-muted" title={s.detail}>
                          {s.detail}
                        </div>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </Panel>
            <Panel title="Dados guardados">
              <dl className="grid grid-cols-2 gap-y-2 text-sm tabular-nums">
                <dt className="text-muted">Conversas</dt>
                <dd>{m.counts.conversations}</dd>
                <dt className="text-muted">Mensagens</dt>
                <dd>{m.counts.messages}</dd>
                <dt className="text-muted">Documentos (RAG)</dt>
                <dd>{m.counts.rag_documents}</dd>
                <dt className="text-muted">Vetores no Qdrant</dt>
                <dd>{m.counts.rag_vectors ?? "indisponível"}</dd>
                <dt className="text-muted">Tokens gerados</dt>
                <dd>{m.inference.total_completion_tokens.toLocaleString("pt-BR")}</dd>
                <dt className="text-muted">Tokens de prompt</dt>
                <dd>{m.inference.total_prompt_tokens.toLocaleString("pt-BR")}</dd>
              </dl>
            </Panel>
          </div>

          <Panel title="Treinos recentes">
            {m.training.length === 0 ? (
              <p className="text-sm text-muted">Nenhum treino ainda.</p>
            ) : (
              <table className="w-full text-sm tabular-nums">
                <thead className="text-left text-xs text-muted">
                  <tr>
                    <th className="py-1 pr-3 font-medium">Nome</th>
                    <th className="py-1 pr-3 font-medium">Status</th>
                    <th className="py-1 pr-3 font-medium">Passo</th>
                    <th className="py-1 pr-3 font-medium">Loss</th>
                    <th className="py-1 pr-3 font-medium">Loss de validação</th>
                    <th className="py-1 font-medium">Criado</th>
                  </tr>
                </thead>
                <tbody>
                  {m.training.map((t) => (
                    <tr key={t.id} className="border-t border-line">
                      <td className="py-1.5 pr-3">
                        <Link className="text-accent hover:underline" to={`/training/${t.id}`}>
                          {t.name}
                        </Link>
                      </td>
                      <td className="py-1.5 pr-3">
                        <StatusBadge status={t.status} />
                      </td>
                      <td className="py-1.5 pr-3">{t.total_steps ? `${t.current_step ?? 0}/${t.total_steps}` : "—"}</td>
                      <td className="py-1.5 pr-3">{formatNumber(t.last_loss, 3)}</td>
                      <td className="py-1.5 pr-3">{formatNumber(t.last_eval_loss, 3)}</td>
                      <td className="py-1.5 text-muted">{formatDate(t.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </Panel>

          {Object.keys(m.unavailable).length ? (
            <Panel title="Métricas indisponíveis">
              <ul className="space-y-1.5 text-sm">
                {Object.entries(m.unavailable).map(([k, why]) => (
                  <li key={k}>
                    <span className="font-medium">{k}</span>: <span className="text-muted">{why}</span>
                  </li>
                ))}
              </ul>
            </Panel>
          ) : null}
          <Note>Atualizado em {formatDate(m.generated_at)}. Valores de CPU e RAM referem-se ao que o contêiner do backend enxerga.</Note>
        </>
      ) : metrics.isLoading ? (
        <p className="text-sm text-muted">Carregando métricas…</p>
      ) : null}
    </div>
  );
}
