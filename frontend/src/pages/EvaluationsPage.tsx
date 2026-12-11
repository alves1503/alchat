import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Play, SquareStack, X } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { EmptyState, ErrorBanner, FieldLabel, Note, PageHeader, Panel, StatusBadge } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Input, Select } from "@/components/ui/input";
import { cn, formatDate, formatMs, formatNumber } from "@/lib/utils";
import { api, errorMessage } from "@/services/api";
import type { Dataset, Evaluation, EvaluationDetail, EvaluationResult, RegisteredModel } from "@/types/api";

function NewEvaluationDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const models = useQuery({ queryKey: ["models"], queryFn: () => api.get<{ models: RegisteredModel[] }>("/models") });
  const sets = useQuery({ queryKey: ["prompt-sets"], queryFn: () => api.get<string[]>("/evaluations/prompt-sets") });
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: () => api.get<Dataset[]>("/datasets") });
  const adapters = (models.data?.models ?? []).filter((m) => m.kind === "adapter");
  const [form, setForm] = useState({ name: "", adapter_key: "", prompt_set: "default", dataset_version_id: "", consistency_samples: 2, max_new_tokens: 160 });
  const create = useMutation({
    mutationFn: () =>
      api.post<Evaluation>("/evaluations", {
        ...form,
        adapter_key: form.adapter_key || null,
        dataset_version_id: form.dataset_version_id ? Number(form.dataset_version_id) : null,
      }),
    onSuccess: (ev) => {
      qc.invalidateQueries({ queryKey: ["evaluations"] });
      onOpenChange(false);
      navigate(`/evaluations/${ev.id}`);
    },
  });
  const calls = 1 + form.consistency_samples;
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-xl" title="Nova avaliação" description="Roda as mesmas perguntas fixas no modelo base e no adaptador, com os mesmos parâmetros, no worker.">
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate();
          }}
        >
          <div className="space-y-1.5">
            <FieldLabel htmlFor="ev-name" label="Nome" />
            <Input id="ev-name" required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="base-vs-tutor-r16" />
          </div>
          <div className="space-y-1.5">
            <FieldLabel htmlFor="ev-adapter" label="Adaptador" help="Sem adaptador, só o modelo base é avaliado (útil como linha de base)." />
            <Select id="ev-adapter" value={form.adapter_key} onChange={(e) => setForm({ ...form, adapter_key: e.target.value })}>
              <option value="">Apenas o modelo base</option>
              {adapters.map((a) => (
                <option key={a.key} value={a.key}>
                  {a.key} — {a.description}
                </option>
              ))}
            </Select>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <FieldLabel htmlFor="ev-set" label="Conjunto de perguntas" help="Arquivos em training/evaluations/prompt_sets. Cada pergunta declara as checagens de formato." />
              <Select id="ev-set" value={form.prompt_set} onChange={(e) => setForm({ ...form, prompt_set: e.target.value })}>
                {(sets.data ?? []).map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </Select>
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="ev-ppl" label="Perplexidade em" help="Calcula a perplexidade nas respostas do split de validação desta versão. Só faz sentido com dados do mesmo domínio do treino." />
              <Select id="ev-ppl" value={form.dataset_version_id} onChange={(e) => setForm({ ...form, dataset_version_id: e.target.value })}>
                <option value="">Não calcular</option>
                {(datasets.data ?? []).flatMap((d) =>
                  d.versions.map((v) => (
                    <option key={v.id} value={v.id}>
                      {d.name} v{v.version} (validação: {v.val_count})
                    </option>
                  )),
                )}
              </Select>
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="ev-cons" label="Amostras de consistência" help="Gerações extras com temperatura 0.7 para medir o quanto as respostas variam. 0 desativa." />
              <Input id="ev-cons" type="number" min={0} max={5} value={form.consistency_samples} onChange={(e) => setForm({ ...form, consistency_samples: Number(e.target.value) })} />
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="ev-max" label="Max new tokens" />
              <Input id="ev-max" type="number" min={16} max={1024} value={form.max_new_tokens} onChange={(e) => setForm({ ...form, max_new_tokens: Number(e.target.value) })} />
            </div>
          </div>
          <Note>
            Cada pergunta gera {calls} resposta(s) por variante. Em CPU, um conjunto de 8 perguntas com adaptador leva de 10 a 25 minutos.
          </Note>
          <ErrorBanner error={create.error ? errorMessage(create.error) : null} />
          <div className="flex justify-end">
            <Button type="submit" variant="primary" disabled={create.isPending}>
              <Play /> Enfileirar avaliação
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function ScoreButtons({ evaluationId, result }: { evaluationId: string; result: EvaluationResult }) {
  const qc = useQueryClient();
  const set = useMutation({
    mutationFn: (score: number | null) => api.patch(`/evaluations/${evaluationId}/results/${result.id}`, { human_score: score }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["evaluation", evaluationId] }),
  });
  return (
    <div className="flex items-center gap-1" role="group" aria-label="Sua nota (1 a 5)">
      <span className="mr-1 text-xs text-muted">Sua nota</span>
      {[1, 2, 3, 4, 5].map((n) => (
        <button
          key={n}
          type="button"
          onClick={() => set.mutate(result.human_score === n ? null : n)}
          className={cn("size-7 rounded-md border text-xs tabular-nums", result.human_score === n ? "border-accent bg-accent text-accent-text" : "border-line hover:bg-surface-2")}
          aria-pressed={result.human_score === n}
        >
          {n}
        </button>
      ))}
      {set.error ? <span className="ml-2 text-xs text-danger">{errorMessage(set.error)}</span> : null}
    </div>
  );
}

function ResultCard({ evaluationId, r }: { evaluationId: string; r: EvaluationResult }) {
  return (
    <div className="flex min-w-0 flex-col gap-2 rounded-lg border border-line p-3">
      <div className="flex items-center justify-between text-xs text-muted">
        <span className="font-medium text-text">{r.variant === "base" ? "Modelo base" : "Com adaptador"}</span>
        <span className="tabular-nums">
          {formatMs(r.latency_ms)}, {r.completion_tokens ?? "—"} tokens
        </span>
      </div>
      <p className="whitespace-pre-wrap text-sm">{r.output || <span className="text-muted">(resposta vazia)</span>}</p>
      <ul className="space-y-0.5 text-xs">
        {Object.entries(r.checks).map(([name, ok]) => (
          <li key={name} className={cn("flex items-center gap-1", ok ? "text-ok" : "text-danger")}>
            {ok ? <Check className="size-3.5" /> : <X className="size-3.5" />}
            <span className="text-text">{name}</span>
          </li>
        ))}
      </ul>
      <div className="mt-auto flex flex-wrap items-center justify-between gap-2 border-t border-line pt-2 text-xs text-muted">
        <span className="tabular-nums">
          checagens {formatNumber(r.auto_score != null ? r.auto_score * 100 : null, 0)}%{r.consistency != null ? `, consistência ${r.consistency.toFixed(2)}` : ""}
        </span>
        <ScoreButtons evaluationId={evaluationId} result={r} />
      </div>
    </div>
  );
}

function EvaluationView({ id }: { id: string }) {
  const { data: ev, error } = useQuery({
    queryKey: ["evaluation", id],
    queryFn: () => api.get<EvaluationDetail>(`/evaluations/${id}`),
    refetchInterval: (q) => (q.state.data && ["queued", "running"].includes(q.state.data.status) ? 4000 : false),
  });
  const grouped = useMemo(() => {
    const map = new Map<string, EvaluationResult[]>();
    for (const r of ev?.results ?? []) map.set(r.prompt_id, [...(map.get(r.prompt_id) ?? []), r]);
    return [...map.entries()];
  }, [ev?.results]);
  if (error) return <ErrorBanner error={errorMessage(error)} />;
  if (!ev) return <p className="text-sm text-muted">Carregando…</p>;
  const variants = (["base", "adapter"] as const).filter((v) => ev.summary[v] || ev.results.some((r) => r.variant === v));
  const human = (v: string) => {
    const scores = ev.results.filter((r) => r.variant === v && r.human_score != null).map((r) => r.human_score!);
    return scores.length ? `${(scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1)} (${scores.length})` : "—";
  };
  const rows: { label: string; get: (v: "base" | "adapter") => string; help: string }[] = [
    { label: "Checagens aprovadas", get: (v) => (ev.summary[v]?.mean_auto_score != null ? `${Math.round(ev.summary[v]!.mean_auto_score! * 100)}%` : "—"), help: "Fração das checagens de formato que passaram." },
    { label: "Consistência", get: (v) => formatNumber(ev.summary[v]?.mean_consistency, 2), help: "Similaridade lexical média entre amostras (1 = sempre igual)." },
    { label: "Perplexidade (validação)", get: (v) => formatNumber(ev.summary[v]?.perplexity?.perplexity, 2), help: "Menor = o modelo considera as respostas de referência mais prováveis." },
    { label: "Latência média", get: (v) => formatMs(ev.summary[v]?.mean_latency_ms), help: "Tempo médio por resposta (greedy)." },
    { label: "Tokens/s", get: (v) => formatNumber(ev.summary[v]?.tokens_per_second, 2), help: "" },
    { label: "Nota humana média", get: (v) => human(v), help: "Suas notas de 1 a 5 nesta tela." },
  ];
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-lg font-semibold">{ev.name}</h2>
            <StatusBadge status={ev.status} />
          </div>
          <p className="text-sm text-muted">
            Conjunto "{ev.prompt_set}", criado em {formatDate(ev.created_at)}
            {ev.training_job_id ? (
              <>
                , experimento{" "}
                <Link className="text-accent hover:underline" to={`/training/${ev.training_job_id}`}>
                  ver treino
                </Link>
              </>
            ) : null}
          </p>
        </div>
      </div>
      <ErrorBanner error={ev.error} />

      <Panel title="Resumo">
        <div className="overflow-x-auto">
          <table className="w-full text-sm tabular-nums">
            <thead className="text-left text-xs text-muted">
              <tr>
                <th className="py-1 pr-4 font-medium">Métrica</th>
                {variants.map((v) => (
                  <th key={v} className="py-1 pr-4 font-medium">
                    {v === "base" ? "Modelo base" : "Com adaptador"}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.label} className="border-t border-line" title={row.help}>
                  <td className="py-1.5 pr-4 text-muted">{row.label}</td>
                  {variants.map((v) => (
                    <td key={v} className="py-1.5 pr-4">
                      {row.get(v)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Note className="mt-4">
          As checagens medem forma (tamanho, termos, regex), não se a resposta está correta. Consistência é lexical, não semântica. Perplexidade só é comparável no mesmo
          texto e tokenizer. Use sua nota para julgar qualidade.
        </Note>
      </Panel>

      <div className="space-y-4">
        {grouped.map(([pid, results]) => (
          <section key={pid} className="space-y-2">
            <h3 className="text-sm font-medium">{results[0].prompt}</h3>
            <div className={cn("grid gap-3", results.length > 1 && "md:grid-cols-2")}>
              {results.map((r) => (
                <ResultCard key={r.id} evaluationId={ev.id} r={r} />
              ))}
            </div>
          </section>
        ))}
      </div>

      <Panel title="Logs">
        <pre className="max-h-60 overflow-auto whitespace-pre-wrap font-mono text-xs">{ev.logs.map((l) => `${formatDate(l.created_at)}  ${l.message}`).join("\n") || "Aguardando o worker."}</pre>
      </Panel>
    </div>
  );
}

export function EvaluationsPage() {
  const { evaluationId } = useParams();
  const [open, setOpen] = useState(false);
  const { data, error } = useQuery({
    queryKey: ["evaluations"],
    queryFn: () => api.get<Evaluation[]>("/evaluations"),
    refetchInterval: (q) => (q.state.data?.some((e) => ["queued", "running"].includes(e.status)) ? 5000 : 30000),
  });
  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <PageHeader
        title="Avaliação"
        description="Compare o modelo original com o ajustado nas mesmas perguntas. A loss do treino sozinha não diz se o modelo ficou melhor."
        actions={
          <Button variant="primary" onClick={() => setOpen(true)}>
            <Play /> Nova avaliação
          </Button>
        }
      />
      <ErrorBanner error={error ? errorMessage(error) : null} />
      {data && data.length === 0 ? (
        <EmptyState icon={<SquareStack />} title="Nenhuma avaliação ainda">
          Treine um adaptador e compare-o com o modelo base usando o conjunto "estilo-alchat".
        </EmptyState>
      ) : null}
      {data && data.length > 0 ? (
        <div className="grid gap-6 lg:grid-cols-[18rem_1fr]">
          <nav className="space-y-1" aria-label="Avaliações">
            {data.map((e) => (
              <Link key={e.id} to={`/evaluations/${e.id}`} className={cn("block rounded-lg px-3 py-2", e.id === evaluationId ? "bg-accent-soft" : "hover:bg-surface-2")}>
                <div className="truncate text-sm font-medium">{e.name}</div>
                <div className="mt-0.5 flex items-center gap-2 text-xs text-muted">
                  <StatusBadge status={e.status} />
                  {formatDate(e.created_at)}
                </div>
              </Link>
            ))}
          </nav>
          <div className="min-w-0">{evaluationId ? <EvaluationView id={evaluationId} /> : <p className="text-sm text-muted">Selecione uma avaliação.</p>}</div>
        </div>
      ) : null}
      <NewEvaluationDialog open={open} onOpenChange={setOpen} />
    </div>
  );
}
