import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FlaskConical, GitCompare, Play, Square } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { LineChart } from "@/components/charts/LineChart";
import { EmptyState, ErrorBanner, FieldLabel, Note, PageHeader, Panel, Stat, StatusBadge } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Input, Select } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { cn, formatDate, formatDuration, formatNumber } from "@/lib/utils";
import { api, errorMessage } from "@/services/api";
import type { Dataset, Experiment, HyperparamDoc, RegisteredModel, TrainingJob, TrainingJobDetail } from "@/types/api";

const ACTIVE = ["queued", "running", "cancelling"];

function NewJobDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const hp = useQuery({ queryKey: ["hyperparameters"], queryFn: () => api.get<{ defaults: Record<string, unknown>; docs: Record<string, HyperparamDoc> }>("/training/hyperparameters") });
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: () => api.get<Dataset[]>("/datasets") });
  const models = useQuery({ queryKey: ["models"], queryFn: () => api.get<{ models: RegisteredModel[] }>("/models") });
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [versionId, setVersionId] = useState<number | null>(null);
  const [baseKey, setBaseKey] = useState("qwen3-0.6b");
  const [values, setValues] = useState<Record<string, unknown>>({});

  const versions = (datasets.data ?? []).flatMap((d) => d.versions.map((v) => ({ ...v, dataset: d.name })));
  const merged = { ...(hp.data?.defaults ?? {}), ...values };
  const create = useMutation({
    mutationFn: () => {
      const docs = hp.data?.docs ?? {};
      const hyperparameters = Object.fromEntries(Object.entries(merged).filter(([k]) => k in docs));
      return api.post<TrainingJob>("/training/jobs", { name, notes: notes || null, base_model_key: baseKey, dataset_version_id: versionId, hyperparameters });
    },
    onSuccess: (job) => {
      qc.invalidateQueries({ queryKey: ["training-jobs"] });
      onOpenChange(false);
      navigate(`/training/${job.id}`);
    },
  });

  const effBatch = Number(merged.batch_size ?? 1) * Number(merged.gradient_accumulation_steps ?? 1);
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-3xl" title="Novo treino (LoRA)" description="O treino roda no worker, separado do chat. Em CPU, conte com ~10 s por exemplo processado; para datasets maiores, use uma GPU (docs/tutorials/treino-gpu-nuvem.md).">
        <form
          className="space-y-4"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate();
          }}
        >
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <FieldLabel htmlFor="job-name" label="Nome do experimento" />
              <Input id="job-name" required maxLength={128} value={name} onChange={(e) => setName(e.target.value)} placeholder="tutor-r16-lr3e-4" />
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="job-ds" label="Dataset (versão congelada)" />
              <Select id="job-ds" required value={versionId ?? ""} onChange={(e) => setVersionId(Number(e.target.value))}>
                <option value="" disabled>
                  Escolha uma versão
                </option>
                {versions.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.dataset} v{v.version} ({v.train_count} treino / {v.val_count} val.)
                  </option>
                ))}
              </Select>
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="job-base" label="Modelo base" help="Precisa ser um modelo com pesos Hugging Face (provedor Transformers)." />
              <Select id="job-base" value={baseKey} onChange={(e) => setBaseKey(e.target.value)}>
                {(models.data?.models ?? [])
                  .filter((m) => m.kind === "base" && m.provider === "transformers")
                  .map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.display_name}
                    </option>
                  ))}
              </Select>
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="job-notes" label="Hipótese / notas" />
              <Input id="job-notes" value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="O que espero observar?" />
            </div>
          </div>
          {versions.length === 0 ? <Note>Nenhuma versão de dataset disponível. Crie um dataset e congele uma versão primeiro.</Note> : null}

          <div className="grid gap-x-5 gap-y-4 border-t border-line pt-4 sm:grid-cols-2">
            {Object.entries(hp.data?.docs ?? {}).map(([key, doc]) => {
              const v = merged[key];
              if (typeof v === "boolean") {
                return (
                  <div key={key} className="flex items-center justify-between gap-3">
                    <FieldLabel label={doc.label} help={doc.help} />
                    <Switch checked={v} onCheckedChange={(c) => setValues({ ...values, [key]: c })} aria-label={doc.label} />
                  </div>
                );
              }
              if (doc.options) {
                return (
                  <div key={key} className="space-y-1.5">
                    <FieldLabel htmlFor={`hp-${key}`} label={doc.label} help={doc.help} />
                    <Select id={`hp-${key}`} value={String(v)} onChange={(e) => setValues({ ...values, [key]: e.target.value })}>
                      {doc.options.map((o) => (
                        <option key={o}>{o}</option>
                      ))}
                    </Select>
                  </div>
                );
              }
              return (
                <div key={key} className="space-y-1.5">
                  <FieldLabel htmlFor={`hp-${key}`} label={doc.label} help={doc.help} />
                  <Input
                    id={`hp-${key}`}
                    type="number"
                    min={doc.min}
                    max={doc.max}
                    step={doc.step ?? "any"}
                    value={String(v ?? "")}
                    onChange={(e) => setValues({ ...values, [key]: e.target.value === "" ? undefined : Number(e.target.value) })}
                  />
                  <p className="text-xs leading-snug text-muted">{doc.help}</p>
                </div>
              );
            })}
          </div>
          <p className="text-sm text-muted">
            Batch efetivo: <span className="tabular-nums text-text">{effBatch}</span> (batch size × gradient accumulation).
          </p>
          <ErrorBanner error={create.error ? errorMessage(create.error) : null} />
          <div className="flex justify-end">
            <Button type="submit" variant="primary" disabled={create.isPending || !versionId}>
              <Play /> Enfileirar treino
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function JobDetail({ id }: { id: string }) {
  const qc = useQueryClient();
  const { data: job, error } = useQuery({
    queryKey: ["training-job", id],
    queryFn: () => api.get<TrainingJobDetail>(`/training/jobs/${id}`),
    refetchInterval: (q) => (q.state.data && ACTIVE.includes(q.state.data.status) ? 3000 : false),
  });
  const cancel = useMutation({
    mutationFn: () => api.post(`/training/jobs/${id}/cancel`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["training-job", id] }),
  });
  const series = useMemo(() => {
    const m = job?.metrics ?? [];
    return [
      { name: "loss de treino", color: "var(--series-1)", points: m.filter((r) => r.loss != null).map((r) => ({ x: r.step, y: r.loss! })) },
      { name: "loss de validação", color: "var(--series-2)", markers: true, points: m.filter((r) => r.eval_loss != null).map((r) => ({ x: r.step, y: r.eval_loss! })) },
    ];
  }, [job?.metrics]);
  const lr = useMemo(() => [{ name: "learning rate", color: "var(--series-1)", points: (job?.metrics ?? []).filter((r) => r.learning_rate != null).map((r) => ({ x: r.step, y: r.learning_rate! })) }], [job?.metrics]);

  if (error) return <ErrorBanner error={errorMessage(error)} />;
  if (!job) return <p className="text-sm text-muted">Carregando…</p>;
  const progress = job.total_steps ? Math.min(1, (job.current_step ?? 0) / job.total_steps) : 0;
  const s = job.summary as Record<string, number | undefined>;
  const elapsed = job.started_at ? ((job.finished_at ? new Date(job.finished_at + "Z") : new Date()).getTime() - new Date(job.started_at + "Z").getTime()) / 1000 : null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-lg font-semibold">{job.name}</h2>
            <StatusBadge status={job.status} />
          </div>
          <p className="text-sm text-muted">
            {job.base_model_key} com {job.dataset_name} v{job.dataset_version_number}, criado em {formatDate(job.created_at)}
          </p>
          {job.notes ? <p className="mt-1 text-sm">{job.notes}</p> : null}
        </div>
        {["queued", "running"].includes(job.status) ? (
          <Button variant="outline" onClick={() => cancel.mutate()} disabled={cancel.isPending}>
            <Square /> Cancelar treino
          </Button>
        ) : null}
      </div>
      <ErrorBanner error={job.error} />
      <ErrorBanner error={cancel.error ? errorMessage(cancel.error) : null} />

      {job.total_steps ? (
        <div className="space-y-1.5">
          <div className="h-1.5 overflow-hidden rounded-full bg-surface-2" role="progressbar" aria-valuenow={Math.round(progress * 100)} aria-valuemin={0} aria-valuemax={100}>
            <div className="h-full bg-accent transition-[width]" style={{ width: `${progress * 100}%` }} />
          </div>
          <p className="text-xs tabular-nums text-muted">
            Passo {job.current_step ?? 0} de {job.total_steps}
          </p>
        </div>
      ) : null}

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
        <Stat label="Época" value={formatNumber(job.current_epoch, 2)} />
        <Stat label="Loss (treino)" value={formatNumber(job.last_loss, 4)} />
        <Stat label="Loss (validação)" value={formatNumber(job.last_eval_loss, 4)} />
        <Stat label="Learning rate" value={job.learning_rate != null ? job.learning_rate.toExponential(2) : "—"} />
        <Stat label="Tempo decorrido" value={formatDuration(elapsed)} />
        <Stat label="Tempo restante" value={job.eta_seconds != null ? formatDuration(job.eta_seconds) : "—"} hint={job.eta_seconds == null && job.status === "running" ? "calculável após o 1º passo" : undefined} />
      </div>

      <Panel>
        <LineChart title="Loss por passo de otimização" series={series} xLabel="passo" yLabel="loss" formatY={(v) => v.toFixed(2)} />
        <p className="mt-3 text-xs text-muted">
          Loss baixa não garante respostas boas: compare com a validação (sinal de overfitting quando ela sobe) e avalie o adaptador na tela Avaliação.
        </p>
      </Panel>
      {lr[0].points.length > 1 ? (
        <Panel>
          <LineChart title="Learning rate (warmup + scheduler)" series={lr} xLabel="passo" yLabel="learning rate" height={160} formatY={(v) => v.toExponential(1)} />
        </Panel>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Resultado">
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
            <dt className="text-muted">Adaptador</dt>
            <dd>{job.adapter_key ?? "—"}</dd>
            <dt className="text-muted">Diretório</dt>
            <dd className="break-all font-mono text-xs">{job.output_dir ?? `/training/adapters/${job.id}`}</dd>
            <dt className="text-muted">Checkpoints</dt>
            <dd className="break-all font-mono text-xs">/training/checkpoints/{job.id}</dd>
            <dt className="text-muted">Parâmetros treináveis</dt>
            <dd className="tabular-nums">{s.trainable_params ? `${formatNumber(s.trainable_params, 0)} de ${formatNumber(s.total_params, 0)}` : "—"}</dd>
            <dt className="text-muted">Perplexidade (validação)</dt>
            <dd className="tabular-nums">{formatNumber(s.eval_perplexity, 2)}</dd>
            <dt className="text-muted">Duração do treino</dt>
            <dd>{formatDuration(s.train_runtime_s)}</dd>
          </dl>
        </Panel>
        <Panel title="Hiperparâmetros e hardware">
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
            {Object.entries(job.hyperparameters)
              .filter(([k]) => k !== "target_modules")
              .map(([k, v]) => (
                <div key={k} className="contents">
                  <dt className="text-muted">{k}</dt>
                  <dd className="tabular-nums">{String(v)}</dd>
                </div>
              ))}
            {Object.entries(job.hardware)
              .filter(([k]) => ["cpu_count", "ram_total_gb", "torch", "cuda_available", "gpu", "transformers", "peft", "trl"].includes(k))
              .map(([k, v]) => (
                <div key={k} className="contents">
                  <dt className="text-muted">{k}</dt>
                  <dd>{String(v)}</dd>
                </div>
              ))}
          </dl>
        </Panel>
      </div>

      <Panel title="Logs">
        <pre className="max-h-80 overflow-auto whitespace-pre-wrap font-mono text-xs leading-relaxed">
          {job.logs.length ? job.logs.map((l) => `${formatDate(l.created_at)}  ${l.level === "ERROR" ? "ERRO " : ""}${l.message}`).join("\n") : "Sem logs ainda (aguardando o worker)."}
        </pre>
      </Panel>
    </div>
  );
}

function CompareDialog({ ids, open, onOpenChange }: { ids: string[]; open: boolean; onOpenChange: (o: boolean) => void }) {
  const { data, error } = useQuery({
    queryKey: ["compare", ids],
    queryFn: () => api.get<{ experiments: Experiment[]; differing_hyperparameters: string[] }>(`/experiments/compare?ids=${ids.join(",")}`),
    enabled: open && ids.length >= 2,
  });
  const metricKeys = ["train_loss", "eval_loss", "eval_perplexity", "train_runtime_s", "trainable_params"];
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-4xl" title="Comparar experimentos" description="Só os hiperparâmetros que diferem são listados. Métricas de loss só são comparáveis com o mesmo dataset de validação.">
        <ErrorBanner error={error ? errorMessage(error) : null} />
        {data ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm tabular-nums">
              <thead>
                <tr className="text-left">
                  <th className="py-1 pr-4 text-xs font-medium text-muted" />
                  {data.experiments.map((e) => (
                    <th key={e.id} className="py-1 pr-4 font-semibold">
                      {e.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr className="border-t border-line">
                  <td className="py-1 pr-4 text-muted">dataset</td>
                  {data.experiments.map((e) => (
                    <td key={e.id} className="py-1 pr-4">
                      {e.dataset} v{e.dataset_version}
                    </td>
                  ))}
                </tr>
                {data.differing_hyperparameters.map((k) => (
                  <tr key={k} className="border-t border-line">
                    <td className="py-1 pr-4 text-muted">{k}</td>
                    {data.experiments.map((e) => (
                      <td key={e.id} className="py-1 pr-4">
                        {String(e.hyperparameters[k])}
                      </td>
                    ))}
                  </tr>
                ))}
                {metricKeys.map((k) => (
                  <tr key={k} className="border-t border-line">
                    <td className="py-1 pr-4 text-muted">{k}</td>
                    {data.experiments.map((e) => (
                      <td key={e.id} className="py-1 pr-4">
                        {formatNumber(e.metrics[k] ?? null, 4)}
                      </td>
                    ))}
                  </tr>
                ))}
                <tr className="border-t border-line">
                  <td className="py-1 pr-4 text-muted">avaliações</td>
                  {data.experiments.map((e) => (
                    <td key={e.id} className="py-1 pr-4">
                      {e.evaluations.length ? e.evaluations.map((ev) => <Link key={ev.id} className="block text-accent hover:underline" to={`/evaluations/${ev.id}`}>{ev.name}</Link>) : "—"}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        ) : null}
      </DialogContent>
    </Dialog>
  );
}

export function TrainingPage() {
  const { jobId } = useParams();
  const [newOpen, setNewOpen] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [compareOpen, setCompareOpen] = useState(false);
  const { data: jobs, error } = useQuery({
    queryKey: ["training-jobs"],
    queryFn: () => api.get<TrainingJob[]>("/training/jobs"),
    refetchInterval: (q) => (q.state.data?.some((j) => ACTIVE.includes(j.status)) ? 4000 : 20000),
  });
  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <PageHeader
        title="Treino e experimentos"
        description="Supervised Fine-Tuning com LoRA. Cada treino é um experimento registrado: dataset versionado, hiperparâmetros, hardware, métricas e adaptador gerado."
        actions={
          <>
            <Button variant="outline" disabled={selected.length < 2} onClick={() => setCompareOpen(true)}>
              <GitCompare /> Comparar ({selected.length})
            </Button>
            <Button variant="primary" onClick={() => setNewOpen(true)}>
              <Play /> Novo treino
            </Button>
          </>
        }
      />
      <ErrorBanner error={error ? errorMessage(error) : null} />
      {jobs && jobs.length === 0 ? (
        <EmptyState icon={<FlaskConical />} title="Nenhum experimento ainda">
          Congele uma versão de dataset e inicie um treino. Com o dataset de demonstração (24 exemplos), um treino de 4 épocas leva ~15 min em CPU.
        </EmptyState>
      ) : null}
      {jobs && jobs.length > 0 ? (
        <div className="grid gap-6 lg:grid-cols-[20rem_1fr]">
          <ul className="space-y-1" aria-label="Experimentos">
            {jobs.map((j) => (
              <li key={j.id} className={cn("flex items-start gap-2 rounded-lg px-2 py-2", j.id === jobId ? "bg-accent-soft" : "hover:bg-surface-2")}>
                <input
                  type="checkbox"
                  className="mt-1"
                  checked={selected.includes(j.id)}
                  onChange={(e) => setSelected(e.target.checked ? [...selected, j.id] : selected.filter((x) => x !== j.id))}
                  aria-label={`Selecionar ${j.name} para comparação`}
                />
                <Link to={`/training/${j.id}`} className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate text-sm font-medium">{j.name}</span>
                  </div>
                  <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-muted">
                    <StatusBadge status={j.status} />
                    <span className="tabular-nums">loss {formatNumber(j.last_loss, 3)}</span>
                    <span>{formatDate(j.created_at)}</span>
                  </div>
                </Link>
              </li>
            ))}
          </ul>
          <div className="min-w-0">{jobId ? <JobDetail id={jobId} /> : <p className="text-sm text-muted">Selecione um experimento.</p>}</div>
        </div>
      ) : null}
      <NewJobDialog open={newOpen} onOpenChange={setNewOpen} />
      <CompareDialog ids={selected} open={compareOpen} onOpenChange={setCompareOpen} />
    </div>
  );
}
