import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, FileUp, GitCommitVertical, Pencil, Plus, Trash2 } from "lucide-react";
import { useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { EmptyState, ErrorBanner, FieldLabel, Note, PageHeader, Panel } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Input, Select, Textarea } from "@/components/ui/input";
import { cn, formatDate } from "@/lib/utils";
import { api, errorMessage } from "@/services/api";
import type { Dataset, DatasetRecord, DatasetVersion, Page, Turn } from "@/types/api";

function CreateDatasetDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [form, setForm] = useState({ name: "", description: "", source: "manual", license: "" });
  const create = useMutation({
    mutationFn: () => api.post<Dataset>("/datasets", { ...form, license: form.license || null, description: form.description || null }),
    onSuccess: (ds) => {
      qc.invalidateQueries({ queryKey: ["datasets"] });
      onOpenChange(false);
      navigate(`/datasets/${ds.id}`);
    },
  });
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Novo dataset" description="Registre de onde vêm os dados: isso fica associado a todo treino feito com eles.">
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault();
            create.mutate();
          }}
        >
          <div className="space-y-1.5">
            <FieldLabel htmlFor="ds-name" label="Nome" />
            <Input id="ds-name" required maxLength={128} pattern="[\w .\-]+" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="tutor-ia-ptbr" />
          </div>
          <div className="space-y-1.5">
            <FieldLabel htmlFor="ds-desc" label="Descrição" />
            <Textarea id="ds-desc" rows={2} value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <FieldLabel htmlFor="ds-src" label="Origem" help="Autoria própria, URL do dataset público, etc." />
              <Input id="ds-src" required value={form.source} onChange={(e) => setForm({ ...form, source: e.target.value })} />
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="ds-lic" label="Licença" />
              <Input id="ds-lic" value={form.license} onChange={(e) => setForm({ ...form, license: e.target.value })} placeholder="ex.: CC-BY-4.0" />
            </div>
          </div>
          <Note>Não inclua dados pessoais ou sensíveis: o modelo pode memorizá-los e reproduzi-los.</Note>
          <ErrorBanner error={create.error ? errorMessage(create.error) : null} />
          <div className="flex justify-end">
            <Button type="submit" variant="primary" disabled={create.isPending}>
              Criar dataset
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function RecordEditor({ datasetId, record, open, onOpenChange }: { datasetId: string; record: DatasetRecord | null; open: boolean; onOpenChange: (o: boolean) => void }) {
  const qc = useQueryClient();
  const [turns, setTurns] = useState<Turn[]>(
    record?.messages?.length ? record.messages : [{ role: "user", content: "" }, { role: "assistant", content: "" }],
  );
  const save = useMutation({
    mutationFn: () =>
      record ? api.put<DatasetRecord>(`/datasets/${datasetId}/records/${record.id}`, { messages: turns }) : api.post<DatasetRecord>(`/datasets/${datasetId}/records`, { messages: turns }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["records", datasetId] });
      qc.invalidateQueries({ queryKey: ["datasets"] });
      onOpenChange(false);
    },
  });
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-2xl" title={record ? `Editar exemplo #${record.id}` : "Novo exemplo"} description="A loss do treino é calculada só nas mensagens do assistant.">
        <div className="space-y-3">
          {turns.map((t, i) => (
            <div key={i} className="space-y-1.5 rounded-lg border border-line p-2.5">
              <div className="flex items-center gap-2">
                <Select className="h-8 w-36" value={t.role} onChange={(e) => setTurns(turns.map((x, j) => (j === i ? { ...x, role: e.target.value as Turn["role"] } : x)))} aria-label="Papel">
                  <option value="system">system</option>
                  <option value="user">user</option>
                  <option value="assistant">assistant</option>
                </Select>
                <Button type="button" size="iconSm" variant="ghost" className="ml-auto" onClick={() => setTurns(turns.filter((_, j) => j !== i))} aria-label="Remover mensagem">
                  <Trash2 />
                </Button>
              </div>
              <Textarea rows={3} value={t.content} onChange={(e) => setTurns(turns.map((x, j) => (j === i ? { ...x, content: e.target.value } : x)))} aria-label={`Conteúdo da mensagem ${i + 1}`} />
            </div>
          ))}
          <Button type="button" size="sm" variant="ghost" onClick={() => setTurns([...turns, { role: turns.at(-1)?.role === "user" ? "assistant" : "user", content: "" }])}>
            <Plus /> Adicionar mensagem
          </Button>
          <ErrorBanner error={save.error ? errorMessage(save.error) : null} />
          <div className="flex justify-end">
            <Button variant="primary" onClick={() => save.mutate()} disabled={save.isPending}>
              Salvar exemplo
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

function VersionDialog({ datasetId, open, onOpenChange }: { datasetId: string; open: boolean; onOpenChange: (o: boolean) => void }) {
  const qc = useQueryClient();
  const [ratio, setRatio] = useState(0.2);
  const [seed, setSeed] = useState(42);
  const [notes, setNotes] = useState("");
  const create = useMutation({
    mutationFn: () => api.post<DatasetVersion>(`/datasets/${datasetId}/versions`, { validation_ratio: ratio, seed, notes: notes || null }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["datasets"] });
      onOpenChange(false);
    },
  });
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Congelar versão" description="Valida todos os exemplos, embaralha com a seed e separa treino/validação em arquivos imutáveis com checksum. Treinos sempre usam uma versão.">
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <FieldLabel htmlFor="v-ratio" label="Fração de validação" help="Parte dos exemplos separada para medir generalização (não usada para aprender)." />
              <Input id="v-ratio" type="number" min={0} max={0.5} step={0.05} value={ratio} onChange={(e) => setRatio(Number(e.target.value))} />
            </div>
            <div className="space-y-1.5">
              <FieldLabel htmlFor="v-seed" label="Seed do embaralhamento" />
              <Input id="v-seed" type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
            </div>
          </div>
          <div className="space-y-1.5">
            <FieldLabel htmlFor="v-notes" label="Notas" />
            <Textarea id="v-notes" rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="O que mudou nesta versão?" />
          </div>
          <ErrorBanner error={create.error ? errorMessage(create.error) : null} />
          <div className="flex justify-end">
            <Button variant="primary" onClick={() => create.mutate()} disabled={create.isPending}>
              Congelar versão
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

function DatasetDetail({ ds }: { ds: Dataset }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const fileRef = useRef<HTMLInputElement>(null);
  const [page, setPage] = useState(1);
  const [onlyInvalid, setOnlyInvalid] = useState(false);
  const [editing, setEditing] = useState<DatasetRecord | null | "new">(null);
  const [versionOpen, setVersionOpen] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [importResult, setImportResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const records = useQuery({
    queryKey: ["records", ds.id, page, onlyInvalid],
    queryFn: () => api.get<Page<DatasetRecord>>(`/datasets/${ds.id}/records?page=${page}&page_size=20&only_invalid=${onlyInvalid}`),
  });
  const invalidate = () => {
    qc.invalidateQueries({ queryKey: ["records", ds.id] });
    qc.invalidateQueries({ queryKey: ["datasets"] });
  };
  const importFile = useMutation({
    mutationFn: (file: File) => {
      const fd = new FormData();
      fd.append("file", file);
      return api.upload<{ imported: number; valid: number; invalid: number; errors: { index: number; errors: string[] }[] }>(`/datasets/${ds.id}/import`, fd);
    },
    onSuccess: (r) => {
      setImportResult(
        `${r.imported} exemplos importados: ${r.valid} válidos, ${r.invalid} inválidos.` + (r.errors.length ? ` Primeiro erro (linha ${r.errors[0].index + 1}): ${r.errors[0].errors[0]}` : ""),
      );
      invalidate();
    },
    onError: (e) => setError(errorMessage(e)),
  });
  const removeRecord = useMutation({ mutationFn: (id: number) => api.del(`/datasets/${ds.id}/records/${id}`), onSuccess: invalidate, onError: (e) => setError(errorMessage(e)) });
  const removeDataset = useMutation({
    mutationFn: () => api.del(`/datasets/${ds.id}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["datasets"] });
      navigate("/datasets");
    },
    onError: (e) => setError(errorMessage(e)),
  });
  const totalPages = records.data ? Math.max(1, Math.ceil(records.data.total / records.data.page_size)) : 1;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">{ds.name}</h2>
          <p className="text-sm text-muted">{ds.description || "Sem descrição."}</p>
          <p className="mt-1 text-xs text-muted">
            Origem: {ds.source} {ds.license ? `| Licença: ${ds.license}` : ""}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <input
            ref={fileRef}
            type="file"
            accept=".json,.jsonl,application/json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) importFile.mutate(f);
              e.target.value = "";
            }}
          />
          <Button variant="outline" onClick={() => fileRef.current?.click()} disabled={importFile.isPending}>
            <FileUp /> {importFile.isPending ? "Importando…" : "Importar JSON/JSONL"}
          </Button>
          <Button variant="outline" onClick={() => setEditing("new")}>
            <Plus /> Exemplo
          </Button>
          <Button variant="primary" onClick={() => setVersionOpen(true)} disabled={!ds.stats.records}>
            <GitCommitVertical /> Congelar versão
          </Button>
        </div>
      </div>

      <ErrorBanner error={error} />
      {importResult ? <Note>{importResult}</Note> : null}

      <div className="flex flex-wrap gap-6 text-sm">
        <span>
          <span className="font-semibold tabular-nums">{ds.stats.records}</span> <span className="text-muted">exemplos</span>
        </span>
        <span>
          <span className="font-semibold tabular-nums">{ds.stats.valid}</span> <span className="text-muted">válidos</span>
        </span>
        <span className={cn(ds.stats.invalid && "text-danger")}>
          <span className="font-semibold tabular-nums">{ds.stats.invalid}</span> inválidos
        </span>
      </div>

      <Panel title="Versões">
        {ds.versions.length === 0 ? (
          <p className="text-sm text-muted">Nenhuma versão ainda. Congele uma versão para poder treinar.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-muted">
                <tr>
                  <th className="py-1 pr-3 font-medium">Versão</th>
                  <th className="py-1 pr-3 font-medium">Treino / validação</th>
                  <th className="py-1 pr-3 font-medium">Seed</th>
                  <th className="py-1 pr-3 font-medium">Checksum</th>
                  <th className="py-1 pr-3 font-medium">Criada</th>
                  <th className="py-1 font-medium">Notas</th>
                </tr>
              </thead>
              <tbody className="tabular-nums">
                {ds.versions.map((v) => (
                  <tr key={v.id} className="border-t border-line">
                    <td className="py-1.5 pr-3 font-medium">v{v.version}</td>
                    <td className="py-1.5 pr-3">
                      {v.train_count} / {v.val_count}
                    </td>
                    <td className="py-1.5 pr-3">{v.seed}</td>
                    <td className="py-1.5 pr-3 font-mono text-xs" title={v.checksum}>
                      {v.checksum.slice(0, 12)}
                    </td>
                    <td className="py-1.5 pr-3">{formatDate(v.created_at)}</td>
                    <td className="py-1.5 text-muted">{v.notes ?? ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title="Exemplos"
        actions={
          <label className="flex items-center gap-2 text-sm text-muted">
            <input
              type="checkbox"
              checked={onlyInvalid}
              onChange={(e) => {
                setOnlyInvalid(e.target.checked);
                setPage(1);
              }}
            />
            Só inválidos
          </label>
        }
      >
        {records.isLoading ? <p className="text-sm text-muted">Carregando…</p> : null}
        {records.data?.items.length === 0 ? <p className="text-sm text-muted">Nenhum exemplo. Importe um arquivo JSONL ou adicione manualmente.</p> : null}
        <div className="space-y-3">
          {records.data?.items.map((r) => (
            <article key={r.id} className={cn("rounded-lg border p-3", r.is_valid ? "border-line" : "border-danger/50")}>
              <div className="mb-2 flex items-center gap-2 text-xs text-muted">
                <span className="tabular-nums">#{r.id}</span>
                {r.is_valid ? <Badge tone="ok">válido</Badge> : <Badge tone="danger">inválido</Badge>}
                <span className="truncate">{r.source}</span>
                <div className="ml-auto flex gap-1">
                  <Button size="iconSm" variant="ghost" onClick={() => setEditing(r)} aria-label={`Editar exemplo ${r.id}`}>
                    <Pencil />
                  </Button>
                  <Button size="iconSm" variant="ghost" onClick={() => removeRecord.mutate(r.id)} aria-label={`Excluir exemplo ${r.id}`}>
                    <Trash2 />
                  </Button>
                </div>
              </div>
              <div className="space-y-1.5 text-sm">
                {r.messages.map((m, i) => (
                  <div key={i} className="grid grid-cols-[5.5rem_1fr] gap-2">
                    <span className={cn("text-xs font-medium", m.role === "assistant" ? "text-accent" : "text-muted")}>{m.role}</span>
                    <span className="line-clamp-4 whitespace-pre-wrap">{m.content}</span>
                  </div>
                ))}
              </div>
              {r.validation_errors.length ? (
                <ul className="mt-2 list-disc pl-5 text-xs text-danger">
                  {r.validation_errors.map((e) => (
                    <li key={e}>{e}</li>
                  ))}
                </ul>
              ) : null}
            </article>
          ))}
        </div>
        {totalPages > 1 ? (
          <div className="mt-4 flex items-center justify-center gap-3 text-sm">
            <Button size="sm" variant="ghost" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
              Anterior
            </Button>
            <span className="tabular-nums text-muted">
              {page} de {totalPages}
            </span>
            <Button size="sm" variant="ghost" disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)}>
              Próxima
            </Button>
          </div>
        ) : null}
      </Panel>

      <div className="flex justify-end">
        <Button variant="ghost" className="text-danger" onClick={() => setConfirmDelete(true)}>
          <Trash2 /> Excluir dataset
        </Button>
      </div>

      {editing ? <RecordEditor key={editing === "new" ? "new" : editing.id} datasetId={ds.id} record={editing === "new" ? null : editing} open onOpenChange={(o) => !o && setEditing(null)} /> : null}
      <VersionDialog datasetId={ds.id} open={versionOpen} onOpenChange={setVersionOpen} />
      <Dialog open={confirmDelete} onOpenChange={setConfirmDelete}>
        <DialogContent title="Excluir dataset?" description="Exemplos e versões serão apagados. Treinos que usaram este dataset continuam registrados, mas não poderão ser refeitos.">
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => setConfirmDelete(false)}>
              Manter
            </Button>
            <Button variant="danger" onClick={() => removeDataset.mutate()}>
              Excluir dataset
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

export function DatasetsPage() {
  const { datasetId } = useParams();
  const [createOpen, setCreateOpen] = useState(false);
  const { data, isLoading, error } = useQuery({ queryKey: ["datasets"], queryFn: () => api.get<Dataset[]>("/datasets") });
  const selected = data?.find((d) => d.id === datasetId);

  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <PageHeader
        title="Datasets"
        description='Exemplos de conversa no formato {"messages": [...]} para Supervised Fine-Tuning. Edite o rascunho à vontade; treinos usam versões congeladas.'
        actions={
          <Button variant="primary" onClick={() => setCreateOpen(true)}>
            <Plus /> Novo dataset
          </Button>
        }
      />
      <ErrorBanner error={error ? errorMessage(error) : null} />
      {isLoading ? <p className="text-sm text-muted">Carregando…</p> : null}
      {data && data.length === 0 ? (
        <EmptyState icon={<Database />} title="Nenhum dataset ainda">
          Crie um dataset e importe <code>training/datasets/alchat_tutor_ptbr.jsonl</code> para experimentar.
        </EmptyState>
      ) : null}
      {data && data.length > 0 ? (
        <div className="grid gap-6 lg:grid-cols-[16rem_1fr]">
          <nav className="space-y-1" aria-label="Datasets">
            {data.map((d) => (
              <Link
                key={d.id}
                to={`/datasets/${d.id}`}
                className={cn("block rounded-lg px-3 py-2 text-sm", d.id === datasetId ? "bg-accent-soft text-accent" : "hover:bg-surface-2")}
              >
                <div className="truncate font-medium">{d.name}</div>
                <div className="text-xs text-muted">
                  {d.stats.records} exemplos, {d.versions.length} versões
                </div>
              </Link>
            ))}
          </nav>
          <div className="min-w-0">{selected ? <DatasetDetail key={selected.id} ds={selected} /> : <p className="text-sm text-muted">Selecione um dataset.</p>}</div>
        </div>
      ) : null}
      <CreateDatasetDialog open={createOpen} onOpenChange={setCreateOpen} />
    </div>
  );
}
