import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FileSearch, Search, Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { EmptyState, ErrorBanner, FieldLabel, Note, PageHeader, Panel, StatusBadge } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { formatBytes, formatDate } from "@/lib/utils";
import { api, errorMessage } from "@/services/api";
import type { RagDocument, Source } from "@/types/api";

export function RagPage() {
  const qc = useQueryClient();
  const fileRef = useRef<HTMLInputElement>(null);
  const [chunkSize, setChunkSize] = useState(800);
  const [overlap, setOverlap] = useState(120);
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(4);
  const [threshold, setThreshold] = useState(0.35);
  const docs = useQuery({
    queryKey: ["rag-docs"],
    queryFn: () => api.get<RagDocument[]>("/rag/documents"),
    refetchInterval: (q) => (q.state.data?.some((d) => d.status === "queued" || d.status === "processing") ? 2500 : false),
  });
  const upload = useMutation({
    mutationFn: (file: File) => {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("chunk_size", String(chunkSize));
      fd.append("chunk_overlap", String(overlap));
      return api.upload<RagDocument>("/rag/documents", fd);
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["rag-docs"] }),
  });
  const remove = useMutation({ mutationFn: (id: string) => api.del(`/rag/documents/${id}`), onSuccess: () => qc.invalidateQueries({ queryKey: ["rag-docs"] }) });
  const search = useMutation({ mutationFn: () => api.post<Source[]>("/rag/search", { query, top_k: topK, score_threshold: threshold }) });

  return (
    <div className="mx-auto w-full max-w-5xl space-y-6 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
      <PageHeader
        title="Documentos (RAG)"
        description="Documentos viram trechos, os trechos viram vetores (embeddings) no Qdrant, e o chat busca os mais parecidos com a pergunta para colocar no prompt. O modelo não é alterado — para isso existe o treino."
      />

      <Panel title="Enviar documento">
        <div className="grid gap-4 sm:grid-cols-2">
          <div className="space-y-2">
            <FieldLabel label="Tamanho do trecho" value={`${chunkSize} caracteres`} help="Trechos grandes trazem mais contexto, mas diluem a similaridade e ocupam mais da janela de contexto. ~800 caracteres ≈ 200 tokens." />
            <Slider min={200} max={2000} step={50} value={[chunkSize]} onValueChange={([v]) => setChunkSize(v)} aria-label="Tamanho do trecho" />
          </div>
          <div className="space-y-2">
            <FieldLabel label="Sobreposição" value={`${overlap} caracteres`} help="Cada trecho repete o final do anterior, para que uma ideia na fronteira apareça inteira em algum trecho." />
            <Slider min={0} max={Math.floor(chunkSize / 2) - 10} step={10} value={[Math.min(overlap, Math.floor(chunkSize / 2) - 10)]} onValueChange={([v]) => setOverlap(v)} aria-label="Sobreposição" />
          </div>
        </div>
        <input
          ref={fileRef}
          type="file"
          accept=".pdf,.txt,.md"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) upload.mutate(f);
            e.target.value = "";
          }}
        />
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button variant="primary" onClick={() => fileRef.current?.click()} disabled={upload.isPending}>
            <Upload /> {upload.isPending ? "Enviando…" : "Escolher PDF, TXT ou MD"}
          </Button>
          <span className="text-xs text-muted">Até 20 MB. PDFs escaneados (só imagem) não têm texto extraível.</span>
        </div>
        <ErrorBanner className="mt-3" error={upload.error ? errorMessage(upload.error) : null} />
      </Panel>

      <Panel title="Documentos indexados">
        {docs.data?.length === 0 ? (
          <EmptyState icon={<FileSearch />} title="Nenhum documento">
            Envie um arquivo e depois ative "Usar documentos (RAG)" nos parâmetros do chat.
          </EmptyState>
        ) : null}
        <ErrorBanner error={docs.error ? errorMessage(docs.error) : remove.error ? errorMessage(remove.error) : null} />
        <ul className="divide-y divide-line">
          {docs.data?.map((d) => (
            <li key={d.id} className="flex flex-wrap items-center gap-3 py-2.5">
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="truncate font-medium">{d.filename}</span>
                  <StatusBadge status={d.status} />
                </div>
                <div className="text-xs tabular-nums text-muted">
                  {formatBytes(d.size_bytes)}
                  {d.chunk_count != null ? `, ${d.chunk_count} trechos de ${d.chunk_size} car. (sobreposição ${d.chunk_overlap})` : ""}, {formatDate(d.created_at)}
                </div>
                {d.error ? <div className="text-xs text-danger">{d.error}</div> : null}
              </div>
              <Button size="iconSm" variant="ghost" onClick={() => remove.mutate(d.id)} aria-label={`Remover ${d.filename}`}>
                <Trash2 />
              </Button>
            </li>
          ))}
        </ul>
        {docs.data?.length ? <p className="mt-2 text-xs text-muted">Modelo de embeddings: {docs.data[0].embedding_model}</p> : null}
      </Panel>

      <Panel title="Testar a busca">
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault();
            if (query.trim()) search.mutate();
          }}
        >
          <div className="flex gap-2">
            <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Faça uma pergunta e veja quais trechos seriam usados" aria-label="Consulta" />
            <Button type="submit" variant="secondary" disabled={search.isPending}>
              <Search /> Buscar
            </Button>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-2">
              <FieldLabel label="Top-k" value={String(topK)} help="Quantos trechos retornar." />
              <Slider min={1} max={10} step={1} value={[topK]} onValueChange={([v]) => setTopK(v)} aria-label="Top-k" />
            </div>
            <div className="space-y-2">
              <FieldLabel label="Similaridade mínima" value={threshold.toFixed(2)} help="Cosseno entre o vetor da pergunta e o do trecho (1 = idênticos)." />
              <Slider min={0} max={0.9} step={0.05} value={[threshold]} onValueChange={([v]) => setThreshold(v)} aria-label="Similaridade mínima" />
            </div>
          </div>
        </form>
        <ErrorBanner className="mt-3" error={search.error ? errorMessage(search.error) : null} />
        {search.data ? (
          search.data.length === 0 ? (
            <Note className="mt-3">Nenhum trecho acima do limiar. Reduza a similaridade mínima ou reformule a pergunta.</Note>
          ) : (
            <ol className="mt-4 space-y-3">
              {search.data.map((s, i) => (
                <li key={`${s.document_id}-${s.chunk_index}`} className="rounded-lg border border-line p-3">
                  <div className="mb-1 flex justify-between text-xs text-muted">
                    <span>
                      [{i + 1}] {s.filename}, trecho {s.chunk_index + 1}
                    </span>
                    <span className="tabular-nums">similaridade {s.score.toFixed(3)}</span>
                  </div>
                  <p className="whitespace-pre-wrap text-sm">{s.text}</p>
                </li>
              ))}
            </ol>
          )
        ) : null}
      </Panel>
    </div>
  );
}
