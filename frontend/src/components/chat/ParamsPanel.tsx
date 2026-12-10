import { RotateCcw } from "lucide-react";
import { FieldLabel } from "@/components/common";
import { Button } from "@/components/ui/button";
import { Input, Textarea } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { DEFAULT_PARAMS, updateSettings, useSettings } from "@/stores/settings";
import type { GenerationParams } from "@/types/api";

interface SliderSpec {
  key: keyof GenerationParams;
  label: string;
  min: number;
  max: number;
  step: number;
  help: string;
}

const SLIDERS: SliderSpec[] = [
  { key: "temperature", label: "Temperature", min: 0, max: 2, step: 0.05, help: "Divide os logits antes do softmax. 0 = sempre o token mais provável (determinístico); valores altos = mais variado e menos coerente." },
  { key: "top_p", label: "Top-P", min: 0.05, max: 1, step: 0.05, help: "Sorteia só entre os tokens cuja probabilidade acumulada chega a P (nucleus sampling)." },
  { key: "top_k", label: "Top-K", min: 0, max: 100, step: 1, help: "Sorteia só entre os K tokens mais prováveis. 0 desativa." },
  { key: "max_new_tokens", label: "Max new tokens", min: 16, max: 4096, step: 16, help: "Limite de tokens da resposta. Em CPU, cada token custa ~0,15–0,4 s." },
  { key: "repetition_penalty", label: "Repetition penalty", min: 1, max: 2, step: 0.01, help: "Reduz a probabilidade de tokens já usados. 1 = desligado; acima de 1.2 pode prejudicar a fluência." },
  { key: "context_window", label: "Context window", min: 512, max: 8192, step: 256, help: "Tokens máximos de prompt + resposta. O histórico antigo que não couber é descartado. Mais contexto = mais RAM (KV cache) e mais lento." },
];

export function ParamsPanel({ modelMaxContext }: { modelMaxContext?: number | null }) {
  const s = useSettings();
  const p = s.params;
  const set = (patch: Partial<GenerationParams>) => updateSettings({ params: { ...p, ...patch } });
  const invalid = p.max_new_tokens >= p.context_window;

  return (
    <div className="space-y-5">
      {SLIDERS.map((sl) => {
        const max = sl.key === "context_window" && modelMaxContext ? Math.min(sl.max, modelMaxContext) : sl.max;
        return (
          <div key={sl.key} className="space-y-2">
            <FieldLabel label={sl.label} help={sl.help} value={String(p[sl.key])} />
            <Slider min={sl.min} max={max} step={sl.step} value={[Number(p[sl.key])]} onValueChange={([v]) => set({ [sl.key]: v } as Partial<GenerationParams>)} aria-label={sl.label} />
          </div>
        );
      })}
      {invalid ? <p className="text-xs text-danger">Max new tokens precisa ser menor que a context window.</p> : null}

      <div className="flex items-center justify-between gap-3">
        <FieldLabel
          label="Modo de raciocínio"
          help="Qwen3 'thinking': o modelo escreve um raciocínio em <think> antes de responder. Melhora tarefas de lógica, mas multiplica o tempo de resposta em CPU. Recomendado: temperature 0.6, top-p 0.95."
        />
        <Switch checked={p.enable_thinking} onCheckedChange={(v) => set({ enable_thinking: v })} aria-label="Modo de raciocínio" />
      </div>

      <div className="space-y-2">
        <FieldLabel htmlFor="seed" label="Seed" help="Fixa o gerador aleatório: mesma seed + mesmos parâmetros = mesma resposta. Vazio = aleatório." />
        <Input id="seed" type="number" min={0} value={p.seed ?? ""} placeholder="aleatória" onChange={(e) => set({ seed: e.target.value === "" ? null : Math.max(0, Number(e.target.value)) })} />
      </div>

      <div className="space-y-2">
        <FieldLabel htmlFor="system" label="System prompt" help="Instruções fixas enviadas antes da conversa. Vazio = prompt padrão do ALCHAT." />
        <Textarea id="system" rows={3} value={s.systemPrompt} onChange={(e) => updateSettings({ systemPrompt: e.target.value })} placeholder="Você é o ALCHAT…" />
      </div>

      <div className="space-y-3 border-t border-line pt-4">
        <div className="flex items-center justify-between gap-3">
          <FieldLabel label="Usar documentos (RAG)" help="Busca trechos relevantes nos documentos indexados e os coloca no prompt. Não altera o modelo." />
          <Switch checked={s.useRag} onCheckedChange={(v) => updateSettings({ useRag: v })} aria-label="Usar documentos" />
        </div>
        {s.useRag ? (
          <>
            <div className="space-y-2">
              <FieldLabel label="Trechos (top-k)" value={String(s.ragTopK)} help="Quantos trechos mais similares incluir." />
              <Slider min={1} max={10} step={1} value={[s.ragTopK]} onValueChange={([v]) => updateSettings({ ragTopK: v })} aria-label="Trechos" />
            </div>
            <div className="space-y-2">
              <FieldLabel label="Similaridade mínima" value={s.ragThreshold.toFixed(2)} help="Trechos com similaridade de cosseno abaixo deste valor são ignorados." />
              <Slider min={0} max={0.9} step={0.05} value={[s.ragThreshold]} onValueChange={([v]) => updateSettings({ ragThreshold: v })} aria-label="Similaridade mínima" />
            </div>
          </>
        ) : null}
      </div>

      <Button variant="ghost" size="sm" onClick={() => updateSettings({ params: DEFAULT_PARAMS })}>
        <RotateCcw /> Restaurar padrões do Qwen3
      </Button>
    </div>
  );
}
