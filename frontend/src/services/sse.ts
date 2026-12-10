// Leitura de Server-Sent Events a partir de um POST (Aula 25).
// EventSource só faz GET, então usamos fetch + ReadableStream e fazemos o parsing do protocolo:
//   event: <nome>\n
//   data: <json>\n
//   \n                      ← linha em branco encerra o evento

import { API_BASE, api, toApiError } from "@/services/api";
import type { GenerationParams, Source } from "@/types/api";

export interface ChatRequestBody {
  conversation_id?: string | null;
  content: string;
  params: GenerationParams;
  system_prompt?: string | null;
  use_rag: boolean;
  rag_top_k: number;
  rag_score_threshold: number;
}

export interface MetaEvent {
  conversation_id: string;
  conversation_title: string;
  user_message_id: number;
  assistant_message_id: number;
  model_key: string;
  prompt_tokens: number | null;
  sources: Source[];
}

export interface DoneEvent {
  status: "complete" | "interrupted" | "error";
  usage: { prompt_tokens: number | null; completion_tokens: number | null; finish_reason: string | null };
  latency_ms: number;
  ttft_ms: number | null;
  tokens_per_second: number | null;
}

export interface StreamHandlers {
  onMeta(m: MetaEvent): void;
  onToken(text: string): void;
  onThinking(text: string): void;
  onDone(d: DoneEvent): void;
  onError(message: string): void;
}

export async function streamChat(body: ChatRequestBody, handlers: StreamHandlers, signal: AbortSignal): Promise<void> {
  const res = await fetch(`${API_BASE}/chat/completions`, {
    method: "POST",
    headers: api.authHeaders(),
    body: JSON.stringify({ ...body, stream: true }),
    signal,
  });
  if (!res.ok || !res.body) throw await toApiError(res);

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (!data) continue;
      const payload = JSON.parse(data);
      if (event === "meta") handlers.onMeta(payload);
      else if (event === "token") handlers.onToken(payload.text);
      else if (event === "thinking") handlers.onThinking(payload.text);
      else if (event === "done") handlers.onDone(payload);
      else if (event === "error") handlers.onError(payload.message);
    }
  }
}
