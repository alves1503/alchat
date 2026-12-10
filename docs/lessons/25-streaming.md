# Aula 25 — Streaming de respostas

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 24](24-gerenciamento-de-modelos.md) · Próxima: [Aula 26 — MySQL aplicado a sistemas de IA](26-mysql.md)

## 1. Objetivo da aula

- Entender por que streaming é essencial para LLMs lentos.
- Comparar SSE, WebSocket e long polling, e entender a escolha do ALCHAT (ADR-004).
- Entender a ponte **thread → asyncio** e o cancelamento de ponta a ponta.
- Entender o consumo de SSE via `fetch` no navegador e os cuidados com proxies.

## 2. Pré-requisitos

- Aulas [22](22-arquitetura-de-inferencia-alchat.md) e [23](23-fastapi.md).

## 3. Explicação teórica

### 3.1 Latência percebida

A 5 tokens/s, uma resposta de 150 tokens leva 30 s. Sem streaming, o usuário vê uma tela parada por 30 s. Com streaming, vê o primeiro token em ~1 s e lê enquanto o resto chega. O modelo não fica mais rápido; a **experiência** muda completamente. É também o que permite o botão **parar**.

### 3.2 Alternativas

| | SSE (escolhido) | WebSocket | Long polling |
|---|---|---|---|
| Direção | Servidor → cliente | Bidirecional | Cliente pergunta |
| Protocolo | HTTP comum | Upgrade para WS | HTTP |
| Proxies (nginx) | Funciona; desligar buffering | Exige configuração de upgrade | Funciona |
| Cancelar | Fechar a conexão | Mensagem ou fechar | — |
| Complexidade | Baixa | Média | Alta (estado no servidor) |

O chat precisa de servidor → cliente durante a resposta. O cliente → servidor é só "parar", que vira **fechar a conexão**. O SSE cobre isso com HTTP puro.

### 3.3 Formato SSE

```text
event: meta
data: {"conversation_id": "…", "prompt_tokens": 87, "sources": []}

event: token
data: {"text": "A softmax"}

event: token
data: {"text": " converte"}

event: done
data: {"status": "complete", "finish_reason": "stop", "usage": {...}, "ttft_ms": 912, "tokens_per_second": 5.4}
```

Cada evento é `event:` + `data:` + uma linha em branco. Os tipos do ALCHAT são `meta`, `token`, `thinking`, `done` e `error`.

O `EventSource` nativo do navegador só faz **GET** e não envia corpo. O ALCHAT precisa de **POST** (mensagem e parâmetros no corpo). Por isso a interface usa `fetch` + `ReadableStream` e faz o parse do SSE à mão ([sse.ts](../../frontend/src/services/sse.ts)).

### 3.4 A ponte thread → asyncio

A geração é síncrona e roda numa thread. O endpoint é assíncrono. Uma thread **não pode** chamar `queue.put_nowait` de uma `asyncio.Queue` diretamente: as estruturas do loop não são thread-safe. A forma correta:

```python
loop.call_soon_threadsafe(queue.put_nowait, item)
```

Isso agenda a chamada para rodar **dentro** do loop, na próxima volta.

```mermaid
sequenceDiagram
  participant G as Thread generate()
  participant L as Event loop
  participant Q as asyncio.Queue
  participant C as Cliente
  G->>L: call_soon_threadsafe(put_nowait, token)
  L->>Q: put_nowait(token)
  Q-->>L: await queue.get()
  L-->>C: event: token
  C--xL: fecha conexão (botão parar)
  L->>G: finally: cancel_event.set()
  G->>G: CancelCriteria → para no próximo token
  G->>G: grava resposta parcial como "interrupted"
```

### 3.5 Cancelamento de ponta a ponta

1. A interface chama `AbortController.abort()` → o `fetch` fecha a conexão.
2. O Starlette percebe a desconexão e cancela o gerador assíncrono.
3. O `finally` do gerador faz `cancel_event.set()`.
4. No provedor, um `StoppingCriteria` consulta o evento **a cada token** e encerra o `generate()`.
5. O serviço grava o texto parcial com status `interrupted` e `finish_reason = "cancelled"`.

Sem o passo 4, o servidor continuaria gerando para ninguém, ocupando a CPU e o lock por dezenas de segundos.

### 3.6 Proxies e buffering

O nginx, por padrão, **acumula** a resposta do upstream antes de repassar, o que destrói o streaming. O ALCHAT usa duas defesas:

- `proxy_buffering off` e `proxy_read_timeout 600s` no [nginx.conf](../../frontend/nginx.conf);
- o cabeçalho `X-Accel-Buffering: no` na resposta.

### 3.7 Tokens que não são texto completo

Um token pode conter **metade** de um caractere UTF-8 (Aula 02). O `TextIteratorStreamer` só libera texto quando pode decodificá-lo com segurança. Da mesma forma, `<think>` pode chegar partido ("<thi" + "nk>"). O `ThinkingParser` guarda o sufixo que ainda pode ser o começo de uma marca e só o libera quando tem certeza.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| SSE | Stream de eventos de texto sobre HTTP |
| Latência percebida | Quando o usuário vê progresso |
| `call_soon_threadsafe` | Única forma segura de tocar o loop a partir de outra thread |
| Cancelamento cooperativo | O trabalhador checa uma flag periodicamente |
| Buffering de proxy | Acúmulo da resposta antes de repassar |

## 5. Exemplos práticos

```bash
curl -N -X POST localhost:8000/api/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data-binary @body.json
```

Com `body.json` = `{"content": "Diga oi", "stream": true}` salvo em UTF-8. O `-N` desliga o buffer do curl, e os eventos aparecem à medida que chegam. No Windows, salve o arquivo em UTF-8: o Git Bash enviaria acentos em cp1252 e o servidor responderia 400. Isso aconteceu durante o desenvolvimento.

## 6. Diagrama: estados de uma mensagem do assistente

```mermaid
stateDiagram-v2
  [*] --> streaming: prepare()
  streaming --> complete: done (stop ou length)
  streaming --> interrupted: cliente cancelou
  streaming --> error: exceção na geração
  streaming --> interrupted: backend reiniciou (lifespan)
```

## 7. Exemplo de código

O consumidor no navegador, simplificado de [sse.ts](../../frontend/src/services/sse.ts):

```ts
export async function streamChat(body: unknown, onEvent: (type: string, data: any) => void, signal: AbortSignal) {
  const res = await fetch("/api/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...(body as object), stream: true }),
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
      const type = /^event: (.*)$/m.exec(block)?.[1] ?? "message";
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (data) onEvent(type, JSON.parse(data));
    }
  }
}
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `signal` | Vem de um `AbortController`; o botão parar chama `abort()` |
| `if (!res.ok)` | Erros de validação (422, 409, 429) chegam como JSON comum, **antes** do stream |
| `TextDecoderStream` | Decodifica UTF-8 de forma incremental, sem quebrar caracteres multibyte |
| `buffer.indexOf("\n\n")` | Um evento SSE termina numa linha em branco; um pedaço de rede pode conter meio evento ou vários |
| regex `^event:` / `^data:` | Extrai o tipo e o JSON do bloco |

## 9. Relação com o ALCHAT

- [backend/app/api/routes/chat.py](../../backend/app/api/routes/chat.py): função `sse`, fila assíncrona, `run_in_executor`, `finally` com `cancel_event.set()`.
- [backend/app/infrastructure/transformers/provider.py](../../backend/app/infrastructure/transformers/provider.py): `TextIteratorStreamer`, thread de geração, `CancelCriteria`.
- [backend/app/services/inference/thinking.py](../../backend/app/services/inference/thinking.py): parser de `<think>` em streaming.
- [frontend/src/pages/ChatPage.tsx](../../frontend/src/pages/ChatPage.tsx): acumula tokens, mostra o cursor piscando, botão parar, telemetria no `done`.
- Teste de integração: `max_new_tokens=8` → `finish_reason == "length"`.

## 10. Erros comuns

1. **`EventSource` para POST**: não suporta.
2. **Proxy com buffering ligado**: tudo chega de uma vez no fim.
3. **Tocar a `asyncio.Queue` de outra thread** sem `call_soon_threadsafe`: corrupção silenciosa ou travamentos.
4. **Não propagar o cancelamento até o modelo**: CPU gasta para ninguém.
5. **Partir o buffer por `\n`** em vez de `\n\n`.

## 11. Exercícios práticos

1. Rode o `curl -N` da seção 5 e observe os eventos.
2. Clique em parar no meio de uma resposta e confira, no histórico, a mensagem marcada como interrompida.
3. Leia os testes de `ThinkingParser` em `backend/tests/test_units.py` e escreva mais um caso com a tag partida em três pedaços.

## 12. Desafio de fixação

Implemente **retomada** do stream: se a conexão cair por rede (não por cancelamento), o cliente reconecta com `last_event_id` e recebe os tokens perdidos, guardados temporariamente no Redis. Discuta o custo e a complexidade em relação ao ganho num laboratório local.

## 13. Perguntas para verificar o aprendizado

1. Por que o streaming não acelera o modelo mas melhora a experiência?
2. Por que o ALCHAT usa `fetch` em vez de `EventSource`?
3. Explique a necessidade de `call_soon_threadsafe`.
4. Descreva os 5 passos do cancelamento.
5. Por que o nginx precisa de `proxy_buffering off`?

## 14. Referências oficiais

- HTML Living Standard, *Server-sent events*: https://html.spec.whatwg.org/multipage/server-sent-events.html
- MDN, `ReadableStream` e `fetch`: https://developer.mozilla.org/docs/Web/API/Streams_API
- Python, `loop.call_soon_threadsafe`: https://docs.python.org/3/library/asyncio-eventloop.html#asyncio.loop.call_soon_threadsafe
- Starlette, `StreamingResponse`: https://www.starlette.io/responses/#streamingresponse
- nginx, `proxy_buffering`: https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering
- Transformers, streamers: https://huggingface.co/docs/transformers/main/en/internal/generation_utils#transformers.TextIteratorStreamer
