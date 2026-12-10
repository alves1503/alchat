# Aula 38 — Deploy e escalabilidade

> Módulo 5 — Agentes e operação · Anterior: [Aula 37](37-seguranca-e-guardrails.md) · Fim do curso: volte ao [índice](README.md)

> **Status no ALCHAT:** deploy local com Docker Compose **executado**; treino em GPU na nuvem **preparado, não executado**; deploy em servidor e escala horizontal **não implementados** (esta aula descreve o caminho).

## 1. Objetivo da aula

- Calcular quanto um modelo custa servir: memória, latência e vazão.
- Entender por que o ALCHAT atende uma geração por vez e o que muda numa GPU.
- Conhecer *continuous batching*, servidores de inferência e escala horizontal.
- Ter um plano concreto para levar o ALCHAT de laboratório a serviço.

## 2. Pré-requisitos

- [Aula 11 — Context window e KV cache](11-context-window-e-kv-cache.md).
- [Aula 12 — Otimização de inferência](12-otimizacao-de-inferencia.md).
- [Aula 30 — Docker](30-docker.md).

## 3. Explicação teórica

### 3.1 O orçamento de memória

Servir um LLM custa:

$$
M \approx M_{\text{pesos}} + n_{\text{req}} \times T \times m_{\text{KV}} + M_{\text{runtime}}
$$

Para o Qwen3-0.6B em bf16: $M_{\text{pesos}} = 1{,}19$ GB e $m_{\text{KV}} = 112$ KiB por token ([Aula 11](11-context-window-e-kv-cache.md)). Com $T = 4096$:

| Requisições simultâneas | KV cache | Total aproximado |
|---|---|---|
| 1 | 0,45 GB | ~1,6 GB + runtime |
| 4 | 1,8 GB | ~3 GB + runtime |
| 16 | 7,2 GB | ~8,4 GB + runtime |

Nesta máquina, com 7,7 GB para a VM inteira e o worker podendo treinar ao mesmo tempo, **uma geração por vez** foi a escolha segura. A segunda requisição recebe `429` em vez de esperar indefinidamente.

### 3.2 Vazão × latência

- **Latência**: quanto tempo um usuário espera.
- **Vazão**: quantos tokens por segundo o sistema entrega no total.

Em CPU com lote 1, a geração é limitada pela banda de memória: cada token lê todos os pesos. Se várias requisições forem processadas **juntas** (batching), os pesos são lidos uma vez para todas, e a vazão sobe quase linearmente até o limite de cálculo. Numa GPU isso é muito mais forte, porque o cálculo disponível é enorme.

### 3.3 Continuous batching

O batching estático espera juntar $n$ requisições e só termina quando a mais longa acaba. O **continuous batching** (vLLM, TGI, SGLang) insere e remove requisições do lote a cada passo de geração. Combinado com **PagedAttention** (KV cache em blocos, como memória virtual), atende dezenas de usuários numa GPU com pouco desperdício.

O ALCHAT não usa isso porque é CPU-first e de usuário único. O `ModelProvider` permite trocar: um `VllmProvider` que fala com um servidor vLLM pela API compatível com OpenAI seria uma nova implementação do mesmo Protocol.

### 3.4 Escalar cada peça

| Componente | Como escala | Observação |
|---|---|---|
| Frontend | CDN / vários nginx | estático, trivial |
| Backend (API) | várias réplicas atrás de um balanceador | hoje guarda o modelo em memória: separar API e inferência primeiro |
| Inferência | servidores dedicados (GPU), batching | o ponto caro |
| Worker de treino | um por GPU | jobs longos, fila RQ já pronta |
| MySQL | réplica de leitura, serviço gerenciado | |
| Redis | serviço gerenciado | fila e rate limit |
| Qdrant | cluster com shards e réplicas | |

O passo mais importante é **separar a API da inferência**. Hoje o processo do backend carrega o modelo; com duas réplicas, seriam dois modelos e dois estados de "modelo carregado".

### 3.5 Do laboratório ao serviço: checklist

1. Autenticação real (usuários, sessões `HttpOnly`) no lugar da chave única.
2. HTTPS com proxy reverso (nginx, Caddy, Traefik).
3. Segredos num cofre (Docker secrets, Vault, secret manager da nuvem).
4. Inferência em servidor dedicado com GPU e batching.
5. Guardrails de conteúdo ([Aula 37](37-seguranca-e-guardrails.md)).
6. Backups do MySQL e snapshots do Qdrant.
7. Observabilidade com percentis e alertas ([Aula 36](36-llmops-e-observabilidade.md)).
8. Rate limit por usuário e fail-closed.
9. Pipeline de CI que roda os 43 testes e o build do frontend.

### 3.6 Treino na nuvem

O pacote `alchat_training` foi separado do backend (ADR-005) justamente para rodar numa GPU alugada sem o resto da stack. O tutorial [treino-gpu-nuvem.md](../tutorials/treino-gpu-nuvem.md) e as configurações `gpu-lora.yaml` e `gpu-qlora.yaml` estão prontos. **Nada disso foi executado**: esta máquina não tem GPU NVIDIA. O que foi executado é o mesmo pipeline em CPU, com o mesmo código.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Vazão (*throughput*) | tokens por segundo do sistema inteiro |
| Latência | tempo de resposta de uma requisição |
| Batching | processar várias requisições juntas |
| Continuous batching | lote que muda a cada passo de geração |
| PagedAttention | KV cache em blocos alocados sob demanda |
| Escala vertical | máquina maior |
| Escala horizontal | mais máquinas |
| Stateless | serviço sem estado local, fácil de replicar |

## 5. Exemplos práticos

Quanto custa atender 10 usuários simultâneos com respostas de 200 tokens nesta CPU, em sequência, a ~5 tok/s?

$$
10 \times \frac{200}{5} = 400 \text{ s}
$$

O último usuário espera quase 7 minutos. Numa GPU com vLLM, um modelo de 0.6B gera centenas de tokens por segundo por requisição e atende as 10 juntas em poucos segundos. É por isso que a CPU serve para aprender e para um usuário, não para um serviço.

## 6. Diagrama: o ALCHAT como serviço

```mermaid
flowchart LR
  U[Usuários] --> LB[HTTPS + balanceador]
  LB --> FE[Frontend estático / CDN]
  LB --> API1[API réplica 1]
  LB --> API2[API réplica 2]
  API1 --> INF[Servidor de inferência GPU<br/>continuous batching]
  API2 --> INF
  API1 --> DB[(MySQL gerenciado)]
  API2 --> DB
  API1 --> R[(Redis gerenciado)]
  R --> WK[Workers de treino GPU]
  API1 --> QD[(Qdrant cluster)]
  WK --> ST[(Armazenamento de adaptadores)]
  ST --> INF
```

## 7. Exemplo de código

Um provedor para um servidor compatível com OpenAI (vLLM, Ollama, TGI), como implementação do `ModelProvider`. Esboço, não faz parte do ALCHAT:

```python
import json, httpx
from app.domain.entities import StreamEvent

class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(self, base_url: str, model: str) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=120)
        self._model = model

    def stream_chat(self, messages, params, cancel_event):
        body = {"model": self._model, "stream": True, "temperature": params.temperature,
                "max_tokens": params.max_new_tokens,
                "messages": [{"role": m.role, "content": m.content} for m in messages]}
        with self._client.stream("POST", "/v1/chat/completions", json=body) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if cancel_event.is_set():
                    break
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                if delta:
                    yield StreamEvent(kind="token", text=delta)
        yield StreamEvent(kind="done", finish_reason="stop")
```

## 8. Explicação linha a linha

- `name`: o `ModelProvider` exige o atributo; ele vai para `inference_logs.provider`.
- `httpx.Client(..., timeout=120)`: geração longa precisa de timeout maior que o padrão.
- `"stream": True`: o servidor devolve SSE, como o próprio ALCHAT faz com o frontend.
- `if cancel_event.is_set(): break`: o cancelamento cooperativo continua funcionando; ao sair do `with`, a conexão é fechada e o servidor para de gerar.
- `line[6:]`: remove o prefixo `data: ` de cada evento.
- `delta.get("content")`: o primeiro evento costuma trazer só o papel, sem conteúdo.
- `StreamEvent(kind="done")`: o serviço de chat espera esse evento para gravar métricas e encerrar o SSE.
- Faltariam `load`, `unload`, `info` e `count_tokens` para satisfazer o Protocol inteiro.

## 9. Relação com o ALCHAT

| Item | Estado |
|---|---|
| Deploy local com Compose, portas em 127.0.0.1, limites de memória | executado |
| Uma geração por vez, `429` para a segunda | executado e testado |
| Fila RQ para treino e ingestão | executado |
| Treino em GPU na nuvem | preparado, não executado |
| Provedor para servidor de inferência externo | Ollama implementado; vLLM não |
| HTTPS, usuários, réplicas, backups automáticos | não implementado |

## 10. Erros comuns

1. **Replicar o backend com o modelo dentro.** Cada réplica carrega o modelo.
2. **Calcular memória só pelos pesos.** O KV cache cresce com usuários × contexto.
3. **Confundir latência com vazão.** Batching melhora a vazão e pode piorar a latência individual.
4. **Expor o laboratório na internet sem autenticação real e HTTPS.**
5. **Deixar o treino competir por memória com a inferência** na mesma máquina, sem limites.

## 11. Exercícios práticos

1. Calcule a memória de KV cache para 8 usuários com janela de 8.192 tokens no Qwen3-0.6B.
2. Refaça a conta da seção 5 com 3,5 tok/s (com RAG) e TTFT de 45 s.
3. Liste o que precisaria mudar no `ModelManager` para que a API não carregue o modelo.

## 12. Desafio de fixação

Numa GPU alugada, suba o vLLM com o Qwen3-0.6B, implemente o `OpenAICompatibleProvider` completo e aponte o ALCHAT para ele. Meça tokens/s com 1, 4 e 16 requisições simultâneas e compare com os números da CPU. Registre os resultados em `docs/experiments/` no mesmo formato do experimento de LoRA.

## 13. Perguntas para verificar o aprendizado

1. Por que o ALCHAT atende uma geração por vez?
2. Qual a diferença entre batching estático e contínuo?
3. Por que separar a API da inferência é o primeiro passo para escalar?
4. Quanta memória de KV cache 16 usuários com 4.096 tokens ocupariam?
5. O que do pacote de treino já está pronto para a nuvem, e o que não foi testado?

## 14. Referências oficiais

- vLLM: https://docs.vllm.ai/
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (2023): https://arxiv.org/abs/2309.06180
- Text Generation Inference: https://huggingface.co/docs/text-generation-inference/
- Docker Compose em produção: https://docs.docker.com/compose/how-tos/production/
