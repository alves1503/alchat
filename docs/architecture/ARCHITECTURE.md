# ALCHAT — Arquitetura

> Laboratório pessoal de LLMs e Engenharia de IA. Este documento é o resultado da **Fase 1 (Planejamento)**
> e é mantido atualizado conforme a implementação evolui. Decisões técnicas relevantes estão registradas
> como ADRs (Architecture Decision Records) na seção 9.

---

## 1. Requisitos condensados

| Área | Requisito central | Restrição que mais pesa |
|---|---|---|
| Chat | Conversar com Qwen3 0.6B local, streaming, histórico persistente | CPU-only (Ryzen 7 5700U), 12 GB RAM |
| Modelos | Registrar, carregar e descarregar; trocar entre Ollama e Transformers | Apenas **um** modelo carregado por vez |
| Datasets | CRUD de exemplos em formato `messages`, validação, versões, split | Dados sem informações pessoais |
| Treino | SFT + LoRA (PEFT/TRL) em worker separado, métricas, adaptadores | Treino em CPU é lento; deve rodar também em GPU remota |
| Avaliação | Base × ajustado com prompts fixos, latência, perplexidade | Métricas automáticas não são verdade absoluta |
| RAG | PDF/TXT → chunks → embeddings → Qdrant → contexto no chat | Desacoplado do chat |
| Infra | Docker Compose, healthchecks, volumes, rede interna | ~14 GB livres em disco na máquina de desenvolvimento |

---

## 2. Visão geral

```mermaid
flowchart LR
    subgraph Browser
        UI[React + Vite SPA]
    end

    subgraph edge[frontend container — nginx]
        NG[nginx: arquivos estáticos + proxy /api]
    end

    subgraph app[rede interna alchat]
        API[backend — FastAPI<br/>inferência carregada aqui]
        W[worker — RQ<br/>treino, avaliação, ingestão RAG]
        DB[(MySQL 8.4<br/>dados persistentes)]
        R[(Redis 7<br/>filas, cache, rate limit, status)]
        Q[(Qdrant<br/>vetores)]
        OL[ollama — opcional<br/>perfil 'ollama']
    end

    subgraph volumes
        M[/models: pesos originais + cache HF/]
        S[/storage: uploads, snapshots de datasets/]
        T[/training: adaptadores, checkpoints, avaliações/]
    end

    UI -->|HTTP + SSE| NG --> API
    API --> DB & R & Q
    API -. HTTP .-> OL
    API -->|enfileira jobs| R
    R -->|consome jobs| W
    W --> DB & Q
    API --- M
    W --- M & S & T
    API --- S & T
```

**Princípios:**

1. **Inferência e treino em processos diferentes.** A API carrega o modelo de chat; o worker carrega
   modelos para treino e avaliação. Um treino lento ou travado nunca bloqueia o chat.
2. **Pesos originais imutáveis.** O cache do Hugging Face (`/models/hf`) é somente leitura na prática;
   adaptadores LoRA e checkpoints ficam em `/training/adapters` e `/training/checkpoints`.
3. **Pipeline de treino portátil.** O código de ML puro vive em `training/alchat_training/`, um pacote
   sem dependência de FastAPI/MySQL. O worker o importa; numa GPU na nuvem você roda o mesmo código via
   `training/scripts/train_lora.py` sem reconstruir a aplicação.
4. **Nada simulado.** Métricas indisponíveis são reportadas como `null` com o motivo, nunca inventadas.

---

## 3. Camadas do backend

```mermaid
flowchart TB
    R[api/routes — HTTP, validação de entrada, status codes] --> S
    S[services — regras de negócio e orquestração] --> RP
    S --> D
    RP[repositories — consultas SQLAlchemy] --> INF
    D[domain — entidades, Protocols ModelProvider, VectorStore, Memory, Tools] 
    INF[infrastructure — MySQL, Redis, Qdrant, Ollama, Transformers, storage] -.implementa.-> D
```

| Camada | Pode importar | Não pode importar |
|---|---|---|
| `api/` | `services`, `api/schemas`, `core` | `infrastructure` diretamente (exceto dependências de sessão) |
| `services/` | `domain`, `repositories`, `infrastructure` (via interfaces) | `api/` |
| `repositories/` | `infrastructure/database` | `services`, `api` |
| `domain/` | biblioteca padrão | qualquer outra camada |
| `infrastructure/` | `domain`, `core` | `services`, `api` |

Não usamos um container de injeção de dependências: as dependências do FastAPI (`Depends`) e um
pequeno objeto `AppState` (criado no `lifespan`) bastam e são mais fáceis de ler.

### Estrutura de diretórios final

```
allchat/
├── backend/
│   ├── app/
│   │   ├── api/            routes/ (um arquivo por domínio), schemas/, deps.py
│   │   ├── core/           config.py, logging.py, security.py, errors.py, rate_limit.py
│   │   ├── domain/         entities.py, interfaces.py (Protocols)
│   │   ├── services/       chat, inference, models, datasets, training, evaluation,
│   │   │                   embeddings, rag, memory, agents
│   │   ├── infrastructure/ database, redis, qdrant, ollama, transformers, storage
│   │   ├── repositories/   acesso a dados por agregado
│   │   ├── workers/        worker.py (entrypoint RQ) e tasks.py
│   │   └── main.py         app factory + lifespan
│   ├── migrations/         Alembic
│   ├── tests/              pytest (unit + integração)
│   ├── requirements*.txt
│   └── Dockerfile
├── frontend/               React + TS + Vite + Tailwind + shadcn/ui
├── training/
│   ├── alchat_training/    pacote de ML puro (formatação, tokenização, LoRA, avaliação)
│   ├── scripts/            CLIs standalone (train_lora.py, evaluate.py, check_compat.py)
│   ├── configs/            YAMLs de hiperparâmetros
│   ├── datasets/           datasets de exemplo (sem dados pessoais)
│   ├── evaluations/        prompt sets fixos + resultados
│   ├── adapters/ checkpoints/  saídas (git-ignored)
│   └── notebooks/
├── docs/                   architecture, lessons (38 aulas), tutorials, experiments, slides
├── infrastructure/         mysql/ (config), docker/ (nginx)
├── models/ storage/        volumes (git-ignored)
└── docker-compose.yml
```

**Mudanças em relação à estrutura sugerida e por quê:**

- `domain/models` + `domain/entities` foram unificados em `domain/entities.py`: os modelos ORM
  ficam em `infrastructure/database/models.py` (são detalhe de persistência), e as entidades de domínio
  que realmente circulam entre camadas (mensagens, parâmetros de geração, eventos de stream) são poucas.
  Duas pastas quase vazias não ajudariam a leitura.
- `api/dependencies/` virou um único `api/deps.py` pelo mesmo motivo.
- `services/agents/` foi adicionado para a preparação de agentes (Tool Registry, Agent Executor).
- `training/alchat_training/` foi adicionado (ver princípio 3).

---

## 4. Entidades e relacionamentos (MySQL)

```mermaid
erDiagram
    users ||--o{ conversations : possui
    conversations ||--o{ messages : contem
    registered_models ||--o{ registered_models : "adapter -> base"
    datasets ||--o{ dataset_records : contem
    datasets ||--o{ dataset_versions : versiona
    dataset_versions ||--o{ training_jobs : alimenta
    registered_models ||--o{ training_jobs : "modelo base"
    training_jobs ||--o{ training_metrics : registra
    training_jobs ||--o{ job_logs : registra
    training_jobs |o--o| registered_models : "gera adaptador"
    registered_models ||--o{ evaluations : avalia
    evaluations ||--o{ evaluation_results : contem
    rag_documents
    inference_logs
    audit_logs
    app_settings
```

| Tabela | Papel | Campos-chave |
|---|---|---|
| `users` | Usuário local (o MVP é single-user; tabela existe para evolução) | `username` |
| `conversations` | Conversa | `title`, `model_id`, `settings` (JSON: parâmetros, RAG) |
| `messages` | Mensagem | `role`, `content`, `thinking`, `status` (`complete`/`interrupted`/`error`), tokens, latência, `meta` (fontes RAG) |
| `registered_models` | Catálogo de modelos e adaptadores | `provider`, `source`, `revision`, `kind` (`base`/`adapter`), `base_model_id`, `path`, `license` |
| `datasets` / `dataset_records` | Rascunho editável de exemplos | `messages` (JSON), `is_valid`, `validation_errors` |
| `dataset_versions` | Snapshot imutável (JSONL em disco + SHA-256) com split treino/validação | `version`, `checksum`, `train_count`, `val_count`, `seed` |
| `training_jobs` | **Um job = um experimento** | hiperparâmetros (JSON), hardware, status, progresso, `adapter_model_id` |
| `training_metrics` / `job_logs` | Séries temporais de loss/LR e logs | `step`, `loss`, `eval_loss`, `learning_rate` |
| `evaluations` / `evaluation_results` | Comparação base × adaptador | `checks`, `latency_ms`, `perplexity`, `human_score` |
| `rag_documents` | Documentos indexados | `sha256`, `chunk_count`, parâmetros de chunking |
| `inference_logs` | Uma linha por geração — base do dashboard | `ttft_ms`, `tokens_per_second`, `completion_tokens` |
| `audit_logs` | Histórico de operações administrativas | `action`, `entity`, `details` |

Experimentos **não** têm tabela própria: um experimento é exatamente um `training_job` (configuração +
dataset versionado + hardware + métricas + adaptador) mais as `evaluations` que o referenciam. Uma tabela
separada duplicaria esses dados.

---

## 5. Contratos de API (`/api/v1`)

Documentação interativa completa em `http://localhost:8000/docs` (OpenAPI gerado pelo FastAPI).
🔒 = exige o cabeçalho `X-API-Key` (chave administrativa definida em `.env`).

| Método | Rota | Descrição |
|---|---|---|
| POST | `/chat/completions` | Gera resposta. `stream=true` → SSE (`text/event-stream`) |
| GET/POST | `/conversations` | Lista paginada / cria |
| GET/PATCH/DELETE | `/conversations/{id}` | Detalhe com mensagens paginadas / renomeia e ajusta settings / exclui |
| GET | `/models` | Catálogo + estado do modelo ativo |
| POST 🔒 | `/models/load`, `/models/unload` | Carrega (assíncrono, acompanhar via `GET /models/status`) / descarrega |
| GET | `/models/status` | Estado do carregamento, memória, provedor |
| POST 🔒 | `/models/adapters/scan` | Registra adaptadores encontrados em `/training/adapters` (ex.: treinados na nuvem) |
| GET/POST 🔒 | `/datasets` | Lista / cria |
| GET/DELETE 🔒 | `/datasets/{id}` | Detalhe / exclui |
| POST 🔒 | `/datasets/{id}/import` | Upload JSON/JSONL |
| GET/POST 🔒 | `/datasets/{id}/records` | Lista paginada / adiciona exemplo |
| PUT/DELETE 🔒 | `/datasets/{id}/records/{rid}` | Edita / remove exemplo |
| POST 🔒 | `/datasets/{id}/versions` | Valida, divide treino/validação e congela snapshot |
| GET | `/training/hyperparameters` | Defaults + explicação de cada hiperparâmetro (usado pela UI) |
| GET/POST 🔒 | `/training/jobs` | Lista / cria e enfileira |
| GET | `/training/jobs/{id}` | Status, métricas, logs |
| POST 🔒 | `/training/jobs/{id}/cancel` | Cancelamento cooperativo |
| GET | `/experiments`, `/experiments/compare?ids=` | Histórico e comparação |
| GET/POST 🔒 | `/evaluations` | Lista / cria e enfileira |
| GET | `/evaluations/{id}` | Resultados lado a lado |
| PATCH 🔒 | `/evaluations/{id}/results/{rid}` | Nota humana (1–5) |
| GET/POST 🔒 | `/rag/documents` | Lista / upload (PDF, TXT) → ingestão no worker |
| DELETE 🔒 | `/rag/documents/{id}` | Remove documento e vetores |
| POST | `/rag/search` | Busca semântica (debug do retrieval) |
| GET | `/system/health` | Saúde de MySQL, Redis, Qdrant, Ollama, worker |
| GET | `/system/metrics` | RAM/CPU, estatísticas reais de inferência, últimos experimentos |

### Contrato de streaming (SSE)

`POST /api/v1/chat/completions` com `stream: true` responde eventos:

```
event: meta      data: {"conversation_id": "...", "user_message_id": "...", "assistant_message_id": "...", "sources": [...]}
event: token     data: {"text": "Olá"}
event: thinking  data: {"text": "..."}          # só quando o modo thinking do Qwen3 está ativo
event: done      data: {"status": "complete", "usage": {...}, "latency_ms": 1234, "ttft_ms": 310}
event: error     data: {"message": "..."}
```

Escolhemos **SSE** em vez de WebSocket (ADR-004).

---

## 6. Fluxos principais

### 6.1 Inferência

```mermaid
sequenceDiagram
    participant U as UI
    participant A as API /chat/completions
    participant C as ChatService
    participant X as ContextManager
    participant G as RAG (opcional)
    participant P as ModelProvider (Transformers|Ollama)
    participant D as MySQL

    U->>A: POST {conversation_id, content, params, stream:true}
    A->>C: valida parâmetros contra o modelo ativo
    C->>D: grava mensagem do usuário
    C->>X: monta contexto (system + histórico que cabe na janela)
    X->>G: (se RAG) embeddings da pergunta → Qdrant top-k
    X-->>C: mensagens finais + fontes
    C->>P: stream(messages, params, cancel_event)
    loop tokens
        P-->>A: delta
        A-->>U: event: token
    end
    C->>D: grava resposta (complete/interrupted) + inference_log
    A-->>U: event: done
```

O botão **Parar** aborta o `fetch`; a API detecta a desconexão, sinaliza `cancel_event`, o provedor
interrompe a geração (StoppingCriteria no Transformers / fechamento do stream HTTP no Ollama) e a
resposta parcial é gravada com `status=interrupted`.

### 6.2 Treino

```mermaid
sequenceDiagram
    participant U as UI
    participant A as API
    participant R as Redis (fila training)
    participant W as Worker
    participant T as alchat_training
    participant D as MySQL
    U->>A: POST /training/jobs {base, dataset_version, hiperparâmetros}
    A->>D: training_job(status=queued)
    A->>R: enqueue(run_training_job, id)
    R->>W: job
    W->>T: valida → tokeniza (máscara só no assistente) → LoRA → SFTTrainer
    loop a cada logging_steps
        T-->>W: callback(step, loss, lr)
        W->>D: training_metrics + progresso
        W->>R: verifica flag de cancelamento
    end
    T-->>W: adaptador salvo em /training/adapters/<job>
    W->>D: registered_models(kind=adapter) + status=completed
```

### 6.3 RAG

```mermaid
flowchart LR
    F[PDF/TXT] --> X[extração de texto] --> CH[chunking<br/>size/overlap em caracteres] --> E[Sentence Transformers<br/>embeddings normalizados] --> Q[(Qdrant<br/>cosine)]
    P[pergunta] --> EQ[embedding da pergunta] --> Q --> K[top-k ≥ limiar] --> CTX[contexto no prompt de sistema] --> LLM
```

---

## 7. Serviços Docker

| Serviço | Imagem | Porta publicada | Healthcheck | Observação |
|---|---|---|---|---|
| `frontend` | build `frontend/` (nginx) | `5173→80` | `wget /` | Proxy `/api` → backend |
| `backend` | build `backend/` | `8000` (somente 127.0.0.1) | `curl /api/v1/system/health/live` | Carrega o modelo de chat |
| `worker` | mesma imagem do backend | — | — | `rq worker training evaluation ingestion` |
| `mysql` | `mysql:8.4` | — (interna) | `mysqladmin ping` | Volume `mysql_data` |
| `redis` | `redis:7-alpine` | — | `redis-cli ping` | AOF ligado |
| `qdrant` | `qdrant/qdrant:v1.14.1` | — | TCP 6333 | Volume `qdrant_data` |
| `ollama` | `ollama/ollama` | — | `ollama list` | **perfil `ollama`** (opcional) |

Somente frontend e backend publicam portas, ambas ligadas a `127.0.0.1`. MySQL, Redis e Qdrant ficam
acessíveis apenas na rede interna `alchat`.

---

## 8. Orçamento de memória e desempenho (medido nesta máquina)

Medições reais (Ryzen 7 5700U, Docker Desktop/WSL2 com 4 vCPUs e 8 GB, prompt de 73 tokens, 32–57 tokens gerados):

| Configuração | Carregamento | Decodificação | Observação |
|---|---|---|---|
| fp32, pesos em bind mount do Windows | 118 s | 1,9–2,1 tok/s | leitura via sistema de arquivos 9p é o gargalo |
| fp32, volume Docker, 2 threads | 10,6 s | 2,8 tok/s | |
| **bf16, volume Docker, 2 threads** | **0,7–3,6 s** | **4,7–6,3 tok/s** | **padrão adotado** |
| bf16, volume Docker, 4 threads | 0,7 s | 1,9 tok/s | 4 vCPUs = 2 núcleos físicos com SMT: threads extras disputam a mesma unidade |

Por que bf16 ganhou mesmo numa CPU Zen 2 sem instruções BF16 nativas: gerar cada token exige ler **todos** os
pesos da memória (~1,2 GB em bf16, ~2,4 GB em fp32). A decodificação é limitada por **banda de memória**, não
por FLOPs — ler metade dos bytes compensa o custo de converter bf16→fp32 nos registradores (Aula 12).

**Prefill × decodificação: o bf16 não ganha sempre.** Medido depois, com um prompt de 692 tokens (chat com RAG),
no container do worker, 2 threads:

| dtype | Prefill de 692 tokens | Decodificação com esse contexto |
|---|---|---|
| bf16 | 73,3 s (9 tok/s) | 2,66 tok/s |
| fp32 | 25,9 s (27 tok/s) | 1,79 tok/s |

O prefill é limitado por **cálculo** (cada peso é reaproveitado por todos os tokens do prompt), e o Zen 2 não
tem multiplicação bf16 nativa: o bf16 vira conversões + fp32, ~3× mais lento. A decodificação continua limitada
por memória, e lá o bf16 ganha. No chat real com RAG (692 tokens de prompt, 57 gerados), o tempo até o primeiro
token em bf16 ficou entre 43 e 48 s em três execuções. Regra prática nesta máquina:

- perguntas curtas e conversas novas → `bf16` (padrão);
- RAG, históricos longos ou system prompts grandes → `TRANSFORMERS_DTYPE=float32` termina antes;
- CPUs com AVX512-BF16/AMX (Zen 4, Xeon Sapphire Rapids) não têm esse problema.

| Componente | RAM aproximada | Observação |
|---|---|---|
| Qwen3-0.6B bf16 (Transformers) | ~1,2 GB de pesos | padrão |
| Qwen3-0.6B fp32 (Transformers) | ~2,4 GB de pesos | |
| Qwen3-0.6B Q4_K_M (Ollama) | ~0,5–0,8 GB | perfil `ollama` |
| Embeddings (MiniLM multilíngue) | ~0,5 GB | carregado sob demanda |
| Treino LoRA fp32, seq 512, batch 1 | ~4–5 GB | pesos fp32 + ativações + estados do otimizador (só LoRA) |
| MySQL + Redis + Qdrant + nginx | ~0,7 GB | configuração enxuta |

Com 12 GB de RAM (8 GB alocados à VM do Docker por padrão), **chat + treino simultâneos não cabem com
folga**. O worker verifica a RAM disponível antes de iniciar um treino e falha com mensagem clara; a
recomendação é descarregar o modelo de chat antes de treinar localmente, ou treinar na nuvem.

## 9. Decisões arquiteturais (ADRs)

### ADR-001 — Provedor padrão de inferência: Transformers (Ollama como alternativa por perfil)

- **Problema:** o requisito pede Ollama como primeira opção local, mas a máquina tem ~14 GB livres e a
  imagem oficial do Ollama inclui bibliotecas CUDA/ROCm (vários GB) inúteis sem GPU.
- **Alternativas:** (a) Ollama no Compose padrão; (b) Ollama instalado no Windows; (c) Transformers
  como padrão e Ollama em perfil opcional.
- **Escolha:** (c). As duas integrações estão implementadas atrás do mesmo `ModelProvider`; o padrão é
  definido por `INFERENCE_PROVIDER`. Rodar `docker compose --profile ollama up` habilita o Ollama.
- **Vantagens:** a imagem do backend já precisa de PyTorch/Transformers para treino e avaliação, então o
  provedor Transformers não custa disco extra; adaptadores LoRA treinados são servidos **diretamente**
  (o Ollama exigiria converter para GGUF); é o caminho mais didático (você vê o `generate`).
- **Desvantagens:** mesmo em bf16 (4,7–6,3 tok/s medidos), é mais lento e usa mais RAM que o GGUF Q4 do Ollama.
- **Escalabilidade:** para servir muitos usuários, nenhum dos dois é a resposta — veja vLLM/llama.cpp
  server na Aula 38. A interface `ModelProvider` permite trocar sem mexer no chat.

### ADR-002 — Fila: RQ sobre Redis

- **Alternativas:** Celery, Dramatiq, arq, threads na própria API.
- **Escolha:** RQ. API mínima (uma função Python = um job), sem broker extra, fácil de inspecionar.
- **Desvantagens:** sem agendamento avançado nem prioridade fina; worker síncrono (um job por vez por
  processo) — o que é **desejável** aqui, pois dois treinos simultâneos não cabem na RAM.
- **Escalabilidade:** múltiplos workers por fila em máquinas diferentes (ex.: worker com GPU só na fila
  `training`).

### ADR-003 — Um job de treino = um experimento

Ver seção 4. Evita duplicação; o histórico de experimentos é uma consulta sobre `training_jobs`.

### ADR-004 — SSE para streaming

- **Alternativas:** WebSocket, long-polling.
- **Escolha:** SSE sobre `POST` (lido com `fetch` + `ReadableStream`). O fluxo é unidirecional
  (servidor → cliente); cancelar = abortar a requisição. Funciona com proxies HTTP comuns (nginx com
  `proxy_buffering off`).
- **Desvantagens:** `EventSource` nativo não suporta POST, então o cliente faz o parsing manual
  (~30 linhas, documentado na Aula 25).

### ADR-005 — Pipeline de treino como pacote independente

`training/alchat_training` não importa nada do backend. O worker o usa localmente; numa VM com GPU você
clona o repositório, instala `training/requirements*.txt` e roda o mesmo código. O adaptador resultante é
copiado para `training/adapters/` e registrado via `POST /models/adapters/scan`.

### ADR-006 — Máscara de loss feita explicitamente

O template de chat do Qwen3 não possui os marcadores `{% generation %}` que o TRL usa para
`assistant_only_loss`. Em vez de depender disso, tokenizamos cada conversa e marcamos explicitamente quais
tokens pertencem às respostas do assistente (`completion_mask`). Além de robusto entre versões, é o melhor
material didático sobre o que o SFT realmente otimiza (Aula 17).

### ADR-007 — Autenticação: chave administrativa

MVP single-user local: endpoints de leitura e o chat são abertos na rede local; operações que consomem
muitos recursos ou alteram dados de treino exigem `X-API-Key`. Em produção multiusuário, substituir por
OAuth2/OIDC com papéis (Aula 37).

### ADR-008 — Thinking mode do Qwen3 desligado por padrão

O Qwen3 suporta `enable_thinking`. No 0.6B em CPU, o raciocínio dobra ou triplica o tempo de resposta.
Fica desligado por padrão e pode ser ativado por conversa; o conteúdo de `<think>` é exibido separado e
**não** é reenviado no histórico (recomendação do model card).

### ADR-009 — Confirmar no banco antes de enfileirar

**Contexto:** a primeira versão enfileirava o job de avaliação depois do `flush`, mas antes do `commit`. O worker
pegou o job antes de a transação ser confirmada e falhou com "Avaliação … não existe".
**Decisão:** `commit_and_enqueue` (em `infrastructure/redis/client.py`) grava o ID determinístico do job
(`{prefixo}-{id}`) na entidade, faz `commit` e só então enfileira. Se o Redis falhar, a entidade é marcada
`failed` com a causa e a API responde 503. Usado por treino e avaliação.
**Alternativas:** outbox transacional (mais robusto, mais complexo); enfileirar com atraso (frágil).
**Consequência:** o worker sempre encontra o registro; uma falha da fila nunca deixa um job "fantasma" em `queued`.

---

## 10. Compatibilidade verificada

O script `training/scripts/check_compat.py` (também executado nos testes de integração) verifica, dentro do
container, as versões instaladas e se a configuração do Qwen3 é reconhecida. Requisitos levantados:

| Componente | Versão usada | Requisito para Qwen3 |
|---|---|---|
| transformers | 4.52.4 | ≥ 4.51.0 (antes disso: `KeyError: 'qwen3'`) |
| peft | 0.15.2 | LoRA genérico sobre `nn.Linear`; módulos `q/k/v/o_proj`, `gate/up/down_proj` |
| trl | 0.18.2 | `SFTTrainer` + `SFTConfig`; `completion_only_loss` com `completion_mask` |
| torch | 2.6.0 (CPU) | — |
| Ollama | ≥ 0.6.6 para `qwen3`; ≥ 0.9 para o campo `think` | tag `qwen3:0.6b` (Q4_K_M) |

A seção "Resultados de verificação" do `README.md` registra o que foi efetivamente executado nesta máquina.
