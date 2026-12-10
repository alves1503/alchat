# Aula 22 — Arquitetura de inferência do ALCHAT

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 21](21-avaliacao-de-modelos.md) · Próxima: [Aula 23 — FastAPI para aplicações de IA](23-fastapi.md)

## 1. Objetivo da aula

- Seguir uma mensagem do usuário da interface até o token e de volta, camada por camada.
- Entender a separação **API → serviços → domínio ← infraestrutura** e por que ela existe.
- Entender as decisões arquiteturais (ADRs) que moldam a inferência.

## 2. Pré-requisitos

- Módulos 1 e 2. Noções de HTTP e de Python orientado a objetos.

## 3. Explicação teórica

### 3.1 Camadas

```mermaid
flowchart TB
  subgraph API["app/api (HTTP)"]
    R[routes/chat.py<br/>validação Pydantic, SSE, rate limit]
  end
  subgraph SVC["app/services (regras de negócio)"]
    CS[ChatService<br/>prepare / generate]
    CM[TokenBudgetContextManager]
    IM[InferenceManager<br/>um modelo, uma geração]
    RS[RagService]
  end
  subgraph DOM["app/domain (contratos)"]
    I[Protocols: ModelProvider, ContextManager, VectorStore...]
    E[Entidades: ChatMessage, GenerationParams, StreamEvent]
  end
  subgraph INF["app/infrastructure (detalhes)"]
    TP[TransformersProvider]
    OP[OllamaProvider]
    DB[(SQLAlchemy/MySQL)]
    QS[(QdrantStore)]
  end
  R --> CS
  CS --> CM & IM & RS
  IM --> I
  TP -.implementa.-> I
  OP -.implementa.-> I
  CS --> DB
  RS --> QS
```

**Regra de dependência**: o domínio não importa nada de fora. Os serviços dependem de **interfaces** do domínio, não de implementações. A infraestrutura implementa as interfaces. A API só traduz HTTP para chamadas de serviço.

Benefícios concretos no projeto:

1. **Testes sem modelo**: os 43 testes usam um `EchoTestProvider` (que implementa `ModelProvider`), SQLite e fakeredis. Rodam em segundos e sem baixar nada.
2. **Dois provedores intercambiáveis**: Transformers e Ollama implementam o mesmo protocolo.
3. **Treino isolado**: o pacote `alchat_training` não conhece FastAPI. É usado pelo worker, pelos scripts de linha de comando e pela avaliação.

### 3.2 O caminho de uma mensagem

```mermaid
sequenceDiagram
  participant UI as ChatPage (React)
  participant API as POST /chat/completions
  participant CS as ChatService
  participant DB as MySQL
  participant CM as ContextManager
  participant IM as InferenceManager
  participant P as Provider
  UI->>API: content, params, conversation_id, use_rag (stream=true)
  API->>CS: prepare() [threadpool]
  CS->>DB: cria conversa se nova; grava msg do usuário e placeholder "streaming"
  CS->>CM: system + RAG + histórico + pergunta ≤ orçamento
  API-->>UI: event: meta (ids, prompt_tokens, fontes)
  API->>CS: generate() [thread]
  CS->>IM: generation_slot() (lock com timeout → 429)
  IM->>P: stream_chat(messages, params, cancel_event)
  loop cada pedaço de texto
    P-->>CS: StreamEvent(token | thinking)
    CS-->>API: emit() → asyncio.Queue
    API-->>UI: event: token / thinking
  end
  CS->>DB: grava resposta, status, InferenceLog (latência, TTFT, tok/s)
  API-->>UI: event: done (usage, finish_reason, métricas)
```

### 3.3 Duas fases: `prepare` e `generate`

- **`prepare`** (rápido, transacional): valida, cria a conversa, salva a mensagem do usuário e uma mensagem do assistente com status `streaming`, monta o contexto e busca no RAG. Se algo falha aqui, o cliente recebe um erro HTTP normal (422, 409...) **antes** de o stream começar.
- **`generate`** (lento): roda a geração, emite eventos e, ao final, **numa sessão nova**, grava o texto, o status (`complete`, `interrupted`, `error`) e as métricas.

Essa separação permite que erros de validação sejam erros HTTP corretos, e que a resposta parcial seja salva mesmo se o cliente desconectar.

### 3.4 Resiliência

- **Mensagens órfãs**: se o backend cair durante uma geração, a mensagem fica `streaming` para sempre. Na inicialização, o `lifespan` marca essas mensagens como `interrupted`.
- **Uma geração por vez**: o lock com timeout devolve 429 com mensagem clara em vez de enfileirar indefinidamente.
- **Modelo não carregado**: 409 `model_not_loaded`, e a interface mostra o botão para carregar.

### 3.5 ADRs relacionadas

| ADR | Decisão |
|---|---|
| ADR-001 | Transformers como provedor padrão; Ollama como alternativa por perfil |
| ADR-002 | Fila RQ sobre Redis para treino, avaliação e ingestão |
| ADR-003 | Um job de treino = um experimento (sem tabela separada) |
| ADR-004 | SSE sobre POST para o streaming |
| ADR-005 | Pipeline de treino como pacote independente (`alchat_training`) |
| ADR-006 | Máscara de loss feita explicitamente por offsets |
| ADR-007 | Chave administrativa para endpoints que mudam estado pesado |
| ADR-008 | Modo de raciocínio do Qwen3 desligado por padrão |
| ADR-009 | Confirmar no banco antes de enfileirar (correção de uma condição de corrida real) |

A regra "um modelo carregado e uma geração por vez" está na seção 8 da arquitetura (orçamento de memória).

Detalhes em [ARCHITECTURE.md](../architecture/ARCHITECTURE.md).

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Arquitetura em camadas | Separação por responsabilidade com dependências numa direção |
| Inversão de dependência | Serviços dependem de interfaces; a infraestrutura as implementa |
| Protocol (Python) | Interface estrutural, checada por tipo |
| Placeholder de mensagem | Registro criado antes da geração e atualizado no fim |
| Lifespan | Código de inicialização e encerramento da aplicação |

## 5. Exemplos práticos

Trocar o provedor sem mudar o serviço: registre `qwen3-0.6b-ollama` (provider `ollama`). O `ModelService.spec_for` devolve um `ModelSpec` com o provedor, e o `InferenceManager` usa o objeto certo. O `ChatService` não muda uma linha.

## 6. Diagrama: dependências entre pacotes

```mermaid
flowchart LR
  api --> services --> domain
  infrastructure --> domain
  services -.usa via interface.-> infrastructure
  workers --> services
  workers --> alchat_training
  alchat_training -.não depende de.-> api
```

## 7. Exemplo de código

O protocolo que qualquer provedor implementa ([domain/interfaces.py](../../backend/app/domain/interfaces.py)), resumido:

```python
class ModelProvider(Protocol):
    name: str

    def load(self, model_key: str, source: str, adapter_path: str | None = None) -> LoadedModelInfo: ...
    def unload(self) -> None: ...
    def info(self) -> LoadedModelInfo | None: ...
    def count_tokens(self, messages: Sequence[ChatMessage], enable_thinking: bool = False) -> int: ...
    def stream_chat(
        self, messages: Sequence[ChatMessage], params: GenerationParams, cancel_event: threading.Event
    ) -> Iterator[StreamEvent]: ...
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `Protocol` | Tipagem estrutural: qualquer classe com esses métodos é um `ModelProvider`, sem herança |
| `load(..., adapter_path)` | O provedor decide como aplicar o adaptador (Transformers mescla; Ollama não suporta) |
| `count_tokens` | O context manager precisa contar com o tokenizer **do modelo ativo** |
| `stream_chat(...) -> Iterator[StreamEvent]` | Gerador síncrono: simples de implementar e de testar. A ponte para async fica na API |
| `cancel_event` | Cancelamento cooperativo: o provedor verifica a cada token |

## 9. Relação com o ALCHAT

- [backend/app/api/routes/chat.py](../../backend/app/api/routes/chat.py), [backend/app/services/chat/service.py](../../backend/app/services/chat/service.py), [backend/app/services/inference/manager.py](../../backend/app/services/inference/manager.py), [backend/app/main.py](../../backend/app/main.py).
- [backend/tests/conftest.py](../../backend/tests/conftest.py): o `EchoTestProvider` mostra o valor da interface. Ele existe **só nos testes**; a aplicação nunca finge respostas de IA.

## 10. Erros comuns

1. **Lógica de negócio no endpoint**: impossível testar sem HTTP e reutilizar no worker.
2. **Serviço importando o PyTorch diretamente**: acopla tudo a um provedor.
3. **Gravar a resposta só no fim**: uma queda perde tudo e a conversa fica inconsistente.
4. **Esperar o modelo dentro do event loop**: congela a API inteira (Aula 23).

## 11. Exercícios práticos

1. Leia `ChatService.prepare` e liste tudo que é gravado no banco antes do primeiro token.
2. Encontre no código onde mensagens `streaming` órfãs viram `interrupted`.
3. Desenhe o diagrama de sequência para uma mensagem com RAG ativado.

## 12. Desafio de fixação

Implemente um `CachedModelProvider` (*decorator*) que envolve qualquer `ModelProvider` e, para requisições **greedy** idênticas (mesmas mensagens e parâmetros), devolve a resposta guardada no Redis. Escreva testes com o `EchoTestProvider`. Discuta quando esse cache é perigoso.

## 13. Perguntas para verificar o aprendizado

1. Qual a regra de dependência entre as camadas?
2. Por que `prepare` e `generate` são separados?
3. O que acontece com uma mensagem se o backend cair no meio da geração?
4. Como os testes rodam sem o modelo real?
5. Por que o `stream_chat` é síncrono?

## 14. Referências oficiais

- Martin, *Clean Architecture* (regra de dependência): https://blog.cleancoder.com/uncle-bob/2012/08/13/the-clean-architecture.html
- PEP 544, *Protocols*: https://peps.python.org/pep-0544/
- FastAPI, *Bigger Applications*: https://fastapi.tiangolo.com/tutorial/bigger-applications/
- Nygard, *Documenting Architecture Decisions* (ADR): https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions
