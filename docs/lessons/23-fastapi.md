# Aula 23 — FastAPI para aplicações de IA

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 22](22-arquitetura-de-inferencia-alchat.md) · Próxima: [Aula 24 — Gerenciamento de modelos](24-gerenciamento-de-modelos.md)

## 1. Objetivo da aula

- Entender o modelo de execução do FastAPI (ASGI, event loop, threadpool) e por que ele importa para cargas de IA.
- Usar Pydantic para validação, dependências para segurança e limites, e tratamento de erros padronizado.
- Entender o `lifespan` e o estado da aplicação.

## 2. Pré-requisitos

- [Aula 22](22-arquitetura-de-inferencia-alchat.md). `async`/`await` em Python.

## 3. Explicação teórica

### 3.1 ASGI e o event loop

O Uvicorn roda **um event loop** por processo. Funções `async def` cooperam: enquanto uma espera I/O (`await`), outra roda. Mas **qualquer código bloqueante** dentro de um `async def` (uma consulta síncrona ao banco, um `model.generate()`) trava o loop inteiro: nenhuma outra requisição é atendida.

Regras práticas do FastAPI:

| Endpoint | Onde roda | Use para |
|---|---|---|
| `def` | Threadpool (40 threads por padrão) | Código bloqueante simples |
| `async def` | Event loop | I/O assíncrono; **nunca** bloquear |
| `async def` + `run_in_threadpool(f)` | Loop delega a uma thread | Misturar: streaming assíncrono com trabalho bloqueante |

A geração de texto leva dezenas de segundos e é bloqueante (PyTorch). O ALCHAT usa `async def` no endpoint de chat (para o streaming), executa `prepare` com `run_in_threadpool` e a geração em `loop.run_in_executor` (Aula 25).

### 3.2 Validação com Pydantic

Cada corpo de requisição é um modelo Pydantic. O FastAPI valida tipos e faixas, e responde **422** com a localização exata do erro, antes de chegar ao serviço.

```python
class GenerationParamsIn(BaseModel):
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.8, gt=0.0, le=1.0)
    top_k: int = Field(20, ge=0, le=200)
    max_new_tokens: int = Field(512, ge=1, le=4096)
```

Há duas camadas de validação:

1. **sintática e de faixa** (Pydantic, na borda);
2. **semântica**, que depende de estado: por exemplo, `context_window` contra o modelo **carregado**, em `validate_params` no serviço.

### 3.3 Dependências

`Depends` injeta coisas comuns de forma declarativa:

| Dependência no ALCHAT | Função |
|---|---|
| `get_db` | Sessão SQLAlchemy por requisição, com commit/rollback |
| `get_state` | Serviços e configurações da aplicação (`AppState`) |
| `require_admin` | Checa `X-API-Key` em tempo constante |
| `rate_limiter(...)` | Janela fixa no Redis por IP e escopo |
| `_upload_limit` | Recusa uploads acima de `MAX_UPLOAD_MB` |

Nos testes, as dependências podem ser substituídas (`app.dependency_overrides`), e o `create_app(state=...)` aceita um estado pronto.

### 3.4 Erros padronizados

Todas as exceções de domínio herdam de `AppError` e viram respostas com o mesmo formato:

```json
{"error": {"code": "model_not_loaded", "message": "Nenhum modelo carregado.", "details": null}}
```

| Exceção | HTTP | Quando |
|---|---|---|
| `NotFoundError` | 404 | Conversa, dataset ou job inexistente |
| `ConflictError` | 409 | Já existe um treino ativo |
| `ValidationFailed` | 422 | Regra de negócio violada |
| `ModelNotLoadedError` | 409 | Chat sem modelo |
| `BusyError` | 429 | Outra geração em andamento |
| `ServiceUnavailableError` | 503 | Redis/fila indisponível |
| `InsufficientResourcesError` | 507 | Pouca RAM para treinar |
| Qualquer outra | 500 | Mensagem genérica; detalhes só no log |

O cliente nunca recebe um stack trace.

### 3.5 Lifespan

```mermaid
flowchart LR
  S[start] --> A[init_engine MySQL] --> B[seed: usuário local, modelos] --> C[mensagens 'streaming' órfãs → 'interrupted'] --> D[monta AppState: serviços, InferenceManager, Redis, Qdrant] --> E[AUTOLOAD_MODEL?] --> R[serve requisições]
  R --> F[shutdown: descarrega modelo]
```

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| ASGI | Interface assíncrona entre servidor e aplicação |
| Event loop | Agendador de corrotinas num único thread |
| Threadpool | Threads para código bloqueante |
| Dependência | Função injetada via `Depends` |
| Lifespan | Inicialização e encerramento da aplicação |
| OpenAPI | Especificação gerada automaticamente em `/docs` |

## 5. Exemplos práticos

- A documentação interativa fica em http://localhost:8000/docs: todos os endpoints, esquemas e exemplos, gerados do código.
- `curl -X POST localhost:8000/api/v1/models/load` sem a chave → 401 com mensagem clara.

## 6. Diagrama: uma requisição de criação de treino

```mermaid
sequenceDiagram
  participant C as Cliente
  participant F as FastAPI
  participant D as Dependências
  participant S as TrainingService
  C->>F: POST /training/jobs
  F->>D: require_admin(X-API-Key)
  F->>F: valida TrainingJobCreateIn (Pydantic)
  F->>S: create_job(...)
  S->>S: TrainConfig.validate(), 1 job ativo?
  S-->>F: TrainingJob (commit + enfileirado)
  F-->>C: 201 TrainingJobOut
```

## 7. Exemplo de código

Um endpoint mínimo no estilo do ALCHAT:

```python
from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import AppState, get_state
from app.core.security import require_admin
from app.infrastructure.database.session import get_db

router = APIRouter(prefix="/notes", tags=["notes"])

class NoteIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

@router.post("", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_admin)])
def create_note(body: NoteIn, state: AppState = Depends(get_state), db: Session = Depends(get_db)) -> dict:
    note = state.notes.create(db, body.text)          # regra de negócio no serviço
    return {"id": note.id}
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `APIRouter(prefix=..., tags=...)` | Agrupa rotas; a tag organiza o `/docs` |
| `Field(min_length=1, max_length=2000)` | Validação de borda |
| `dependencies=[Depends(require_admin)]` | Segurança declarativa, sem código no corpo |
| `def` (não `async`) | Código bloqueante (SQLAlchemy síncrono) vai para o threadpool |
| `state.notes.create(db, ...)` | O endpoint só traduz; a regra fica no serviço |

## 9. Relação com o ALCHAT

- [backend/app/main.py](../../backend/app/main.py): `create_app`, lifespan, CORS, routers sob `/api/v1`, handlers de erro.
- [backend/app/core/errors.py](../../backend/app/core/errors.py), [security.py](../../backend/app/core/security.py), [rate_limit.py](../../backend/app/core/rate_limit.py).
- [backend/app/api/schemas/](../../backend/app/api/schemas/): todos os contratos de entrada e saída.

## 10. Erros comuns

1. **`async def` com código bloqueante**: a API inteira congela durante a geração.
2. **Validar só no frontend.**
3. **Vazar exceções** (stack trace com caminhos e segredos) para o cliente.
4. **Sessão de banco global** compartilhada entre threads.
5. **Carregar o modelo no import do módulo**: o servidor demora a subir e os testes ficam pesados.

## 11. Exercícios práticos

1. Abra `/docs` e execute `GET /api/v1/system/health`.
2. Envie `temperature: 5` ao chat e leia o 422.
3. Mande duas mensagens ao mesmo tempo (duas abas) e observe o 429 da segunda.

## 12. Desafio de fixação

Adicione um endpoint `GET /api/v1/conversations/{id}/export` que devolva a conversa em Markdown, seguindo a arquitetura: schema, serviço, rota e teste com o cliente de teste. Ele não deve incluir o raciocínio (`thinking`) por padrão.

## 13. Perguntas para verificar o aprendizado

1. O que acontece se você chamar `model.generate()` dentro de um `async def`?
2. Qual a diferença entre a validação Pydantic e a `validate_params`?
3. Para que servem as dependências?
4. Por que todas as exceções têm o mesmo formato?
5. O que o lifespan faz no ALCHAT?

## 14. Referências oficiais

- FastAPI: https://fastapi.tiangolo.com
- FastAPI, *Concurrency and async/await*: https://fastapi.tiangolo.com/async/
- Pydantic v2: https://docs.pydantic.dev
- Starlette, lifespan: https://www.starlette.io/lifespan/
- Uvicorn: https://www.uvicorn.org
