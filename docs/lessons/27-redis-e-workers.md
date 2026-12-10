# Aula 27 — Redis e processamento assíncrono

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 26](26-mysql.md) · Próxima: [Aula 28 — Qdrant e Vector Databases](28-qdrant.md)

## 1. Objetivo da aula

- Entender por que treino, avaliação e ingestão rodam **fora** da API.
- Entender filas com Redis + RQ: produtor, fila, worker, timeouts, falhas.
- Entender cancelamento cooperativo, rate limiting e os limites do que o Redis deve guardar.

## 2. Pré-requisitos

- Aulas [23](23-fastapi.md) e [26](26-mysql.md).

## 3. Explicação teórica

### 3.1 Por que um worker separado

| Trabalho | Duração no ALCHAT | Se rodasse na API |
|---|---|---|
| Treino LoRA | 12 min | Requisição HTTP estoura o timeout; reiniciar a API mata o treino; disputa de RAM com o chat |
| Avaliação base × adaptador | ~25 min (6 perguntas × 2 variantes × 2 gerações) | Idem |
| Ingestão de PDF (embeddings) | segundos a minutos | Upload "pendurado" |

O worker é **outro processo** (outro container), com seu próprio limite de memória (5 GB no compose). A API só registra o pedido, enfileira e responde na hora. O progresso é lido do MySQL.

### 3.2 Anatomia de uma fila

```mermaid
flowchart LR
  API[API: produtor] -->|commit no MySQL| DB[(MySQL)]
  API -->|enqueue job_id determinístico| Q[(Redis: filas training / evaluation / ingestion)]
  Q --> W[Worker RQ<br/>SimpleWorker]
  W -->|lê e atualiza status, métricas, logs| DB
  W -->|consulta flag de cancelamento| C[(Redis: cancel:type:id)]
  UI[Interface] -->|polling GET status| API
```

- **Três filas**, uma por tipo: permite dedicar um worker com GPU só à fila `training` (veja o [tutorial de GPU](../tutorials/treino-gpu-nuvem.md)).
- **Timeouts por fila**: treino 12 h, avaliação 4 h, ingestão 30 min.
- **ID determinístico** (`training-<uuid>`): o banco grava o ID do job antes de enfileirar; não há segunda escrita.
- **`SimpleWorker`**: executa o job no próprio processo, sem *fork*. O modelo e as bibliotecas pesadas ficam importados entre jobs, e o comportamento no Windows/Docker é previsível.

### 3.3 Cancelamento cooperativo

Matar um processo no meio do treino pode deixar arquivos pela metade. O ALCHAT usa uma **flag**:

1. `POST /training/jobs/{id}/cancel` → status `cancelling` + `SET cancel:training:<id>` no Redis.
2. O `ProgressCallback.on_step_end` consulta a flag a cada passo.
3. Se setada: `control.should_training_stop = True` e o Trainer termina **depois do passo atual**, de forma limpa.
4. O worker grava `cancelled`.

Jobs ainda na fila (`queued`) são cancelados direto no RQ.

### 3.4 Falhas e garantias

| Cenário | Comportamento |
|---|---|
| Exceção no job | O worker grava `failed` + a mensagem no job; o RQ registra o job na lista de falhas |
| RAM insuficiente | Checagem **antes** de carregar o modelo (`TRAINING_MIN_FREE_RAM_GB`) → falha com mensagem orientando a descarregar o chat |
| Redis fora do ar ao enfileirar | `commit_and_enqueue` marca a linha como `failed` e a API responde 503 |
| Worker morre no meio | O job fica `running` no banco: limitação conhecida, sem *heartbeat* nem recuperação automática |

A entrega do RQ é **no máximo uma vez** do ponto de vista do job: não há reexecução automática. Para treinos longos isso é desejável, porque reexecutar sem querer custaria horas.

### 3.5 Rate limiting com Redis

Janela fixa: a chave `rl:{escopo}:{ip}:{minuto}` recebe `INCR` + `EXPIRE 70`. Acima do limite, 429. Se o Redis cair, o limite é **ignorado** (fail-open), uma escolha consciente para um laboratório local: preferimos o chat funcionando.

### 3.6 O que o Redis **não** é aqui

O Redis tem persistência (AOF), mas o ALCHAT o trata como **efêmero**: filas, flags e contadores. Nada que não possa ser reconstruído fica só no Redis. A verdade sobre jobs, conversas e métricas está no MySQL. O `maxmemory` é de 256 MB.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Fila de tarefas | Desacopla quem pede de quem executa |
| Produtor / consumidor | API enfileira / worker executa |
| Cancelamento cooperativo | O trabalhador checa uma flag em pontos seguros |
| Fail-open | Na falha da dependência, permitir em vez de bloquear |
| Janela fixa | Contador por intervalo de tempo |
| Idempotência | Repetir a operação não muda o resultado |

## 5. Exemplos práticos

```bash
docker compose exec redis redis-cli KEYS 'rq:queue:*'
docker compose exec redis redis-cli LLEN rq:queue:training
docker compose logs -f worker      # logs JSON de cada etapa do job
```

## 6. Diagrama: estados de um job de treino

```mermaid
stateDiagram-v2
  [*] --> queued: POST /training/jobs
  queued --> running: worker pegou
  queued --> cancelled: cancel (sai da fila)
  running --> cancelling: cancel (flag no Redis)
  cancelling --> cancelled: fim do passo atual
  running --> completed: adaptador salvo e registrado
  running --> failed: exceção / RAM insuficiente
```

## 7. Exemplo de código

O helper que corrigiu a corrida banco × fila ([client.py](../../backend/app/infrastructure/redis/client.py)):

```python
def commit_and_enqueue(session: Session, redis: Redis, queue: str, func: str, entity: Any, prefix: str) -> None:
    job_id = f"{prefix}-{entity.id}"
    entity.rq_job_id = job_id
    session.commit()
    try:
        get_queue(queue, redis).enqueue(func, entity.id, job_id=job_id)
    except Exception as exc:  # noqa: BLE001
        entity.status = "failed"
        entity.error = f"Não foi possível enfileirar o job: {exc}"
        session.commit()
        raise ServiceUnavailableError("Fila de jobs (Redis) indisponível.") from exc
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `job_id = f"{prefix}-{entity.id}"` | Determinístico: dá para gravar antes de enfileirar |
| `session.commit()` **antes** de `enqueue` | O worker é outro processo; sem commit, ele não vê a linha. Antes da correção, a avaliação falhou com "Avaliação … não existe" |
| `enqueue(func, entity.id, ...)` | `func` é uma string (`"app.workers.tasks.run_evaluation_job"`): a API não importa o código pesado do worker |
| `except` → `failed` + 503 | Nada fica "na fila" para sempre se o Redis estiver fora |

## 9. Relação com o ALCHAT

- [backend/app/workers/worker.py](../../backend/app/workers/worker.py) e [tasks.py](../../backend/app/workers/tasks.py): `run_training_job`, `run_evaluation_job`, `run_ingestion_job`.
- [backend/app/services/training/service.py](../../backend/app/services/training/service.py): um job ativo, cancelamento.
- [backend/app/core/rate_limit.py](../../backend/app/core/rate_limit.py).
- [docker-compose.yml](../../docker-compose.yml): `redis` com AOF e `maxmemory`; `worker` dependendo do backend saudável.

## 10. Erros comuns

1. **Trabalho longo dentro da requisição HTTP.**
2. **Enfileirar antes do commit.**
3. **Passar objetos grandes na fila** em vez de IDs.
4. **Matar o processo para cancelar.**
5. **Redis como banco principal.**
6. **Sem timeout de job**: um job travado bloqueia a fila para sempre.

## 11. Exercícios práticos

1. Crie um treino e cancele-o durante a execução. Leia os logs do worker.
2. Pare o Redis (`docker compose stop redis`), tente criar um treino e leia o erro 503. Depois suba de novo.
3. Mande 31 mensagens em menos de um minuto e observe o 429.

## 12. Desafio de fixação

Implemente um *heartbeat*: o worker grava `heartbeat:training:<id>` com TTL de 60 s a cada passo, e uma rotina no `lifespan` marca como `failed` os jobs `running` sem heartbeat. Teste com fakeredis.

## 13. Perguntas para verificar o aprendizado

1. Por que o treino não roda no processo da API?
2. Por que três filas em vez de uma?
3. Como funciona o cancelamento cooperativo?
4. O que o ALCHAT faz se o Redis cair no momento de enfileirar? E no rate limit?
5. Por que o Redis não guarda nada que não possa ser reconstruído?

## 14. Referências oficiais

- RQ: https://python-rq.org/docs/
- Redis: https://redis.io/docs/latest/
- Redis, padrão de rate limiting: https://redis.io/glossary/rate-limiting/
- Kleppmann, *Designing Data-Intensive Applications*, cap. 11 (filas e mensagens).
