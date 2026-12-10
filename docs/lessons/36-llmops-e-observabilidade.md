# Aula 36 — LLMOps e observabilidade

> Módulo 5 — Agentes e operação · Anterior: [Aula 35](35-multi-agent.md) · Próxima: [Aula 37 — Segurança e guardrails](37-seguranca-e-guardrails.md)

> **Status no ALCHAT:** logs estruturados, registro de inferências, auditoria, healthchecks e Dashboard **implementados e verificados**.

## 1. Objetivo da aula

- Entender o que é LLMOps e o que um sistema de IA precisa medir.
- Conhecer as métricas de inferência: latência, TTFT, tokens/s, erros.
- Ler o registro de inferências, os logs JSON e o endpoint de métricas do ALCHAT.
- Entender a regra "métrica indisponível é declarada, nunca inventada".

## 2. Pré-requisitos

- [Aula 25 — Streaming](25-streaming.md).
- [Aula 26 — MySQL](26-mysql.md).

## 3. Explicação teórica

### 3.1 LLMOps

LLMOps é o conjunto de práticas para operar sistemas com LLM: versionar modelos, adaptadores e datasets, avaliar antes de trocar, monitorar em uso e conseguir reproduzir qualquer resultado. O ciclo:

$$
\text{dados} \rightarrow \text{treino} \rightarrow \text{avaliação} \rightarrow \text{implantação} \rightarrow \text{monitoramento} \rightarrow \text{dados}
$$

O ALCHAT cobre esse ciclo em escala de laboratório: datasets com versões imutáveis e checksum, um job de treino por experimento (ADR-003), avaliação base × ajustado, registro de modelos, e as métricas desta aula.

### 3.2 As métricas de inferência

| Métrica | Definição | Medido no ALCHAT |
|---|---|---|
| Latência total | do pedido ao último token | ~12–16 s (avaliação, 160 tokens) |
| TTFT | tempo até o primeiro token = fila + prefill | 43–48 s com RAG e 692 tokens de prompt |
| Tokens/s | tokens gerados ÷ tempo de geração | 4,7–6,3 (prompts curtos), 3,4–3,55 (com RAG) |
| Taxa de erro | gerações com `status=error` ÷ total | contada no Dashboard |

TTFT e tokens/s medem coisas diferentes: TTFT é dominado pelo **prefill** (limitado por cálculo), tokens/s pelo **decode** (limitado por memória). Por isso a troca bf16 → fp32 piora um e melhora o outro ([Aula 12](12-otimizacao-de-inferencia.md)).

$$
\text{latência} \approx \text{TTFT} + \frac{\text{tokens gerados}}{\text{tokens/s}}
$$

Verificação com o chat RAG real: $45 + 57/3{,}5 \approx 61$ s, e a latência medida foi de 60–64 s.

### 3.3 Três tipos de registro

| Tipo | Para quê | No ALCHAT |
|---|---|---|
| **Logs** | eventos para depurar, uma linha JSON por evento | `core/logging.py` |
| **Métricas** | números agregáveis ao longo do tempo | tabela `inference_logs` + `/system/metrics` |
| **Auditoria** | quem fez o quê (ações administrativas) | tabela `audit_logs` |

### 3.4 Logs sem dados sensíveis

O pedido do projeto exige logs sem exposição de dados sensíveis. O ALCHAT:

- nunca registra o **conteúdo** das mensagens, só tamanhos, IDs e tempos;
- substitui por `***` campos com nomes sensíveis (`api_key`, `password`, `content`, `authorization`, `token`);
- registra o ID do documento, não o texto dele.

### 3.5 Honestidade nas métricas

O Dashboard nunca preenche uma métrica que não foi medida. O endpoint devolve um objeto `unavailable` com o motivo:

- `"inference": "Nenhuma inferência registrada ainda."`
- `"model_memory": "Nenhum modelo carregado."`
- `"gpu": "Sem GPU dedicada nesta máquina (inferência em CPU)."`

E a memória vem com escopo explícito: *"Valores do container/VM Docker, não do Windows hospedeiro."*

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Observabilidade | capacidade de entender o estado do sistema pelas saídas dele |
| Log estruturado | evento em formato de máquina (JSON), com campos |
| TTFT | *time to first token* |
| Percentil (p50, p95) | valor abaixo do qual estão 50% / 95% das medidas |
| Healthcheck | verificação de que um serviço responde |
| Liveness × readiness | "o processo está vivo" × "o serviço pode atender" |
| Redação (*redaction*) | remover dados sensíveis antes de registrar |

## 5. Exemplos práticos

```bash
curl -s localhost:8000/api/v1/system/health/live    # liveness: o processo responde
curl -s localhost:8000/api/v1/system/health         # mysql, redis, qdrant, worker, ollama
curl -s localhost:8000/api/v1/system/metrics        # agregados + últimas 30 inferências
docker compose logs backend --since 5m | head       # logs JSON
```

Uma linha real do log do backend:

```json
{"ts": "2026-12-10T16:05:25.748+00:00", "level": "INFO", "logger": "app.infrastructure.transformers.provider",
 "msg": "model_loaded", "key": "qwen3-0.6b", "seconds": 5.15}
```

O que fica registrado por geração não vai para o log: vai para a tabela `inference_logs` (números, sem texto). O log só recebe eventos de ciclo de vida (`model_loading`, `model_loaded`, `startup_complete`) e erros (`generation_failed`, com o ID da conversa e o traceback, sem a mensagem).

## 6. Diagrama: de onde vem cada número do Dashboard

```mermaid
flowchart LR
  C[Chat: geração SSE] -->|ao terminar| IL[(inference_logs)]
  A[Ações administrativas] --> AL[(audit_logs)]
  W[Worker: treino] --> TJ[(training_jobs)]
  IL --> M[/system/metrics/]
  TJ --> M
  P[psutil no container] --> M
  Q[(Qdrant count)] --> M
  MM[ModelManager.status] --> M
  M --> D[Dashboard]
  M -->|unavailable + motivo| D
```

## 7. Exemplo de código

Formatador de logs ([backend/app/core/logging.py](../../backend/app/core/logging.py)):

```python
_SENSITIVE_KEYS = {"api_key", "x-api-key", "password", "content", "authorization", "token"}

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update({k: ("***" if k.lower() in _SENSITIVE_KEYS else v) for k, v in fields.items()})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)
```

Agregação ([backend/app/api/routes/system.py](../../backend/app/api/routes/system.py)):

```python
agg = db.execute(
    select(func.count(InferenceLog.id), func.avg(InferenceLog.latency_ms),
           func.avg(InferenceLog.ttft_ms), func.avg(InferenceLog.tokens_per_second), ...)
    .where(InferenceLog.status.in_(("complete", "interrupted")))
).one()
```

## 8. Explicação linha a linha

- `_SENSITIVE_KEYS`: lista de nomes de campo que nunca aparecem em claro. `content` está na lista: mesmo que alguém registre o texto de uma mensagem por engano, ele sai como `***`.
- `isoformat(timespec="milliseconds")` em UTC: ordenação e correlação entre containers sem ambiguidade de fuso.
- `record.getMessage()`: o `msg` é um nome de evento curto (`model_loaded`), não uma frase com dados interpolados.
- `extra={"fields": {...}}`: os dados estruturados vão em campos, que ferramentas de log conseguem filtrar.
- `default=str`: um UUID ou `datetime` não derruba o log.
- `.where(status.in_(("complete", "interrupted")))`: as médias de desempenho ignoram gerações com erro, que teriam latência artificial; os erros são contados à parte.
- `func.avg` no banco: o MySQL agrega sem trazer as linhas para o Python.

## 9. Relação com o ALCHAT

- `inference_logs` grava, para cada geração: modelo, provedor, status, tokens de prompt e de resposta, latência, TTFT, tokens/s, parâmetros e se usou RAG.
- Tela **Dashboard**: tiles, gráfico de tokens/s, gráfico de latência (total e primeiro token), saúde dos serviços, contagens, últimos treinos, métricas indisponíveis.
- O treino registra loss por passo e eval_loss por época no job; a tela de Treino mostra as curvas.
- O que falta para produção: percentis (p95), alertas, retenção de logs, tracing distribuído (OpenTelemetry).

## 10. Erros comuns

1. **Registrar prompts e respostas por padrão.** Viola privacidade e enche o disco.
2. **Só olhar a média.** Um TTFT médio de 10 s pode esconder 5% de requisições com 60 s.
3. **Misturar gerações com erro nas médias.**
4. **Inventar métricas para o painel não ficar vazio.**
5. **Medir a memória do lugar errado.** No Docker Desktop, `psutil` vê a VM, não o Windows.
6. **Ler RSS logo após carregar pesos com mmap**: as páginas só contam quando tocadas, e o número sai subestimado.

## 11. Exercícios práticos

1. Faça 5 perguntas curtas e 5 com RAG. Compare TTFT e tokens/s no Dashboard.
2. Calcule o p50 e o p95 de latência a partir de `history` em `/system/metrics`.
3. Pare o worker e veja o que `/system/health` mostra.
4. Procure nos logs do backend qualquer trecho de mensagem do usuário. Deve haver zero ocorrências.

## 12. Desafio de fixação

Adicione percentis ao `/system/metrics`: p50 e p95 de latência e TTFT nas últimas 200 inferências. O MySQL 8 não tem `PERCENTILE_CONT`; use uma window function (`PERCENT_RANK()` ou `ROW_NUMBER()` com contagem). Escreva um teste com dados conhecidos.

## 13. Perguntas para verificar o aprendizado

1. Qual a diferença entre TTFT e tokens/s, e qual fase do modelo domina cada um?
2. Por que o ALCHAT não registra o conteúdo das mensagens?
3. Para que serve a tabela `audit_logs`?
4. O que é a seção `unavailable` e por que ela existe?
5. Qual a diferença entre liveness e readiness?

## 14. Referências oficiais

- Python `logging`: https://docs.python.org/3/library/logging.html
- OpenTelemetry: https://opentelemetry.io/docs/
- psutil: https://psutil.readthedocs.io/
- Google SRE Book — Monitoring Distributed Systems: https://sre.google/sre-book/monitoring-distributed-systems/
