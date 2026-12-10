# Aula 24 — Gerenciamento de modelos

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 23](23-fastapi.md) · Próxima: [Aula 25 — Streaming de respostas](25-streaming.md)

## 1. Objetivo da aula

- Entender o registro de modelos (base e adaptadores) e sua linhagem.
- Entender o ciclo de vida de um modelo em memória e a concorrência envolvida.
- Entender como adaptadores treinados viram modelos selecionáveis no chat.

## 2. Pré-requisitos

- Aulas [10](10-carregamento-de-modelos.md), [18](18-lora-e-qlora.md) e [22](22-arquitetura-de-inferencia-alchat.md).

## 3. Explicação teórica

### 3.1 O registro (`registered_models`)

| Coluna | Exemplo base | Exemplo adaptador |
|---|---|---|
| `key` | `qwen3-0.6b` | `adapter-80b2c89a` |
| `kind` | `base` | `adapter` |
| `provider` | `transformers` | `transformers` |
| `source` | `Qwen/Qwen3-0.6B` | `/training/adapters/80b2c89a-…` |
| `base_model_id` | — | FK → `qwen3-0.6b` |
| `revision` | (vazio: última versão) | — |
| `parameters` (JSON) | contexto máximo e parâmetros recomendados do cartão | métricas e configuração do treino |

A coluna `base_model_id` (autorreferência) registra a **linhagem**: todo adaptador sabe sobre qual modelo foi treinado. O `training_job` guarda `adapter_model_id`, e a versão do dataset guarda o checksum. Dá para ir de uma resposta no chat até os dados exatos que formaram o adaptador.

### 3.2 Como um adaptador entra no registro

1. **Automático**: ao fim de um treino, o worker chama `register_adapter(session, adapter_dir, key=f"adapter-{id[:8]}")`.
2. **Manual**: adaptadores copiados de fora (por exemplo, treinados em GPU) entram pelo botão **Procurar adaptadores** (`POST /models/adapters/scan`), que varre `training/adapters/`, lê `adapter_config.json` e `alchat_meta.json` e registra os novos.

O registro **deduplica** por caminho ou chave: escanear duas vezes não cria duplicatas.

### 3.3 Ciclo de vida e concorrência

O `InferenceManager` usa dois locks:

| Lock | Protege | Comportamento |
|---|---|---|
| `_state_lock` | Estado (carregando, carregado, erro) | Rápido; nunca bloqueia por muito tempo |
| `_gen_lock` | Uma geração por vez | `acquire(timeout)`; falhou → `BusyError` (429) |

Regras:

- carregar um modelo novo **descarrega** o anterior antes, porque não cabem dois em 12 GB com folga;
- não se troca de modelo **durante** uma geração;
- dois carregamentos simultâneos → o segundo recebe 429 ("Já existe um modelo sendo carregado");
- o estado é exposto em `GET /models/status`, com `loading_elapsed_s` para a interface mostrar o progresso.

### 3.4 Um modelo por vez: a decisão

| | Um por vez (escolhido) | Vários em memória |
|---|---|---|
| RAM | 1,2–2,4 GB | Soma de todos |
| Troca | 3–4 s (do volume Docker) | Instantânea |
| Complexidade | Baixa | Política de despejo (LRU), contabilidade de memória |
| Escalabilidade | Uma máquina, um usuário | Requer um servidor de modelos |

Para mais usuários e modelos, o caminho é um servidor dedicado (vLLM, TGI, Ollama) atrás do mesmo `ModelProvider` (Aula 38).

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Registro de modelos | Catálogo com metadados e linhagem |
| Linhagem | Base → adaptador → job → versão do dataset |
| Lock com timeout | Exclusão mútua que falha em vez de esperar para sempre |
| Varredura (scan) | Descobrir artefatos no disco e registrá-los |

## 5. Exemplos práticos

- Tela **Modelos**: o modelo base, o adaptador da fumaça (`adapter-d5c9c0a0`) e o do experimento (`adapter-80b2c89a`), cada um com descrição, data e métricas.
- Seletor de modelo no chat (`ModelPill`): troca o modelo ativo; a interface mostra "carregando…" até o status virar `loaded`.

## 6. Diagrama: linhagem

```mermaid
erDiagram
  REGISTERED_MODELS ||--o{ REGISTERED_MODELS : "base_model_id"
  DATASET_VERSIONS ||--o{ TRAINING_JOBS : "dataset_version_id"
  REGISTERED_MODELS ||--o{ TRAINING_JOBS : "base_model_id"
  TRAINING_JOBS ||--o| REGISTERED_MODELS : "adapter_model_id"
  REGISTERED_MODELS ||--o{ EVALUATIONS : "adapter_model_id"
```

## 7. Exemplo de código

A guarda de geração ([manager.py](../../backend/app/services/inference/manager.py)), simplificada:

```python
@contextmanager
def generation_slot(self) -> Iterator[ModelProvider]:
    acquired = self._gen_lock.acquire(timeout=self._settings.generation_lock_timeout_s)
    if not acquired:
        raise BusyError("O modelo está ocupado com outra geração. Tente novamente em instantes.")
    try:
        provider = self.provider          # levanta ModelNotLoadedError se não houver modelo carregado
        self._generating = True
        yield provider
    finally:
        self._generating = False
        self._gen_lock.release()
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `@contextmanager` | Permite `with manager.generation_slot() as provider:`; o `finally` libera o lock mesmo com erro |
| `acquire(timeout=...)` | Espera um pouco (útil para cliques duplos) e desiste com 429 |
| `self.provider` **dentro** do lock | A propriedade verifica o estado e levanta `ModelNotLoadedError` (409). Ler dentro do lock evita a corrida "verifiquei que estava carregado, mas descarregaram antes de eu usar" |
| `_generating` | Exposto em `/models/status`; a interface mostra "gerando" |
| `yield self.provider` | O chamador usa o provedor só enquanto segura o lock |

## 9. Relação com o ALCHAT

- [backend/app/services/models/service.py](../../backend/app/services/models/service.py): `list`, `spec_for`, `load`, `unload`, `scan_adapters`, `register_adapter`.
- [backend/app/services/inference/manager.py](../../backend/app/services/inference/manager.py): locks, estado, thread de carregamento.
- [backend/app/infrastructure/database/seed.py](../../backend/app/infrastructure/database/seed.py): registro inicial dos dois modelos base.
- [frontend/src/pages/ModelsPage.tsx](../../frontend/src/pages/ModelsPage.tsx).

## 10. Erros comuns

1. **Checar o estado fora do lock** (condição de corrida).
2. **Lock sem timeout**: requisições penduradas indefinidamente.
3. **Adaptador sem referência ao base**: impossível saber como carregá-lo.
4. **Registrar adaptadores sem deduplicar**.

## 11. Exercícios práticos

1. Copie a pasta de um adaptador para `training/adapters/copia-teste` e use "Procurar adaptadores". Que chave ele recebe?
2. Clique em carregar duas vezes rapidamente e observe a resposta.
3. Siga a linhagem no banco: do adaptador `adapter-80b2c89a` até o checksum da versão do dataset.

## 12. Desafio de fixação

Implemente "manter até 2 modelos em memória" com despejo LRU, controlado por uma configuração `MAX_LOADED_MODELS`. Mantenha a regra de uma geração por vez. Meça o ganho na troca entre base e adaptador.

## 13. Perguntas para verificar o aprendizado

1. Para que serve `base_model_id`?
2. Quais os dois caminhos para um adaptador entrar no registro?
3. Por que existem dois locks diferentes?
4. Por que o provedor é obtido dentro do lock?
5. Quais os custos de manter vários modelos carregados?

## 14. Referências oficiais

- Python `threading.Lock`: https://docs.python.org/3/library/threading.html#lock-objects
- `contextlib.contextmanager`: https://docs.python.org/3/library/contextlib.html
- MLflow Model Registry (conceitos de registro e linhagem): https://mlflow.org/docs/latest/model-registry.html
- PEFT, salvar e carregar adaptadores: https://huggingface.co/docs/peft/main/en/tutorial/peft_model_config
