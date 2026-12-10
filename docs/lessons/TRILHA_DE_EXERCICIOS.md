# Trilha de exercícios

Cada aula tem exercícios e um desafio. Esta trilha ordena os mais importantes em **cinco níveis**, do primeiro contato até contribuir com o projeto. Cada nível termina num **marco**: algo verificável que você consegue mostrar.

Convenções:

- 🟢 roda nesta máquina em minutos;
- 🟡 roda nesta máquina, mas leva de 10 a 60 minutos (treino, avaliação);
- 🔴 exige GPU ou mudança grande no código.

Comandos `docker compose exec backend python` rodam dentro do container, que já tem as bibliotecas e o modelo no cache.

## Nível 1 — Usar e observar (Módulo 1)

| # | Exercício | Aula | Tipo |
|---|---|---|---|
| 1.1 | Contar tokens da mesma frase em português e em inglês com o tokenizer do Qwen3 | [02](02-tokens-e-tokenizers.md) | 🟢 |
| 1.2 | Ver o texto exato que o chat template gera, com e sem `enable_thinking` | [02](02-tokens-e-tokenizers.md) | 🟢 |
| 1.3 | Calcular similaridades de cosseno entre 5 frases e ordenar | [03](03-embeddings.md) | 🟢 |
| 1.4 | Recontar os 596 M de parâmetros a partir do `config.json` | [04](04-arquitetura-transformer.md) | 🟢 |
| 1.5 | Gerar a mesma pergunta com temperatura 0,1, 0,7 e 1,5 e comparar | [06](06-inferencia-e-sampling.md) | 🟢 |
| 1.6 | Comparar tokens/s em bf16 e fp32 com um prompt curto e um longo | [07](07-quantizacao-e-modelos-pequenos.md) | 🟡 |

**Marco 1:** explicar, com os seus próprios números, por que o bf16 ganha em prompts curtos e perde em prompts longos nesta CPU.

## Nível 2 — Entender o modelo por dentro (Módulo 2)

| # | Exercício | Aula | Tipo |
|---|---|---|---|
| 2.1 | Listar os arquivos do modelo no cache e identificar a revisão | [08](08-hugging-face.md) | 🟢 |
| 2.2 | Inspecionar os nomes e formatos dos tensores de uma camada | [09](09-arquitetura-qwen3.md) | 🟢 |
| 2.3 | Medir a carga do modelo e a memória (RSS) antes e depois da primeira geração | [10](10-carregamento-de-modelos.md) | 🟢 |
| 2.4 | Calcular o KV cache para 1.024, 4.096 e 8.192 tokens | [11](11-context-window-e-kv-cache.md) | 🟢 |
| 2.5 | Medir tokens/s com 1, 2 e 4 threads | [12](12-otimizacao-de-inferencia.md) | 🟡 |

**Marco 2:** uma tabela com carga, memória e tokens/s nas suas configurações, e a explicação de qual recurso é o gargalo em cada fase.

## Nível 3 — Treinar e avaliar (Módulo 3)

| # | Exercício | Aula | Tipo |
|---|---|---|---|
| 3.1 | Calcular à mão a loss de cross-entropy de 3 tokens e a perplexidade | [15](15-loss-e-gradient-descent.md) | 🟢 |
| 3.2 | Criar um dataset de 20 exemplos no editor, validar e versionar | [16](16-datasets.md) | 🟢 |
| 3.3 | Decodificar a máscara de loss de um exemplo e conferir quais tokens contam | [17](17-supervised-fine-tuning.md) | 🟢 |
| 3.4 | Contar os parâmetros treináveis para r = 4, 8, 16, 32 | [18](18-lora-e-qlora.md) | 🟢 |
| 3.5 | Treinar com `cpu-smoke.yaml` e acompanhar a curva na tela de Treino | [19](19-hiperparametros.md) | 🟡 |
| 3.6 | Treinar 2 épocas em vez de 4 e comparar eval_loss com o experimento de referência | [20](20-overfitting-e-generalizacao.md) | 🟡 |
| 3.7 | Avaliar base × adaptador e dar notas humanas às 12 respostas | [21](21-avaliacao-de-modelos.md) | 🟡 |

**Marco 3:** um relatório de experimento em `docs/experiments/`, no formato do [experimento de referência](../experiments/2026-12-10-tutor-resumo-r16.md), com curvas, avaliação e uma leitura honesta das respostas.

## Nível 4 — Construir o sistema (Módulo 4)

| # | Exercício | Aula | Tipo |
|---|---|---|---|
| 4.1 | Desenhar o caminho de uma mensagem do navegador ao modelo e de volta | [22](22-arquitetura-de-inferencia-alchat.md) | 🟢 |
| 4.2 | Ler a documentação OpenAPI em `/docs` e chamar 3 endpoints com `curl` | [23](23-fastapi.md) | 🟢 |
| 4.3 | Disparar duas gerações ao mesmo tempo e observar o `429` | [24](24-gerenciamento-de-modelos.md) | 🟢 |
| 4.4 | Consumir o SSE do chat com `curl -N` e identificar cada evento | [25](25-streaming.md) | 🟢 |
| 4.5 | Consultar `inference_logs` e calcular a média de TTFT por uso de RAG | [26](26-mysql.md) | 🟢 |
| 4.6 | Cancelar um treino e verificar a chave `cancel:*` no Redis | [27](27-redis-e-workers.md) | 🟡 |
| 4.7 | Indexar um documento, fazer 5 perguntas e medir o recall@1 e o recall@3 | [29](29-embeddings-e-rag.md) | 🟢 |
| 4.8 | Comparar o tempo de carga com os pesos em volume e em bind mount | [30](30-docker.md) | 🟡 |

**Marco 4:** um diagnóstico de RAG com 10 perguntas, separando falhas do retriever das falhas do gerador.

## Nível 5 — Estender e operar (Módulo 5)

| # | Exercício | Aula | Tipo |
|---|---|---|---|
| 5.1 | Tentar quebrar a calculadora segura com 5 expressões maliciosas | [32](32-tool-calling.md) | 🟢 |
| 5.2 | Registrar uma nova ferramenta no `ToolRegistry` com teste | [32](32-tool-calling.md) | 🟢 |
| 5.3 | Testar injeção de prompt indireta com um documento no RAG | [37](37-seguranca-e-guardrails.md) | 🟢 |
| 5.4 | Calcular p50 e p95 de latência a partir de `/system/metrics` | [36](36-llmops-e-observabilidade.md) | 🟢 |
| 5.5 | Implementar o agente ReAct com a calculadora | [31](31-ai-agents.md) | 🔴 |
| 5.6 | Implementar `QdrantLongTermMemory` com filtro por usuário | [34](34-memory-systems.md) | 🔴 |
| 5.7 | Expor `rag_search` por um servidor MCP | [33](33-mcp.md) | 🔴 |
| 5.8 | Treinar com `gpu-lora.yaml` numa GPU alugada e trazer o adaptador de volta | [38](38-deploy-e-escalabilidade.md) | 🔴 |

**Marco 5:** uma contribuição ao ALCHAT com código, testes passando e uma nota na documentação dizendo o que foi medido.

## Projeto final

Escolha um:

1. **Tutor de uma disciplina**: dataset de 100 exemplos no estilo desejado, adaptador treinado em GPU, RAG com o material da disciplina e avaliação base × adaptador × adaptador + RAG.
2. **Guardrail de citações**: implementar o desafio da [Aula 37](37-seguranca-e-guardrails.md), medir a taxa de respostas com citação e tentar melhorá-la com fine-tuning.
3. **ALCHAT em GPU**: provedor compatível com OpenAI apontando para vLLM, com medições de vazão para 1, 4 e 16 usuários ([Aula 38](38-deploy-e-escalabilidade.md)).

Em todos: os números do relatório têm de ser medidos, e o que não foi executado tem de estar marcado como tal.
