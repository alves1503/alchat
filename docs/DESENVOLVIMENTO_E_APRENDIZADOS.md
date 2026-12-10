# ALCHAT — o que foi desenvolvido e o que aprendemos

Este documento registra como o ALCHAT foi construído: o que existe, o que foi executado e medido, os problemas reais encontrados e as lições que eles deixaram. É o diário técnico do projeto. A arquitetura formal está em [ARCHITECTURE.md](architecture/ARCHITECTURE.md), e o curso, em [lessons/](lessons/README.md).

Máquina de referência: Ryzen 7 5700U (Zen 2, 8 núcleos / 16 threads), 12 GB de RAM, sem GPU dedicada, Windows 10, Docker Desktop com WSL2 (4 vCPUs e 7,7 GB visíveis para a VM). Data: dezembro de 2026.

## 1. Legenda de status

Cada item deste documento usa um dos três estados:

| Estado | Significa |
|---|---|
| **Executado** | rodou de verdade nesta máquina, com o resultado registrado aqui |
| **Testado** | coberto por teste automatizado que passa |
| **Preparado** | código, configuração ou documentação prontos, mas não executados (normalmente por exigir GPU) |

## 2. O que foi construído

### 2.1 Visão geral

```mermaid
flowchart LR
  FE[Frontend React] -->|REST + SSE| BE[Backend FastAPI]
  BE --> MM[ModelManager]
  MM --> TP[TransformersProvider]
  MM -.perfil.-> OP[OllamaProvider]
  BE --> MY[(MySQL)]
  BE --> RE[(Redis)]
  BE --> QD[(Qdrant)]
  RE --> WK[Worker RQ]
  WK --> TR[alchat_training: LoRA, avaliação]
  WK --> QD
  TR --> AD[(Adaptadores)]
  AD --> MM
```

### 2.2 Componentes e estado

| Componente | O que faz | Estado |
|---|---|---|
| Chat com streaming SSE | conversa, cancelamento, thinking opcional, parâmetros | executado e testado |
| Gerenciamento de modelos | carregar, descarregar, base ou base + adaptador, um por vez | executado e testado |
| Provedor Transformers | bf16/fp32, threads configuráveis, adaptador mesclado | executado |
| Provedor Ollama | alternativa via perfil do Compose | preparado (código e perfil prontos; não usado nas medições) |
| Datasets | importar JSON/JSONL, editar, validar, versionar com checksum | executado e testado |
| Treino LoRA | job na fila, progresso, cancelamento, checkpoints, registro do adaptador | executado e testado |
| QLoRA | configuração e dependências | preparado |
| Treino em GPU na nuvem | tutorial, configs, requirements com CUDA | preparado |
| Avaliação base × ajustado | conjuntos de prompts, métricas automáticas, notas humanas | executado e testado |
| RAG | upload, ingestão no worker, busca, chat com fontes | executado e testado |
| Dashboard | métricas reais, saúde dos serviços, métricas indisponíveis declaradas | executado |
| Logs JSON com redação | eventos sem conteúdo de mensagens | executado |
| Ferramentas (agentes) | `ToolRegistry` e calculadora por AST | testado |
| Agente, MCP, memória de longo prazo, multi-agente | só interfaces (Protocols) ou conceitual | não implementado |

### 2.3 Números do projeto

| Item | Valor |
|---|---|
| Testes de backend (unidade + API) | 43 passando |
| Testes de integração com a stack real | 5 passando |
| Aulas | 38, cada uma com 14 seções |
| Endpoints REST | prefixo `/api/v1`, documentação em `/docs` |
| Serviços Docker | 6 (backend, worker, frontend, mysql, redis, qdrant) + ollama opcional |

Os testes cobrem os fluxos principais pedidos: saúde do sistema, chat com streaming e persistência, histórico, parâmetros de geração, cancelamento, conversas, carga de modelo com autenticação, datasets (importar, validar, corrigir, versionar), ciclo de vida do treino, avaliação com nota humana, RAG ponta a ponta, limites de upload, sanitização de nomes, rate limit, erros sem detalhes internos, a chave placeholder e a exclusão de documento durante a ingestão.

## 3. O que foi medido

### 3.1 Inferência

| Medida | Valor | Condição |
|---|---|---|
| Primeira versão | 1,14 tok/s; 280 s de carga | fp32, pesos em pasta do Windows, threads padrão |
| Carga do modelo | 118 s → 10,6 s | bind mount → volume nomeado (fp32) |
| Carga do modelo | 3,6 s | bf16, volume nomeado |
| Geração, prompt curto | 4,7–6,3 tok/s | bf16, 2 threads |
| Geração, prompt curto | ~2,8 tok/s | fp32 |
| Prefill de 692 tokens | 73,3 s (bf16) × 25,9 s (fp32) | worker, 2 threads |
| Geração com 692 tokens de contexto | 2,66 tok/s (bf16) × 1,79 tok/s (fp32) | idem |
| Chat com RAG real | TTFT 43–48 s; 3,4–3,55 tok/s; 60–64 s no total | bf16, 3 execuções |
| Memória dos pesos | 1,19 GB (bf16) | |

### 3.2 Treino (job `80b2c89a`)

| Medida | Valor |
|---|---|
| Dataset | `alchat-tutor-ptbr`, 30 exemplos → 24 treino / 6 validação |
| Configuração | LoRA r=16, 7 módulos, 4 épocas, lr 3e-4, fp32 em CPU |
| Parâmetros treináveis | 10.092.544 (1,67%) |
| Tempo | 730 s (12 min 10 s), 24 passos |
| Loss de treino | 1,496 média; 0,6885 no fim |
| eval_loss por época | 2,437 → **2,404** → 2,463 → 2,482 |
| Adaptador | 39 MB; checkpoints, 263 MB |

### 3.3 Avaliação (estilo ALCHAT, 6 prompts)

| | Base | Adaptador |
|---|---|---|
| Score automático de formato | 0,611 | 1,0 |
| Perplexidade nas referências | 25,556 | 12,197 |
| Consistência | 0,393 | 0,389 |
| Latência média | 15.826 ms | 12.651 ms |
| Tokens/s | 4,93 | 3,89 |

Leitura qualitativa: o adaptador aprendeu o formato, mas errou fatos em 3 das 6 respostas. O base entrou em repetição em um prompt. Detalhes em [experiments/2026-12-10-tutor-resumo-r16.md](experiments/2026-12-10-tutor-resumo-r16.md).

### 3.4 RAG

Documento de 4.963 caracteres, 9 chunks. Na pergunta de teste, o trecho com a resposta ficou em 3º lugar (0,565), atrás da introdução (0,646). A resposta foi parcial e sem citação `[n]`.

## 4. Problemas reais e como foram resolvidos

Cada problema abaixo aconteceu durante o desenvolvimento. Eles estão aqui porque ensinam mais que os acertos.

### 4.1 Pesos lentos numa pasta do Windows

- **Sintoma:** a primeira carga do modelo levou 280 s, e as seguintes, 118 s.
- **Causa:** a pasta do Windows montada no container passa por uma camada de compartilhamento de arquivos entre o Windows e a VM do WSL2, lenta para ler 1,5 GB.
- **Correção:** cache do Hugging Face num volume Docker nomeado (`models_data`). Carga: 10,6 s em fp32 e 3,6 s em bf16.
- **Lição:** em Docker Desktop, **onde** os dados ficam importa tanto quanto o código que os lê. Meça antes de otimizar o modelo.

### 4.2 Mais threads, menos velocidade

- **Sintoma:** com 4 threads, a geração era mais lenta que com 2.
- **Causa:** as 4 vCPUs da VM correspondem a 2 núcleos físicos com SMT. A geração é limitada pela memória, e threads extras só disputam o mesmo barramento.
- **Correção:** `TORCH_NUM_THREADS=2`.
- **Lição:** em cargas limitadas por memória, paralelismo além dos núcleos físicos piora.

### 4.3 bf16 mais rápido… e mais lento

- **Sintoma:** bf16 dobrou a velocidade da geração em prompts curtos, mas o chat com RAG levava 45 s até o primeiro token.
- **Causa:** o Zen 2 não multiplica bf16 em hardware. Na geração (limitada por memória), ler metade dos bytes compensa a conversão. No prefill (limitado por cálculo), a conversão domina: 73 s em bf16 contra 26 s em fp32 para 692 tokens.
- **Decisão:** bf16 continua o padrão (conversas curtas); `float32` está documentado para RAG e conversas longas.
- **Lição:** "menos bits = mais rápido" só vale quando o gargalo é a memória. Prefill e decode têm gargalos diferentes.

### 4.4 Memória do modelo subestimada

- **Sintoma:** o painel mostrava 0,17 GB de memória com o modelo carregado.
- **Causa:** os safetensors são mapeados com mmap; as páginas só entram no RSS quando são tocadas.
- **Correção:** a métrica principal passou a ser o tamanho real dos pesos (1,19 GB em bf16), com o RSS como informação secundária.
- **Lição:** confira de onde vem cada número de memória antes de mostrá-lo.

### 4.5 Avaliação que não encontrava a si mesma (condição de corrida)

- **Sintoma:** o worker falhou com "Avaliação … não existe" logo depois de a API criar a avaliação.
- **Causa:** a API enfileirava o job depois do `flush`, mas antes do `commit`. O worker, rápido, lia o banco antes de a transação ser confirmada.
- **Correção:** função `commit_and_enqueue`: grava o ID determinístico do job, faz `commit` e só então enfileira. Se a fila falhar, marca a entidade como `failed` com a mensagem e responde 503. Aplicada à avaliação e ao treino.
- **Lição:** com uma fila e um banco, a ordem é sempre **confirmar no banco, depois avisar a fila**. Ver a [Aula 27](lessons/27-redis-e-workers.md).

### 4.6 Documento apagado no meio da ingestão

- **Sintoma:** achado ao testar a correção anterior. Um documento foi apagado enquanto o worker ainda calculava os embeddings.
- **Causa:** a exclusão remove os pontos do Qdrant que existem naquele momento. Se o worker grava os pontos depois, eles ficam órfãos: aparecem na busca de um documento que não existe mais. O job ainda falhava com "Documento não encontrado".
- **Correção:** se a linha sumiu durante a ingestão, o worker apaga os pontos que acabou de gravar e encerra sem erro. A rota de upload do RAG também passou a usar `commit_and_enqueue`. Um teste simula a exclusão no meio do processo; ele falha sem a correção e passa com ela.
- **Lição:** quando dois armazenamentos (MySQL e Qdrant) guardam partes do mesmo objeto, toda operação concorrente precisa de um plano para o estado intermediário.

### 4.7 Chave administrativa de exemplo aceita

- **Sintoma:** encontrado em revisão de segurança. Com o `.env` copiado do exemplo sem trocar `ADMIN_API_KEY`, os endpoints administrativos aceitavam o valor público.
- **Correção:** placeholders conhecidos são recusados com 503 fora do ambiente de teste, e um teste garante isso.
- **Lição:** um padrão inseguro é uma vulnerabilidade, mesmo documentado. Falhe fechado.

### 4.8 Build do frontend quebrado por versões desalinhadas

- **Sintoma:** `vite build` falhava com "Cannot convert undefined or null to object".
- **Causa:** `@tailwindcss/vite@4.0.0` puxava `@tailwindcss/node` e `oxide` 4.3.5; as versões internas eram incompatíveis.
- **Correção:** `tailwindcss` e `@tailwindcss/vite` fixados exatamente em 4.3.5.
- **Lição:** fixe versões exatas de pacotes que se dividem em vários subpacotes.

### 4.9 Testes de unidade contaminando os de integração

- **Sintoma:** os testes de integração falhavam com 401.
- **Causa:** o `conftest.py` dos testes de unidade sobrescrevia `ADMIN_API_KEY` e valia também para a pasta de integração.
- **Correção:** testes de integração movidos para `backend/tests_integration/`.
- **Lição:** fixtures globais têm escopo de diretório. Separe suítes com necessidades diferentes.

### 4.10 Campo de schema colidindo com relacionamento do ORM

- **Sintoma:** criar um job de treino retornava 500 com `ValidationError` em `TrainingJobOut`.
- **Causa:** o schema tinha um campo `dataset_version` (número), mas o modelo SQLAlchemy tem um relacionamento com o mesmo nome. O `model_validate` lia o objeto relacionado em vez do número.
- **Correção:** campo renomeado para `dataset_version_number`.
- **Lição:** com `from_attributes`, nomes de campos do schema precisam ser diferentes dos relacionamentos do ORM.

### 4.11 Rate limit ignorando a configuração dos testes

- **Sintoma:** o teste de rate limit não conseguia baixar o limite.
- **Causa:** o limitador lia `get_settings()` (global e em cache), não as configurações da aplicação em execução.
- **Correção:** o limitador recebe as `Settings` de `request.app.state`.
- **Lição:** dependências devem ler a configuração da instância da aplicação, não um singleton global.

### 4.12 Erros de documentação encontrados na revisão

As aulas foram conferidas contra o código. Foram corrigidos: o caminho do endpoint de carga de modelos (aulas 08 e 10), o nome da coleção e o status final no Qdrant (aula 28), a tabela de ADRs (aula 22), o gerenciamento de geração (aula 24), a ordem de corte do contexto com RAG (aulas 29 e 34) e o conteúdo da pasta do adaptador (tutorial de GPU).

**Lição:** documentação técnica também tem bugs. Confira cada afirmação contra o código ou uma execução.

## 5. Decisões de arquitetura

As decisões formais estão nas ADRs de [ARCHITECTURE.md](architecture/ARCHITECTURE.md#9-decisões-arquiteturais-adrs):

| ADR | Decisão | Por quê, em uma linha |
|---|---|---|
| 001 | Transformers como padrão; Ollama por perfil | o mesmo provedor que treina também serve o adaptador |
| 002 | RQ sobre Redis | fila simples, Python puro, suficiente para um worker |
| 003 | Um job de treino = um experimento | rastreabilidade sem tabela extra |
| 004 | SSE para streaming | unidirecional, HTTP comum, fácil de depurar |
| 005 | Treino como pacote independente | o mesmo código roda no worker e numa GPU na nuvem |
| 006 | Máscara de loss explícita | controle e teste exatos sobre quais tokens contam |
| 007 | Chave administrativa | proteção suficiente para um laboratório local |
| 008 | Thinking mode desligado por padrão | em CPU, o raciocínio custa minutos |
| 009 | Commit antes de enfileirar | evita a condição de corrida da seção 4.5 |

## 6. Aprendizados sobre modelos pequenos

1. **O 0.6B segue formato melhor do que fatos.** Com 24 exemplos, o adaptador aprendeu o formato "Resumo:" em todas as respostas, e errou fatos em metade delas.
2. **Perplexidade menor não é resposta melhor.** A perplexidade nas referências caiu de 25,6 para 12,2, mas a correção factual não melhorou.
3. **Overfitting chega cedo.** Com 24 exemplos, o melhor ponto foi a época 2 de 4.
4. **RAG recupera melhor do que o modelo usa.** O trecho certo estava no prompt, e a resposta o aproveitou só em parte.
5. **Instruções longas no system prompt são seguidas em parte.** O pedido de citação `[n]` foi ignorado.
6. **Repetição é o modo de falha típico do base** em perguntas abertas.

## 7. Aprendizados de engenharia

1. **Meça antes de otimizar.** Os maiores ganhos (volume nomeado, threads, dtype) vieram de medições, não de intuição.
2. **Declare o que não foi medido.** O Dashboard mostra "indisponível" com o motivo em vez de números inventados.
3. **Separe o que foi executado do que foi preparado.** O QLoRA e o treino em GPU estão prontos, mas não foram rodados, e todo documento diz isso.
4. **Interfaces cedo, implementação quando houver necessidade.** Os Protocols de agente e memória custaram pouco e deixam a evolução aberta.
5. **Uma coisa pesada por vez, numa máquina pequena.** Um modelo carregado, uma geração, um treino.
6. **Testes que usam a stack real pegam o que os mocks escondem.** O teste de máscara com o tokenizer real e o de streaming real ficam em `tests_integration/`.

## 8. Próximos passos sugeridos

| Prioridade | Item | Aula |
|---|---|---|
| Alta | Reranker no RAG para pôr o trecho certo em primeiro | [29](lessons/29-embeddings-e-rag.md) |
| Alta | Guardrail de citações nas respostas com RAG | [37](lessons/37-seguranca-e-guardrails.md) |
| Alta | Treinar em GPU com mais exemplos e `load_best_model_at_end` | [20](lessons/20-overfitting-e-generalizacao.md) |
| Média | Escolher o dtype automaticamente pelo tamanho do prompt | [12](lessons/12-otimizacao-de-inferencia.md) |
| Média | Percentis de latência no Dashboard | [36](lessons/36-llmops-e-observabilidade.md) |
| Média | Agente ReAct com a calculadora | [31](lessons/31-ai-agents.md) |
| Baixa | Servidor MCP com `rag_search` | [33](lessons/33-mcp.md) |
| Baixa | Memória de longo prazo | [34](lessons/34-memory-systems.md) |
