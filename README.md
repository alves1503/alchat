# ALCHAT

Laboratório local de engenharia de IA: um chat no estilo ChatGPT rodando o **Qwen3-0.6B** na sua CPU, com o caminho completo para estudar como um assistente é feito por dentro. Inclui inferência com streaming, histórico persistente, RAG com documentos próprios, criação de datasets, fine-tuning com LoRA, avaliação "modelo base × ajustado" e métricas reais.

Ele foi feito para **estudar**, não para produção. Cada decisão técnica está explicada em [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md), e as aulas estão em [docs/lessons/](docs/lessons/).

```mermaid
flowchart LR
  UI[React + Vite<br/>nginx] -->|/api/v1 + SSE| API[FastAPI]
  API --> INF[InferenceManager<br/>Transformers ou Ollama]
  API --> DB[(MySQL 8)]
  API --> R[(Redis<br/>cache, limites, filas)]
  API --> Q[(Qdrant<br/>vetores)]
  R --> W[Worker RQ<br/>treino, avaliação, ingestão]
  W --> DB
  W --> Q
  W --> AD[/training/adapters/]
```

## Requisitos

| | Mínimo testado |
|---|---|
| Sistema | Windows 10 com Docker Desktop (WSL2). Linux e macOS devem funcionar, mas não foram testados |
| CPU | Ryzen 7 5700U (8 núcleos; a VM do Docker enxergou 4 vCPUs) |
| RAM | 12 GB no host (a VM do Docker ficou com ~7,7 GB) |
| Disco | ~15 GB livres: imagens Docker ~9 GB, modelo 1,5 GB, embeddings 0,5 GB, checkpoints |
| GPU | Não é necessária. Treino em GPU: [docs/tutorials/treino-gpu-nuvem.md](docs/tutorials/treino-gpu-nuvem.md) |

## Como iniciar

```bash
# 1. Configuração: copie e troque as senhas e a chave de administrador
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"   # use como ADMIN_API_KEY

# 2. Suba tudo (o primeiro build baixa o PyTorch CPU e leva ~10–15 min)
docker compose up -d --build

# 3. Acompanhe até todos ficarem "healthy"
docker compose ps
```

Abra **http://localhost:5173**. Na engrenagem (Configurações), cole a `ADMIN_API_KEY`: ações administrativas, como carregar modelos, treinar e enviar documentos, exigem a chave. Depois abra **Modelos** e clique em **Carregar** no `qwen3-0.6b`. O primeiro carregamento baixa ~1,5 GB do Hugging Face; os seguintes levam ~4 s.

| Serviço | Endereço | Exposto? |
|---|---|---|
| Interface | http://localhost:5173 | Só em 127.0.0.1 |
| API + documentação OpenAPI | http://localhost:8000/docs | Só em 127.0.0.1 |
| MySQL, Redis, Qdrant | rede interna do Docker | **Não** |
| Ollama (opcional) | `docker compose --profile ollama up -d` | Não |

Para parar: `docker compose down`. Os dados ficam nos volumes. `docker compose down -v` apaga **tudo**, inclusive o modelo baixado.

### Usar o Ollama em vez do Transformers

```bash
docker compose --profile ollama up -d ollama
```

Em seguida, carregue `qwen3-0.6b-ollama` na tela Modelos (o ALCHAT faz o `pull` de `qwen3:0.6b`, ~520 MB). O Ollama roda o modelo quantizado (Q4_K_M) e costuma ser mais rápido em CPU; o Transformers dá acesso aos pesos e é o que o treino usa. Os dois provedores implementam a mesma interface `ModelProvider` ([backend/app/domain/interfaces.py](backend/app/domain/interfaces.py)).

## O que dá para fazer

| Tela | Para quê |
|---|---|
| **Chat** | Conversas com streaming, botão parar, markdown com código, raciocínio (`<think>`) opcional, parâmetros de geração, RAG por conversa, telemetria por resposta (tokens/s, 1º token) |
| **Modelos** | Carregar/descarregar o modelo, ver memória e configuração, registrar adaptadores treinados |
| **Datasets** | Criar, importar JSON/JSONL, editar exemplos, validar, gerar versões congeladas com divisão treino/validação |
| **Treino** | Fine-tuning LoRA no worker, com explicação de cada hiperparâmetro, curvas de loss em tempo real, cancelamento e comparação de experimentos |
| **Avaliação** | Mesmas perguntas no modelo base e no ajustado: checagens de formato, consistência, perplexidade, latência e sua nota de 1 a 5 |
| **Documentos** | Upload de PDF/TXT/MD, divisão em trechos, embeddings no Qdrant e teste de busca |
| **Painel** | Métricas reais: memória, CPU, tokens/s, latência e saúde dos serviços. O que não é mensurável aparece como indisponível |

### Fluxo de fine-tuning, de ponta a ponta

1. **Datasets → Importar** `training/datasets/alchat_tutor_ptbr.jsonl` (30 exemplos escritos para este projeto, sem dados pessoais).
2. **Nova versão** com 20% de validação (gera um JSONL congelado com checksum).
3. **Treino → Novo treino**, escolhendo a versão. Os valores padrão rodam em CPU.
4. Acompanhe a loss. Quando terminar, o adaptador é registrado automaticamente como `adapter-xxxxxxxx`.
5. **Avaliação → Nova avaliação**: escolha o adaptador e o conjunto `estilo-alchat`.
6. No chat, selecione o adaptador no seletor de modelo e converse com ele.

O modelo original **nunca é alterado**. Adaptadores ficam em `training/adapters/` e checkpoints em `training/checkpoints/`.

### Sem a interface

O treino e a avaliação também rodam como scripts, com o mesmo código do worker:

```bash
cd training
python scripts/check_compat.py
python scripts/train_lora.py --config configs/cpu-smoke.yaml --dataset datasets/alchat_tutor_ptbr.jsonl
python scripts/evaluate.py --adapter adapters/<id> --prompt-set evaluations/prompt_sets/estilo-alchat.json
```

## Estrutura

```
backend/         FastAPI (api → services → domain ← infrastructure), Alembic, testes
frontend/        React + TypeScript + Tailwind; servido por nginx no container
training/        pacote alchat_training (sem FastAPI), scripts CLI, configs YAML, datasets, prompt sets
docs/            arquitetura, aulas, slides, tutoriais, experimentos
infrastructure/  configuração do MySQL
models/ storage/ volumes de dados (ignorados pelo git)
```

## Testes

```bash
docker compose exec backend pytest -q                                    # 43 testes: API, serviços, unidades
docker compose exec backend pytest -m integration tests_integration -q  # 5 testes com o modelo real
```

Os testes de unidade usam SQLite, fakeredis e um provedor de eco **só de teste**, sem modelo. Os de integração usam a stack real e exigem o `qwen3-0.6b` carregado.

## Resultados verificados nesta máquina

Medidos no Ryzen 7 5700U, Docker Desktop/WSL2, 4 vCPUs e 7,7 GB visíveis para a VM:

| Medida | Valor |
|---|---|
| Carregar o modelo (bf16, volume Docker nomeado) | ~3,6 s |
| Velocidade de geração (bf16, 2 threads) | 4,7–6,3 tokens/s |
| Memória dos pesos (bf16) | 1,19 GB |
| Prompt de 692 tokens (chat com RAG): prefill bf16 × fp32 | 73,3 s × 25,9 s |
| Chat com RAG real (bf16): tempo até o 1º token | 43–48 s |
| Treino LoRA r=16, 24 exemplos, 4 épocas (24 passos) | 12 min 10 s |
| Parâmetros treináveis (r=16, 7 módulos) | 10,1 M de 606 M (1,67%) |

O relatório do experimento, com curvas e a avaliação base × ajustado, está em [docs/experiments/](docs/experiments/).

## Limitações conhecidas

- **Um modelo e uma geração por vez.** Com 12 GB de RAM, isso é deliberado. Uma segunda requisição recebe `429` em vez de esperar indefinidamente.
- **Treino em CPU serve para aprender, não para escala.** 24 exemplos levam 12 minutos; milhares exigem GPU.
- **O 0.6B é pequeno.** Ele erra fatos, mistura idiomas e às vezes ignora instruções. O fine-tuning ensina **formato e estilo** com poucos exemplos, não conhecimento novo. Para conhecimento, use RAG.
- **QLoRA está preparado, não executado**, porque exige GPU NVIDIA.
- **Métricas automáticas medem forma, não verdade.** Veja a seção de limitações na tela de Avaliação.
- **Autenticação simples**: uma chave de administrador e um único usuário local. Não exponha o ALCHAT na internet como está.
- **Prompts longos são lentos em bf16 nesta CPU.** O Zen 2 não multiplica bf16 nativamente: o prefill de um prompt de 692 tokens levou 73 s em bf16 contra 26 s em fp32. Para RAG e conversas longas, `TRANSFORMERS_DTYPE=float32` responde antes (a geração token a token fica ~30% mais lenta).
- **Pasta montada do Windows é lenta para pesos**: o modelo fica num volume Docker nomeado (`alchat_models_data`). Medido: 118 s para carregar a partir da pasta do Windows, contra 10,6 s no volume.

## Documentação e material de estudo

| Documento | Conteúdo |
|---|---|
| [docs/lessons/README.md](docs/lessons/README.md) | Índice das 38 aulas, mapa de dependências e ordens de estudo |
| [docs/lessons/GLOSSARIO.md](docs/lessons/GLOSSARIO.md) | Glossário com os valores reais do ALCHAT |
| [docs/lessons/TRILHA_DE_EXERCICIOS.md](docs/lessons/TRILHA_DE_EXERCICIOS.md) | Exercícios em cinco níveis e projetos finais |
| [docs/DESENVOLVIMENTO_E_APRENDIZADOS.md](docs/DESENVOLVIMENTO_E_APRENDIZADOS.md) | O que foi feito, medido e corrigido, e as lições |
| [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md) | Arquitetura, orçamento de memória e ADRs |
| [docs/experiments/](docs/experiments/) | Relatório do experimento LoRA real |
| [docs/tutorials/treino-gpu-nuvem.md](docs/tutorials/treino-gpu-nuvem.md) | Treino em GPU na nuvem (preparado, não executado) |
| [docs/slides/ALCHAT_ENGENHARIA_DE_IA.pptx](docs/slides/ALCHAT_ENGENHARIA_DE_IA.pptx) | 19 slides com notas; gerados por `docs/slides/gerar_slides.py` |
| [docs/slides/ROTEIRO_DO_INSTRUTOR.md](docs/slides/ROTEIRO_DO_INSTRUTOR.md) | Roteiro de 90 minutos com demonstrações |

## Licenças

- Qwen3-0.6B: Apache-2.0 ([cartão do modelo](https://huggingface.co/Qwen/Qwen3-0.6B)).
- paraphrase-multilingual-MiniLM-L12-v2: Apache-2.0.
- O dataset de demonstração foi escrito para este projeto.
