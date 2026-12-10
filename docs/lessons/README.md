# Curso ALCHAT — Engenharia de IA na prática

38 aulas que explicam, com o código e os números reais do ALCHAT, como um sistema de LLM local funciona de ponta a ponta: do token ao deploy.

Cada aula tem as mesmas 14 seções: objetivo, pré-requisitos, teoria, conceitos, exemplos, diagrama, código, explicação linha a linha, relação com o ALCHAT, erros comuns, exercícios, desafio, perguntas de verificação e referências.

Material de apoio:

- [Glossário](GLOSSARIO.md)
- [Trilha de exercícios](TRILHA_DE_EXERCICIOS.md)
- [Desenvolvimento e aprendizados do projeto](../DESENVOLVIMENTO_E_APRENDIZADOS.md)
- [Arquitetura](../architecture/ARCHITECTURE.md)
- [Experimento LoRA real](../experiments/2026-12-10-tutor-resumo-r16.md)
- [Slides](../slides/ALCHAT_ENGENHARIA_DE_IA.pptx) e [roteiro do instrutor](../slides/ROTEIRO_DO_INSTRUTOR.md)

## Como os números foram obtidos

Todo número de desempenho nas aulas foi medido nesta máquina (Ryzen 7 5700U, 12 GB, sem GPU, Docker Desktop/WSL2) ou calculado a partir da configuração real do Qwen3-0.6B. O que não foi executado está marcado como **preparado** ou **não implementado** no topo da aula.

## Módulo 1 — Fundamentos de LLMs

| Aula | Tema | Destaque com dado real |
|---|---|---|
| [01](01-o-que-e-uma-llm.md) | O que é uma LLM | 596.049.920 parâmetros, contados camada a camada |
| [02](02-tokens-e-tokenizers.md) | Tokens e tokenizers | a mesma frase: 22 tokens em português, 13 em inglês |
| [03](03-embeddings.md) | Embeddings | tradução 0,951; paráfrase 0,655; assunto aleatório −0,035 |
| [04](04-arquitetura-transformer.md) | Transformer | 15.730.944 parâmetros por bloco |
| [05](05-self-attention.md) | Self-attention | GQA: 16 cabeças de Q, 8 de KV |
| [06](06-inferencia-e-sampling.md) | Inferência e sampling | temperatura, top-p, repetição |
| [07](07-quantizacao-e-modelos-pequenos.md) | Quantização | bf16 ~1,7× mais rápido na geração, ~3× mais lento no prefill |

## Módulo 2 — Engenharia de modelos

| Aula | Tema | Destaque |
|---|---|---|
| [08](08-hugging-face.md) | Hugging Face | cache, revisões, licenças |
| [09](09-arquitetura-qwen3.md) | Arquitetura do Qwen3 | 28 camadas, d=1024, RoPE θ=10⁶ |
| [10](10-carregamento-de-modelos.md) | Carregamento | 118 s → 3,6 s |
| [11](11-context-window-e-kv-cache.md) | Contexto e KV cache | 112 KiB por token |
| [12](12-otimizacao-de-inferencia.md) | Otimização | 1,14 → 4,7–6,3 tok/s |

## Módulo 3 — Machine Learning e treinamento

| Aula | Tema | Destaque |
|---|---|---|
| [13](13-fundamentos-de-ml.md) | Fundamentos de ML | |
| [14](14-redes-neurais-e-backpropagation.md) | Redes neurais e backprop | |
| [15](15-loss-e-gradient-descent.md) | Loss e gradiente | perplexidade = e^loss |
| [16](16-datasets.md) | Datasets | versões imutáveis com checksum |
| [17](17-supervised-fine-tuning.md) | SFT | loss só nos tokens da resposta |
| [18](18-lora-e-qlora.md) | LoRA e QLoRA | 10,1 M treináveis (1,67%) |
| [19](19-hiperparametros.md) | Hiperparâmetros | warmup e decaimento medidos |
| [20](20-overfitting-e-generalizacao.md) | Overfitting | melhor eval_loss na época 2 de 4 |
| [21](21-avaliacao-de-modelos.md) | Avaliação | perplexidade de referência 25,6 → 12,2 |

## Módulo 4 — Engenharia de sistemas de IA

| Aula | Tema | Destaque |
|---|---|---|
| [22](22-arquitetura-de-inferencia-alchat.md) | Arquitetura do ALCHAT | 9 ADRs |
| [23](23-fastapi.md) | FastAPI | |
| [24](24-gerenciamento-de-modelos.md) | Gerenciamento de modelos | um modelo e uma geração por vez |
| [25](25-streaming.md) | Streaming | SSE sobre POST |
| [26](26-mysql.md) | MySQL | |
| [27](27-redis-e-workers.md) | Redis e workers | commit antes de enfileirar (bug real) |
| [28](28-qdrant.md) | Qdrant | IDs determinísticos |
| [29](29-embeddings-e-rag.md) | RAG | trecho certo em 3º; 45 s até o 1º token |
| [30](30-docker.md) | Docker | volume nomeado 11× mais rápido |

## Módulo 5 — Agentes e operação

| Aula | Tema | Estado no ALCHAT |
|---|---|---|
| [31](31-ai-agents.md) | AI Agents | interfaces |
| [32](32-tool-calling.md) | Tool calling | registro e calculadora segura |
| [33](33-mcp.md) | MCP | conceitual |
| [34](34-memory-systems.md) | Memória | curto prazo implementado |
| [35](35-multi-agent.md) | Multi-agente | conceitual |
| [36](36-llmops-e-observabilidade.md) | LLMOps e observabilidade | implementado |
| [37](37-seguranca-e-guardrails.md) | Segurança e guardrails | controles de aplicação implementados |
| [38](38-deploy-e-escalabilidade.md) | Deploy e escala | local executado; nuvem preparada |

## Mapa de dependências entre conceitos

Uma seta de A para B quer dizer que A é pré-requisito de B.

```mermaid
flowchart LR
  subgraph M1[Fundamentos]
    A01[01 LLM] --> A02[02 Tokens]
    A02 --> A03[03 Embeddings]
    A03 --> A04[04 Transformer]
    A04 --> A05[05 Atenção]
    A05 --> A06[06 Sampling]
    A04 --> A07[07 Quantização]
  end
  subgraph M2[Modelos]
    A08[08 Hugging Face] --> A09[09 Qwen3]
    A05 --> A09
    A09 --> A10[10 Carregamento]
    A07 --> A10
    A05 --> A11[11 KV cache]
    A10 --> A12[12 Otimização]
    A11 --> A12
  end
  subgraph M3[Treinamento]
    A13[13 ML] --> A14[14 Backprop]
    A14 --> A15[15 Loss]
    A15 --> A17[17 SFT]
    A16[16 Datasets] --> A17
    A17 --> A18[18 LoRA]
    A18 --> A19[19 Hiperparâmetros]
    A19 --> A20[20 Overfitting]
    A20 --> A21[21 Avaliação]
  end
  subgraph M4[Sistemas]
    A22[22 Arquitetura] --> A23[23 FastAPI]
    A23 --> A24[24 Gerenciamento]
    A23 --> A25[25 Streaming]
    A23 --> A26[26 MySQL]
    A26 --> A27[27 Redis/workers]
    A03 --> A28[28 Qdrant]
    A28 --> A29[29 RAG]
    A27 --> A30[30 Docker]
  end
  subgraph M5[Agentes e operação]
    A31[31 Agentes] --> A32[32 Tools]
    A32 --> A33[33 MCP]
    A29 --> A34[34 Memória]
    A31 --> A35[35 Multi-agente]
    A36[36 LLMOps]
    A37[37 Segurança]
    A38[38 Deploy]
  end
  A12 --> A22
  A06 --> A22
  A10 --> A18
  A11 --> A34
  A21 --> A36
  A06 --> A31
  A29 --> A31
  A32 --> A37
  A30 --> A38
  A12 --> A38
  A25 --> A36
```

## Ordens de estudo sugeridas

- **Curso completo**: 01 → 38 na ordem.
- **Só fine-tuning** (~8 aulas): 01, 02, 13, 15, 16, 17, 18, 20, 21.
- **Só aplicação** (~9 aulas): 01, 02, 03, 22, 23, 25, 28, 29, 30.
- **Desempenho em CPU**: 07, 10, 11, 12, 29 (seção 3.6), 38.
