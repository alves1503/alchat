# Roteiro do instrutor: ALCHAT, Engenharia de IA na prática

Este roteiro acompanha os slides [ALCHAT_ENGENHARIA_DE_IA.pptx](ALCHAT_ENGENHARIA_DE_IA.pptx), que têm 19 slides, cada um com notas do apresentador. Para regenerar os slides depois de mudar algum número, rode `python docs/slides/gerar_slides.py` (requer `python-pptx==1.0.2`).

## Formato

| Item | Sugestão |
|---|---|
| Duração | 60 minutos de apresentação + 20 de demonstração + 10 de perguntas |
| Público | quem programa em Python e quer entender sistemas com LLM; não exige ML prévio |
| Preparação | stack no ar (`docker compose up -d`), modelo carregado, um documento já indexado no RAG |
| Regra de ouro | todo número nos slides foi medido; diga isso e mostre de onde ele vem |

## Antes de começar (15 minutos antes)

1. `docker compose ps`: todos os serviços `healthy`.
2. Abra a interface em `http://localhost:5173` e carregue o `qwen3-0.6b` na tela **Modelos**. A carga leva poucos segundos; a primeira resposta, mais.
3. Faça uma pergunta de aquecimento no chat. A primeira geração depois de carregar é mais lenta.
4. Deixe abertas três abas: **Chat**, **Treino** (com o job `80b2c89a` concluído) e **Dashboard**.
5. Não mostre o arquivo `.env` na tela: ele contém a chave administrativa.

## Roteiro por slide

| # | Slide | Tempo | Mensagem central | Pergunta para a turma |
|---|---|---|---|---|
| 1 | Capa | 1 min | Tudo roda numa CPU de notebook | “Quem acha que dá para treinar um LLM sem GPU?” |
| 2 | Objetivo | 3 min | As três regras: respostas reais, números medidos, limites declarados | — |
| 3 | Arquitetura | 4 min | A API nunca faz o trabalho pesado; o worker faz | “Por que separar treino da API?” |
| 4 | Stack | 2 min | Ferramentas comuns, versões fixas (conte o caso do Tailwind) | — |
| 5 | Como uma LLM funciona | 4 min | Tokens, não palavras; português custa mais tokens | “Quantos tokens tem ‘laboratório’?” |
| 6 | Transformer | 4 min | 28 blocos iguais; a conta dos 596 M fecha | — |
| 7 | Embeddings | 4 min | Embeddings medem assunto, não lógica (a negação a 0,557) | “Isso é bom ou ruim para uma busca?” |
| 8 | Fluxo de inferência | 3 min | O tempo até o primeiro token é quase todo prefill | — |
| 9 | Desempenho em CPU | 5 min | bf16 ganha na geração e perde no prefill | “Qual dtype você usaria para RAG?” |
| 10 | Pipeline de treino | 4 min | Máscara da loss e overfitting a partir da época 3 | “Quantas épocas você treinaria?” |
| 11 | LoRA | 4 min | 1,67% dos parâmetros, 39 MB, base intacta | — |
| 12 | RAG | 4 min | Separar falha do retriever da falha do gerador | “Quem errou aqui: a busca ou o modelo?” |
| 13 | Docker | 3 min | 118 s → 3,6 s mudando onde os pesos ficam | — |
| 14 | Fluxo de dados | 2 min | Cada dado no armazenamento certo | — |
| 15 | Banco de dados | 2 min | Versões imutáveis de datasets; logs sem texto | — |
| 16 | Redis e workers | 3 min | O bug do commit depois da fila | “Em que ordem você faria: commit ou enfileirar?” |
| 17 | Avaliação | 4 min | Métrica automática mede forma; leia as respostas | “A perplexidade caiu pela metade. O modelo melhorou?” |
| 18 | Roadmap | 2 min | Só a primeira coluna foi executada | — |
| 19 | Conclusões | 2 min | Quatro lições, todas tiradas de problemas reais | — |

Total: cerca de 60 minutos.

## Demonstrações ao vivo

Faça cada demonstração logo depois do slide indicado.

### Demonstração 1: streaming e métricas (depois do slide 8, 5 minutos)

1. No chat, pergunte “O que é um token?” com o RAG desligado.
2. Mostre os tokens chegando um a um.
3. Mostre as métricas exibidas abaixo da resposta, como o tempo até o primeiro token e os tokens/s; passe o mouse para ver a explicação de cada uma.
4. Abra o **Dashboard** e mostre que a geração entrou no gráfico.

**Ponto a destacar:** nenhum número é estimado. Se nada foi medido, o Dashboard diz “indisponível” e explica por quê.

### Demonstração 2: o efeito do RAG no tempo (depois do slide 12, 7 minutos)

1. Ligue “Usar documentos (RAG)” e faça uma pergunta sobre o documento indexado.
2. Mostre as fontes abaixo da resposta e os scores.
3. Compare o tempo até o primeiro token com a demonstração 1.
4. Na tela **RAG**, use o testador de busca com a mesma pergunta e mostre a ordem dos trechos.

**Ponto a destacar:** com RAG, o prompt cresce e o prefill domina. Em bf16 nesta CPU, isso passa de 40 s.

**Se der errado:** se a resposta demorar demais, deixe-a gerando e siga para o slide 13. Volte a ela no fim.

### Demonstração 3: treino e avaliação (depois do slide 17, 8 minutos)

Não comece um treino ao vivo: ele leva 12 minutos. Use o job já concluído.

1. Na tela **Treino**, abra o job `80b2c89a` e mostre a curva de loss e a de validação.
2. Aponte a época 2 como o melhor ponto.
3. Na tela **Avaliação**, abra a avaliação `b113589a`, escolha uma resposta do adaptador com erro factual e leia-a em voz alta.
4. Peça para a turma dar uma nota de 1 a 5 e registre-a com os botões.

**Ponto a destacar:** a nota humana fica em branco até alguém avaliar. O sistema não a inventa.

## Perguntas frequentes e respostas curtas

| Pergunta | Resposta |
|---|---|
| Por que um modelo tão pequeno? | Porque cabe e roda em CPU com 12 GB. O objetivo é entender o sistema, não competir em qualidade. |
| Dá para usar um modelo maior? | Sim, trocando a chave do modelo. Um 7 B em bf16 precisa de ~14 GB só para os pesos: não cabe nesta máquina. Em int4 (Ollama), cabe. |
| O fine-tuning ensinou fatos novos? | Não. Ensinou formato. Fatos vêm do RAG. A avaliação mostra 3 de 6 respostas com erro factual. |
| Por que não treinar em GPU? | Esta máquina não tem GPU NVIDIA. O tutorial e as configurações para GPU estão prontos, mas não foram executados. |
| Por que o thinking mode está desligado? | Em CPU, o raciocínio multiplica o tempo de resposta (ADR-008). Pode ser ligado por conversa. |
| É seguro expor isso na internet? | Não. Há uma única chave administrativa e nenhum login de usuários. Ver a aula 37. |
| Onde estão os agentes? | Só as interfaces e uma ferramenta segura. Um agente com 0.6B em CPU seria lento e pouco confiável. Ver as aulas 31 a 35. |

## Depois da aula

- Indique a [trilha de exercícios](../lessons/TRILHA_DE_EXERCICIOS.md): níveis 1 e 2 para a primeira semana.
- Indique o [glossário](../lessons/GLOSSARIO.md) e o [mapa de dependências](../lessons/README.md#mapa-de-dependências-entre-conceitos).
- Para quem quiser ir fundo: [desenvolvimento e aprendizados](../DESENVOLVIMENTO_E_APRENDIZADOS.md), com os bugs reais do projeto.

## Variações do roteiro

| Formato | O que fazer |
|---|---|
| 30 minutos | Slides 1, 2, 3, 5, 8, 9, 11, 12, 17, 19, sem demonstrações |
| Aula só de fine-tuning | Slides 1, 5, 6, 10, 11, 17, 19 + demonstração 3 + aulas 15 a 21 |
| Aula só de engenharia | Slides 1, 3, 8, 9, 12 a 16, 19 + demonstrações 1 e 2 + aulas 22 a 30 |
