# Experimento: tutor-resumo-r16-4ep

**Data:** 2026-12-10 · **Status:** executado de ponta a ponta nesta máquina (Ryzen 7 5700U, CPU, Docker/WSL2 com 4 vCPUs e 7,7 GB)

Todos os números abaixo foram lidos da API do ALCHAT (`GET /api/v1/training/jobs/80b2c89a-…` e `GET /api/v1/evaluations/b113589a-…`). Nenhum foi estimado ou arredondado para ficar mais bonito.

## Pergunta

Com 24 exemplos e treino em CPU, um adaptador LoRA consegue ensinar ao Qwen3-0.6B um **formato** de resposta (até três frases e uma linha final `Resumo:`) que ele não segue de forma confiável só com a instrução no system prompt? E o que isso custa em qualidade?

## Configuração

| Item | Valor |
|---|---|
| Modelo base | `Qwen/Qwen3-0.6B` (pesos originais intocados) |
| Dataset | `alchat-tutor-ptbr` v1: 30 exemplos escritos para o projeto, divididos em **24 de treino / 6 de validação** (seed 42), checksum `7d34ee77…` |
| Tokens de treino | 2 860 no total, dos quais **1 292 treináveis** (só as respostas do assistente; ADR-006). Maior exemplo: 132 tokens, nenhum truncado |
| LoRA | r = 16, α = 32, dropout 0,05, nos 7 módulos (`q,k,v,o,gate,up,down_proj`) |
| Parâmetros treináveis | **10 092 544 de 606 142 464 (1,665%)** |
| Otimização | lr 3e-4, cosseno com warmup de 10%, batch 1 × acumulação 4 (efetivo 4), 4 épocas = **24 passos** |
| Precisão | fp32 (CPU) |
| Duração | **730 s de treino** (12 min 10 s); 12 min 51 s no total do job, incluindo carregamento e salvamento |
| Adaptador | `training/adapters/80b2c89a-3c0a-48ec-baa5-5e2a1ef447a3` (39 MB), registrado como `adapter-80b2c89a` |
| Reproduzir | `training/configs/cpu-tutor.yaml`, ou o mesmo formulário na tela Treino |

## Curva de treino

Loss de treino a cada passo (cada passo = 4 exemplos) e loss de validação ao fim de cada época:

| Época | Passos | Loss de treino (início → fim da época) | Loss de validação | Perplexidade de validação |
|---|---|---|---|---|
| 1 | 1–6 | 2,53 → 2,55 (mín. 2,09) | **2,437** | 11,44 |
| 2 | 7–12 | 1,78 → 1,45 | **2,404** ← mínimo | 11,07 |
| 3 | 13–18 | 1,21 → 0,95 | 2,463 | 11,74 |
| 4 | 19–24 | 0,89 → 0,69 | 2,482 | 11,96 |

Loss de treino média do job: 1,496.

**Leitura.** A loss de treino caiu de forma contínua até 0,69, mas a de validação parou de cair na **época 2** e subiu nas épocas 3 e 4. É o padrão clássico de **overfitting** (Aula 20): depois da época 2, o adaptador passou a memorizar os 24 exemplos em vez de aprender algo que generaliza para os 6 de validação. Com esses dados, `epochs: 2` teria sido a escolha melhor. O ALCHAT ainda não implementa *early stopping* nem guarda o melhor checkpoint: o adaptador salvo é o da época 4.

## Avaliação: modelo base × adaptador

Conjunto `estilo-alchat`: 6 perguntas que **não estão no dataset de treino**, com o mesmo system prompt pedindo o formato. Geração greedy (temperatura 0) com até 160 tokens; mais 1 amostra a temperatura 0,7 por pergunta para medir consistência. Os dois modelos rodaram no mesmo processo, em bf16, com o adaptador ligado e desligado (`disable_adapter()`).

| Métrica | Modelo base | Com adaptador |
|---|---|---|
| Checagens de formato aprovadas | 61% | **100%** |
| Respostas com linha `Resumo:` | 0 de 6 | **6 de 6** |
| Respostas dentro de 90 palavras | 5 de 6 | 6 de 6 |
| Perplexidade nas respostas de validação (308 tokens) | 25,56 | **12,20** |
| Consistência (Jaccard entre greedy e amostra) | 0,393 | 0,389 |
| Latência média por resposta | 15,8 s | 12,7 s |
| Tokens/s | 4,93 | 3,89 |

Notas sobre os números:

- **Perplexidade 12,20 × 11,96 do treino.** A diferença vem do dtype: o treino mede em fp32 e a avaliação em bf16. As duas medidas são consistentes entre si.
- **O adaptador é mais rápido por resposta, mas mais lento por token.** As respostas dele são mais curtas (49 tokens em média, contra 78 do base). Na avaliação, o adaptador fica **separado** (PEFT não mesclado), o que soma multiplicações extras em 196 módulos. No chat, o ALCHAT mescla o adaptador ao carregar (`merge_and_unload`), e esse custo some.
- **Interferência de medição.** Durante a primeira pergunta (`softmax`), outro processo (`check_compat.py`) usou CPU por alguns segundos. As latências dessa pergunta podem estar levemente infladas nas duas variantes.

## As respostas, na íntegra

Lidas diretamente da avaliação. Respostas greedy, as mesmas para quem repetir o experimento com a mesma versão das bibliotecas.

| Pergunta | Modelo base | Com adaptador |
|---|---|---|
| O que é a função softmax? | A função softmax é usada para transformar valores de um vetor de classes em valores entre 0 e 1, garantindo que os valores sejam distribuídos uniformemente. Resumo: A função softmax converte valores de um vetor de classes em valores entre 0 e 1, garantindo uma distribuição uniforme. | A softmax converte os logits em valores entre 0 e 1, que representam a probabilidade de cada token. O valor mais alto indica o token mais provável.<br>Resumo: converte logits em probabilidade entre 0 e 1. |
| Para que serve o dropout? | O dropout é usado para reduzir a sobrecarga do modelo, evitando que o modelo aprenda padrões não relevantes. Resumo: O dropout é uma técnica de regularização que reduz a sobrecarga do modelo. | O dropout reduz a complexidade de treino ao apagar aleatoriamente por um por cento de tokens. Isso ajuda a evitar overfitting.<br>Resumo: evitar overfitting. |
| O que é batch size? | O batch size é a quantidade de dados que é processado em uma única iteração do algoritmo. Resumo: O batch size é a quantidade de dados que é processado em uma única iteração do algoritmo. | O batch size é o número de tokens que o modelo processa em vez de esperar o feedback por token. O batch aumenta quando há mais dados e o modelo processa mais em um tempo limitado.<br>Resumo: quantidade de tokens que o modelo processa em vez de esperar. |
| Por que usar Docker em projetos de IA? | Usar Docker em projetos de IA é importante porque simplifica o gerenciamento de dependências, permite o compartilhamento de arquivos e configurações, e facilita o deploy em ambientes distribuídos. Resumo: Usar Docker ajuda a manter projetos de IA estáveis e escaláveis em qualquer ambiente. | Docker simplifica o armazenamento e o compartilhamento de arquivos entre containers. Ele mantém o modelo e o prompt mesmo que o ambiente mudar.<br>Resumo: armazena o modelo e o prompt. |
| O que é chunking em RAG? | Chunking em RAG refere-se à divisão de um conjunto de dados em partes menores, permitindo que o sistema de resposta seja mais eficiente e mais acessível. Resumo: O chunking é uma técnica usada para organizar e processar dados em partes menores, facilitando a resposta em tempo real. | Chunking divide o texto em partes menores e busca por cada parte. O modelo responde com o texto completo.<br>Resumo: dividir o texto em partes menores. |
| O que é multi-head attention? | *(entrou em repetição: a mesma frase seguida de "Resumo:" três vezes, até o limite de 160 tokens)* | O multi-head attention permite que cada token seja analisado por múltiplos heads. Cada head calcula uma combinação diferente entre tokens e armazena o resultado.<br>Resumo: analisar tokens por múltiplos heads. |

## Leitura qualitativa (do autor do experimento, não é métrica)

As notas humanas da tela de Avaliação foram deixadas em branco de propósito: são suas para dar. A leitura abaixo é uma opinião, registrada separadamente dos números.

1. **O formato foi aprendido e generalizou.** Nenhuma das 6 perguntas estava no treino, e todas saíram com uma linha final `Resumo:` curta. O modelo base "tenta": escreve "Resumo:" em todas as 6 respostas, mas sempre no meio do parágrafo, com resumos tão longos quanto a própria resposta. Uma vez, entrou em repetição.
2. **A correção do conteúdo piorou em parte das respostas.** O adaptador afirmou que o dropout apaga "um por cento de tokens" (o dropout zera ativações com probabilidade *p*, que não é 1% nem atua sobre "tokens"), que batch size é "o número de tokens que o modelo processa em vez de esperar o feedback" (confuso) e que Docker "armazena o modelo e o prompt" (errado). Nesses três casos, as respostas do base eram mais corretas.
3. **As métricas automáticas não viram o problema do item 2.** Checagens de formato: 100%. Perplexidade: muito melhor. As duas medem **forma e semelhança com o estilo das respostas de referência**, não veracidade. É exatamente o limite documentado na tela de Avaliação e na Aula 21.
4. **Hipóteses para a piora** (não testadas):
   - overfitting, porque a validação já indicava que a época 2 era melhor;
   - respostas de treino muito curtas, porque o limite de três frases pressiona o modelo a comprimir conceitos e "inventar" atalhos;
   - LoRA com lr 3e-4 em 24 passos, uma perturbação forte para 24 exemplos.

## Conclusões

- **Sim:** com 24 exemplos, 12 minutos de CPU e 1,67% dos parâmetros treináveis, o LoRA ensinou um formato que o system prompt sozinho não conseguiu impor.
- **Mas:** o ganho de forma veio junto com perda de correção em parte das respostas, e as métricas automáticas não detectam isso. Avaliação humana (ou um juiz mais forte) é indispensável.
- A curva de validação deu o aviso certo: **parar na época 2** teria sido melhor.

## Próximos experimentos sugeridos

1. Repetir com `epochs: 2` e comparar as mesmas 6 respostas.
2. Reduzir o lr para 1e-4 e manter 4 épocas.
3. Aumentar o dataset para 100 ou mais exemplos, com respostas revisadas por correção técnica.
4. Misturar ~30% de exemplos de conversa geral (sem o formato) para reduzir o esquecimento.
5. Dar notas humanas de 1 a 5 às 12 respostas acima na tela de Avaliação e ver se elas concordam com a leitura qualitativa.

## Experimento anterior: teste de fumaça

`d5c9c0a0` (job `d5c9c0a0-fb76-45db-86ad-8064989a9c9f`): r = 8, 3 passos, 59 s. Serviu só para validar o pipeline: 5 046 272 parâmetros treináveis (0,84%), loss de treino 2,63, loss de validação 2,877 (perplexidade 17,76). Não é comparável ao experimento principal.
