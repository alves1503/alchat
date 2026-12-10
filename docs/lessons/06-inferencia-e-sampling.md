# Aula 06 — Inferência, Sampling e Geração de Texto

> Módulo 1 — Fundamentos de LLMs · Anterior: [Aula 05](05-self-attention.md) · Próxima: [Aula 07 — Quantização e Modelos Pequenos](07-quantizacao-e-modelos-pequenos.md)

## 1. Objetivo da aula

- Entender como uma distribuição de probabilidade vira **um** token: greedy, amostragem, temperatura, top-k, top-p.
- Entender a **penalidade de repetição** e por que modelos pequenos entram em laço.
- Saber os critérios de parada: `<|im_end|>`, `max_new_tokens` e cancelamento.
- Configurar cada parâmetro no ALCHAT sabendo o efeito matemático.

## 2. Pré-requisitos

- [Aula 01](01-o-que-e-uma-llm.md): logits, softmax e laço autorregressivo.

## 3. Explicação teórica

### 3.1 Decodificação: de distribuição para token

A cada passo, o modelo entrega logits $\mathbf{z} \in \mathbb{R}^{|V|}$. A **estratégia de decodificação** decide qual token anexar. Ela não altera o modelo: só a forma de ler a distribuição. Por isso o mesmo modelo pode soar "criativo" ou "robótico" só mudando parâmetros.

### 3.2 Greedy

$$
x_t = \arg\max_i \; z_i
$$

É determinístico e reprodutível. Mas escolher o melhor token **a cada passo** não garante a melhor sequência. Modelos pequenos em greedy tendem a **repetir** frases: depois que uma frase aparece, repeti-la fica muito provável. O ALCHAT registrou isso de verdade. Na avaliação de 2026-12-10, o Qwen3-0.6B base, em greedy, respondeu "O que é multi-head attention?" com a mesma frase e um "Resumo:" três vezes, até o limite de tokens ([relatório](../experiments/2026-12-10-tutor-resumo-r16.md)).

### 3.3 Temperatura

$$
p_i(T) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

- $T$ é a temperatura ($T > 0$);
- $T < 1$ **afia** a distribuição (os prováveis ficam mais prováveis); $T \to 0$ tende ao greedy;
- $T > 1$ **achata** a distribuição: mais diversidade e mais erros;
- $T = 1$ é a distribuição original do modelo.

Exemplo com logits $(2{,}0;\ 1{,}0;\ 0{,}1)$:

| T | p(token 1) | p(token 2) | p(token 3) |
|---|---|---|---|
| 0,5 | 0,86 | 0,12 | 0,02 |
| 1,0 | 0,66 | 0,24 | 0,10 |
| 2,0 | 0,50 | 0,30 | 0,19 |

### 3.4 Top-k

Mantém só os $k$ tokens de maior probabilidade, zera o resto e renormaliza:

$$
p'_i = \begin{cases} \dfrac{p_i}{\sum_{j \in \text{top-}k} p_j} & i \in \text{top-}k \\ 0 & \text{caso contrário} \end{cases}
$$

Corta a "cauda longa" de tokens absurdos, que individualmente são improváveis mas juntos somam muita probabilidade. O problema: $k$ é fixo. Numa posição óbvia, $k = 20$ ainda deixa 19 opções ruins; numa posição aberta, pode cortar boas opções.

### 3.5 Top-p (nucleus sampling)

Ordena os tokens por probabilidade e mantém o **menor conjunto** cuja soma atinge $p$:

$$
\mathcal{N}_p = \text{menor } S \subseteq V \text{ tal que } \sum_{i \in S} p_i \ge p
$$

O tamanho do núcleo se **adapta**: quando o modelo está confiante, o núcleo tem 1 ou 2 tokens; quando está incerto, tem dezenas. É o filtro mais usado.

### 3.6 Ordem de aplicação no Hugging Face

```mermaid
flowchart LR
  L[logits] --> RP[penalidade de repetição] --> T[÷ temperatura] --> K[top-k] --> P[top-p] --> S[softmax + sorteio]
```

### 3.7 Penalidade de repetição

Para cada token $i$ que **já apareceu** (no prompt ou na resposta), com penalidade $\theta > 1$:

$$
z_i' = \begin{cases} z_i / \theta & z_i > 0 \\ z_i \cdot \theta & z_i \le 0 \end{cases}
$$

Ou seja, empurra o logit para baixo nos dois casos. É uma heurística grosseira: também penaliza tokens que **deveriam** se repetir (nomes, termos técnicos, pontuação). Valores de 1,05 a 1,15 costumam ajudar modelos pequenos; acima de 1,3 o texto degrada.

### 3.8 Critérios de parada

1. **Token de fim**: o modelo emite `<|im_end|>`. O ALCHAT reporta `finish_reason = "stop"`.
2. **Limite**: atingiu `max_new_tokens` → `"length"`. O teste de integração do ALCHAT verifica exatamente isso com `max_new_tokens=8`.
3. **Cancelamento**: o usuário clicou em parar ou fechou a conexão → `"cancelled"` (Aula 25).

### 3.9 Parâmetros recomendados para o Qwen3

O cartão do modelo recomenda, e o ALCHAT grava no registro do modelo ([seed.py](../../backend/app/infrastructure/database/seed.py)):

| Modo | temperature | top_p | top_k |
|---|---|---|---|
| Sem raciocínio (`enable_thinking=False`) | 0,7 | 0,8 | 20 |
| Com raciocínio | 0,6 | 0,95 | 20 |

O cartão desaconselha greedy no modo de raciocínio, pelo risco de repetição infinita.

### 3.10 Semente (seed)

A amostragem usa um gerador pseudoaleatório. Com a mesma **seed**, os mesmos parâmetros, o mesmo hardware e as mesmas bibliotecas, a resposta se repete. O ALCHAT expõe `seed` nos parâmetros para experimentos reprodutíveis.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Decodificação | Regra que transforma a distribuição em um token |
| Greedy | Sempre o mais provável |
| Temperatura | Divide os logits; controla a "nitidez" da distribuição |
| Top-k | Mantém os $k$ mais prováveis |
| Top-p | Mantém o menor núcleo com massa $\ge p$ |
| Penalidade de repetição | Reduz logits de tokens já vistos |
| finish_reason | Por que a geração parou: stop, length ou cancelled |
| Seed | Semente do sorteio; garante reprodutibilidade |

## 5. Exemplos práticos

- **Respostas factuais e código**: temperatura 0,2–0,5, top-p 0,8.
- **Ideias e brainstorming**: temperatura 0,8–1,0, top-p 0,95.
- **Avaliação de modelos**: greedy, para comparar base × adaptador sem ruído; algumas amostras a 0,7 para medir consistência. É o que o `estilo-alchat` faz.
- **Laço de repetição** no 0.6B: suba `repetition_penalty` para 1,1 ou use amostragem leve.

## 6. Diagrama: onde cada parâmetro atua no ALCHAT

```mermaid
sequenceDiagram
  participant UI as ParamsPanel (React)
  participant API as POST /chat/completions
  participant V as validate_params
  participant P as TransformersProvider
  UI->>API: temperature, top_p, top_k, repetition_penalty, max_new_tokens, context_window, seed
  API->>V: valida contra o modelo ativo
  V-->>API: ok ou 422 com a lista de erros
  API->>P: GenerationParams
  P->>P: do_sample = temperature > 0
  P-->>UI: tokens via SSE + finish_reason
```

## 7. Exemplo de código

Os filtros implementados à mão sobre um vetor de logits:

```python
import torch

def filtrar(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    z = logits / temperature
    if top_k > 0:
        kth = torch.topk(z, top_k).values[-1]
        z = torch.where(z < kth, torch.tensor(float("-inf")), z)
    probs = torch.softmax(z, dim=-1)
    ordenadas, idx = torch.sort(probs, descending=True)
    acumulada = torch.cumsum(ordenadas, dim=-1)
    remover = acumulada - ordenadas > top_p          # mantém até cruzar p (inclui o que cruza)
    ordenadas[remover] = 0.0
    final = torch.zeros_like(probs).scatter(0, idx, ordenadas)
    return final / final.sum()

torch.manual_seed(0)
logits = torch.tensor([2.0, 1.0, 0.1, -1.0, -3.0])
p = filtrar(logits, temperature=0.7, top_k=4, top_p=0.9)
print(p.round(decimals=3))
print(int(torch.multinomial(p, 1)))
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `logits / temperature` | Seção 3.3: escala antes do softmax |
| `torch.topk(z, top_k).values[-1]` | O k-ésimo maior logit vira o corte |
| `torch.where(z < kth, -inf, z)` | Tokens abaixo do corte nunca serão sorteados |
| `torch.sort(..., descending=True)` | Ordena para acumular a massa do núcleo |
| `acumulada - ordenadas > top_p` | Remove os tokens cuja massa **anterior** já passou de $p$, de modo que o token que cruza o limiar fica |
| `scatter(0, idx, ordenadas)` | Devolve as probabilidades às posições originais do vocabulário |
| `final / final.sum()` | Renormaliza para somar 1 |
| `torch.multinomial(p, 1)` | Sorteia um índice com essas probabilidades |

## 9. Relação com o ALCHAT

- [backend/app/domain/entities.py](../../backend/app/domain/entities.py) — `GenerationParams` com os padrões do Qwen3 (0,7 / 0,8 / 20, penalidade 1,05).
- [backend/app/infrastructure/transformers/provider.py](../../backend/app/infrastructure/transformers/provider.py) — `do_sample = temperature > 0`. Em greedy, passa `temperature/top_p/top_k = None` explicitamente. Sem isso, o Transformers avisaria que os valores do `generation_config.json` do Qwen3 estão sendo ignorados.
- [backend/app/services/inference/params.py](../../backend/app/services/inference/params.py) — recusa `max_new_tokens >= context_window`, porque o prompt também ocupa a janela.
- [frontend/src/components/chat/ParamsPanel.tsx](../../frontend/src/components/chat/ParamsPanel.tsx) — cada controle tem uma explicação curta e os limites do modelo ativo.

## 10. Erros comuns

1. **Temperatura 0 com top-p/top-k**: em greedy os filtros não fazem nada.
2. **Temperatura alta "para ser criativo"** num modelo de 0,6B: o texto vira ruído rápido.
3. **Penalidade de repetição alta** estraga código e listas, que precisam repetir símbolos.
4. **`max_new_tokens` pequeno demais**: a resposta é cortada no meio. Olhe o `finish_reason`.
5. **Comparar modelos com amostragem** sem fixar seed: a diferença pode ser só sorte.

## 11. Exercícios práticos

1. Calcule a tabela da seção 3.3 para $T = 0{,}1$.
2. Rode a função `filtrar` com `top_p=0.5` e com `top_p=0.99`. Quantos tokens sobram em cada caso?
3. No chat do ALCHAT, peça "Liste 5 ideias de nome para um gato" com temperatura 0,2 e com 1,0, três vezes cada.
4. Reproduza o laço de repetição: pergunte ao modelo base "O que é multi-head attention?" com temperatura 0 e penalidade 1,0. Depois suba a penalidade para 1,15.

## 12. Desafio de fixação

Implemente **min-p sampling** (mantém tokens com $p_i \ge p_{\min} \cdot \max_j p_j$) na função da seção 7 e compare com top-p em 20 gerações do Qwen3 a temperatura 1,0. Meça a fração de respostas com palavras inexistentes ou mistura de idiomas.

## 13. Perguntas para verificar o aprendizado

1. Por que greedy não garante a sequência mais provável?
2. O que acontece com a distribuição quando $T \to 0$ e quando $T \to \infty$?
3. Qual a vantagem do top-p sobre o top-k?
4. Por que a penalidade de repetição divide logits positivos e multiplica os negativos?
5. Quais são os três valores possíveis de `finish_reason` no ALCHAT e o que cada um significa?
6. Por que a avaliação base × adaptador usa greedy?

## 14. Referências oficiais

- Holtzman et al., *The Curious Case of Neural Text Degeneration* (top-p, 2019): https://arxiv.org/abs/1904.09751
- Keskar et al., *CTRL* (penalidade de repetição, 2019): https://arxiv.org/abs/1909.05858
- Hugging Face, estratégias de geração: https://huggingface.co/docs/transformers/main/en/generation_strategies
- Cartão do Qwen3-0.6B, *Best Practices*: https://huggingface.co/Qwen/Qwen3-0.6B
