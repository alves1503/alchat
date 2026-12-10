# Aula 05 — Self-Attention e Multi-Head Attention

> Módulo 1 — Fundamentos de LLMs · Anterior: [Aula 04](04-arquitetura-transformer.md) · Próxima: [Aula 06 — Inferência e Sampling](06-inferencia-e-sampling.md)

## 1. Objetivo da aula

- Derivar a atenção *scaled dot-product* passo a passo e entender o papel de cada termo.
- Entender a **máscara causal** e por que ela permite treinar todas as posições em paralelo.
- Entender **multi-head attention** e a variante **GQA** (*Grouped-Query Attention*) usada pelo Qwen3.
- Calcular o custo de memória e de tempo da atenção em função do comprimento da sequência.

## 2. Pré-requisitos

- [Aula 04](04-arquitetura-transformer.md): o bloco Transformer e as projeções `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- [Aula 01](01-o-que-e-uma-llm.md): softmax.

## 3. Explicação teórica

### 3.1 A intuição: uma busca suave

Considere a frase "O modelo carregou o adaptador porque **ele** era pequeno". Para representar "ele", o modelo precisa olhar para "modelo" ou "adaptador". A atenção implementa isso como uma **busca suave** num dicionário:

- cada token emite uma **consulta** ($\mathbf{q}$): "o que eu procuro?";
- cada token anterior oferece uma **chave** ($\mathbf{k}$): "o que eu contenho?" e um **valor** ($\mathbf{v}$): "o que eu entrego se for escolhido";
- a semelhança $\mathbf{q} \cdot \mathbf{k}$ decide **quanto** de cada valor entra na mistura.

Ao contrário de um dicionário comum, não se escolhe uma única chave: faz-se uma **média ponderada** de todos os valores. Por isso é diferenciável e pode ser treinada com gradiente.

### 3.2 A fórmula

Para uma cabeça, com os estados da sequência empilhados em $X \in \mathbb{R}^{T \times d}$:

$$
Q = X W_Q,\quad K = X W_K,\quad V = X W_V \qquad (Q, K, V \in \mathbb{R}^{T \times d_h})
$$

$$
\text{Atenção}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right) V
$$

- $T$ é o número de tokens; $d_h$ é a dimensão da cabeça (`head_dim` = 128 no Qwen3);
- $Q K^\top \in \mathbb{R}^{T \times T}$: a entrada $(i, j)$ é a afinidade entre a consulta do token $i$ e a chave do token $j$;
- $\sqrt{d_h}$ é o fator de escala (ver 3.3);
- $M$ é a **máscara causal**: $M_{ij} = 0$ se $j \le i$ e $M_{ij} = -\infty$ se $j > i$;
- o softmax é aplicado **por linha**: cada token distribui 100% da sua atenção entre os tokens visíveis;
- multiplicar por $V$ produz, para cada token, a média ponderada dos valores.

### 3.3 Por que dividir por $\sqrt{d_h}$

Se os componentes de $\mathbf{q}$ e $\mathbf{k}$ têm média 0 e variância 1, então $\mathbf{q}\cdot\mathbf{k} = \sum_{m=1}^{d_h} q_m k_m$ tem variância $d_h$. Com $d_h = 128$, o desvio-padrão dos produtos seria ~11. Logits dessa ordem saturam o softmax: um token fica com probabilidade ~1 e os outros com ~0, e o gradiente quase zera. Dividir por $\sqrt{d_h}$ devolve a variância a 1. É uma correção estatística, não um detalhe estético.

### 3.4 A máscara causal e o treino paralelo

Com a máscara, a linha $i$ do resultado só depende dos tokens $1..i$. Uma única passada sobre um texto de $T$ tokens produz, **ao mesmo tempo**, as previsões para todas as posições, cada uma sem "espiar o futuro". O treino então calcula a loss das $T$ posições de uma vez (Aula 17). Sem a máscara, o modelo aprenderia a copiar o próximo token, que estaria visível.

```mermaid
flowchart LR
  subgraph Máscara causal para T=4
    direction TB
    R1["t1: ✔ · · ·"]
    R2["t2: ✔ ✔ · ·"]
    R3["t3: ✔ ✔ ✔ ·"]
    R4["t4: ✔ ✔ ✔ ✔"]
  end
```

### 3.5 Multi-head attention

Uma única cabeça produz uma única distribuição de atenção por token. Mas um token pode precisar olhar, ao mesmo tempo, para o sujeito da frase, para a palavra anterior e para um parêntese aberto. A solução é ter $h$ cabeças independentes, cada uma com suas projeções, e concatenar os resultados:

$$
\text{MHA}(X) = \text{Concat}(\text{cabeça}_1, \dots, \text{cabeça}_h)\, W_O
$$

No Qwen3-0.6B são 16 cabeças de consulta com $d_h = 128$. A concatenação tem 2 048 dimensões, e $W_O$ (`o_proj`) volta para 1 024.

### 3.6 GQA: compartilhar chaves e valores

Durante a geração, as chaves e valores de todos os tokens anteriores ficam guardados no **KV cache** (Aula 11), que cresce com o comprimento da conversa. Para economizar, o Qwen3 usa **Grouped-Query Attention**: 16 cabeças de consulta, mas só **8** cabeças de chave/valor. Cada par K/V é compartilhado por 2 cabeças de consulta.

| Variante | Cabeças Q | Cabeças K/V | KV cache relativo |
|---|---|---|---|
| MHA (clássica) | 16 | 16 | 100% |
| **GQA (Qwen3-0.6B)** | 16 | 8 | **50%** |
| MQA | 16 | 1 | 6,25% |

A GQA é um meio-termo: economiza memória com perda de qualidade pequena em relação à MHA, menor que a da MQA.

### 3.7 Custo: por que contexto longo é caro

Para uma sequência de $T$ tokens, por camada:

- a matriz de pontuações $QK^\top$ tem $T^2$ entradas por cabeça;
- o tempo para processar o prompt cresce com $O(T^2 \cdot d)$;
- na **geração**, com KV cache, cada novo token faz só $O(T \cdot d)$ de atenção, mas precisa **ler** todo o cache.

Tamanho do KV cache do Qwen3-0.6B em bf16, por token:

$$
\underbrace{2}_{K \text{ e } V} \times \underbrace{28}_{\text{camadas}} \times \underbrace{8}_{\text{cabeças KV}} \times \underbrace{128}_{d_h} \times \underbrace{2 \text{ bytes}}_{\text{bf16}} = 114\,688 \text{ bytes} \approx 112 \text{ KiB/token}
$$

Uma conversa de 4 096 tokens (a janela padrão do ALCHAT) ocupa ~448 MiB de cache. Com a janela máxima do modelo (40 960 tokens), seriam ~4,4 GiB, mais que o triplo dos pesos. É por isso que o ALCHAT limita a janela por padrão (Aula 11).

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Consulta, chave, valor | Três projeções do estado de cada token |
| Pontuação de atenção | $\mathbf{q}_i \cdot \mathbf{k}_j / \sqrt{d_h}$ |
| Pesos de atenção | Softmax das pontuações por linha; cada linha soma 1 |
| Máscara causal | Impede a posição $i$ de ver $j > i$ |
| Cabeça | Um conjunto independente de projeções Q/K/V |
| GQA | Várias cabeças Q compartilham um par K/V |
| KV cache | Chaves e valores guardados dos tokens anteriores |
| Complexidade quadrática | Custo $O(T^2)$ no comprimento da sequência |

## 5. Exemplos práticos

**Atenção numérica com 3 tokens e $d_h = 2$.** Seja

$$
Q = \begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix},\quad
K = \begin{pmatrix}1&0\\1&1\\0&1\end{pmatrix},\quad
V = \begin{pmatrix}1&0\\0&2\\3&3\end{pmatrix}
$$

Para o token 3: as pontuações são $\mathbf{q}_3 \cdot \mathbf{k}_j = (1, 2, 1)$, divididas por $\sqrt{2}$: $(0{,}71;\ 1{,}41;\ 0{,}71)$. O softmax dá $\approx (0{,}25;\ 0{,}50;\ 0{,}25)$. A saída é $0{,}25\cdot(1,0) + 0{,}50\cdot(0,2) + 0{,}25\cdot(3,3) = (1{,}0;\ 1{,}75)$.

Para o token 1, a máscara só deixa ver $j = 1$: o peso é 1 e a saída é $\mathbf{v}_1 = (1, 0)$.

**Por que a resposta demora mais em conversas longas.** No ALCHAT, o "1º token" (tempo até o primeiro token) cresce com o tamanho do prompt, porque todo o histórico passa pela atenção. Compare na telemetria a primeira mensagem de uma conversa com a décima.

## 6. Diagrama

```mermaid
flowchart LR
  X["X (T × 1 024)"] --> WQ["W_Q"] --> Q["Q: 16 cabeças × 128"]
  X --> WK["W_K"] --> K["K: 8 cabeças × 128"]
  X --> WV["W_V"] --> V["V: 8 cabeças × 128"]
  Q --> RQ["q_norm + RoPE"]
  K --> RK["k_norm + RoPE"]
  RQ & RK --> S["QKᵀ/√128 + máscara"]
  S --> SM["softmax por linha"]
  SM & V --> MIX["média ponderada"]
  MIX --> C["concat 16 × 128 = 2 048"] --> WO["W_O → 1 024"]
```

## 7. Exemplo de código

Atenção causal com GQA escrita à mão, comparada com a implementação otimizada do PyTorch:

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
T, n_q, n_kv, dh = 5, 4, 2, 8
q = torch.randn(1, n_q, T, dh)
k = torch.randn(1, n_kv, T, dh)
v = torch.randn(1, n_kv, T, dh)

# GQA: repete cada cabeça K/V para os grupos de consultas
grupo = n_q // n_kv
k_rep = k.repeat_interleave(grupo, dim=1)            # (1, n_q, T, dh)
v_rep = v.repeat_interleave(grupo, dim=1)

scores = q @ k_rep.transpose(-1, -2) / math.sqrt(dh)  # (1, n_q, T, T)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(mask, float("-inf"))
pesos = scores.softmax(dim=-1)
saida_manual = pesos @ v_rep                          # (1, n_q, T, dh)

saida_torch = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
print(torch.allclose(saida_manual, saida_torch, atol=1e-6))   # True
print(pesos[0, 0])                                    # triangular inferior, linhas somam 1
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `q: (1, n_q, T, dh)` | Lote 1, 4 cabeças de consulta, 5 tokens, 8 dimensões por cabeça |
| `k, v: (1, n_kv, ...)` | Só 2 cabeças K/V: é a GQA |
| `repeat_interleave(grupo, dim=1)` | Cabeças K/V 0,0,1,1 para as cabeças Q 0,1,2,3. O cache guarda só 2; a repetição é feita na hora |
| `q @ k.transpose / sqrt(dh)` | Matriz de pontuações $T \times T$ por cabeça, com a escala da seção 3.3 |
| `torch.triu(..., diagonal=1)` | Verdadeiro acima da diagonal: as posições futuras |
| `masked_fill(mask, -inf)` | $e^{-\infty} = 0$: o futuro recebe peso zero no softmax |
| `softmax(dim=-1)` | Normaliza cada linha (cada token consultante) |
| `pesos @ v_rep` | Média ponderada dos valores |
| `F.scaled_dot_product_attention` | Implementação fundida e otimizada (no Transformers, `attn_implementation="sdpa"`) |

## 9. Relação com o ALCHAT

- O Qwen3 carregado pelo ALCHAT usa a atenção SDPA do PyTorch, sem FlashAttention, que exige GPU.
- O **custo quadrático** aparece no "1º token" da telemetria, e o **custo linear por token** com o cache aparece na queda gradual de tokens/s em conversas longas.
- O limite `DEFAULT_CONTEXT_WINDOW=4096` do `.env` existe por causa do cálculo da seção 3.7: protege a RAM de uma máquina de 12 GB.
- A tela Modelos mostra "16 cabeças de atenção / 8 KV" lidos do `config.json`.

## 10. Erros comuns

1. **Esquecer a escala $\sqrt{d_h}$** ao implementar: o treino fica instável.
2. **Aplicar o softmax na dimensão errada** (colunas em vez de linhas).
3. **Usar `0` em vez de `-inf` na máscara**: um logit 0 ainda recebe peso no softmax.
4. **Achar que a atenção "explica" o modelo.** Os pesos mostram onde a informação foi buscada, não *por que*. Interpretar mapas de atenção exige cuidado.
5. **Subestimar o KV cache.** Em contextos longos, ele passa a ocupar mais memória que os pesos.

## 11. Exercícios práticos

1. Refaça à mão o exemplo da seção 5 para o token 2.
2. Rode o código da seção 7 com `T = 6`, mude `n_kv` para 1 (MQA) e para 4 (MHA). O `allclose` continua verdadeiro?
3. Calcule o tamanho do KV cache para 8 192 tokens em fp32 e em bf16.
4. No ALCHAT, envie 6 mensagens longas na mesma conversa e anote o "1º token" de cada uma. Faça um gráfico.

## 12. Desafio de fixação

Extraia os pesos de atenção reais do Qwen3 (`model(ids, output_attentions=True, attn_implementation="eager")`) para a frase "O modelo carregou o adaptador porque ele era pequeno". Para o token " ele", liste as 3 posições com maior peso em cada uma das 16 cabeças da camada 14. Alguma cabeça parece resolver a referência? Discuta os limites dessa interpretação.

## 13. Perguntas para verificar o aprendizado

1. O que representam $Q K^\top$ e cada uma de suas entradas?
2. Por que dividir por $\sqrt{d_h}$? Derive a variância do produto escalar.
3. Como a máscara causal permite treinar todas as posições em uma passada?
4. Qual é a economia de memória da GQA do Qwen3 em relação à MHA?
5. Calcule o KV cache por token do Qwen3-0.6B em bf16.
6. Por que o tempo até o primeiro token cresce mais rápido que o tempo por token em conversas longas?

## 14. Referências oficiais

- Vaswani et al., *Attention Is All You Need* (2017): https://arxiv.org/abs/1706.03762
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models* (2023): https://arxiv.org/abs/2305.13245
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA, 2019): https://arxiv.org/abs/1911.02150
- PyTorch, `scaled_dot_product_attention`: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- Dao et al., *FlashAttention* (2022): https://arxiv.org/abs/2205.14135
