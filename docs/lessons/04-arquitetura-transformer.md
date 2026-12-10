# Aula 04 — Arquitetura Transformer

> Módulo 1 — Fundamentos de LLMs · Anterior: [Aula 03](03-embeddings.md) · Próxima: [Aula 05 — Self-Attention](05-self-attention.md)

## 1. Objetivo da aula

- Descrever o caminho completo de um token pelo Transformer *decoder-only*: embedding → N blocos → normalização → logits.
- Entender cada componente do bloco: **atenção**, **MLP**, **conexões residuais** e **normalização**.
- Contar os parâmetros do Qwen3-0.6B a partir da configuração e conferir com o número medido.
- Relacionar a arquitetura às escolhas de memória e velocidade do ALCHAT.

## 2. Pré-requisitos

- [Aula 03](03-embeddings.md): tokens viram vetores de dimensão $d$.
- Multiplicação de matrizes e a notação $\mathbb{R}^{m \times n}$.

## 3. Explicação teórica

### 3.1 Visão geral

O Transformer original (2017) tinha um *encoder* e um *decoder*. LLMs como o Qwen3 usam só a pilha de **decoder**, com atenção **causal**: cada posição só enxerga as anteriores, o que permite treinar a previsão do próximo token em paralelo.

Para uma sequência de $T$ tokens, o modelo mantém uma matriz de **estados ocultos** $H \in \mathbb{R}^{T \times d}$, uma linha por token, que cada bloco refina:

$$
H^{(0)} = E[\text{ids}] \qquad H^{(\ell)} = \text{Bloco}_\ell\big(H^{(\ell-1)}\big),\ \ell = 1..L \qquad \text{logits} = \text{RMSNorm}\big(H^{(L)}\big)\, E^\top
$$

- $E[\text{ids}]$ é a consulta à tabela de embeddings (Aula 03);
- $L$ é o número de blocos: 28 no Qwen3-0.6B;
- no final, os estados são projetados de volta para o vocabulário. Como o Qwen3-0.6B usa *tied embeddings*, a projeção usa a **mesma** matriz $E$, transposta.

```mermaid
flowchart TB
  IDS[IDs dos tokens] --> EMB[Embedding E: 151 936 × 1 024]
  EMB --> B1
  subgraph B1["Bloco ℓ (× 28)"]
    direction TB
    X0((h)) --> N1[RMSNorm] --> ATT[Self-attention causal<br/>com RoPE] --> ADD1((+))
    X0 --> ADD1
    ADD1 --> N2[RMSNorm] --> MLP[MLP SwiGLU<br/>1 024 → 3 072 → 1 024] --> ADD2((+))
    ADD1 --> ADD2
  end
  B1 --> NF[RMSNorm final] --> LM["Projeção para o vocabulário (Eᵀ)"] --> LOG[Logits]
```

### 3.2 O bloco *pre-norm*

Cada bloco do Qwen3 faz duas sub-camadas, cada uma com uma **conexão residual**:

$$
\begin{aligned}
\mathbf{h}' &= \mathbf{h} + \text{Atenção}\big(\text{RMSNorm}(\mathbf{h})\big) \\
\mathbf{h}'' &= \mathbf{h}' + \text{MLP}\big(\text{RMSNorm}(\mathbf{h}')\big)
\end{aligned}
$$

**Conexão residual** ($\mathbf{h} + f(\mathbf{h})$): cada sub-camada aprende só uma **correção** ao vetor, em vez de reconstruí-lo do zero. O gradiente tem um caminho direto da saída até as primeiras camadas (Aula 14). Sem isso, redes com dezenas de camadas não treinam bem. Uma forma útil de visualizar: existe um "fluxo residual", a memória de trabalho de cada token, em que cada sub-camada lê e escreve.

**Pre-norm**: a normalização vem **antes** da sub-camada, não depois como no Transformer original. Isso estabiliza o treino de modelos profundos.

### 3.3 RMSNorm

$$
\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{k=1}^{d} x_k^2 + \epsilon}} \odot \boldsymbol{\gamma}
$$

- o denominador é a raiz da média dos quadrados (*root mean square*) do vetor;
- $\epsilon = 10^{-6}$ no Qwen3 evita divisão por zero;
- $\boldsymbol{\gamma} \in \mathbb{R}^d$ é um vetor de ganho treinável;
- $\odot$ é a multiplicação elemento a elemento.

Comparada à LayerNorm clássica, a RMSNorm não subtrai a média nem tem viés. É mais barata e, na prática, tão boa quanto.

### 3.4 Atenção: o único lugar onde tokens conversam

A atenção é a **única** operação em que a informação passa de uma posição para outra. A MLP processa cada token isoladamente. A Aula 05 detalha a matemática. Por ora, basta saber que cada token produz uma consulta $\mathbf{q}$, uma chave $\mathbf{k}$ e um valor $\mathbf{v}$, e sua nova representação é uma média dos valores das posições anteriores, ponderada pela semelhança $\mathbf{q}\cdot\mathbf{k}$.

A **posição** de cada token entra via **RoPE** (*Rotary Position Embedding*): $\mathbf{q}$ e $\mathbf{k}$ são rotacionados por um ângulo proporcional à posição. Assim, o produto $\mathbf{q}_i \cdot \mathbf{k}_j$ depende da distância $i - j$. Sem isso, a atenção seria cega à ordem: "o cão mordeu o homem" e "o homem mordeu o cão" teriam a mesma representação.

### 3.5 MLP com SwiGLU

A MLP de cada bloco é onde fica boa parte do "conhecimento" do modelo. No Qwen3 ela é uma **SwiGLU**:

$$
\text{MLP}(\mathbf{x}) = W_{\text{down}} \Big( \text{SiLU}(W_{\text{gate}}\,\mathbf{x}) \odot (W_{\text{up}}\,\mathbf{x}) \Big)
$$

- $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{3072 \times 1024}$ expandem de 1 024 para 3 072 dimensões;
- $\text{SiLU}(z) = z \cdot \sigma(z)$, com $\sigma$ a sigmoide, é uma não linearidade suave;
- o produto $\odot$ funciona como um **portão**: o ramo *gate* decide quanto de cada dimensão do ramo *up* passa;
- $W_{\text{down}} \in \mathbb{R}^{1024 \times 3072}$ volta para 1 024 dimensões.

Sem a não linearidade, empilhar camadas seria inútil: a composição de transformações lineares é linear (Aula 14).

### 3.6 Contando os parâmetros do Qwen3-0.6B

Configuração lida do `config.json` no ALCHAT: $d = 1024$, $L = 28$, 16 cabeças de consulta, 8 cabeças de chave/valor, `head_dim` = 128 e MLP intermediária de 3 072.

**Por bloco:**

| Componente | Forma | Parâmetros |
|---|---|---|
| $W_Q$ (`q_proj`) | 1 024 → 16 × 128 = 2 048 | 2 097 152 |
| $W_K$ (`k_proj`) | 1 024 → 8 × 128 = 1 024 | 1 048 576 |
| $W_V$ (`v_proj`) | 1 024 → 1 024 | 1 048 576 |
| $W_O$ (`o_proj`) | 2 048 → 1 024 | 2 097 152 |
| `q_norm`, `k_norm` | 128 + 128 | 256 |
| `gate_proj`, `up_proj` | 2 × (1 024 → 3 072) | 6 291 456 |
| `down_proj` | 3 072 → 1 024 | 3 145 728 |
| 2 × RMSNorm | 2 × 1 024 | 2 048 |
| **Total do bloco** | | **15 730 944** |

**Modelo:**

$$
28 \times 15\,730\,944 + \underbrace{151\,936 \times 1\,024}_{\text{embedding}} + \underbrace{1\,024}_{\text{norm final}} = 440\,466\,432 + 155\,582\,464 + 1\,024 = 596\,049\,920
$$

Isso confere com o que o ALCHAT mediu: o treino LoRA registrou **606 142 464** parâmetros totais, que são os 596 049 920 do modelo base mais os **10 092 544** do adaptador (Aula 18). Também confere com o cartão do modelo: "0,44 B sem embeddings".

Dois detalhes do Qwen3 que você só descobre lendo a configuração:

1. **`head_dim` = 128, e não $1024/16 = 64$.** As consultas vivem num espaço de 2 048 dimensões, maior que o próprio $d$.
2. **`q_norm` e `k_norm`**: uma RMSNorm aplicada a cada cabeça de $\mathbf{q}$ e $\mathbf{k}$ antes do RoPE. Isso estabiliza os valores de atenção. É uma novidade do Qwen3 em relação ao Qwen2.

### 3.7 Onde vai o tempo e a memória

- **Memória dos pesos**: $596\text{ M} \times 2 \text{ bytes (bf16)} = 1{,}19\text{ GB}$. É o valor que o ALCHAT mostra na tela Modelos.
- **Custo por token gerado**: aproximadamente $2 \times$ (número de parâmetros) operações de ponto flutuante, cerca de 1,2 GFLOP por token. Uma CPU moderna faz dezenas de GFLOP/s, então o limite **não** é o cálculo: é ler 1,19 GB de pesos da RAM **a cada token** (Aula 12). Por isso o ALCHAT mediu de 4,7 a 6,3 tokens/s, e não centenas.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Decoder-only | Pilha de blocos com atenção causal; gera da esquerda para a direita |
| Estado oculto | Vetor $\in \mathbb{R}^d$ de cada token em cada camada |
| Conexão residual | $\mathbf{h} + f(\mathbf{h})$: a sub-camada aprende uma correção |
| Pre-norm | Normalizar antes de cada sub-camada |
| RMSNorm | Normaliza pela raiz da média dos quadrados, com ganho treinável |
| RoPE | Codifica posição rotacionando $\mathbf{q}$ e $\mathbf{k}$ |
| SwiGLU | MLP com portão multiplicativo e ativação SiLU |
| Tied embeddings | Mesma matriz para entrada e saída do vocabulário |

## 5. Exemplos práticos

- **Ver a arquitetura**: `print(model)` no Qwen3 lista `Qwen3ForCausalLM → model.layers[0..27] → self_attn (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm) + mlp (gate_proj, up_proj, down_proj)`. Esses nomes são os `target_modules` do LoRA no ALCHAT.
- **Por que LoRA mira esses 7 módulos**: eles somam ~99,9% dos parâmetros de cada bloco. Ajustá-los cobre tanto a atenção (como os tokens se relacionam) quanto a MLP (o que é armazenado e transformado).

## 6. Diagrama: dimensões ao longo do bloco

```mermaid
flowchart LR
  H["h: T × 1 024"] --> Q["Q: T × 16 × 128"]
  H --> K["K: T × 8 × 128"]
  H --> V["V: T × 8 × 128"]
  Q & K & V --> A["Atenção: T × 16 × 128"]
  A --> O["o_proj → T × 1 024"]
  O --> M1["gate/up → T × 3 072"]
  M1 --> M2["down → T × 1 024"]
```

## 7. Exemplo de código

```python
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.bfloat16)
cfg = model.config

total = sum(p.numel() for p in model.parameters())          # parâmetros únicos (E aparece uma vez)
bloco = sum(p.numel() for p in model.model.layers[0].parameters())
print(f"total={total:,}  por_bloco={bloco:,}  blocos={cfg.num_hidden_layers}")
print("tied:", model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr())

for name, p in model.model.layers[0].named_parameters():
    print(f"{name:<32} {tuple(p.shape)}")

ids = torch.tensor([[151644, 872, 198]])                       # "<|im_start|>user\n"
out = model(ids, output_hidden_states=True)
print(len(out.hidden_states), out.hidden_states[0].shape, out.logits.shape)
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `sum(p.numel() ...)` | `parameters()` não repete tensores compartilhados, então $E$ é contada uma vez. Deve imprimir 596 049 920 |
| `layers[0].parameters()` | Um bloco: 15 730 944, como na tabela 3.6 |
| `lm_head.weight.data_ptr() == embed_tokens...` | Confirma o *weight tying*: os dois apontam para a mesma memória |
| `named_parameters()` do bloco | Mostra `self_attn.q_proj.weight (2048, 1024)` e outros. O PyTorch guarda pesos como (saída, entrada) |
| `output_hidden_states=True` | Devolve $H^{(0)}..H^{(28)}$: 29 tensores de forma (1, 3, 1 024) |
| `out.logits.shape` | (1, 3, 151 936): um vetor de logits por posição |

## 9. Relação com o ALCHAT

- [backend/app/infrastructure/transformers/provider.py](../../backend/app/infrastructure/transformers/provider.py) calcula `memory_bytes` exatamente como na seção 3.7: soma de `numel × element_size` de cada tensor. Não usa a RSS do processo, porque os pesos bf16 são mapeados em memória (*mmap*) e só contam quando lidos. Essa armadilha foi encontrada durante o desenvolvimento: a RSS mostrava 0,17 GB.
- A tela **Modelos** mostra camadas, cabeças e dtype lidos da configuração real.
- [training/alchat_training/config.py](../../training/alchat_training/config.py): `DEFAULT_TARGET_MODULES` lista os 7 módulos da seção 5.

## 10. Erros comuns

1. **Supor `head_dim = d / n_heads`.** No Qwen3 isso dá errado (128, não 64). Leia a configuração.
2. **Contar parâmetros somando `lm_head` e `embed_tokens`** em modelos com *tied embeddings*. Você conta 155 M a mais.
3. **Esquecer que a MLP domina os parâmetros**: 60% de cada bloco no Qwen3.
4. **Achar que o modelo "lembra" do contexto entre requisições.** Os pesos não mudam na inferência; o histórico precisa ser reenviado (Aula 34).
5. **Confundir FLOPs com velocidade real.** Em CPU, a banda de memória limita antes do cálculo.

## 11. Exercícios práticos

1. Rode o código da seção 7 e confira os números da tabela 3.6.
2. Calcule a memória dos pesos em fp32, bf16, int8 e int4.
3. Desenhe à mão o caminho de um único token pelo bloco, anotando a dimensão em cada seta.
4. Usando `out.hidden_states`, calcule a norma média dos estados em cada camada. Ela cresce? Por quê, considerando as residuais?

## 12. Desafio de fixação

Implemente um bloco Transformer pre-norm (RMSNorm + atenção causal multi-cabeça simples + MLP SwiGLU) em ~60 linhas de PyTorch, com $d=64$, 4 cabeças e sem RoPE. Treine-o por 200 passos para prever o próximo caractere de um texto curto e verifique se a loss cai. Depois remova as conexões residuais, empilhe 8 blocos e compare a curva de loss.

## 13. Perguntas para verificar o aprendizado

1. Em qual sub-camada a informação passa de um token para outro?
2. Escreva as duas equações do bloco pre-norm.
3. Qual é a função do produto $\odot$ na SwiGLU?
4. Por que RoPE é necessário?
5. De onde vêm os 10 092 544 parâmetros extras medidos no treino?
6. Por que a geração em CPU é limitada pela memória e não pelo cálculo?

## 14. Referências oficiais

- Vaswani et al., *Attention Is All You Need* (2017): https://arxiv.org/abs/1706.03762
- Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019): https://arxiv.org/abs/1910.07467
- Shazeer, *GLU Variants Improve Transformer* (2020): https://arxiv.org/abs/2002.05202
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021): https://arxiv.org/abs/2104.09864
- Código do Qwen3 no Transformers: https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3
- Qwen3 Technical Report: https://arxiv.org/abs/2505.09388
