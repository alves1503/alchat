# Aula 15 — Loss Functions e Gradient Descent

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 14](14-redes-neurais-e-backpropagation.md) · Próxima: [Aula 16 — Datasets e preparação dos dados](16-datasets.md)

## 1. Objetivo da aula

- Entender a **entropia cruzada** como loss de modelos de linguagem e sua relação com a **perplexidade**.
- Entender o gradiente descendente, o SGD com mini-lotes e o **AdamW**.
- Entender agendamento da taxa de aprendizado (warmup + cosseno) e acumulação de gradiente.
- Ler a curva de loss real do ALCHAT.

## 2. Pré-requisitos

- [Aula 14](14-redes-neurais-e-backpropagation.md). Logaritmo e exponencial.

## 3. Explicação teórica

### 3.1 Entropia cruzada

Para um token alvo $y$ e probabilidades previstas $\mathbf p$, a perda é o **log negativo da probabilidade atribuída ao alvo**:

$$
\ell = -\log p_y
$$

Para uma sequência, com a máscara $m_t \in \{0, 1\}$ que diz quais posições contam (Aula 17):

$$
\mathcal{L} = -\frac{1}{\sum_t m_t} \sum_{t} m_t \log P_\theta(x_t \mid x_{<t})
$$

Interpretação: se o modelo deu probabilidade 1 ao token certo, $\ell = 0$; se deu 0,5, $\ell = 0{,}69$; se deu 0,01, $\ell = 4{,}6$. A perda pune muito confiança errada.

### 3.2 Gradiente da entropia cruzada com softmax

Com $\mathbf p = \text{softmax}(\mathbf z)$ e alvo $y$ (vetor one-hot $\mathbf e_y$):

$$
\frac{\partial \ell}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{e}_y
$$

Uma das derivadas mais elegantes da área: o gradiente nos logits é "o que previ menos o que deveria". Ele empurra para cima o logit do alvo e para baixo os outros, proporcionalmente à probabilidade que receberam.

### 3.3 Perplexidade

$$
\text{PPL} = \exp(\mathcal{L})
$$

É o "número efetivo de opções" entre as quais o modelo hesita a cada token. PPL = 12 significa que, em média, o modelo estava tão incerto quanto se escolhesse uniformemente entre 12 tokens. No ALCHAT: o modelo base tem PPL **25,56** nas respostas de validação, e o adaptador, **12,20**.

### 3.4 Gradiente descendente

$$
\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}
$$

- $\eta$ é a taxa de aprendizado (*learning rate*);
- $\nabla_\theta \mathcal L$ aponta para onde a perda **cresce** mais rápido, então andamos no sentido oposto.

**SGD com mini-lotes**: calcular o gradiente sobre todos os dados é caro, então usamos uma estimativa com $B$ exemplos. O ruído dessa estimativa até ajuda a escapar de regiões ruins.

### 3.5 Adam e AdamW

O Adam mantém médias móveis do gradiente ($m$) e do seu quadrado ($v$):

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat m_t &= \frac{m_t}{1-\beta_1^t}, \quad \hat v_t = \frac{v_t}{1-\beta_2^t} \\
\theta_t &= \theta_{t-1} - \eta \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_{t-1} \right)
\end{aligned}
$$

- $g_t$ é o gradiente no passo $t$; $\beta_1 = 0{,}9$ e $\beta_2 = 0{,}999$ são os padrões;
- $\hat m, \hat v$ corrigem o viés de inicialização em zero;
- dividir por $\sqrt{\hat v}$ dá a cada parâmetro sua própria escala de passo: parâmetros com gradientes grandes andam com cuidado;
- $\lambda$ é o *weight decay*. No **AdamW** ele é aplicado **separado** do gradiente, o que regulariza corretamente.

Custo: 2 números a mais por parâmetro treinável (por isso Adam é caro em treino completo; ver Aula 14).

### 3.6 Agendamento da taxa de aprendizado

O ALCHAT usa **warmup linear + decaimento cosseno**:

$$
\eta_t = \begin{cases}
\eta_{\max} \cdot \dfrac{t}{t_w} & t < t_w \\[2mm]
\eta_{\max} \cdot \dfrac{1}{2}\left(1 + \cos\left(\pi \dfrac{t - t_w}{T - t_w}\right)\right) & t \ge t_w
\end{cases}
$$

- $t_w$ = passos de warmup (`warmup_ratio` × total); $T$ = total de passos.
- **Warmup**: no início, as estimativas $\hat v$ do Adam são ruins e os gradientes grandes; começar com lr pequeno evita estragar o modelo pré-treinado.
- **Cosseno**: passos grandes no meio e um pouso suave no fim.

No job real (24 passos, `warmup_ratio` 0,1 → ~3 passos): lr 0 → 1e-4 → 2e-4 → **3e-4 no passo 4**, depois cai em cosseno até 1,7e-6 no passo 24. Exatamente o registrado.

### 3.7 Acumulação de gradiente

Com pouca memória, usa-se micro-lote 1 e somam-se os gradientes de $k$ micro-lotes antes de atualizar:

$$
\text{batch efetivo} = \text{batch\_size} \times \text{gradient\_accumulation\_steps}
$$

No ALCHAT: 1 × 4 = 4. Matematicamente equivale a um lote de 4 (a menos de detalhes da normalização da loss), com a memória de um lote de 1.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Entropia cruzada | $-\log p_{\text{alvo}}$ |
| Perplexidade | $e^{\mathcal L}$, o número efetivo de opções |
| Learning rate | Tamanho do passo |
| SGD | Gradiente estimado em mini-lotes |
| AdamW | Adam com weight decay desacoplado |
| Warmup | Crescer o lr no início |
| Cosseno | Decair o lr suavemente |
| Acumulação | Somar gradientes de vários micro-lotes |

## 5. Exemplos práticos

Curva real do job `tutor-resumo-r16-4ep` (loss de treino ao fim de cada época e loss de validação):

| Época | Treino | Validação |
|---|---|---|
| 1 | 2,55 | 2,437 |
| 2 | 1,45 | **2,404** |
| 3 | 0,95 | 2,463 |
| 4 | 0,69 | 2,482 |

A loss de treino de um passo isolado oscila (passo 2: 3,17; passo 4: 2,21) porque cada passo vê só 4 exemplos diferentes. É o ruído do mini-lote.

## 6. Diagrama: um passo de otimização com acumulação

```mermaid
flowchart LR
  subgraph "1 passo do otimizador (batch efetivo 4)"
    M1[micro-lote 1] --> G1[backward: soma gradientes]
    M2[micro-lote 2] --> G1
    M3[micro-lote 3] --> G1
    M4[micro-lote 4] --> G1
  end
  G1 --> C[clip da norma em 1,0] --> A[AdamW com lr do agendador] --> Z[zera gradientes]
```

## 7. Exemplo de código

Entropia cruzada, gradiente analítico e o agendador real:

```python
import math, torch
from transformers import get_cosine_schedule_with_warmup

z = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)
alvo = torch.tensor(0)
loss = torch.nn.functional.cross_entropy(z.unsqueeze(0), alvo.unsqueeze(0))
loss.backward()
p = torch.softmax(z.detach(), -1)
print(f"loss={loss.item():.4f}  ppl={math.exp(loss.item()):.3f}")
print(z.grad, p - torch.nn.functional.one_hot(alvo, 3))     # iguais

param = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.AdamW([param], lr=3e-4)
sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=math.ceil(0.1 * 24), num_training_steps=24)
lrs = []
for _ in range(24):
    lrs.append(sched.get_last_lr()[0]); opt.step(); sched.step()
print([f"{x:.2e}" for x in lrs])
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `cross_entropy(z, alvo)` | Aplica log-softmax e pega o negativo da posição do alvo |
| `z.grad` × `p - one_hot` | Confirma a fórmula da seção 3.2 |
| `math.exp(loss)` | Perplexidade |
| `get_cosine_schedule_with_warmup` | O mesmo agendador que o Trainer usa com `lr_scheduler_type="cosine"` |
| `num_warmup_steps=ceil(0.1*24)` | 3 passos, como no job |
| `lrs` | Reproduz a coluna `learning_rate` registrada no job: 0, 1e-4, 2e-4, 3e-4, 2,98e-4… |

## 9. Relação com o ALCHAT

- [training/alchat_training/trainer.py](../../training/alchat_training/trainer.py): `SFTConfig` com lr, warmup, agendador, acumulação e `eval_strategy="epoch"`; perplexidade final $= e^{\text{eval\_loss}}$.
- [training/alchat_training/evaluation.py](../../training/alchat_training/evaluation.py): `perplexity()` calcula a NLL média **só nos tokens da resposta**, com a mesma máscara do treino.
- A tela Treino plota loss (treino e validação) e lr por passo, com tabela de dados para acessibilidade.

## 10. Erros comuns

1. **Comparar perplexidades de tokenizers diferentes**: a unidade "token" muda.
2. **Comparar a loss de treino de passos isolados**: é ruidosa; olhe a tendência.
3. **lr de pré-treino em fine-tuning completo** (ou o contrário): LoRA tolera lr ~10× maior que o fine-tuning completo.
4. **Sem warmup** com Adam: os primeiros passos podem estragar o modelo.
5. **Achar que loss de treino baixa = modelo bom.** O experimento do ALCHAT mostra o contrário.

## 11. Exercícios práticos

1. Calcule à mão $-\log p$ para $p \in \{0{,}9;\ 0{,}5;\ 0{,}1;\ 0{,}01\}$.
2. Rode o código da seção 7 e compare os lrs com a coluna `learning_rate` do job na tela Treino.
3. Converta as losses de validação da tabela da seção 5 em perplexidade.

## 12. Desafio de fixação

Treine duas vezes o mesmo dataset no ALCHAT, mudando só o agendador (`cosine` × `constant`), com `max_steps` = 12. Compare as curvas de loss de validação e as 6 respostas da avaliação `estilo-alchat`.

## 13. Perguntas para verificar o aprendizado

1. Por que a entropia cruzada pune tanto a confiança errada?
2. Derive $\partial \ell / \partial \mathbf z$ para softmax + entropia cruzada.
3. O que a perplexidade mede intuitivamente?
4. Por que o AdamW divide por $\sqrt{\hat v}$?
5. Para que serve o warmup?
6. Qual o batch efetivo do experimento do ALCHAT e como ele foi obtido?

## 14. Referências oficiais

- Kingma & Ba, *Adam* (2014): https://arxiv.org/abs/1412.6980
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW, 2017): https://arxiv.org/abs/1711.05101
- Loshchilov & Hutter, *SGDR* (cosseno, 2016): https://arxiv.org/abs/1608.03983
- PyTorch `cross_entropy`: https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html
- Transformers, agendadores: https://huggingface.co/docs/transformers/main/en/main_classes/optimizer_schedules
