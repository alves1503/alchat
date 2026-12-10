# Aula 14 — Redes Neurais e Backpropagation

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 13](13-fundamentos-de-ml.md) · Próxima: [Aula 15 — Loss Functions e Gradient Descent](15-loss-e-gradient-descent.md)

## 1. Objetivo da aula

- Entender o neurônio artificial, a camada densa e por que a não linearidade é indispensável.
- Derivar a **regra da cadeia** aplicada a redes: *backpropagation*.
- Entender o grafo computacional e a diferenciação automática do PyTorch.
- Entender por que residuais e normalização tornam redes profundas treináveis.

## 2. Pré-requisitos

- [Aula 13](13-fundamentos-de-ml.md). Derivada e regra da cadeia de uma variável.

## 3. Explicação teórica

### 3.1 Da regressão linear à camada densa

Uma **camada densa** (linear) calcula:

$$
\mathbf{h} = W\mathbf{x} + \mathbf{b}, \qquad W \in \mathbb{R}^{m \times n},\ \mathbf{x} \in \mathbb{R}^n,\ \mathbf{b} \in \mathbb{R}^m
$$

Cada saída $h_j = \sum_k W_{jk} x_k + b_j$ é um "neurônio": uma soma ponderada das entradas. Todas as projeções do Transformer (`q_proj`, `up_proj`...) são camadas densas sem viés.

### 3.2 Por que a não linearidade

Duas camadas lineares seguidas são uma só: $W_2(W_1\mathbf{x}) = (W_2 W_1)\mathbf{x}$. Sem não linearidade, uma rede de 100 camadas tem o mesmo poder de uma regressão linear. Intercalar uma função não linear $\sigma$ (ReLU, GELU, SiLU) permite aproximar funções arbitrariamente complexas. Esse é o **teorema da aproximação universal**: uma camada oculta larga o suficiente aproxima qualquer função contínua num domínio compacto.

$$
\mathbf{y} = W_2\, \sigma(W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
$$

### 3.3 Backpropagation: a regra da cadeia organizada

Seja a perda $\mathcal{L}$ uma composição $\mathcal{L} = \ell(g(f(\mathbf{x}; \theta_1); \theta_2))$. Para saber como mudar $\theta_1$, precisamos de $\partial \mathcal{L}/\partial \theta_1$. A regra da cadeia dá:

$$
\frac{\partial \mathcal{L}}{\partial \theta_1} = \frac{\partial \mathcal{L}}{\partial g} \cdot \frac{\partial g}{\partial f} \cdot \frac{\partial f}{\partial \theta_1}
$$

O *backpropagation* calcula esses produtos **de trás para a frente**, reaproveitando $\partial\mathcal{L}/\partial g$ para todas as camadas anteriores. O custo é da mesma ordem de um forward, em vez de um forward por parâmetro (como seria com diferenças finitas: inviável com 600 M de parâmetros).

Para uma camada densa $\mathbf h = W\mathbf x$, com o gradiente vindo de cima $\boldsymbol\delta = \partial \mathcal L/\partial \mathbf h$:

$$
\frac{\partial \mathcal{L}}{\partial W} = \boldsymbol{\delta}\, \mathbf{x}^\top, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{x}} = W^\top \boldsymbol{\delta}
$$

- o gradiente do peso é o produto externo "erro × entrada": a entrada precisa ser **guardada** do forward. Daí vem a memória de **ativações** no treino;
- o gradiente que segue para a camada anterior é o erro "projetado de volta" por $W^\top$.

### 3.4 Grafo computacional e autograd

O PyTorch registra cada operação num **grafo** durante o forward. `loss.backward()` percorre o grafo ao contrário aplicando a derivada local de cada operação. Tensores com `requires_grad=False`, como os pesos congelados no LoRA, não recebem gradiente: o grafo calcula só o necessário para chegar às matrizes A e B.

```mermaid
flowchart LR
  x((x)) --> M1["W₁x"] --> A["σ(·)"] --> M2["W₂·"] --> L["ℓ(·, y)"]
  L -.->|∂ℓ/∂ŷ| M2 -.->|W₂ᵀδ| A -.->|σ'(·)⊙| M1 -.->|δxᵀ| W1[∂L/∂W₁]
```

### 3.5 Gradientes que somem ou explodem

Numa rede de $L$ camadas, o gradiente da primeira camada é um produto de $L$ jacobianos. Se suas normas são menores que 1, o produto vai a zero (**gradiente que desaparece**); se maiores, explode. As soluções presentes no Qwen3:

1. **Conexões residuais**: $\mathbf h' = \mathbf h + f(\mathbf h)$, então $\partial \mathbf h'/\partial \mathbf h = I + \partial f/\partial \mathbf h$. A identidade garante um caminho em que o gradiente passa intacto.
2. **Normalização (RMSNorm)**: mantém a escala das ativações estável entre camadas.
3. **Inicialização cuidadosa** e, no treino, **gradient clipping**: o Trainer limita a norma do gradiente a 1,0 por padrão.

No log do treino do ALCHAT, a coluna `grad_norm` mostra a norma do gradiente a cada passo. Ela começou em 6,3 e caiu para ~2,4 ao final.

### 3.6 Memória do treino

| Item | Inferência | Treino completo | Treino LoRA |
|---|---|---|---|
| Pesos | sim | sim | sim (congelados) |
| Ativações guardadas para o backward | não | sim | sim |
| Gradientes | não | 1× os pesos | só A e B |
| Estado do otimizador (Adam) | não | 2× os pesos | 2× (A e B) |

Treino completo em fp32 do 0,6 B: ~2,4 GB de pesos + 2,4 de gradientes + 4,8 do Adam ≈ 9,6 GB, mais as ativações. Não cabe com folga em 12 GB. Com LoRA, gradientes e Adam se aplicam a 10 M de parâmetros (~120 MB). É por isso que o LoRA viabiliza treinar nesta máquina.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Camada densa | $W\mathbf x + \mathbf b$ |
| Ativação | Não linearidade entre camadas |
| Backpropagation | Regra da cadeia de trás para a frente |
| Autograd | Diferenciação automática pelo grafo |
| Jacobiano | Matriz de derivadas parciais de uma camada |
| Gradiente que desaparece | Produto de jacobianos tendendo a zero |
| Gradient clipping | Limitar a norma do gradiente |

## 5. Exemplos práticos

Rede de 1 neurônio: $\hat y = w x$, $\ell = (\hat y - y)^2$. Com $x = 2$, $y = 3$, $w = 1$: $\hat y = 2$, $\ell = 1$, $\partial \ell/\partial w = 2(\hat y - y)\,x = 2(-1)(2) = -4$. Com taxa 0,1: $w \leftarrow 1 - 0{,}1 \cdot (-4) = 1{,}4$, e agora $\hat y = 2{,}8$: mais perto de 3.

## 6. Diagrama: forward e backward

```mermaid
sequenceDiagram
  participant F as Forward
  participant G as Grafo
  participant B as Backward
  F->>G: guarda entradas de cada operação
  F->>B: loss
  B->>G: percorre ao contrário
  G-->>B: ∂L/∂θ para cada θ com requires_grad
  B->>B: otimizador atualiza θ
```

## 7. Exemplo de código

Backprop manual comparado ao autograd:

```python
import torch

torch.manual_seed(0)
x = torch.randn(4, 3)
y = torch.randn(4, 1)
W1 = torch.randn(3, 5, requires_grad=True)
W2 = torch.randn(5, 1, requires_grad=True)

h = x @ W1
a = torch.nn.functional.silu(h)
pred = a @ W2
loss = ((pred - y) ** 2).mean()
loss.backward()

# manual
d_pred = 2 * (pred - y) / y.numel()
dW2 = a.T @ d_pred
d_a = d_pred @ W2.T
sig = torch.sigmoid(h)
d_h = d_a * (sig + h * sig * (1 - sig))           # derivada da SiLU
dW1 = x.T @ d_h

print(torch.allclose(dW2, W2.grad), torch.allclose(dW1, W1.grad))   # True True
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `requires_grad=True` | Pede ao autograd que calcule gradientes para estes tensores |
| `loss.backward()` | Preenche `W1.grad` e `W2.grad` |
| `d_pred = 2(pred-y)/n` | Derivada do erro quadrático médio |
| `dW2 = a.T @ d_pred` | "Erro × entrada" (seção 3.3), em forma de lote |
| `d_a = d_pred @ W2.T` | Erro projetado de volta para a camada anterior |
| `sig + h*sig*(1-sig)` | $\frac{d}{dh}[h\,\sigma(h)] = \sigma(h) + h\,\sigma(h)(1-\sigma(h))$ |
| `allclose` | Confirma que o autograd calculou exatamente a regra da cadeia |

## 9. Relação com o ALCHAT

- O `SFTTrainer` chama `loss.backward()` a cada micro-lote e acumula gradientes por `gradient_accumulation_steps` antes de atualizar ([trainer.py](../../training/alchat_training/trainer.py)).
- `get_peft_model` congela os pesos originais (`requires_grad=False`) e cria A e B treináveis. O log mostra "10,092,544 parâmetros treináveis de 606,142,464".
- `gradient_checkpointing` (opção na tela Treino) troca memória por tempo: não guarda as ativações e as recalcula no backward.
- `grad_norm` aparece nas métricas de cada passo do job.

## 10. Erros comuns

1. **Esquecer de zerar os gradientes** entre passos (o Trainer faz isso por você).
2. **Achar que pesos congelados não ocupam memória**: ocupam, só não têm gradiente nem estado do otimizador.
3. **Ignorar `grad_norm`**: picos indicam lr alto demais ou dados problemáticos.
4. **Usar `torch.no_grad()` no treino**: nada aprende.

## 11. Exercícios práticos

1. Refaça o exemplo da seção 5 por 5 passos. Para onde $w$ converge?
2. Rode o código da seção 7 trocando SiLU por ReLU e ajuste a derivada manual.
3. Plote a coluna `grad_norm` do job `tutor-resumo-r16-4ep` (tela Treino → métricas) e descreva a tendência.

## 12. Desafio de fixação

Implemente uma MLP de 2 camadas em NumPy puro (forward e backward manuais) e treine-a para aprender XOR. Depois remova a não linearidade e mostre que ela não consegue aprender, explicando o motivo com a seção 3.2.

## 13. Perguntas para verificar o aprendizado

1. Por que 100 camadas lineares sem ativação equivalem a uma?
2. Escreva $\partial\mathcal L/\partial W$ e $\partial\mathcal L/\partial\mathbf x$ para uma camada densa.
3. Por que o treino precisa de mais memória que a inferência?
4. Como as residuais ajudam o gradiente?
5. Por que o LoRA reduz tanto a memória de treino?

## 14. Referências oficiais

- Rumelhart, Hinton, Williams, *Learning representations by back-propagating errors* (1986): https://doi.org/10.1038/323533a0
- Goodfellow et al., *Deep Learning*, cap. 6: https://www.deeplearningbook.org/contents/mlp.html
- He et al., *Deep Residual Learning* (2015): https://arxiv.org/abs/1512.03385
- PyTorch autograd: https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html
- Karpathy, *micrograd*: https://github.com/karpathy/micrograd
