# Aula 13 — Fundamentos de Machine Learning

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 12](12-otimizacao-de-inferencia.md) · Próxima: [Aula 14 — Redes Neurais e Backpropagation](14-redes-neurais-e-backpropagation.md)

## 1. Objetivo da aula

- Formalizar o que é "aprender a partir de dados": modelo, parâmetros, função de perda, otimização.
- Entender os tipos de aprendizado e onde cada etapa de um LLM se encaixa.
- Entender a divisão treino/validação/teste e por que ela é a base de qualquer conclusão honesta.
- Entender o dilema viés × variância.

## 2. Pré-requisitos

- Funções, derivadas (noção intuitiva), média e variância.

## 3. Explicação teórica

### 3.1 O problema de aprendizado

Temos exemplos $\{(x_i, y_i)\}_{i=1}^N$ tirados de uma distribuição desconhecida $\mathcal{D}$. Queremos uma função $f_\theta$, com parâmetros $\theta$, que acerte $y$ para **novos** $x$ da mesma distribuição. Formalmente, queremos minimizar o **risco esperado**:

$$
R(\theta) = \mathbb{E}_{(x,y)\sim\mathcal{D}}\big[\ell(f_\theta(x), y)\big]
$$

- $\ell$ é a função de perda (quanto erramos num exemplo);
- a esperança é sobre **todos** os exemplos possíveis, que não temos.

Como $\mathcal{D}$ é desconhecida, minimizamos o **risco empírico**, a média nos dados que temos:

$$
\hat R(\theta) = \frac{1}{N}\sum_{i=1}^{N} \ell(f_\theta(x_i), y_i)
$$

Toda a dificuldade do aprendizado de máquina está na distância entre $\hat R$ (o que conseguimos medir e otimizar) e $R$ (o que importa). Essa distância é a **generalização** (Aula 20).

### 3.2 Os ingredientes

| Ingrediente | O que é | No fine-tuning do ALCHAT |
|---|---|---|
| Dados | Pares entrada → saída | Conversas do dataset `alchat-tutor-ptbr` |
| Modelo $f_\theta$ | Família de funções parametrizada | Qwen3-0.6B + LoRA |
| Parâmetros $\theta$ | O que se ajusta | Só as matrizes A e B do LoRA: 10,1 M |
| Perda $\ell$ | Medida de erro | Entropia cruzada nos tokens da resposta |
| Otimizador | Regra para ajustar $\theta$ | AdamW (padrão do Trainer) |
| Avaliação | Medida em dados não vistos | Loss de validação + avaliação base × adaptador |

### 3.3 Tipos de aprendizado

| Tipo | Sinal de treino | Exemplo em LLMs |
|---|---|---|
| Supervisionado | Rótulo $y$ dado por humano | SFT: pergunta → resposta escrita |
| Auto-supervisionado | O próprio dado gera o rótulo | Pré-treino: o próximo token é o rótulo |
| Por reforço | Recompensa escalar | RLHF: preferência humana vira recompensa |
| Não supervisionado | Sem rótulo | Agrupamento de embeddings |

O pré-treino de um LLM é auto-supervisionado: não precisa de rotuladores, e por isso escala para trilhões de tokens.

### 3.4 Treino, validação e teste

```mermaid
flowchart LR
  D[(Dados)] --> T[Treino<br/>ajusta θ]
  D --> V[Validação<br/>escolhe hiperparâmetros, detecta overfitting]
  D --> X[Teste<br/>medida final, usada uma vez]
```

- **Treino**: o otimizador vê.
- **Validação**: o otimizador **não** vê, mas **você** vê, e decide coisas com base nela (épocas, lr). Por isso ela se "contamina" aos poucos.
- **Teste**: só para o número final.

No ALCHAT, cada versão de dataset congela uma divisão treino/validação com semente fixa. O conjunto de perguntas `estilo-alchat` faz o papel de teste: perguntas que não estão no dataset.

### 3.5 Viés × variância

O erro esperado em dados novos (para perda quadrática) se decompõe em:

$$
\mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat f(x)] - f(x)\big)^2}_{\text{viés}^2} + \underbrace{\mathbb{E}\big[(\hat f(x) - \mathbb{E}[\hat f(x)])^2\big]}_{\text{variância}} + \underbrace{\sigma^2}_{\text{ruído}}
$$

- **viés**: o modelo é simples demais e erra sistematicamente (*underfitting*);
- **variância**: o modelo é tão flexível que muda muito com os dados de treino específicos (*overfitting*);
- **ruído**: o erro irredutível dos próprios dados.

Com 24 exemplos e 10 milhões de parâmetros treináveis, a variância é o risco dominante. O experimento do ALCHAT mostrou isso na prática: a loss de validação subiu a partir da época 3.

### 3.6 Hiperparâmetros × parâmetros

**Parâmetros** são aprendidos pelo otimizador (os pesos). **Hiperparâmetros** são escolhidos por você antes do treino (lr, épocas, r do LoRA). Escolher hiperparâmetros olhando o conjunto de teste é a forma mais comum de se enganar.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Risco esperado | Erro médio na distribuição real |
| Risco empírico | Erro médio nos dados de treino |
| Generalização | Desempenho em dados não vistos |
| Validação | Dados para decisões, fora do otimizador |
| Viés / variância | Erro por rigidez / por excesso de flexibilidade |
| Hiperparâmetro | Configuração escolhida fora do otimizador |

## 5. Exemplos práticos

Ajuste de um polinômio a 10 pontos ruidosos: grau 1 tem viés alto; grau 9 passa por todos os pontos (erro de treino 0) mas oscila loucamente entre eles (variância alta). O grau 3 equilibra. O mesmo fenômeno, em escala, acontece no fine-tuning.

## 6. Diagrama: o ciclo de experimento do ALCHAT

```mermaid
flowchart LR
  A[Dataset] --> B[Versão congelada<br/>treino/validação + checksum]
  B --> C[Treino LoRA]
  C --> D[Curvas de loss]
  D --> E[Avaliação base × adaptador<br/>perguntas fora do treino]
  E --> F[Decisão: novos hiperparâmetros ou dados]
  F --> A
```

## 7. Exemplo de código

```python
import numpy as np

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-1, 1, 30))
y = np.sin(3 * x) + rng.normal(0, 0.2, x.size)
idx = rng.permutation(x.size)
tr, va = idx[:20], idx[20:]                      # 20 treino, 10 validação

for grau in (1, 3, 9, 15):
    coefs = np.polyfit(x[tr], y[tr], grau)
    erro = lambda i: np.mean((np.polyval(coefs, x[i]) - y[i]) ** 2)
    print(f"grau {grau:>2}: treino={erro(tr):.3f}  validação={erro(va):.3f}")
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `np.sin(3*x) + ruído` | A "verdade" $f(x)$ mais ruído $\sigma = 0{,}2$ |
| `rng.permutation` | Divisão aleatória com semente fixa, como `split_train_validation` |
| `np.polyfit(..., grau)` | Ajuste por mínimos quadrados: minimiza o risco empírico |
| `erro(tr)` × `erro(va)` | O erro de treino sempre cai com o grau; o de validação cai e depois sobe |

## 9. Relação com o ALCHAT

- [training/alchat_training/data.py](../../training/alchat_training/data.py) — `split_train_validation`: semente fixa e pelo menos 1 exemplo de validação.
- [backend/app/services/datasets/service.py](../../backend/app/services/datasets/service.py) — `create_version` congela a divisão em JSONL com checksum, para o experimento ser reprodutível e auditável.
- O relatório [docs/experiments/2026-12-10-tutor-resumo-r16.md](../experiments/2026-12-10-tutor-resumo-r16.md) aplica tudo isso com números reais.

## 10. Erros comuns

1. **Avaliar no próprio conjunto de treino.**
2. **Vazamento de dados**: exemplos quase iguais em treino e validação.
3. **Ajustar hiperparâmetros até a validação ficar boa** e reportá-la como resultado final.
4. **Validação pequena demais**: 6 exemplos dão uma estimativa ruidosa. Uma diferença pequena de loss pode ser só ruído.
5. **Mudar a divisão entre experimentos** e comparar os números.

## 11. Exercícios práticos

1. Rode o código da seção 7 com 5 sementes diferentes. A escolha do "melhor grau" muda?
2. Verifique no ALCHAT que criar duas versões do mesmo dataset com a mesma seed gera o mesmo checksum.
3. Classifique cada etapa do ciclo de vida do Qwen3 (pré-treino, SFT, RLHF, seu LoRA) pelo tipo de aprendizado.

## 12. Desafio de fixação

Implemente validação cruzada *k-fold* (k = 5) para o dataset `alchat-tutor-ptbr` usando `training/scripts/train_lora.py` com `max_steps` pequeno, e reporte a média e o desvio da loss de validação. Quanto a estimativa de um único split (6 exemplos) pode estar errada?

## 13. Perguntas para verificar o aprendizado

1. Qual a diferença entre risco esperado e risco empírico?
2. Por que a validação "se contamina" com o uso?
3. Explique viés e variância com o exemplo do polinômio.
4. Por que o pré-treino de LLMs é auto-supervisionado?
5. Que papel o conjunto `estilo-alchat` cumpre no experimento?

## 14. Referências oficiais

- Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*: https://hastie.su.domains/ElemStatLearn/
- Goodfellow, Bengio, Courville, *Deep Learning*, cap. 5: https://www.deeplearningbook.org/contents/ml.html
- scikit-learn, validação cruzada: https://scikit-learn.org/stable/modules/cross_validation.html
