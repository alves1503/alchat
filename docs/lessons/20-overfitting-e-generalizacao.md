# Aula 20 — Overfitting e Generalização

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 19](19-hiperparametros.md) · Próxima: [Aula 21 — Avaliação de modelos](21-avaliacao-de-modelos.md)

## 1. Objetivo da aula

- Reconhecer o overfitting em curvas de loss reais, usando o experimento do ALCHAT.
- Entender as ferramentas de regularização: menos épocas, *early stopping*, dropout, weight decay, menor $r$, mais dados.
- Distinguir generalização de **formato** (aconteceu) de generalização de **conteúdo** (não aconteceu).

## 2. Pré-requisitos

- Aulas [13](13-fundamentos-de-ml.md), [15](15-loss-e-gradient-descent.md) e [19](19-hiperparametros.md).

## 3. Explicação teórica

### 3.1 O diagnóstico pelas curvas

| Padrão | Treino | Validação | Diagnóstico |
|---|---|---|---|
| Ambas altas e paradas | alta | alta | Underfitting: modelo, lr ou épocas insuficientes |
| Ambas caem juntas | ↓ | ↓ | Aprendendo e generalizando: continue |
| Treino cai, validação estaciona ou sobe | ↓ | → ou ↑ | **Overfitting**: pare ou regularize |
| Validação oscila muito | — | ↕ | Conjunto de validação pequeno ou lr alto |

### 3.2 O caso real do ALCHAT

Job `tutor-resumo-r16-4ep` (24 exemplos de treino, 6 de validação):

| Época | Loss de treino (fim) | Loss de validação |
|---|---|---|
| 1 | 2,55 | 2,437 |
| 2 | 1,45 | **2,404** |
| 3 | 0,95 | 2,463 |
| 4 | 0,69 | 2,482 |

A loss de treino caiu 73% (de 2,53 para 0,69). A de validação melhorou só até a época 2 e depois piorou. A partir da época 3, cada passo reduzia o erro nos 24 exemplos **conhecidos** às custas dos não vistos: o modelo estava decorando.

Duas ressalvas honestas:

1. com 6 exemplos de validação (308 tokens), uma diferença de 0,08 na loss está perto do ruído. Um único split não prova o ponto exato do mínimo;
2. mesmo assim, a tendência (treino ↓↓, validação ↑) e a avaliação qualitativa apontam na mesma direção.

### 3.3 Por que acontece: capacidade × dados

O adaptador tem **10,1 milhões** de parâmetros treináveis e o treino tinha **1 292 tokens** treináveis. São ~7 800 parâmetros por token-alvo. Há capacidade de sobra para memorizar cada resposta.

$$
\text{erro de generalização} = R(\theta) - \hat R(\theta)
$$

Ele cresce com a capacidade efetiva do modelo e diminui com o número de exemplos. Esta é a intuição dos limites de generalização (por exemplo, os baseados em dimensão VC ou complexidade de Rademacher).

### 3.4 Generalização de formato × de conteúdo

A avaliação com perguntas **fora do treino** mostrou que:

- o **formato** generalizou: 6 de 6 respostas com "Resumo:" em linha própria;
- o **conteúdo** não melhorou e piorou em algumas respostas: o dropout descrito como apagar "um por cento de tokens", Docker que "armazena o modelo e o prompt".

O formato é um padrão superficial, repetido em todos os 24 exemplos, então foi fácil de extrair. Conteúdo técnico correto sobre perguntas novas exigiria conhecimento que 24 exemplos não fornecem. E o treino empurrou o modelo a produzir respostas curtas e confiantes, que é o estilo dos exemplos.

### 3.5 Remédios

| Remédio | Como no ALCHAT | Custo |
|---|---|---|
| Menos épocas / early stopping | `epochs: 2`; o early stopping ainda não está implementado | Nenhum |
| Menor $r$ | `lora_r: 8` | Menos capacidade |
| Menor lr | `1e-4` | Mais passos para o mesmo efeito |
| Dropout | `lora_dropout: 0.1` | Treino mais lento para convergir |
| Weight decay | `weight_decay: 0.01` | Leve |
| Mais dados e diversidade | Novas versões do dataset | Trabalho humano |
| Misturar dados gerais | ~30% de conversas sem o formato | Diluição do sinal |

**Early stopping** com melhor checkpoint: o Trainer suporta `load_best_model_at_end=True` + `metric_for_best_model="eval_loss"`. O ALCHAT ainda não usa isso, e o `save_total_limit=2` apagou o checkpoint da época 2. Fica registrado como melhoria (próximas evoluções).

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Overfitting | Ajuste ao ruído e às particularidades do treino |
| Underfitting | Incapacidade de ajustar nem o treino |
| Erro de generalização | Diferença entre risco real e empírico |
| Early stopping | Parar quando a validação para de melhorar |
| Regularização | Qualquer técnica que reduz a variância |

## 5. Exemplos práticos

Sinal de memorização que você pode testar: pergunte ao adaptador uma pergunta **idêntica** a uma do treino e outra **reformulada**. Se a primeira sai quase palavra por palavra igual à do dataset e a segunda degrada muito, há memorização.

## 6. Diagrama

```mermaid
flowchart LR
  E1["Época 1<br/>val 2,437"] --> E2["Época 2<br/>val 2,404 ✓ melhor"] --> E3["Época 3<br/>val 2,463"] --> E4["Época 4<br/>val 2,482 (salvo)"]
  E2 -.->|early stopping pararia aqui| STOP[adaptador ideal]
```

## 7. Exemplo de código

Como ativar early stopping no trainer do ALCHAT (proposta, não aplicada):

```python
from transformers import EarlyStoppingCallback

sft_args = SFTConfig(
    # ... mesmos argumentos de trainer.py ...
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,          # recarrega o checkpoint com menor eval_loss
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=2,                   # o melhor é sempre preservado quando load_best_model_at_end=True
)
trainer = SFTTrainer(
    model=model, args=sft_args, train_dataset=train_ds, eval_dataset=val_ds,
    processing_class=tokenizer,
    callbacks=[ProgressCallback(), EarlyStoppingCallback(early_stopping_patience=1)],
)
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `load_best_model_at_end=True` | Ao final, volta aos pesos do melhor checkpoint; exige que `save_strategy` coincida com `eval_strategy` |
| `metric_for_best_model="eval_loss"` | Critério do "melhor" |
| `greater_is_better=False` | Loss menor é melhor |
| `EarlyStoppingCallback(patience=1)` | Para se a validação piorar uma vez. Com 6 exemplos ruidosos, patience 1 pode parar cedo demais; é um compromisso |

## 9. Relação com o ALCHAT

- [docs/experiments/2026-12-10-tutor-resumo-r16.md](../experiments/2026-12-10-tutor-resumo-r16.md): os dados completos.
- A ajuda do campo `epochs` na interface foi **atualizada** com essa evidência ([config.py](../../training/alchat_training/config.py)).
- A tela Treino desenha a loss de validação com marcadores por época sobre a curva de treino: o padrão da seção 3.1 fica visível.

## 10. Erros comuns

1. **Concluir pelo último ponto** de uma curva ruidosa.
2. **Confiar numa validação minúscula** como se fosse definitiva.
3. **Medir só formato** e declarar o modelo "melhor".
4. **Treinar mais para "consertar"** um overfitting.

## 11. Exercícios práticos

1. Reproduza o experimento com `epochs: 2` e compare as 6 respostas da avaliação.
2. Faça o teste de memorização da seção 5.
3. Converta as losses de validação em perplexidade e calcule a variação percentual entre as épocas 2 e 4.

## 12. Desafio de fixação

Implemente o early stopping da seção 7 no [trainer.py](../../training/alchat_training/trainer.py) como opção em `TrainConfig` (`early_stopping_patience`), com documentação em `HYPERPARAMETER_DOCS`, teste de unidade e uma nova execução. Atualize o relatório do experimento com o resultado.

## 13. Perguntas para verificar o aprendizado

1. Descreva o padrão de curvas que caracteriza o overfitting.
2. Em que época o experimento do ALCHAT deveria ter parado e por quê?
3. Por que o formato generalizou e o conteúdo não?
4. Cite quatro remédios e o custo de cada um.
5. Por que 6 exemplos de validação tornam a conclusão incerta?

## 14. Referências oficiais

- Goodfellow et al., *Deep Learning*, cap. 7 (regularização): https://www.deeplearningbook.org/contents/regularization.html
- Prechelt, *Early Stopping — But When?* (1998): https://doi.org/10.1007/3-540-49430-8_3
- Zhang et al., *Understanding deep learning requires rethinking generalization* (2016): https://arxiv.org/abs/1611.03530
- Transformers, `EarlyStoppingCallback`: https://huggingface.co/docs/transformers/main/en/main_classes/callback
