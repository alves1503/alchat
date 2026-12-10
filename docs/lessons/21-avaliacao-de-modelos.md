# Aula 21 — Avaliação de modelos

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 20](20-overfitting-e-generalizacao.md) · Próxima: [Aula 22 — Arquitetura de inferência do ALCHAT](22-arquitetura-de-inferencia-alchat.md)

## 1. Objetivo da aula

- Entender o que cada métrica do ALCHAT mede e, principalmente, **o que não mede**.
- Desenhar uma avaliação justa entre modelo base e ajustado.
- Entender avaliação humana, LLM-como-juiz e benchmarks.
- Interpretar a avaliação real `base-vs-tutor-r16-4ep`.

## 2. Pré-requisitos

- Aulas [15](15-loss-e-gradient-descent.md), [17](17-supervised-fine-tuning.md) e [20](20-overfitting-e-generalizacao.md).

## 3. Explicação teórica

### 3.1 Por que avaliar é difícil

Uma pergunta aberta tem muitas respostas boas. Não existe um "gabarito" único, como em classificação. Toda métrica automática é um **proxy** de qualidade, e um proxy otimizado deixa de ser bom: é a **lei de Goodhart**.

### 3.2 Princípios de uma comparação justa

1. **Mesmas perguntas, mesmos parâmetros, mesmo dtype** para as duas variantes. O ALCHAT carrega o modelo uma vez e liga/desliga o adaptador (`disable_adapter()`), garantindo que só o adaptador varie.
2. **Perguntas fora do treino**, para medir generalização.
3. **Greedy** para a resposta principal, sem ruído de amostragem.
4. **Várias métricas** que medem coisas diferentes.
5. **Olhar as respostas**: os números nunca substituem a leitura.

### 3.3 As métricas do ALCHAT

| Métrica | Definição | Mede | **Não** mede |
|---|---|---|---|
| Checagens | Regras declaradas por pergunta: regex, tamanho, termos obrigatórios ou proibidos | Formato, restrições | Correção, utilidade |
| `auto_score` | Fração de checagens aprovadas | Idem | Idem |
| Consistência | Jaccard entre os conjuntos de palavras das amostras | Estabilidade lexical | Equivalência de sentido |
| Perplexidade | $\exp$ da NLL média nas respostas de referência da validação | Proximidade ao estilo/distribuição das referências | Qualidade de respostas geradas |
| Latência, tokens/s | Tempo medido | Custo | Qualidade |
| Nota humana (1–5) | Sua avaliação na interface | Qualidade percebida | Escala; é subjetiva |

**Jaccard:**

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

onde $A, B$ são os conjuntos de palavras de duas respostas. Paráfrases perfeitas podem ter $J$ baixo, e frases com sentidos opostos podem ter $J$ alto.

**Perplexidade de referência:** mede quão "provável" o modelo acha as respostas escritas pelo autor do dataset. Uma queda grande (25,6 → 12,2) significa que o adaptador ficou muito mais parecido com **o estilo daquelas respostas**, o que é esperado depois de treinar nelas, mas não garante respostas corretas para perguntas novas.

### 3.4 A avaliação real

`base-vs-tutor-r16-4ep`: conjunto `estilo-alchat`, 6 perguntas fora do treino.

| Métrica | Base | Adaptador |
|---|---|---|
| Checagens | 61% | **100%** |
| Perplexidade de referência | 25,56 | **12,20** |
| Consistência | 0,393 | 0,389 |
| Latência média | 15,8 s | 12,7 s |

E a leitura das respostas mostrou que o adaptador produziu **erros factuais que o base não cometeu** em 3 das 6 perguntas. Nenhuma métrica automática capturou isso. É o exemplo perfeito da seção 3.1: um adaptador "100%" nas métricas, mas pior em correção em parte dos casos.

### 3.5 Outras formas de avaliar

| Método | Prós | Contras |
|---|---|---|
| Humana às cegas, A/B | Padrão-ouro | Cara, lenta, subjetiva |
| LLM-como-juiz | Escala, captura sentido | Vieses (posição, tamanho, auto-preferência); custo; exige um modelo melhor que o avaliado |
| Benchmarks (MMLU, GSM8K…) | Comparáveis entre modelos | Contaminação; pouco relacionados à **sua** tarefa |
| Testes de regressão | Previnem pioras conhecidas | Cobrem só o que você pensou |
| Métricas de referência (BLEU, ROUGE) | Baratas | Correlação fraca com qualidade em geração aberta |

Para o ALCHAT, a combinação recomendada é: checagens automáticas (formato) + nota humana (conteúdo) + perplexidade (sanidade) + um conjunto de regressão que cresce com o tempo.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Lei de Goodhart | Uma métrica otimizada deixa de medir bem |
| Avaliação pareada | As mesmas entradas nas duas variantes |
| Jaccard | Interseção sobre união de conjuntos |
| Perplexidade de referência | Probabilidade que o modelo atribui a respostas escritas |
| LLM-como-juiz | Outro modelo atribui notas |
| Contaminação | O benchmark estava nos dados de treino |

## 5. Exemplos práticos

Um bom prompt set declara as checagens por pergunta:

```json
{ "id": "softmax",
  "system": "Você é o tutor do ALCHAT. Responda em português, em até três frases, e termine sempre com uma linha 'Resumo:' de no máximo dez palavras.",
  "prompt": "O que é a função softmax?",
  "checks": { "regex": "^\\s*Resumo:", "max_words": 90 } }
```

Para medir conteúdo automaticamente, dá para acrescentar `must_contain: ["probabilidade"]` ou `must_not_contain: ["uniforme"]`. É uma forma grosseira, mas útil, de verificar fatos.

## 6. Diagrama: como o runner avalia

```mermaid
sequenceDiagram
  participant W as Worker (fila evaluation)
  participant R as eval_runner
  participant M as Qwen3 + PeftModel (bf16)
  W->>R: prompt set + adaptador + versão de referência
  R->>M: carrega uma vez
  loop para cada pergunta
    R->>M: disable_adapter() → greedy + amostras (base)
    R->>M: adaptador ligado → greedy + amostras
    R->>R: checks, auto_score, Jaccard, latência
    R-->>W: on_result (grava evaluation_results)
  end
  R->>M: perplexidade nas respostas de validação (base e adaptador)
  R-->>W: summary
```

## 7. Exemplo de código

```python
from alchat_training.evaluation import run_checks, auto_score, consistency

saida = "A softmax converte logits em probabilidades.\nResumo: logits viram probabilidades."
spec = {"regex": "^\\s*Resumo:", "max_words": 90, "must_not_contain": ["uniforme"]}
checks = run_checks(saida, spec)
print(checks, auto_score(checks))

print(consistency(["o gato subiu no telhado", "o gato subiu no muro"]))      # alto: mesmas palavras
print(consistency(["o modelo é seguro", "o modelo não é seguro"]))          # alto também: Jaccard ignora o sentido
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `run_checks(saida, spec)` | Cada regra vira uma chave booleana; o regex usa `MULTILINE`, então `^` casa no início de qualquer linha |
| `auto_score` | Média das checagens |
| `consistency([...])` | Jaccard médio entre pares de amostras |
| exemplo da negação | Mostra o limite da métrica: sentidos opostos, Jaccard alto |

## 9. Relação com o ALCHAT

- [training/alchat_training/evaluation.py](../../training/alchat_training/evaluation.py) e [eval_runner.py](../../training/alchat_training/eval_runner.py).
- [training/evaluations/prompt_sets/](../../training/evaluations/prompt_sets/): `default.json` (8 perguntas gerais) e `estilo-alchat.json` (6 perguntas de formato).
- Tela **Avaliação**: tabela-resumo, respostas lado a lado, checagens por resposta, botões de nota 1–5 e um aviso com os limites das métricas.
- O resultado completo e a leitura qualitativa estão em [docs/experiments/](../experiments/).

## 10. Erros comuns

1. **Declarar vitória pela métrica automática.**
2. **Avaliar com amostragem e uma amostra só.**
3. **Usar perguntas do treino.**
4. **Comparar dtypes diferentes** entre as variantes.
5. **LLM-juiz mais fraco que o modelo avaliado.**

## 11. Exercícios práticos

1. Dê notas de 1 a 5 às 12 respostas da avaliação `base-vs-tutor-r16-4ep` na interface. A média humana concorda com o `auto_score`?
2. Acrescente `must_not_contain` com os erros observados (por exemplo "um por cento") e rode uma nova avaliação.
3. Crie um prompt set com 5 perguntas do seu domínio.

## 12. Desafio de fixação

Implemente uma métrica de **consistência semântica**: o cosseno médio entre os embeddings (MiniLM) das amostras, ao lado do Jaccard. Rode-a nas mesmas avaliações e discuta onde as duas divergem.

## 13. Perguntas para verificar o aprendizado

1. O que é a lei de Goodhart e como ela apareceu no experimento?
2. Por que o ALCHAT usa `disable_adapter()` em vez de carregar dois modelos?
3. O que a queda de perplexidade de 25,6 para 12,2 significa e o que não significa?
4. Por que o Jaccard falha com negações?
5. Proponha uma bateria de avaliação mínima para um adaptador novo.

## 14. Referências oficiais

- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023): https://arxiv.org/abs/2306.05685
- Liang et al., *Holistic Evaluation of Language Models (HELM)* (2022): https://arxiv.org/abs/2211.09110
- Hugging Face, `evaluate`: https://huggingface.co/docs/evaluate
- Goodhart's law (Strathern, 1997): https://doi.org/10.1002/(SICI)1234-981X(199707)5:3%3C305::AID-EURO184%3E3.0.CO;2-4
