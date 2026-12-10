# Aula 03 — Embeddings e Representações Vetoriais

> Módulo 1 — Fundamentos de LLMs · Anterior: [Aula 02](02-tokens-e-tokenizers.md) · Próxima: [Aula 04 — Arquitetura Transformer](04-arquitetura-transformer.md)

## 1. Objetivo da aula

- Entender o que é um **embedding**: um vetor de números reais que representa um token, uma frase ou um documento.
- Calcular e interpretar **similaridade de cosseno**.
- Distinguir os **embeddings de token** dentro de um LLM dos **embeddings de sentença** usados em busca semântica (RAG).
- Saber por que o ALCHAT usa um modelo de embeddings separado do Qwen3.

## 2. Pré-requisitos

- [Aula 02](02-tokens-e-tokenizers.md): texto vira IDs de tokens.
- Álgebra linear básica: vetor, produto escalar, norma.

## 3. Explicação teórica

### 3.1 De IDs para vetores

Um ID de token (por exemplo 8948) é só um rótulo: o número em si não carrega significado, e 8948 não é "parecido" com 8949. A rede precisa de uma representação em que **proximidade signifique semelhança**. A solução é uma **tabela de consulta treinável**:

$$
E \in \mathbb{R}^{|V| \times d}, \qquad \mathbf{e}_i = E[i, :] \in \mathbb{R}^{d}
$$

- $|V|$ é o tamanho do vocabulário (151 936 linhas no Qwen3);
- $d$ é a dimensão do embedding (1 024 no Qwen3-0.6B);
- $\mathbf{e}_i$ é a linha $i$: o vetor do token de ID $i$.

Matematicamente, isso é o mesmo que multiplicar um vetor *one-hot* $\mathbf{o}_i$ (zeros com um 1 na posição $i$) pela matriz: $\mathbf{e}_i = \mathbf{o}_i^\top E$. Na prática, faz-se só a indexação, que é muito mais barata.

No início do treino, $E$ é aleatória. O gradiente da loss (Aula 15) ajusta as linhas de modo que tokens usados em contextos parecidos acabem com vetores parecidos. Essa é a **hipótese distribucional**: "uma palavra é conhecida pelas companhias que mantém" (J. R. Firth, 1957).

### 3.2 Geometria: produto escalar e cosseno

Duas medidas de semelhança entre vetores $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$:

$$
\mathbf{a} \cdot \mathbf{b} = \sum_{k=1}^{d} a_k b_k
\qquad\qquad
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
$$

- $\lVert \mathbf{a} \rVert = \sqrt{\sum_k a_k^2}$ é a norma (comprimento) do vetor;
- o cosseno varia de $-1$ (sentidos opostos) a $1$ (mesmo sentido), e $0$ indica vetores ortogonais;
- o cosseno ignora o comprimento e mede só a **direção**.

Se os vetores forem **normalizados** ($\lVert \mathbf{a} \rVert = \lVert \mathbf{b} \rVert = 1$), o cosseno é igual ao produto escalar. O ALCHAT normaliza os embeddings ao gerá-los, então o Qdrant pode usar a distância de cosseno de forma barata.

### 3.3 Embeddings de token × embeddings de sentença

| | Embedding de token (dentro do LLM) | Embedding de sentença (busca) |
|---|---|---|
| Representa | Um token, **antes** do contexto | Um texto inteiro, **depois** de processado |
| Onde | Primeira camada do Transformer | Saída de um modelo treinado para isso |
| Treinado para | Ajudar a prever o próximo token | Aproximar textos de mesmo significado (aprendizado contrastivo) |
| Exemplo no ALCHAT | `model.embed_tokens` do Qwen3 (151 936 × 1 024) | `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensões) |

O vetor de um token na tabela $E$ é **estático**: "banco" tem um único vetor, seja banco de praça ou banco financeiro. As camadas do Transformer (Aulas 04 e 05) misturam informação do contexto e produzem representações **contextuais**, em que cada ocorrência de "banco" ganha um vetor diferente.

Modelos de embeddings de sentença, como o da família *Sentence-BERT*, pegam essas representações contextuais, fazem uma média (*mean pooling*) sobre os tokens e são treinados com pares de frases: aproximam paráfrases e afastam frases não relacionadas. A loss contrastiva típica (*Multiple Negatives Ranking*) é:

$$
\mathcal{L} = -\log \frac{e^{\cos(\mathbf{a}_i, \mathbf{p}_i)/\tau}}{\sum_{j} e^{\cos(\mathbf{a}_i, \mathbf{p}_j)/\tau}}
$$

- $\mathbf{a}_i$ é a âncora (por exemplo, uma pergunta) e $\mathbf{p}_i$ o par positivo (a resposta certa);
- os $\mathbf{p}_j$ com $j \ne i$ são os outros exemplos do lote, usados como negativos;
- $\tau$ é uma temperatura que controla o quão "afiada" é a distribuição.

É um softmax (Aula 01) em que a "classe correta" é o par verdadeiro.

### 3.4 Por que não usar o próprio Qwen3 para gerar embeddings?

Seria possível tirar a média dos estados ocultos do Qwen3, mas:

1. ele **não foi treinado** com objetivo contrastivo, então a geometria dos seus estados não é otimizada para similaridade semântica;
2. ele é **5× maior** e mais lento que o MiniLM (117,7 M parâmetros, medidos);
3. o ALCHAT carrega **um LLM por vez** (Aula 24). Usar o LLM para embeddings criaria competição pela mesma memória e pelo mesmo lock.

Por isso o RAG do ALCHAT usa um modelo dedicado, carregado sob demanda pelo worker e pela API ([backend/app/services/embeddings/service.py](../../backend/app/services/embeddings/service.py)).

### 3.5 A maldição da dimensionalidade

Em dimensões altas, vetores aleatórios tendem a ser quase ortogonais: o cosseno entre dois vetores aleatórios em $\mathbb{R}^{384}$ fica perto de 0, com desvio de cerca de $1/\sqrt{384} \approx 0{,}05$. Duas consequências:

- uma similaridade de 0,3 já pode ser **significativa**, sem estar "baixa";
- o limiar de similaridade do RAG (Aula 29) precisa ser **calibrado empiricamente** para cada modelo de embeddings, não chutado.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Embedding | Vetor denso de reais que representa um objeto discreto |
| Matriz de embedding $E$ | Tabela $\lvert V\rvert \times d$ treinável |
| Similaridade de cosseno | Produto escalar dos vetores normalizados |
| Representação contextual | Vetor de um token depois que o Transformer misturou o contexto |
| Mean pooling | Média dos vetores dos tokens para obter um vetor da frase |
| Aprendizado contrastivo | Treino que aproxima pares positivos e afasta negativos |
| Normalização L2 | Dividir o vetor pela sua norma, deixando-o com comprimento 1 |

## 5. Exemplos práticos

Similaridades **medidas** com o modelo de embeddings do ALCHAT (`paraphrase-multilingual-MiniLM-L12-v2`, vetores normalizados):

Âncora: *"Como faço para treinar um adaptador LoRA?"*

| Frase comparada | Cosseno |
|---|---|
| "How do I train a LoRA adapter?" (tradução) | **0,951** |
| "Quais são os passos para ajustar o modelo com LoRA?" (paráfrase) | 0,655 |
| "Não use LoRA para treinar o modelo." (negação, mesmas palavras-chave) | 0,557 |
| "Como faço para carregar um modelo no chat?" (mesma estrutura, outro assunto) | 0,243 |
| "Qual é a receita de pão de queijo?" (sem relação) | −0,035 |

E, como referência, 1 000 pares de vetores **aleatórios** normalizados em 384 dimensões: média −0,0003 e desvio 0,0499 (a teoria prevê $1/\sqrt{384} \approx 0{,}051$).

Observe:

- a paráfrase em outro idioma fica próxima porque o modelo é **multilíngue**: foi treinado para alinhar traduções;
- a **negação ficou com 0,557**, mais perto da âncora do que a pergunta de mesma estrutura sobre outro assunto. Embeddings capturam o **tema** muito melhor do que a **polaridade**: um sistema RAG pode recuperar exatamente o trecho que diz o contrário do que se pergunta;
- nenhum valor é exatamente 0 ou 1. Por isso o ALCHAT expõe o limiar de similaridade como parâmetro na tela de Documentos.

## 6. Diagrama: dois usos de embeddings no ALCHAT

```mermaid
flowchart TB
  subgraph LLM["Qwen3 (geração)"]
    I[IDs de tokens] --> E[Tabela E<br/>151 936 × 1 024]
    E --> T[28 camadas Transformer<br/>representações contextuais]
    T --> O[Logits do próximo token]
  end
  subgraph RAG["MiniLM (busca)"]
    D[Trecho de documento] --> M[MiniLM 12 camadas]
    M --> P[Mean pooling + normalização]
    P --> V[Vetor 384-d] --> Q[(Qdrant)]
    U[Pergunta do usuário] --> M2[MiniLM] --> V2[Vetor 384-d] -->|cosseno| Q
  end
```

## 7. Exemplo de código

```python
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
frases = [
    "Como faço para treinar um adaptador LoRA?",
    "Quais são os passos para ajustar o modelo com LoRA?",
    "How do I train a LoRA adapter?",
    "Qual é a receita de pão de queijo?",
]
vecs = model.encode(frases, normalize_embeddings=True)   # shape (4, 384)
print(vecs.shape, np.linalg.norm(vecs, axis=1))            # normas = 1.0

sims = vecs @ vecs.T                                        # cossenos, pois os vetores são unitários
for i, f in enumerate(frases[1:], start=1):
    print(f"{sims[0, i]:.3f}  {f}")
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `SentenceTransformer(...)` | Carrega o encoder (MiniLM de 12 camadas) + a camada de *pooling* definida no repositório do modelo |
| `encode(..., normalize_embeddings=True)` | Tokeniza, passa pelo encoder, faz mean pooling e normaliza para norma 1. É o mesmo que o `EmbeddingService` do ALCHAT faz |
| `vecs.shape` → `(4, 384)` | 4 frases, 384 dimensões cada |
| `np.linalg.norm(...)` | Confirma a normalização |
| `vecs @ vecs.T` | Matriz de produtos escalares 4×4. Com vetores unitários, cada entrada é o cosseno |
| `sims[0, i]` | Similaridade da primeira frase com cada uma das outras |

## 9. Relação com o ALCHAT

- [backend/app/services/embeddings/service.py](../../backend/app/services/embeddings/service.py): carrega o MiniLM **sob demanda** (*lazy*), para não ocupar RAM se você nunca usar RAG, e sempre normaliza os vetores.
- [backend/app/infrastructure/qdrant/store.py](../../backend/app/infrastructure/qdrant/store.py): cria a coleção com `Distance.COSINE` e dimensão igual à do modelo.
- Tela **Documentos → Testar a busca**: mostra o cosseno de cada trecho recuperado, para você calibrar o limiar.
- O nome do modelo de embeddings fica gravado em cada documento (`embedding_model`). Trocar de modelo exige reindexar, porque vetores de modelos diferentes **não são comparáveis**.

## 10. Erros comuns

1. **Comparar vetores de modelos diferentes.** Cada modelo define seu próprio espaço; os eixos não se correspondem.
2. **Esquecer de normalizar** e usar produto escalar como se fosse cosseno.
3. **Fixar um limiar universal** ("acima de 0,8 é relevante"). O limiar depende do modelo e do domínio.
4. **Usar um modelo monolíngue em inglês** para textos em português. A qualidade cai muito.
5. **Achar que embedding captura tudo.** Negações ("é seguro" vs "não é seguro") às vezes ficam muito próximas.

## 11. Exercícios práticos

1. Rode o código da seção 7 e acrescente outras duas negações. Elas também ficam acima de 0,5? Por que isso é perigoso num RAG?
2. Calcule à mão o cosseno entre $(1, 2, 2)$ e $(2, 0, 1)$.
3. Gere 1 000 pares de vetores aleatórios em $\mathbb{R}^{384}$, normalize e calcule a média e o desvio dos cossenos. Compare com o 0,0499 medido na seção 5 e com $1/\sqrt{384}$.
4. Na tela Documentos, envie um TXT seu e teste 3 perguntas, variando o limiar. Qual valor separa bem trechos úteis de inúteis?

## 12. Desafio de fixação

Implemente o *mean pooling* manualmente com `transformers` (sem `sentence-transformers`): carregue o MiniLM com `AutoModel`, faça a média dos `last_hidden_state` ponderada pela `attention_mask`, normalize e confirme que o resultado coincide com `model.encode` até a 5ª casa decimal.

## 13. Perguntas para verificar o aprendizado

1. Por que um ID de token não pode ser usado diretamente como número de entrada?
2. Qual a diferença entre o embedding estático de "banco" e sua representação contextual?
3. Quando o produto escalar é igual ao cosseno?
4. Por que o ALCHAT não usa o Qwen3 para gerar os embeddings do RAG?
5. O que acontece se você trocar o modelo de embeddings sem reindexar os documentos?
6. Por que um cosseno de 0,3 pode ser relevante em 384 dimensões?

## 14. Referências oficiais

- Mikolov et al., *Efficient Estimation of Word Representations in Vector Space* (word2vec, 2013): https://arxiv.org/abs/1301.3781
- Reimers & Gurevych, *Sentence-BERT* (2019): https://arxiv.org/abs/1908.10084
- Reimers & Gurevych, *Making Monolingual Sentence Embeddings Multilingual* (2020): https://arxiv.org/abs/2004.09813
- Documentação Sentence Transformers: https://www.sbert.net
- Cartão do modelo: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
