# Aula 29 — Embeddings e RAG (Retrieval-Augmented Generation)

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 28](28-qdrant.md) · Próxima: [Aula 30 — Docker](30-docker.md)

## 1. Objetivo da aula

- Entender por que um modelo precisa de documentos externos e como o RAG resolve isso sem treinar.
- Seguir o pipeline completo: extração → chunking → embedding → indexação → busca → prompt → resposta.
- Ler os **resultados reais** do RAG do ALCHAT, incluindo o que deu errado.
- Saber quando usar RAG, quando usar fine-tuning e quando usar os dois.

## 2. Pré-requisitos

- [Aula 03 — Embeddings](03-embeddings.md): similaridade de cosseno.
- [Aula 11 — Context window e KV cache](11-context-window-e-kv-cache.md).
- [Aula 28 — Qdrant](28-qdrant.md).

## 3. Explicação teórica

### 3.1 O problema

O Qwen3-0.6B sabe apenas o que viu no pré-treino. Ele não conhece os seus documentos, e o que sabe ele lembra mal (596 M de parâmetros não guardam muitos fatos). Há duas formas de dar conhecimento novo a um modelo:

| | Fine-tuning | RAG |
|---|---|---|
| Onde fica o conhecimento | nos pesos (ou adaptador) | no prompt, na hora da pergunta |
| Atualizar | treinar de novo | trocar o documento |
| Citar a fonte | impossível | natural |
| Bom para | estilo, formato, comportamento | fatos, documentos, dados que mudam |
| Custo no ALCHAT | 12 min de CPU por 24 exemplos | segundos para indexar, mas prompt maior |

A experiência da [Aula 20](20-overfitting-e-generalizacao.md) mostrou isso na prática: o adaptador aprendeu o **formato** "Resumo:" mas inventou fatos (dropout "um por cento de tokens"). Para fatos, a ferramenta certa é RAG.

### 3.2 O pipeline

1. **Extração**: PDF → texto (pypdf); TXT/MD → UTF-8. PDF escaneado não tem texto: sem OCR, falha com mensagem clara.
2. **Chunking**: o documento é cortado em pedaços de ~800 caracteres (≈ 200 tokens) com 120 de sobreposição.
3. **Embedding**: cada chunk vira um vetor de 384 dimensões (MiniLM multilíngue).
4. **Indexação**: os vetores vão para o Qdrant com o texto no payload.
5. **Busca**: a pergunta vira vetor; o Qdrant devolve os $k$ chunks mais próximos (cosseno) acima de um limiar.
6. **Montagem do prompt**: os trechos entram no system prompt, numerados `[1]`, `[2]`…
7. **Geração**: o modelo responde, idealmente citando `[n]`.

### 3.3 Por que chunking?

- O embedding de um texto longo é uma **média** do significado: um documento de 10 páginas vira um vetor genérico que não se parece com nenhuma pergunta específica.
- A janela de contexto é limitada e cada token de prompt custa tempo de prefill.
- Chunks pequenos demais perdem o contexto ("isso" sem saber o que é "isso").

A sobreposição evita que uma frase importante fique cortada entre dois chunks.

O ALCHAT corta de forma **recursiva**: primeiro por parágrafos; se um parágrafo é grande demais, por frases (regex `(?<=[.!?…])\s+`); se uma frase é grande demais, por caracteres. A sobreposição começa sempre em um limite de palavra.

### 3.4 A matemática da busca

Com a pergunta $q$ e cada chunk $c_i$ transformados em vetores normalizados:

$$
\text{score}(q, c_i) = \cos(\vec q, \vec c_i) = \frac{\vec q \cdot \vec c_i}{\|\vec q\|\,\|\vec c_i\|}
$$

Retornamos os $k$ maiores com $\text{score} \ge \tau$. No ALCHAT, $k = 4$ e $\tau = 0{,}35$. Na [Aula 03](03-embeddings.md) medimos que pares aleatórios ficam em torno de 0 (desvio 0,05) e frases do mesmo assunto em 0,5–0,95. O limiar 0,35 corta o ruído sem perder paráfrases.

### 3.5 Orçamento de contexto

Os trechos competem com o histórico pela janela. O `TokenBudgetContextManager` faz:

$$
\text{orçamento} = \text{context\_window} - \text{max\_new\_tokens}
$$

A prioridade é: **system prompt + trechos do RAG + pergunta atual** primeiro; o histórico preenche o que sobrar, do mais recente para o mais antigo. Com RAG ligado, é o histórico que encolhe. Os trechos só são descartados (do menos para o mais relevante) se nem o essencial couber sozinho.

### 3.6 O custo escondido: prefill

Cada trecho adiciona ~200 tokens. Com 3 trechos e o histórico, o prompt real teve **692 tokens**. Na [Aula 12](12-otimizacao-de-inferencia.md) vimos que o prefill é limitado por cálculo. Medido em bf16: **43–48 s até o primeiro token**. Em fp32, o mesmo prefill levou 26 s. RAG em CPU é viável, mas não é instantâneo.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Retriever | componente que encontra os trechos relevantes (embedding + Qdrant) |
| Generator | o LLM que escreve a resposta a partir dos trechos |
| Chunk | pedaço de documento indexado separadamente |
| Overlap | trecho repetido entre chunks vizinhos |
| top-k | quantos trechos recuperar |
| Score threshold | similaridade mínima para aceitar um trecho |
| Grounding | a resposta se apoia em fonte verificável |
| Recall@k | fração das perguntas cujo trecho correto aparece entre os $k$ primeiros |

## 5. Exemplos práticos

### O teste real do ALCHAT

Indexamos uma cópia do tutorial de GPU ([treino-gpu-nuvem.md](../tutorials/treino-gpu-nuvem.md)): **4.963 caracteres → 9 chunks**.

Pergunta: *"Como trago o adaptador treinado na GPU de volta…"*

| Posição | Chunk | Score | Contém a resposta? |
|---|---|---|---|
| 1 | 0 (introdução) | 0,646 | não |
| 2 | 7 | 0,601 | parcialmente |
| 3 | 6 | 0,565 | **sim**: o passo de copiar a pasta |

O trecho com a resposta exata ficou em **terceiro**. A introdução fala de "GPU", "adaptador" e "treino" (as mesmas palavras da pergunta) e por isso ganhou. Isso é típico de embeddings densos pequenos.

Resposta do chat (bf16, 692 tokens de prompt, 57 gerados, 3,4–3,55 tok/s):

- mencionou carregar e comparar o adaptador (correto);
- **omitiu o passo de copiar a pasta** (estava no trecho 3);
- **não citou `[n]`**, apesar da instrução.

Leitura honesta: o retriever acertou (o trecho certo estava no prompt), o gerador de 0.6B não aproveitou tudo. Isso aponta duas melhorias: um *reranker* para pôr o chunk 6 em primeiro e um modelo maior (ou fine-tuning para citar).

## 6. Diagrama: o fluxo do RAG no ALCHAT

```mermaid
flowchart LR
  subgraph Ingestão [Ingestão — worker RQ]
    U[Upload PDF/TXT/MD] --> V[Validação: tamanho, assinatura, UTF-8, SHA-256]
    V --> X[extract_text]
    X --> C[chunk_text 800/120]
    C --> E[MiniLM 384-d]
    E --> Q[(Qdrant alchat_documents)]
  end
  subgraph Consulta [Consulta — API]
    P[Pergunta] --> EQ[MiniLM]
    EQ --> S{Busca cosseno top-4 ≥ 0,35}
    Q --> S
    S --> CM[ContextManager: orçamento de tokens]
    H[(Histórico MySQL)] --> CM
    CM --> L[Qwen3-0.6B]
    L --> R[Resposta + fontes via SSE]
  end
```

## 7. Exemplo de código

Montagem do contexto ([backend/app/services/memory/context.py](../../backend/app/services/memory/context.py)):

```python
RAG_INSTRUCTIONS = (
    "Use os trechos de documentos abaixo como fonte principal. Cite a fonte entre colchetes, por exemplo [1]. "
    "Se a resposta não estiver nos trechos, diga que não encontrou a informação nos documentos."
)

def format_sources(chunks):
    parts = [f"[{i}] ({c.filename}, trecho {c.chunk_index + 1})\n{c.text.strip()}"
             for i, c in enumerate(chunks, start=1)]
    return "\n\n".join(parts)
```

Ingestão ([backend/app/services/rag/service.py](../../backend/app/services/rag/service.py)):

```python
text = extract_text(doc.content_type, data)
chunks = chunk_text(text, doc.chunk_size, doc.chunk_overlap)
if not chunks:
    raise ValueError("Nenhum texto extraível (PDF escaneado sem OCR?).")
vectors = self._embeddings.embed(chunks)
self._store.ensure_collection(len(vectors[0]))
self._store.delete_document(doc.id)  # reprocessamento idempotente
ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.id}:{i}")) for i in range(len(chunks))]
payloads = [{"document_id": doc.id, "filename": doc.filename, "chunk_index": i, "text": c}
            for i, c in enumerate(chunks)]
self._store.upsert(ids, vectors, payloads)
```

## 8. Explicação linha a linha

- `RAG_INSTRUCTIONS`: diz ao modelo o que fazer com os trechos **e** o que fazer quando eles não bastam. A segunda parte reduz alucinação; em modelos pequenos, funciona só às vezes.
- `format_sources`: numera as fontes a partir de 1 e inclui nome do arquivo e número do trecho, para que a citação `[n]` seja rastreável na interface.
- `extract_text`: escolhe pypdf ou decodificação UTF-8 pelo tipo **já validado** no upload.
- `if not chunks`: um PDF escaneado vira texto vazio. Falhar com mensagem clara é melhor que indexar nada em silêncio.
- `ensure_collection(len(vectors[0]))`: cria a coleção com a dimensão real do modelo de embedding e recusa se já existir com outra dimensão.
- `delete_document` antes do `upsert`: se o documento for reprocessado com outro tamanho de chunk, os pontos antigos não ficam órfãos.
- `uuid5(..., f"{doc.id}:{i}")`: ID determinístico. Reprocessar gera os mesmos IDs, o que torna a operação idempotente.
- O payload guarda o **texto**: a busca devolve o trecho pronto, sem consulta extra ao MySQL.

## 9. Relação com o ALCHAT

- Tela **RAG**: upload com controles de tamanho de chunk e overlap, lista de documentos, testador de busca com scores.
- Chat: o interruptor "Usar documentos" ativa o RAG; as fontes aparecem abaixo da resposta.
- Configuração: `RAG_CHUNK_SIZE=800`, `RAG_CHUNK_OVERLAP=120`, `RAG_TOP_K=4`, `RAG_SCORE_THRESHOLD=0.35`.
- `POST /api/v1/rag/search` é público, para depurar a recuperação isoladamente.
- `inference_logs.used_rag` permite comparar latência com e sem RAG no Dashboard.

## 10. Erros comuns

1. **Avaliar só a resposta final.** Separe: o trecho certo foi recuperado? (retriever) O modelo o usou? (generator). No nosso teste, o retriever acertou e o gerador falhou.
2. **Chunks enormes.** O vetor vira média e a busca perde precisão.
3. **Trocar o modelo de embedding sem reindexar.** Vetores de modelos diferentes não são comparáveis. O ALCHAT grava `embedding_model` em cada documento por isso.
4. **Esperar citações perfeitas de um 0.6B.** Instruções complexas no system prompt são seguidas parcialmente.
5. **Ignorar o custo de prefill.** Mais trechos → mais tokens → mais segundos até o primeiro token.
6. **Indexar dados pessoais.** O texto fica em claro no payload do Qdrant.

## 11. Exercícios práticos

1. Indexe a [Aula 18](18-lora-e-qlora.md) com chunk 400 e depois com 1.200. Faça a mesma pergunta e compare os scores e os trechos.
2. Faça 5 perguntas sobre um documento e anote em qual posição aparece o trecho correto. Calcule o recall@1 e o recall@3.
3. Mude `TRANSFORMERS_DTYPE` para `float32`, reinicie e meça o tempo até o primeiro token de uma pergunta com RAG.
4. Faça uma pergunta cuja resposta não está nos documentos. O modelo admite que não encontrou?

## 12. Desafio de fixação

Implemente um **reranker** simples: depois de recuperar 8 trechos, reordene-os por um cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) e mantenha os 3 melhores. Meça se o chunk 6 do teste acima passa para o primeiro lugar, e quanto tempo o reranking adiciona em CPU.

## 13. Perguntas para verificar o aprendizado

1. Por que RAG é melhor que fine-tuning para ensinar fatos?
2. Por que o chunk da introdução ganhou do chunk com a resposta?
3. O que acontece se você trocar o modelo de embedding sem reindexar?
4. Com RAG ligado e janela pequena, o que o ContextManager corta primeiro: trechos ou histórico? Por quê?
5. Por que o tempo até o primeiro token sobe tanto com RAG nesta máquina?
6. Como você diferencia uma falha do retriever de uma falha do gerador?

## 14. Referências oficiais

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020): https://arxiv.org/abs/2005.11401
- Sentence Transformers: https://www.sbert.net/
- Qdrant — documentação: https://qdrant.tech/documentation/
- pypdf: https://pypdf.readthedocs.io/
