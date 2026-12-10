# Aula 28 — Qdrant e Vector Databases

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 27](27-redis-e-workers.md) · Próxima: [Aula 29 — Embeddings e RAG](29-embeddings-e-rag.md)

## 1. Objetivo da aula

- Entender o problema da busca de vizinhos mais próximos em alta dimensão.
- Entender o índice **HNSW** e o compromisso velocidade × recall.
- Entender coleções, pontos, payloads e filtros no Qdrant.
- Ler a integração real do ALCHAT.

## 2. Pré-requisitos

- [Aula 03](03-embeddings.md): cosseno e embeddings normalizados.

## 3. Explicação teórica

### 3.1 O problema

Dado um vetor de consulta $\mathbf q \in \mathbb{R}^{384}$ e $N$ vetores guardados, encontrar os $k$ mais similares:

$$
\text{top-}k(\mathbf q) = \arg\max_{S \subseteq \{1..N\},\ |S| = k} \sum_{i \in S} \cos(\mathbf q, \mathbf v_i)
$$

A busca exata (força bruta) custa $O(N \cdot d)$ por consulta. Com $N = 10^6$ e $d = 384$, são ~400 milhões de multiplicações por pergunta. Índices **aproximados** (ANN) respondem em milissegundos, com uma pequena chance de perder um vizinho verdadeiro.

### 3.2 HNSW

*Hierarchical Navigable Small World*: um grafo em camadas.

- Cada vetor é um nó ligado a até $M$ vizinhos próximos.
- As camadas superiores têm poucos nós e ligações longas, como "rodovias"; a camada 0 tem todos os nós e ligações curtas.
- A busca começa no topo, desce de forma gulosa em direção à consulta e refina na camada 0 com uma lista de candidatos de tamanho `ef`.

```mermaid
flowchart TB
  subgraph L2["Camada 2 (esparsa)"]
    A2((a)) --- D2((d))
  end
  subgraph L1["Camada 1"]
    A1((a)) --- B1((b)) --- D1((d)) --- F1((f))
  end
  subgraph L0["Camada 0 (todos)"]
    A0((a)) --- B0((b)) --- C0((c)) --- D0((d)) --- E0((e)) --- F0((f)) --- G0((g))
  end
  A2 -.desce.-> A1 -.desce.-> A0
```

| Parâmetro | Efeito ao aumentar |
|---|---|
| `m` | Mais ligações: melhor recall, mais memória |
| `ef_construct` | Grafo de melhor qualidade, indexação mais lenta |
| `ef` (busca) | Melhor recall, busca mais lenta |

O custo de busca é aproximadamente $O(\log N)$.

### 3.3 Modelo de dados do Qdrant

| Conceito | No ALCHAT |
|---|---|
| Coleção | `alchat_documents`, com dimensão 384 e distância **cosseno** |
| Ponto | Um trecho de documento |
| ID | `uuid5(document_id:índice)`: determinístico, então reprocessar sobrescreve em vez de duplicar |
| Vetor | Embedding normalizado do trecho |
| Payload | `document_id`, `filename`, `chunk_index`, `text` |
| Índice de payload | `document_id` (keyword): apagar ou filtrar por documento sem varrer tudo |

### 3.4 Por que um banco vetorial dedicado

| Alternativa | Prós | Contras |
|---|---|---|
| NumPy em memória | Zero dependências | Some ao reiniciar; força bruta; sem filtros |
| MySQL | Já existe | Sem índice ANN nativo no 8.4 |
| pgvector | SQL + vetores juntos | Exigiria Postgres além do MySQL |
| **Qdrant** (escolhido) | ANN rápido, filtros por payload, persistência, API simples | Mais um serviço (~100–200 MB de RAM) |

O requisito do projeto pedia Qdrant, e ele também é a opção didaticamente mais clara: separa o "banco de vetores" do "banco de registros".

### 3.5 Consistência entre MySQL e Qdrant

Um documento existe em **dois** lugares: o registro em `rag_documents` (MySQL) e os pontos no Qdrant. O ALCHAT trata o MySQL como fonte da verdade:

- a ingestão **apaga** os pontos antigos do documento (reprocessamento idempotente), grava os novos e **só depois** marca o documento como `indexed`, com `chunk_count`;
- `ensure_collection` verifica se a dimensão da coleção bate com a do modelo de embeddings e falha com uma mensagem clara se não bater;
- apagar um documento remove os pontos por filtro (`document_id`) e depois o registro;
- uma falha no meio deixa o documento como `failed`, com o erro, e ele pode ser reprocessado.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| ANN | Busca aproximada de vizinhos mais próximos |
| Recall@k | Fração dos verdadeiros top-k encontrados |
| HNSW | Grafo hierárquico navegável |
| Payload | Metadados JSON junto do vetor |
| Filtro de payload | Restringe a busca por metadados |

## 5. Exemplos práticos

O Qdrant fica só na rede interna do Docker (sem porta publicada). Para inspecionar, de dentro do backend:

```bash
docker compose exec backend python -c "
from qdrant_client import QdrantClient
c = QdrantClient(url='http://qdrant:6333')
print(c.get_collections())
print(c.count('alchat_documents'))"
```

## 6. Diagrama: ingestão e busca

```mermaid
sequenceDiagram
  participant W as Worker (ingestion)
  participant E as MiniLM
  participant Q as Qdrant
  participant DB as MySQL
  W->>DB: documento "processing"
  W->>E: encode(trechos) → vetores 384-d normalizados
  W->>Q: upsert em lotes de 128 (wait=True)
  W->>DB: "indexed", chunk_count
  Note over Q: busca
  participant API as API (chat ou /rag/search)
  API->>E: encode(pergunta)
  API->>Q: query_points(top_k, score_threshold)
  Q-->>API: trechos + score
```

## 7. Exemplo de código

Resumo de [store.py](../../backend/app/infrastructure/qdrant/store.py):

```python
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

client = QdrantClient(url="http://qdrant:6333")
client.create_collection("demo", vectors_config=qm.VectorParams(size=384, distance=qm.Distance.COSINE))
client.create_payload_index("demo", "document_id", qm.PayloadSchemaType.KEYWORD)

points = [qm.PointStruct(id=pid, vector=vec, payload={"document_id": doc, "text": txt})
          for pid, vec, doc, txt in dados]
for i in range(0, len(points), 128):
    client.upsert("demo", points=points[i:i + 128], wait=True)

res = client.query_points("demo", query=vetor_pergunta, limit=4, score_threshold=0.35, with_payload=True)
for p in res.points:
    print(round(p.score, 3), p.payload["text"][:80])

client.delete("demo", points_selector=qm.FilterSelector(filter=qm.Filter(
    must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=doc_id))])))
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `Distance.COSINE` | O Qdrant normaliza internamente; o ALCHAT já envia vetores normalizados |
| `create_payload_index(..., KEYWORD)` | Torna filtros e deleções por documento eficientes |
| lotes de 128 | Requisições menores e previsíveis; um PDF grande não vira um único POST gigante |
| `wait=True` | Só retorna quando os pontos estão indexados: o `indexed` no MySQL é verdadeiro |
| `score_threshold` | Corta trechos pouco similares antes de chegarem ao prompt |
| `FilterSelector` | Apaga todos os pontos de um documento de uma vez |

## 9. Relação com o ALCHAT

- [backend/app/infrastructure/qdrant/store.py](../../backend/app/infrastructure/qdrant/store.py): implementa o protocolo `VectorStore`.
- [backend/tests/conftest.py](../../backend/tests/conftest.py): `InMemoryVectorStore` de teste, com força bruta, que implementa o mesmo protocolo.
- [docker-compose.yml](../../docker-compose.yml): `qdrant/qdrant:v1.14.1`, volume `qdrant_data`, healthcheck via `/dev/tcp`, porta não publicada.
- Painel: "Vetores no Qdrant" vem de `count()`.

## 10. Erros comuns

1. **Dimensão da coleção ≠ dimensão do modelo**: erro em todo upsert.
2. **Trocar o modelo de embeddings sem recriar a coleção.**
3. **Sem índice de payload** e deleções lentas.
4. **Marcar `indexed` antes de indexar** (sem `wait=True`).
5. **Expor a porta do Qdrant sem autenticação.**

## 11. Exercícios práticos

1. Rode o exemplo da seção 5 depois de enviar um documento.
2. Compare a busca do Qdrant com uma busca exata em NumPy sobre os mesmos vetores. Os top-4 coincidem?
3. Apague um documento na interface e confirme que a contagem de pontos caiu.

## 12. Desafio de fixação

Implemente **busca híbrida**: some ao cosseno um sinal lexical (BM25 simples sobre os trechos recuperados em top-20) e reordene para top-4. Compare as respostas do RAG em 5 perguntas com termos técnicos exatos (por exemplo nomes de funções).

## 13. Perguntas para verificar o aprendizado

1. Por que a busca exata não escala?
2. Como o HNSW encontra vizinhos rapidamente?
3. O que é um payload e para que serve o índice em `document_id`?
4. Como o ALCHAT mantém MySQL e Qdrant consistentes?
5. Por que o Qdrant não tem porta publicada?

## 14. Referências oficiais

- Malkov & Yashunin, *HNSW* (2016): https://arxiv.org/abs/1603.09320
- Qdrant: https://qdrant.tech/documentation/
- Qdrant, indexação: https://qdrant.tech/documentation/concepts/indexing/
- ANN Benchmarks: https://ann-benchmarks.com
