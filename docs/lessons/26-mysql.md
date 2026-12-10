# Aula 26 — MySQL aplicado a sistemas de IA

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 25](25-streaming.md) · Próxima: [Aula 27 — Redis e processamento assíncrono](27-redis-e-workers.md)

## 1. Objetivo da aula

- Entender o que um sistema de IA precisa persistir e por quê.
- Ler o esquema do ALCHAT: 16 tabelas, relacionamentos, índices e tipos.
- Entender o SQLAlchemy 2 (ORM tipado), as sessões e as migrações com Alembic.
- Entender a paginação por cursor do histórico.

## 2. Pré-requisitos

- SQL básico (SELECT, JOIN, índices). [Aula 22](22-arquitetura-de-inferencia-alchat.md).

## 3. Explicação teórica

### 3.1 O que persistir

| Dado | Por quê | Tabela |
|---|---|---|
| Conversas e mensagens | Histórico, contexto e auditoria | `conversations`, `messages` |
| Modelos e adaptadores | Catálogo e linhagem | `registered_models` |
| Datasets, exemplos e versões | Reprodutibilidade do treino | `datasets`, `dataset_records`, `dataset_versions` |
| Jobs, métricas e logs | Acompanhamento e comparação de experimentos | `training_jobs`, `training_metrics`, `job_logs` |
| Avaliações e resultados | Comparação base × adaptador, notas humanas | `evaluations`, `evaluation_results` |
| Documentos do RAG | Status da ingestão e parâmetros de chunking | `rag_documents` |
| Logs de inferência | Métricas reais do painel | `inference_logs` |
| Auditoria | Quem fez o quê | `audit_logs` |
| Configurações | Preferências | `app_settings`, `users` |

**O que não vai no MySQL**: pesos de modelos (arquivos no volume), vetores (Qdrant), filas e flags efêmeras (Redis). O banco relacional guarda o que precisa de **consistência, relacionamentos e consultas**.

### 3.2 Esquema central

```mermaid
erDiagram
  USERS ||--o{ CONVERSATIONS : possui
  CONVERSATIONS ||--o{ MESSAGES : contém
  DATASETS ||--o{ DATASET_RECORDS : contém
  DATASETS ||--o{ DATASET_VERSIONS : congela
  DATASET_VERSIONS ||--o{ TRAINING_JOBS : alimenta
  REGISTERED_MODELS ||--o{ TRAINING_JOBS : "base"
  TRAINING_JOBS ||--o{ TRAINING_METRICS : registra
  TRAINING_JOBS ||--o| REGISTERED_MODELS : "gera adaptador"
  EVALUATIONS ||--o{ EVALUATION_RESULTS : contém
  REGISTERED_MODELS ||--o{ EVALUATIONS : avalia
```

### 3.3 Decisões de tipo

| Decisão | Motivo |
|---|---|
| `LONGTEXT` (MySQL) para o conteúdo das mensagens | Respostas longas e trechos de código passam de 64 KB (`TEXT`) |
| `JSON` para `meta`, `hyperparameters`, `summary`, `checks` | Estrutura flexível, que evolui sem migração; não usamos esses campos em `WHERE` |
| UUID (`String(36)`) em entidades expostas na URL | IDs não sequenciais não revelam volume nem permitem enumeração trivial |
| `BigInteger` autoincremento em mensagens e métricas | Volume alto, ordenação natural |
| `utf8mb4` | Acentos e emoji. O `utf8` antigo do MySQL tem só 3 bytes e quebra emojis |
| Tipos com variante (`Text().with_variant(LONGTEXT(), "mysql")`) | Os testes rodam em SQLite com o mesmo modelo |

### 3.4 Índices

- `ix_conversations_user_updated (user_id, updated_at)`: lista da barra lateral, ordenada pela atividade mais recente.
- `ix_messages_conversation_id_id (conversation_id, id)`: histórico de uma conversa, paginado.
- `training_jobs.status`: encontrar o job ativo.

Um índice composto serve consultas que filtram pela **primeira** coluna e ordenam pela segunda, sem ordenar em memória.

### 3.5 Paginação por cursor

Paginação por `OFFSET` fica lenta (o banco percorre e descarta $N$ linhas) e instável (uma mensagem nova desloca as páginas). O ALCHAT usa **cursor**:

```sql
SELECT * FROM messages
WHERE conversation_id = :cid AND id < :before_id
ORDER BY id DESC
LIMIT :limit;
```

O índice `(conversation_id, id)` resolve isso com uma busca de intervalo, e o custo não depende da profundidade da página.

### 3.6 Sessões e transações

- **API**: uma sessão por requisição (`get_db`), com commit no fim e rollback em erro.
- **Worker** e trechos longos: `session_scope()`, um context manager com commit/rollback.
- **Nunca** manter uma transação aberta durante a geração de texto (dezenas de segundos). O `ChatService` grava o placeholder, faz commit, gera, e abre **outra** sessão para gravar o resultado.
- **Commit antes de enfileirar**: o worker é outro processo e só enxerga dados commitados. O ALCHAT teve exatamente esse bug: a avaliação era enfileirada após um `flush` e o worker não encontrava a linha ("Avaliação … não existe"). A correção `commit_and_enqueue` grava, commita e só então enfileira ([client.py](../../backend/app/infrastructure/redis/client.py)).

### 3.7 Migrações com Alembic

O esquema evolui por **migrações versionadas**, nunca por `create_all` em produção. A migração inicial `d4eef224cc8c_initial_schema.py` foi **gerada automaticamente** comparando os modelos com o MySQL real e revisada à mão. O backend executa `alembic upgrade head` ao subir.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| ORM | Mapeia classes Python para tabelas |
| Sessão | Unidade de trabalho com transação |
| Migração | Mudança de esquema versionada e reversível |
| Índice composto | Índice sobre várias colunas, em ordem |
| Paginação por cursor | "Depois/antes deste id" em vez de offset |
| Isolamento | Outros processos só veem dados commitados |

## 5. Exemplos práticos

```bash
docker compose exec mysql sh -c 'mysql -u"$MYSQL_USER" -p"$MYSQL_PASSWORD" "$MYSQL_DATABASE" \
  -e "SELECT status, COUNT(*) FROM messages GROUP BY status; EXPLAIN SELECT id FROM messages WHERE conversation_id=\"x\" AND id < 100 ORDER BY id DESC LIMIT 20;"'
```

O `EXPLAIN` deve mostrar o uso de `ix_messages_conversation_id_id`. As credenciais vêm do ambiente do container, sem aparecer na linha de comando do host.

## 6. Diagrama: transações durante um chat

```mermaid
sequenceDiagram
  participant A as API
  participant DB as MySQL
  A->>DB: T1: insere user msg + assistant "streaming"
  A->>DB: COMMIT
  Note over A: geração (sem transação aberta)
  A->>DB: T2: atualiza assistant (texto, status, meta) + inference_log
  A->>DB: COMMIT
```

## 7. Exemplo de código

Um modelo e uma consulta paginada no estilo do ALCHAT (SQLAlchemy 2):

```python
from sqlalchemy import ForeignKey, Index, String, Text, select
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

LongText = Text().with_variant(LONGTEXT(), "mysql")

class Base(DeclarativeBase):
    pass

class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(LongText)
    status: Mapped[str] = mapped_column(String(16), default="complete")
    __table_args__ = (Index("ix_messages_conversation_id_id", "conversation_id", "id"),)

def page(session, conversation_id: str, before_id: int | None, limit: int = 30) -> list[Message]:
    q = select(Message).where(Message.conversation_id == conversation_id)
    if before_id is not None:
        q = q.where(Message.id < before_id)
    rows = session.scalars(q.order_by(Message.id.desc()).limit(limit)).all()
    return list(reversed(rows))
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `with_variant(LONGTEXT(), "mysql")` | `LONGTEXT` no MySQL, `TEXT` no SQLite dos testes |
| `Mapped[int]` | Tipagem estática: o mypy e o editor sabem o tipo do atributo |
| `ondelete="CASCADE"` | Apagar a conversa apaga as mensagens no banco |
| `Index(...)` em `__table_args__` | Índice composto da seção 3.4 |
| `Message.id < before_id` | O cursor |
| `order_by(desc).limit` + `reversed` | Busca as N mais recentes antes do cursor e devolve em ordem cronológica |

## 9. Relação com o ALCHAT

- [backend/app/infrastructure/database/models.py](../../backend/app/infrastructure/database/models.py), [session.py](../../backend/app/infrastructure/database/session.py), [seed.py](../../backend/app/infrastructure/database/seed.py).
- [backend/migrations/](../../backend/migrations/) e [alembic.ini](../../backend/alembic.ini).
- [infrastructure/mysql/alchat.cnf](../../infrastructure/mysql/alchat.cnf): `utf8mb4`, `innodb_buffer_pool_size` de 128 MB e `performance_schema` desligado para economizar RAM (MySQL limitado a 768 MB no compose).
- [backend/app/api/routes/conversations.py](../../backend/app/api/routes/conversations.py): `before_id`.

## 10. Erros comuns

1. **Transação aberta durante a geração**: bloqueios e conexões esgotadas.
2. **Enfileirar antes do commit**: o worker não encontra o registro (aconteceu no projeto).
3. **`utf8` em vez de `utf8mb4`**.
4. **Paginação por offset** em tabelas que crescem.
5. **Guardar vetores ou pesos no MySQL**.
6. **`create_all` em produção** em vez de migrações.

## 11. Exercícios práticos

1. Rode o `EXPLAIN` da seção 5.
2. Liste as conversas com mais mensagens com um `JOIN` e `GROUP BY`.
3. Gere uma migração nova (`alembic revision --autogenerate -m "teste"`) depois de adicionar uma coluna ao modelo, e leia o arquivo gerado antes de aplicar.

## 12. Desafio de fixação

Adicione busca de texto no histórico: um índice `FULLTEXT` em `messages.content` (MySQL), uma migração, um endpoint `GET /conversations/search?q=` com paginação e um fallback `LIKE` para o SQLite dos testes. Meça a consulta com `EXPLAIN`.

## 13. Perguntas para verificar o aprendizado

1. Que dados vão para MySQL, Redis, Qdrant e disco, e por quê?
2. Por que o conteúdo das mensagens é `LONGTEXT`?
3. Por que a paginação por cursor é melhor que offset aqui?
4. Por que nunca manter uma transação aberta durante a geração?
5. Explique o bug de enfileirar antes do commit e a correção.

## 14. Referências oficiais

- SQLAlchemy 2.0: https://docs.sqlalchemy.org/en/20/
- Alembic: https://alembic.sqlalchemy.org
- MySQL 8.4, `utf8mb4`: https://dev.mysql.com/doc/refman/8.4/en/charset-unicode-utf8mb4.html
- MySQL, índices de várias colunas: https://dev.mysql.com/doc/refman/8.4/en/multiple-column-indexes.html
- Use The Index, Luke (paginação sem offset): https://use-the-index-luke.com/no-offset
