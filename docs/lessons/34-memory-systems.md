# Aula 34 — Sistemas de memória

> Módulo 5 — Agentes e operação · Anterior: [Aula 33](33-mcp.md) · Próxima: [Aula 35 — Multi-agent](35-multi-agent.md)

> **Status no ALCHAT:** memória de curto prazo (histórico) e gerenciamento de contexto **implementados e testados**; memória de longo prazo **só interface** (`LongTermMemory`).

## 1. Objetivo da aula

- Entender por que um LLM "não lembra" de nada.
- Distinguir memória de trabalho, de curto prazo e de longo prazo.
- Ler o `TokenBudgetContextManager` do ALCHAT.
- Projetar uma memória de longo prazo com o Qdrant.

## 2. Pré-requisitos

- [Aula 11 — Context window e KV cache](11-context-window-e-kv-cache.md).
- [Aula 29 — RAG](29-embeddings-e-rag.md).

## 3. Explicação teórica

### 3.1 O modelo não tem estado

Cada chamada ao Qwen3 é independente. A "memória" de uma conversa é o programa reenviando as mensagens anteriores a cada pergunta. Tudo que o modelo sabe sobre a conversa está **no prompt**.

### 3.2 Três níveis

| Nível | Onde fica | Duração | No ALCHAT |
|---|---|---|---|
| Trabalho | janela de contexto (e KV cache) | uma geração | sim |
| Curto prazo | histórico da conversa no MySQL | a conversa | `DbConversationMemory` |
| Longo prazo | armazenamento externo, recuperado por relevância | entre conversas | interface `LongTermMemory` |

### 3.3 O orçamento de tokens

A janela é finita. O ALCHAT calcula:

$$
B = W - G
$$

onde $W$ é a janela configurada (padrão 4096) e $G$ é `max_new_tokens`, o espaço reservado para a resposta. Então:

1. o **essencial** é montado primeiro: system prompt + trechos do RAG + pergunta atual;
2. se nem o essencial cabe, os trechos do RAG saem um a um, do menos para o mais relevante; se mesmo sem trechos não couber, a requisição é recusada com uma mensagem que mostra a conta;
3. o histórico preenche o que sobrar, **do mais recente para o mais antigo**;
4. uma mensagem que não cabe sai **inteira**; truncar no meio confunde o modelo;
5. se o histórico começar com uma resposta do assistente sem a pergunta correspondente, ela é removida.

Por que o histórico mais antigo sai primeiro: em conversas, a informação recente costuma ser a mais relevante. Por que os trechos do RAG têm prioridade sobre o histórico: quando o usuário liga o RAG, a pergunta é sobre os documentos, e os trechos são a evidência da resposta. O custo é que, com RAG e janela pequena, o modelo "esquece" a conversa mais cedo.

### 3.4 O raciocínio não volta

Quando o thinking mode está ligado, o texto dentro de `<think>` **não** é reenviado no histórico. É a recomendação do model card do Qwen3: o raciocínio antigo ocupa tokens e não ajuda as próximas respostas.

### 3.5 Memória de longo prazo

A ideia é usar a mesma técnica do RAG para fatos sobre o usuário:

- **escrever**: extrair fatos de uma conversa ("o usuário prefere respostas curtas") e gravá-los como vetores numa coleção própria;
- **ler**: a cada pergunta, buscar os fatos mais parecidos e colocá-los no system prompt;
- **esquecer**: apagar um fato a pedido do usuário.

O difícil não é guardar, é **decidir o que guardar**. Um modelo pequeno extraindo fatos vai errar, e um fato errado na memória contamina todas as conversas seguintes. Por isso `forget` faz parte do contrato desde o início.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Stateless | o modelo não guarda nada entre chamadas |
| Histórico | mensagens anteriores reenviadas |
| Orçamento de contexto | tokens disponíveis para o prompt |
| Janela deslizante | manter só as $n$ mensagens mais recentes |
| Sumarização | trocar mensagens antigas por um resumo |
| Memória episódica | o que aconteceu (conversas) |
| Memória semântica | fatos extraídos (preferências, dados) |

## 5. Exemplos práticos

Com $W = 4096$ e $G = 512$, o orçamento é $B = 3584$ tokens. Suponha:

| Item | Tokens |
|---|---|
| System prompt + instruções do RAG | 90 |
| 4 trechos do RAG | 4 × 200 = 800 |
| Pergunta atual | 30 |
| Histórico (20 mensagens) | 3.000 |

Total: 3.920 > 3.584. O essencial (system + trechos + pergunta) soma 920 tokens e cabe, então nenhum trecho sai. Sobram 3.584 − 920 = 2.664 tokens para o histórico: as mensagens entram da mais recente para a mais antiga até esse limite, e as mais antigas ficam de fora.

Agora com $W = 1024$ e $G = 512$: $B = 512$. O essencial (920) não cabe. O gerenciador remove o 4º trecho (720), o 3º (520), o 2º (320): cabe com um trecho só, e não sobra espaço para histórico nenhum.

## 6. Diagrama: montagem do contexto

```mermaid
flowchart TD
  E[Essencial: system + trechos RAG + pergunta] --> F{Cabe em W − G?}
  F -- não, há trechos --> D1[Remove o trecho menos relevante] --> F
  F -- não, sem trechos --> ERR[Recusa com a conta de tokens]
  F -- sim --> H[Histórico do MySQL, do mais recente ao mais antigo]
  H --> G{Próxima mensagem cabe?}
  G -- sim --> H
  G -- não --> O[Remove resposta órfã do assistente no início]
  O --> P[Prompt final]
  LT[(Memória de longo prazo — futura)] -. recall .-> E
```

## 7. Exemplo de código

O contrato de longo prazo, em [backend/app/domain/interfaces.py](../../backend/app/domain/interfaces.py):

```python
class LongTermMemory(Protocol):
    def remember(self, user_id: int, text: str, metadata: dict[str, Any] | None = None) -> str: ...
    def recall(self, user_id: int, query: str, top_k: int = 5) -> list[str]: ...
    def forget(self, user_id: int, memory_id: str) -> None: ...
```

O histórico de curto prazo, em [backend/app/services/memory/context.py](../../backend/app/services/memory/context.py):

```python
stmt = select(Message).where(
    Message.conversation_id == conversation_id,
    Message.status.in_(("complete", "interrupted")),
    Message.role.in_(("user", "assistant")),
    Message.content != "",
)
if before_id is not None:
    stmt = stmt.where(Message.id < before_id)
rows = list(self._session.scalars(stmt.order_by(Message.id.desc()).limit(self._max)))
return [ChatMessage(role=m.role, content=m.content) for m in reversed(rows)]
```

## 8. Explicação linha a linha

- `status.in_(("complete", "interrupted"))`: respostas com erro não voltam ao histórico; respostas interrompidas pelo usuário voltam, porque o usuário as viu.
- `Message.content != ""`: uma geração cancelada antes do primeiro token não deixa mensagem vazia no histórico.
- `before_id`: parâmetro opcional para montar o histórico só até uma mensagem. O chat atual não o usa; ele prepara uma futura função de regenerar resposta, que precisaria do histórico anterior à mensagem regenerada.
- `order_by(desc()).limit(self._max)`: pega as 40 mais recentes direto no banco (índice em `conversation_id`), em vez de carregar a conversa inteira.
- `reversed(rows)`: devolve em ordem cronológica, que é a que o template espera.
- `remember` devolve um ID: é o que permite `forget` depois.
- `user_id` em todos os métodos: memória de longo prazo é por usuário, nunca global.

## 9. Relação com o ALCHAT

- `DbConversationMemory` e `TokenBudgetContextManager` estão em uso no chat e têm testes de unidade.
- O painel de parâmetros permite mudar a janela de contexto (até `MAX_CONTEXT_WINDOW=8192`).
- O KV cache custa 112 KiB por token em bf16 ([Aula 11](11-context-window-e-kv-cache.md)): uma janela de 4.096 tokens cheia ocupa ~448 MiB além dos pesos.
- A memória de longo prazo não existe ainda. O ALCHAT tem um único usuário local, então não há `user_id` real para separar.

## 10. Erros comuns

1. **Achar que o modelo lembra.** É o código que reenvia.
2. **Truncar uma mensagem no meio.**
3. **Reenviar o `<think>`.** Gasta tokens e piora respostas.
4. **Guardar tudo na memória de longo prazo.** Fatos errados contaminam o futuro.
5. **Memória compartilhada entre usuários.** Vazamento de dados.

## 11. Exercícios práticos

1. Converse 15 turnos com a janela em 1.024 tokens. Pergunte algo do primeiro turno. O modelo sabe?
2. Conte os tokens do system prompt padrão com o tokenizer do Qwen3.
3. Calcule quantos turnos de ~150 tokens cabem numa janela de 4.096 com `max_new_tokens=512` e RAG de 4 trechos.

## 12. Desafio de fixação

Implemente `QdrantLongTermMemory` com uma coleção `alchat_memories`, payload `{user_id, text, created_at}` e filtro por `user_id` na busca. Adicione um passo no chat que, quando o usuário diz "lembre que…", grava o fato. Escreva testes para `remember`, `recall` com filtro e `forget`.

## 13. Perguntas para verificar o aprendizado

1. Onde está a "memória" de uma conversa com um LLM?
2. Por que o histórico mais antigo é descartado primeiro, e por que os trechos do RAG têm prioridade sobre ele?
3. Por que mensagens são descartadas inteiras?
4. Por que o raciocínio `<think>` não volta ao histórico?
5. Qual o maior risco de uma memória de longo prazo automática?

## 14. Referências oficiais

- Qwen3 — model card (boas práticas de histórico): https://huggingface.co/Qwen/Qwen3-0.6B
- Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023): https://arxiv.org/abs/2310.08560
- Qdrant — filtros por payload: https://qdrant.tech/documentation/concepts/filtering/
