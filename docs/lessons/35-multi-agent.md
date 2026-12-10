# Aula 35 — Sistemas multi-agente

> Módulo 5 — Agentes e operação · Anterior: [Aula 34](34-memory-systems.md) · Próxima: [Aula 36 — LLMOps e observabilidade](36-llmops-e-observabilidade.md)

> **Status no ALCHAT:** **não implementado.** Aula conceitual, com uma análise de custo feita a partir dos números medidos nesta máquina.

## 1. Objetivo da aula

- Conhecer os padrões multi-agente: orquestrador-trabalhadores, pipeline, debate e avaliador-otimizador.
- Entender quando vários agentes ajudam e quando só multiplicam custo e erro.
- Estimar o custo de um sistema multi-agente na CPU do ALCHAT.

## 2. Pré-requisitos

- [Aula 31 — AI Agents](31-ai-agents.md).
- [Aula 21 — Avaliação de modelos](21-avaliacao-de-modelos.md).

## 3. Explicação teórica

### 3.1 O que é

Um sistema multi-agente divide um trabalho entre vários agentes, cada um com seu papel (prompt), ferramentas e às vezes seu modelo. A coordenação pode ser feita por código fixo ou por outro agente.

### 3.2 Padrões

| Padrão | Como funciona | Bom para |
|---|---|---|
| **Pipeline** | A → B → C, ordem fixa em código | etapas conhecidas (extrair → resumir → revisar) |
| **Orquestrador-trabalhadores** | um agente divide a tarefa e distribui | tarefas que se dividem em partes independentes |
| **Avaliador-otimizador** | um gera, outro critica, o primeiro revisa | quando há critério claro de qualidade |
| **Debate / votação** | vários respondem, um agrega | reduzir erros aleatórios |

O padrão mais útil e mais simples é o **pipeline**: ele não é bem um "multi-agente", é um programa que chama o LLM várias vezes com prompts diferentes. Comece por ele.

### 3.3 A matemática do erro composto

Se cada passo acerta com probabilidade $p$ e os erros são independentes, um pipeline de $n$ passos acerta com:

$$
P(\text{sucesso}) = p^n
$$

Com $p = 0{,}9$ e $n = 5$: $0{,}9^5 \approx 0{,}59$. Mais agentes em série significam mais chances de errar. O contrário vale para votação: com 3 respostas independentes e maioria, se cada uma acerta com $p = 0{,}7$:

$$
P(\text{maioria certa}) = p^3 + 3p^2(1-p) = 0{,}343 + 0{,}441 = 0{,}784
$$

Mas os erros de um mesmo modelo **não** são independentes. A medição de consistência do ALCHAT mostra isso: respostas do mesmo modelo para o mesmo prompt tiveram similaridade de 0,39. Elas variam, mas compartilham os mesmos pontos fracos.

### 3.4 O custo nesta máquina

Medidas reais: ~3,5–5 tok/s na geração e prefill de ~9 tok/s em bf16 para prompts longos. Um sistema orquestrador + 3 trabalhadores + 1 revisor, cada um com prompt de ~500 tokens e resposta de ~150:

| Item | Por chamada | 5 chamadas |
|---|---|---|
| Prefill (500 tokens a 9 tok/s em bf16) | ~55 s | ~4,6 min |
| Geração (150 tokens a 4 tok/s) | ~37 s | ~3,1 min |
| **Total** | ~1,5 min | **~7,7 min** |

E, como o ALCHAT só faz **uma geração por vez** (decisão de memória da [Aula 24](24-gerenciamento-de-modelos.md)), não há paralelismo: os trabalhadores rodam em sequência. Multi-agente com LLM local em CPU é viável como experimento, não como produto interativo.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Papel | o prompt que especializa um agente |
| Orquestrador | agente ou código que divide e coordena |
| Handoff | passagem de controle de um agente para outro |
| Estado compartilhado | dados que todos os agentes leem e escrevem |
| Erro composto | erros que se acumulam ao longo da cadeia |

## 5. Exemplos práticos

Um pipeline que faz sentido no ALCHAT: **gerador de dataset assistido**.

1. Agente "autor": a partir de um trecho de documento, escreve uma pergunta e uma resposta no formato do dataset.
2. Agente "revisor": confere se a resposta está no trecho; se não, rejeita.
3. Humano: aprova ou edita no editor de datasets.

O passo 3 é essencial: a [Aula 16](16-datasets.md) mostrou que dados ruins ensinam erros ao adaptador.

## 6. Diagrama: dois padrões

```mermaid
flowchart LR
  subgraph Pipeline
    A1[Autor] --> A2[Revisor] --> H[Humano aprova]
  end
  subgraph Orquestrador
    O[Orquestrador] --> W1[Trabalhador 1]
    O --> W2[Trabalhador 2]
    O --> W3[Trabalhador 3]
    W1 --> S[Síntese]
    W2 --> S
    W3 --> S
  end
```

## 7. Exemplo de código

Esboço do pipeline autor → revisor usando o `ModelProvider` real do ALCHAT (não faz parte do projeto):

```python
import threading
from app.domain.entities import ChatMessage, GenerationParams

def complete(provider, system: str, user: str, params: GenerationParams) -> str:
    cancel = threading.Event()
    msgs = [ChatMessage("system", system), ChatMessage("user", user)]
    return "".join(e.text for e in provider.stream_chat(msgs, params, cancel) if e.kind == "token")

def draft_example(provider, chunk: str, params) -> dict | None:
    qa = complete(provider, "Escreva UMA pergunta e a resposta, usando só o trecho. Formato:\nP: ...\nR: ...", chunk, params)
    verdict = complete(provider, "Responda só SIM ou NÃO: a resposta está apoiada no trecho?",
                       f"Trecho:\n{chunk}\n\n{qa}", params)
    if not verdict.strip().upper().startswith("SIM"):
        return None
    pergunta, _, resposta = qa.partition("R:")
    return {"instruction": pergunta.removeprefix("P:").strip(), "output": resposta.strip()}
```

## 8. Explicação linha a linha

- `complete`: reaproveita o streaming do provedor e junta só os eventos `token` (ignora `thinking`).
- Cada agente é só um **system prompt diferente** sobre o mesmo modelo carregado. Não há segundo modelo na memória.
- O revisor recebe o trecho **e** a resposta, para julgar o apoio na fonte.
- `startswith("SIM")`: a saída do modelo é texto livre; a decisão precisa de um formato que o código consiga verificar.
- `partition("R:")`: análise frágil de propósito. Em produção, peça JSON e valide (como na [Aula 32](32-tool-calling.md)).
- O retorno vai para revisão humana, nunca direto para o dataset de treino.

## 9. Relação com o ALCHAT

- Nenhum componente multi-agente existe no código.
- O `ModelProvider` e o `ToolRegistry` permitem montar pipelines sem mudar a arquitetura.
- A restrição de uma geração por vez torna tudo sequencial nesta máquina.
- O avaliador do ALCHAT já usa uma ideia parecida com votação: a métrica de **consistência** gera várias amostras e mede a similaridade entre elas.

## 10. Erros comuns

1. **Usar multi-agente para tarefas que um prompt resolve.**
2. **Ignorar o erro composto.**
3. **Agentes "revisores" do mesmo modelo concordando com os próprios erros.**
4. **Estado compartilhado sem controle**, com um agente sobrescrevendo o outro.
5. **Esquecer o custo**: cada agente é uma chamada inteira ao modelo.

## 11. Exercícios práticos

1. Calcule $P(\text{sucesso})$ para $n = 3, 5, 10$ com $p = 0{,}95$ e $p = 0{,}8$.
2. Recalcule a tabela de custo da seção 3.4 usando fp32 (prefill a 27 tok/s, geração a 1,8 tok/s). Qual dtype ganha?
3. Desenhe um pipeline de três passos para gerar um resumo de um PDF longo que não cabe na janela.

## 12. Desafio de fixação

Implemente o `draft_example` da seção 7, rode-o em 10 chunks de um documento indexado e meça: tempo total, quantos exemplos o revisor aprovou e quantos desses você aprovaria. O revisor do mesmo modelo ajuda ou só concorda?

## 13. Perguntas para verificar o aprendizado

1. Por que o pipeline é o primeiro padrão a tentar?
2. Por que a votação entre respostas do mesmo modelo ajuda menos que a fórmula sugere?
3. Quanto tempo levaria um sistema de 5 chamadas nesta CPU?
4. Por que os trabalhadores rodam em sequência no ALCHAT?
5. Onde o humano deve entrar num pipeline que gera dados de treino?

## 14. Referências oficiais

- Anthropic, *Building effective agents*: https://www.anthropic.com/engineering/building-effective-agents
- Wu et al., *AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation* (2023): https://arxiv.org/abs/2308.08155
- Du et al., *Improving Factuality and Reasoning through Multiagent Debate* (2023): https://arxiv.org/abs/2305.14325
