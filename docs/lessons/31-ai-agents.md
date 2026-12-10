# Aula 31 — AI Agents

> Módulo 5 — Agentes e operação · Anterior: [Aula 30](30-docker.md) · Próxima: [Aula 32 — Tool calling](32-tool-calling.md)

> **Status no ALCHAT:** interfaces e ferramenta de exemplo **implementadas e testadas**; laço de agente **não implementado** (só o contrato `AgentExecutor`).

## 1. Objetivo da aula

- Definir o que é um agente e como ele difere de um chat.
- Entender o laço ReAct: pensar → agir → observar.
- Conhecer os riscos e limites, principalmente com um modelo de 0.6B.
- Ver o que o ALCHAT já tem preparado e o que falta.

## 2. Pré-requisitos

- [Aula 06 — Inferência e sampling](06-inferencia-e-sampling.md).
- [Aula 29 — RAG](29-embeddings-e-rag.md).

## 3. Explicação teórica

### 3.1 Chat × agente

Um **chat** recebe uma mensagem e devolve uma resposta. Um **agente** recebe um objetivo e decide, em vários passos, que ações tomar, observando o resultado de cada uma.

$$
\text{agente} = \text{LLM} + \text{ferramentas} + \text{laço de controle} + \text{memória}
$$

O LLM não executa nada sozinho. Ele produz **texto** que descreve uma ação; o código em volta valida, executa e devolve o resultado como nova mensagem.

### 3.2 O laço ReAct

ReAct (*Reason + Act*) intercala raciocínio e ação:

```
Objetivo: quanto é 17% de 2.340?
Pensamento: preciso calcular 0,17 × 2340.
Ação: calculator({"expression": "0.17 * 2340"})
Observação: 397.8
Pensamento: tenho a resposta.
Resposta final: 397,80.
```

Cada volta custa uma geração completa. Com 3–5 tok/s nesta CPU, um agente de 4 passos pode levar minutos.

### 3.3 Por que limitar passos

Um agente pode entrar em laço: repetir a mesma ação, ou nunca decidir que terminou. Por isso o contrato do ALCHAT tem `max_steps` (padrão 5). Outros freios comuns: orçamento de tokens, tempo máximo e detecção de ação repetida.

### 3.4 Agentes com modelos pequenos

Os modelos pequenos são fracos exatamente no que agentes exigem:

- seguir um formato estrito (JSON) por vários turnos;
- planejar mais de um passo;
- saber quando parar.

Na avaliação do ALCHAT, o modelo base entrou em **repetição** num prompt simples (atenção multi-cabeça). Num laço de agente, isso vira uma ação repetida. O Qwen3 foi treinado com *tool calling* e é melhor que modelos antigos do mesmo tamanho, mas um agente confiável com 0.6B é um projeto de pesquisa, não uma configuração.

### 3.5 Riscos

Um agente transforma texto do modelo em ações reais. Tudo que o modelo lê (documentos, páginas, respostas de ferramentas) pode conter instruções maliciosas: é a **injeção de prompt indireta**. Defesas:

1. ferramentas com o **menor poder** possível (a calculadora não executa código);
2. validação estrita dos argumentos;
3. confirmação humana para ações irreversíveis;
4. registro de cada ação (o ALCHAT já tem `audit_logs`).

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Agente | sistema em que o LLM escolhe ações em laço até atingir um objetivo |
| Ferramenta | função com nome, descrição e esquema de argumentos |
| Observação | resultado da ferramenta, devolvido ao modelo |
| ReAct | padrão que alterna raciocínio e ação |
| Planejador | componente que quebra o objetivo em passos |
| Guardrail | regra que limita o que o agente pode fazer |
| Injeção indireta | instrução maliciosa escondida em dados que o agente lê |

## 5. Exemplos práticos

O que já funciona no ALCHAT (dentro do container do backend):

```python
from app.services.agents.tools import default_registry
reg = default_registry()
reg.definitions()          # lista no formato de function calling
reg.call("calculator", '{"expression": "0.17 * 2340"}')   # '397.8'
reg.call("calculator", '{"expression": "__import__(\'os\')"}')  # ToolError: Expressão não permitida.
```

## 6. Diagrama: o laço de agente

```mermaid
flowchart TD
  G[Objetivo do usuário] --> M[LLM gera próximo passo]
  M --> D{Chamou ferramenta?}
  D -- não --> F[Resposta final]
  D -- sim --> V[Validar nome e argumentos]
  V -- inválido --> E[Erro como observação]
  V -- válido --> T[Executar ferramenta]
  T --> O[Observação]
  E --> C{passos < max_steps?}
  O --> C
  C -- sim --> M
  C -- não --> P[Parar e informar limite]
```

## 7. Exemplo de código

O contrato em [backend/app/domain/interfaces.py](../../backend/app/domain/interfaces.py):

```python
class AgentExecutor(Protocol):
    """Laço de agente: pensar → escolher ferramenta → observar → repetir até responder."""
    def run(self, goal: str, max_steps: int = 5) -> str: ...
```

Um esboço de implementação (não faz parte do código do ALCHAT):

```python
class SimpleReActAgent:
    def __init__(self, provider, registry, params):
        self.provider, self.registry, self.params = provider, registry, params

    def run(self, goal: str, max_steps: int = 5) -> str:
        messages = [ChatMessage(role="user", content=goal)]
        for _ in range(max_steps):
            reply = self.provider.generate(messages, self.params, tools=self.registry.definitions())
            if not reply.tool_calls:
                return reply.content
            messages.append(reply.as_message())
            for call in reply.tool_calls:
                try:
                    result = self.registry.call(call.name, call.arguments)
                except ToolError as exc:
                    result = f"Erro: {exc}"
                messages.append(ChatMessage(role="tool", content=result))
        return "Limite de passos atingido sem resposta final."
```

## 8. Explicação linha a linha

- `Protocol`: qualquer classe com um método `run(goal, max_steps)` satisfaz o contrato. Não há herança obrigatória.
- `for _ in range(max_steps)`: o freio mais simples contra laços infinitos.
- `tools=self.registry.definitions()`: o template de chat do Qwen3 aceita a lista de ferramentas e a insere no prompt.
- `if not reply.tool_calls`: o modelo decidiu responder; o laço termina.
- `except ToolError`: um erro de ferramenta vira **observação**, para que o modelo possa corrigir os argumentos, em vez de derrubar o agente.
- A última linha devolve uma mensagem honesta quando o limite é atingido.
- Note que `provider.generate(..., tools=...)` e `reply.tool_calls` **não existem** no `ModelProvider` atual: implementar o agente exige estender o provedor para analisar as tags `<tool_call>` do Qwen3 (próxima aula).

## 9. Relação com o ALCHAT

| Peça | Estado |
|---|---|
| `Tool` (Protocol) | implementado |
| `ToolRegistry` com validação | implementado e testado |
| `CalculatorTool` (AST seguro) | implementado e testado |
| `AgentExecutor` (Protocol) | só interface |
| Suporte a `tools` no `ModelProvider` | não implementado |
| Tela de agentes | não existe |

A escolha foi deliberada: o pedido original colocava agentes como evolução futura, e um agente com 0.6B em CPU seria lento e pouco confiável. As interfaces existem para que a evolução não exija mudar o resto do sistema.

## 10. Erros comuns

1. **Dar ferramentas poderosas demais** (shell, `eval`, SQL livre).
2. **Não limitar passos.**
3. **Confiar no JSON do modelo sem validar.**
4. **Tratar a saída de uma ferramenta como instrução confiável.**
5. **Começar por um agente quando um pipeline fixo resolve.** Se os passos são sempre os mesmos, escreva-os em código.

## 11. Exercícios práticos

1. Escreva três objetivos que exigem a calculadora e um que não exige. Como o agente deveria decidir?
2. Rode `reg.call` com argumentos faltando, extras e com JSON inválido. Anote as mensagens.
3. Liste 3 ações que um agente do ALCHAT poderia ter e classifique cada uma por risco (leitura, escrita reversível, irreversível).

## 12. Desafio de fixação

Implemente o `SimpleReActAgent` de verdade: estenda o `TransformersProvider` para passar `tools` ao `apply_chat_template`, gere sem streaming, analise as tags `<tool_call>…</tool_call>` da saída e devolva as chamadas. Teste com 10 perguntas aritméticas e registre quantas o 0.6B resolve corretamente, quantas chamam a ferramenta e quantas entram em laço.

## 13. Perguntas para verificar o aprendizado

1. O que diferencia um agente de um chat?
2. Por que o LLM nunca executa a ação diretamente?
3. Por que um erro de ferramenta deve virar observação?
4. Por que agentes são difíceis com modelos pequenos?
5. O que é injeção de prompt indireta?

## 14. Referências oficiais

- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022): https://arxiv.org/abs/2210.03629
- Qwen — function calling: https://qwen.readthedocs.io/en/latest/framework/function_call.html
- Anthropic, *Building effective agents*: https://www.anthropic.com/engineering/building-effective-agents
- OWASP Top 10 para aplicações LLM: https://genai.owasp.org/
