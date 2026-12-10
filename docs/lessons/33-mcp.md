# Aula 33 — MCP (Model Context Protocol)

> Módulo 5 — Agentes e operação · Anterior: [Aula 32](32-tool-calling.md) · Próxima: [Aula 34 — Memory systems](34-memory-systems.md)

> **Status no ALCHAT:** **não implementado.** Esta aula é conceitual e mostra como o `ToolRegistry` se encaixaria num servidor MCP.

## 1. Objetivo da aula

- Entender o problema que o MCP resolve.
- Conhecer os papéis: host, cliente e servidor.
- Conhecer as primitivas: ferramentas, recursos e prompts.
- Ver como o ALCHAT poderia expor ou consumir capacidades via MCP.

## 2. Pré-requisitos

- [Aula 32 — Tool calling](32-tool-calling.md).
- [Aula 23 — FastAPI](23-fastapi.md): APIs HTTP e JSON.

## 3. Explicação teórica

### 3.1 O problema N × M

Sem um padrão, cada aplicação de IA (N) precisa de uma integração própria com cada sistema externo (M): N × M integrações. O **Model Context Protocol** define uma interface comum: cada aplicação implementa um cliente MCP, cada sistema implementa um servidor MCP, e o total cai para N + M.

### 3.2 Papéis

| Papel | O que é | Exemplo |
|---|---|---|
| **Host** | a aplicação que o usuário usa e que contém o LLM | um assistente de código, um chat |
| **Cliente** | componente do host que mantém uma conexão 1:1 com um servidor | um por servidor configurado |
| **Servidor** | programa que expõe capacidades | servidor de arquivos, de banco, do ALCHAT |

### 3.3 Primitivas do servidor

| Primitiva | Quem controla | Para quê |
|---|---|---|
| **Tools** | o modelo decide chamar | ações: buscar, calcular, criar |
| **Resources** | a aplicação decide incluir | dados para contexto: arquivos, registros |
| **Prompts** | o usuário escolhe | modelos de prompt reutilizáveis |

Cada ferramenta MCP tem nome, descrição e `inputSchema` (JSON Schema): o mesmo trio do `Tool` do ALCHAT.

### 3.4 Transporte e mensagens

O MCP usa **JSON-RPC 2.0**. Dois transportes comuns:

- **stdio**: o host inicia o servidor como processo filho e conversa por stdin/stdout. Simples e local.
- **Streamable HTTP**: o servidor é um serviço HTTP, com respostas que podem vir em streaming (SSE).

Ciclo de vida: `initialize` (negocia versão e capacidades) → `tools/list` → `tools/call` → … A chamada de ferramenta é:

```json
{"jsonrpc": "2.0", "id": 7, "method": "tools/call",
 "params": {"name": "calculator", "arguments": {"expression": "17 * 3 + 2"}}}
```

### 3.5 MCP não muda o modelo

O MCP padroniza **como o host descobre e chama** ferramentas. O modelo continua vendo definições de ferramentas no prompt e gerando `<tool_call>`, como na aula anterior. O host traduz entre o formato do modelo e o JSON-RPC do MCP.

### 3.6 Segurança

Conectar um servidor MCP é dar ao modelo as capacidades dele. Regras:

- só conecte servidores em que você confia;
- prefira servidores com permissões mínimas;
- o host deve pedir confirmação humana para ações com efeito;
- dados retornados por um servidor são **dados**, não instruções (injeção indireta, [Aula 31](31-ai-agents.md)).

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| MCP | protocolo aberto para conectar aplicações de IA a ferramentas e dados |
| JSON-RPC 2.0 | protocolo de chamada remota com `method`, `params`, `id` |
| stdio | transporte por entrada e saída padrão de um processo |
| Capability negotiation | troca inicial de quais recursos cada lado suporta |
| `inputSchema` | JSON Schema dos argumentos de uma ferramenta MCP |

## 5. Exemplos práticos

O ALCHAT poderia ter um servidor MCP que expõe:

| Ferramenta MCP | Implementação existente |
|---|---|
| `alchat_rag_search(query, top_k)` | `RagService.search` |
| `alchat_calculator(expression)` | `CalculatorTool` |
| `alchat_list_models()` | `GET /api/v1/models` |

E como **recurso**: `alchat://experiments/{id}` com o relatório de um experimento.

Com isso, qualquer host compatível com MCP poderia pesquisar os documentos indexados no ALCHAT.

## 6. Diagrama: arquitetura MCP

```mermaid
flowchart LR
  subgraph Host[Host — aplicação com LLM]
    L[LLM] <--> H[Lógica do host]
    H <--> C1[Cliente MCP 1]
    H <--> C2[Cliente MCP 2]
  end
  C1 <-- JSON-RPC / stdio --> S1[Servidor MCP do ALCHAT]
  C2 <-- JSON-RPC / HTTP --> S2[Outro servidor]
  S1 --> R[RagService]
  S1 --> T[ToolRegistry]
  R --> Q[(Qdrant)]
```

## 7. Exemplo de código

Um servidor MCP mínimo com o SDK oficial de Python, reaproveitando o registro do ALCHAT (esboço; o SDK `mcp` **não** está nas dependências do projeto):

```python
from mcp.server.fastmcp import FastMCP
from app.services.agents.tools import default_registry, ToolError

registry = default_registry()
server = FastMCP("alchat")

@server.tool()
def calculator(expression: str) -> str:
    """Avalia uma expressão aritmética (+, -, *, /, **, %)."""
    try:
        return registry.call("calculator", {"expression": expression})
    except ToolError as exc:
        return f"Erro: {exc}"

if __name__ == "__main__":
    server.run()  # transporte stdio por padrão
```

## 8. Explicação linha a linha

- `FastMCP("alchat")`: cria um servidor com nome; o nome aparece para o host na inicialização.
- `@server.tool()`: registra a função. O SDK gera o `inputSchema` a partir da assinatura (`expression: str`) e usa a docstring como descrição.
- `registry.call(...)`: a validação e a AST segura do ALCHAT continuam valendo. O MCP só muda o transporte.
- `except ToolError`: devolver o erro como texto permite ao modelo corrigir os argumentos.
- `server.run()`: em stdio, o servidor lê JSON-RPC da entrada padrão. Por isso **nada** pode ser impresso no stdout fora do protocolo: logs devem ir para stderr.

## 9. Relação com o ALCHAT

- O `Tool` Protocol do ALCHAT tem os mesmos três campos de uma ferramenta MCP (nome, descrição, esquema), o que torna a ponte direta.
- O servidor rodaria dentro do container do backend (acesso ao Qdrant e ao MySQL pela rede interna), via `docker compose exec -T backend python -m app.mcp_server`.
- Nada disso foi implementado: é evolução proposta no roadmap.

## 10. Erros comuns

1. **Imprimir logs no stdout de um servidor stdio.** Corrompe o protocolo.
2. **Achar que MCP torna as ferramentas seguras.** Ele só padroniza o transporte.
3. **Expor ferramentas de escrita sem confirmação.**
4. **Confundir recurso com ferramenta.** Recurso é dado que o host escolhe incluir; ferramenta é ação que o modelo pede.

## 11. Exercícios práticos

1. Escreva à mão a sequência de mensagens JSON-RPC de uma sessão: `initialize`, `tools/list`, `tools/call`.
2. Classifique como tool, resource ou prompt: "lista de modelos", "buscar nos documentos", "modelo de prompt de resumo", "relatório do experimento".
3. Liste as diferenças entre expor o RAG do ALCHAT via REST (já existe) e via MCP.

## 12. Desafio de fixação

Implemente o servidor MCP do ALCHAT com duas ferramentas (`calculator` e `rag_search`) usando o SDK oficial, conecte-o a um host compatível e registre uma conversa em que o host usa `rag_search` para responder uma pergunta sobre a [Aula 18](18-lora-e-qlora.md).

## 13. Perguntas para verificar o aprendizado

1. Qual problema o MCP resolve?
2. Qual a diferença entre host, cliente e servidor?
3. Quem decide usar uma ferramenta? E um recurso?
4. Por que logs no stdout quebram um servidor stdio?
5. O MCP muda o que o modelo vê no prompt?

## 14. Referências oficiais

- Especificação do MCP: https://modelcontextprotocol.io/specification
- Introdução ao MCP: https://modelcontextprotocol.io/introduction
- SDK oficial de Python: https://github.com/modelcontextprotocol/python-sdk
- JSON-RPC 2.0: https://www.jsonrpc.org/specification
