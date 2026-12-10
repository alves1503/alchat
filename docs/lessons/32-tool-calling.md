# Aula 32 — Tool calling (function calling)

> Módulo 5 — Agentes e operação · Anterior: [Aula 31](31-ai-agents.md) · Próxima: [Aula 33 — MCP](33-mcp.md)

> **Status no ALCHAT:** registro de ferramentas e validação **implementados e testados**; o chat **não** envia ferramentas ao modelo ainda.

## 1. Objetivo da aula

- Entender como um modelo "chama uma função" sem executar nada.
- Ver o formato que o Qwen3 usa para ferramentas.
- Entender JSON Schema como contrato de argumentos.
- Aprender a expor capacidade sem abrir execução arbitrária.

## 2. Pré-requisitos

- [Aula 02 — Tokens e tokenizers](02-tokens-e-tokenizers.md): templates de chat.
- [Aula 31 — AI Agents](31-ai-agents.md).

## 3. Explicação teórica

### 3.1 O mecanismo

Tool calling é **geração de texto estruturado**. O fluxo:

1. O programa envia ao modelo a conversa **e** a lista de ferramentas (nome, descrição, esquema).
2. O template de chat insere essa lista no system prompt.
3. O modelo, treinado para isso, pode gerar um bloco especial em vez de texto livre.
4. O programa reconhece o bloco, valida, executa a função e devolve o resultado com o papel `tool`.
5. O modelo gera a resposta final usando o resultado.

No Qwen3, o modelo escreve:

```
<tool_call>
{"name": "calculator", "arguments": {"expression": "17 * 3 + 2"}}
</tool_call>
```

`<tool_call>` e `</tool_call>` são tokens especiais do vocabulário (IDs 151657 e 151658). O resultado volta no papel `tool`, que o template envolve em `<tool_response>`.

### 3.2 Por que um modelo consegue fazer isso?

Porque foi treinado com milhões de exemplos nesse formato. Não há nada de especial na arquitetura: é a mesma previsão do próximo token. Isso tem uma consequência: o modelo **pode errar o formato**, inventar ferramentas que não existem ou passar argumentos inválidos. O código em volta precisa tratar tudo isso.

### 3.3 JSON Schema como contrato

Cada ferramenta descreve seus argumentos com JSON Schema:

```json
{
  "type": "object",
  "properties": {"expression": {"type": "string", "description": "Ex.: (17 * 3) + 2"}},
  "required": ["expression"]
}
```

O esquema serve a dois leitores: o **modelo**, que lê a descrição para decidir como chamar, e o **validador**, que rejeita chamadas fora do contrato.

### 3.4 Avaliação segura: o caso da calculadora

A forma ingênua seria `eval(expression)`. Isso permite `__import__('os').system('...')`: execução arbitrária de comandos, exatamente o que o pedido do projeto proíbe.

A calculadora do ALCHAT faz o parse para uma **árvore sintática (AST)** e só avalia nós de uma lista branca: números, `+ - * / ** %` e sinais. Qualquer outro nó (nome, chamada, atributo, subscrito) gera erro. Além disso:

- expressão com mais de 200 caracteres é recusada;
- expoente com valor absoluto acima de 100 é recusado, porque `9**9**9` travaria a CPU.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Tool / function | capacidade exposta ao modelo com nome, descrição e esquema |
| Tool call | pedido estruturado do modelo para usar uma ferramenta |
| Tool result | saída da ferramenta, devolvida no papel `tool` |
| JSON Schema | linguagem para descrever a forma de um JSON |
| Lista branca | só o que foi explicitamente permitido é aceito |
| AST | árvore sintática: o código como estrutura, sem executá-lo |

## 5. Exemplos práticos

Ver o que o template do Qwen3 gera com ferramentas (dentro do container do backend):

```python
from transformers import AutoTokenizer
from app.services.agents.tools import default_registry
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", cache_dir="/models/hf")
msgs = [{"role": "user", "content": "Quanto é 17*3+2?"}]
print(tok.apply_chat_template(msgs, tools=default_registry().definitions(),
                              tokenize=False, add_generation_prompt=True, enable_thinking=False))
```

O texto impresso mostra um bloco `# Tools` com a definição em JSON dentro de `<tools></tools>` e a instrução de responder com `<tool_call>`.

Medido: a mesma pergunta tem **23 tokens** sem ferramentas e **191 tokens** com apenas a calculadora. São 168 tokens a mais de prefill, por uma ferramenta, em toda chamada.

Validação do registro:

| Chamada | Resultado |
|---|---|
| `call("calculator", '{"expression": "2**10"}')` | `'1024'` |
| `call("calculator", '{}')` | `ToolError: Argumentos obrigatórios ausentes: ['expression']` |
| `call("calculator", '{"expression": "1", "x": 2}')` | `ToolError: Argumentos não permitidos: ['x']` |
| `call("shell", '{}')` | `ToolError: Ferramenta desconhecida: shell` |
| `call("calculator", '{"expression": "9**999"}')` | `ToolError: Expoente grande demais.` |

## 6. Diagrama: uma chamada de ferramenta

```mermaid
sequenceDiagram
  participant U as Usuário
  participant A as ALCHAT
  participant M as Qwen3
  participant T as ToolRegistry
  U->>A: "Quanto é 17*3+2?"
  A->>M: conversa + definições das ferramentas
  M-->>A: <tool_call>{"name":"calculator",...}</tool_call>
  A->>T: call("calculator", args)
  T->>T: valida esquema, parse AST
  T-->>A: "53"
  A->>M: conversa + resultado (papel tool)
  M-->>A: "17 × 3 + 2 = 53."
  A-->>U: resposta
```

## 7. Exemplo de código

[backend/app/services/agents/tools.py](../../backend/app/services/agents/tools.py):

```python
def call(self, name: str, arguments: str | dict[str, Any]) -> str:
    tool = self._tools.get(name)
    if tool is None:
        raise ToolError(f"Ferramenta desconhecida: {name}")
    args = json.loads(arguments) if isinstance(arguments, str) else arguments
    if not isinstance(args, dict):
        raise ToolError("Argumentos devem ser um objeto JSON.")
    required = tool.parameters.get("required", [])
    missing = [r for r in required if r not in args]
    if missing:
        raise ToolError(f"Argumentos obrigatórios ausentes: {missing}")
    allowed = set(tool.parameters.get("properties", {}))
    extra = set(args) - allowed
    if extra:
        raise ToolError(f"Argumentos não permitidos: {sorted(extra)}")
    return tool.run(**args)

def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolError("Expoente grande demais.")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ToolError("Expressão não permitida.")
```

## 8. Explicação linha a linha

- `self._tools.get(name)`: o nome vem do modelo. Nunca use `getattr` ou `globals()` com ele: só o que foi registrado existe.
- `json.loads(arguments)`: o modelo envia texto. Se o JSON for inválido, `json.loads` lança `JSONDecodeError`. Num agente real, converta em observação de erro.
- `isinstance(args, dict)`: `"[1,2]"` é JSON válido, mas não é um objeto de argumentos.
- `missing` e `extra`: uma validação mínima do esquema (obrigatórios e permitidos). Para esquemas complexos, use a biblioteca `jsonschema`.
- `_safe_eval`: percorre a árvore recursivamente. Cada ramo aceita um tipo de nó; o `raise` final pega todo o resto.
- `isinstance(node.value, (int, float))`: recusa strings e `None` como constantes. Note que `bool` é subclasse de `int` em Python, então `True + 1` passa e dá 2, o que é inofensivo.
- `abs(right) > 100`: protege contra negação de serviço por exponenciação.

## 9. Relação com o ALCHAT

- `ToolRegistry.definitions()` já gera o formato que `apply_chat_template(tools=...)` do Qwen3 aceita.
- Testes unitários cobrem a calculadora e a validação.
- Falta: o provedor analisar `<tool_call>` na saída e o serviço de chat executar o laço (ver o desafio da [Aula 31](31-ai-agents.md)).
- O Ollama também aceita `tools` na API `/api/chat`; o `OllamaProvider` precisaria repassá-las.

## 10. Erros comuns

1. **`eval` ou `exec` em argumentos do modelo.** Execução arbitrária.
2. **Confiar que o modelo segue o esquema.** Valide sempre.
3. **Descrições vagas.** O modelo escolhe a ferramenta pela descrição.
4. **Muitas ferramentas.** Cada definição ocupa tokens do prompt (prefill mais lento) e confunde modelos pequenos.
5. **Deixar o thinking mode ligado sem tratar `<think>`** antes de procurar `<tool_call>`.

## 11. Exercícios práticos

1. Rode o exemplo da seção 5 e conte quantos tokens as definições de ferramentas adicionam ao prompt.
2. Tente quebrar a calculadora: `(1).__class__`, `[1][0]`, `1 if 1 else 2`, `9**9**9`. Explique qual regra barra cada um.
3. Escreva uma `DateTool` que devolve a data de hoje em ISO, com esquema sem argumentos, e registre-a.

## 12. Desafio de fixação

Gere 20 respostas do Qwen3-0.6B para perguntas aritméticas com a calculadora disponível. Meça: (a) quantas vezes ele chamou a ferramenta; (b) quantas chamadas tinham JSON válido; (c) quantas tinham argumentos válidos; (d) quantas respostas finais estavam corretas. Compare com o mesmo teste sem ferramentas.

## 13. Perguntas para verificar o aprendizado

1. O modelo executa a função? Quem executa?
2. Por que o esquema serve a dois leitores?
3. Por que uma AST com lista branca é mais segura que `eval` com filtros de texto?
4. O que acontece com a latência quando você adiciona 10 ferramentas?
5. Como tratar um nome de ferramenta inexistente vindo do modelo?

## 14. Referências oficiais

- Qwen — function calling: https://qwen.readthedocs.io/en/latest/framework/function_call.html
- Transformers — chat templates com tools: https://huggingface.co/docs/transformers/chat_extras
- JSON Schema: https://json-schema.org/
- Python `ast`: https://docs.python.org/3/library/ast.html
