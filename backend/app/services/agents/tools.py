"""Tool Registry — preparação para agentes e function calling (Aulas 31–33).

O MVP não executa agentes. Este módulo materializa o conceito central de forma explícita e testável:
uma ferramenta é (nome, descrição, JSON Schema dos argumentos, função). O registro:
- expõe as definições no formato que modelos com tool calling esperam (o template do Qwen3 aceita `tools`);
- valida e despacha a chamada que o modelo pedir.

Segurança: ferramentas NUNCA executam comandos de shell nem `eval`. A calculadora abaixo usa um parser
de AST com lista branca de operações — exemplo de como expor capacidade sem abrir execução arbitrária.
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from typing import Any

from app.domain.interfaces import Tool


class ToolError(Exception):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ToolError(f"Ferramenta '{tool.name}' já registrada.")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def definitions(self) -> list[dict[str, Any]]:
        """Formato OpenAI/Qwen de function calling."""
        return [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in self._tools.values()
        ]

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


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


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


@dataclass
class CalculatorTool:
    name: str = "calculator"
    description: str = "Avalia uma expressão aritmética (+, -, *, /, **, %)."
    parameters: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.parameters = {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "Ex.: (17 * 3) + 2"}},
            "required": ["expression"],
        }

    def run(self, **kwargs: Any) -> str:
        expression = str(kwargs["expression"])
        if len(expression) > 200:
            raise ToolError("Expressão longa demais.")
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ToolError("Expressão inválida.") from exc
        return str(_safe_eval(tree))


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    return registry
