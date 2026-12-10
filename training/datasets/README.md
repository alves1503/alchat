# Datasets de demonstração

## `alchat_tutor_ptbr.jsonl`

- **Conteúdo:** 30 perguntas e respostas sobre conceitos de Engenharia de IA, escritas para este projeto.
- **Origem:** autoria própria (gerado para o ALCHAT). Sem dados pessoais ou sensíveis.
- **Licença:** mesma do repositório.
- **Objetivo didático:** ensinar um **comportamento mensurável** — toda resposta termina com uma linha
  `Resumo:` de até dez palavras. O prompt set `estilo-alchat` verifica exatamente isso, permitindo
  comparar o modelo base e o ajustado de forma objetiva (Aula 21).
- **Limitação honesta:** 30 exemplos ensinam formato e estilo, não conhecimento novo. Para fatos,
  use RAG (Aula 29).

Formato (um exemplo por linha):

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "...\nResumo: ..."}]}
```
