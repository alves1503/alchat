# Aula 17 — Supervised Fine-Tuning

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 16](16-datasets.md) · Próxima: [Aula 18 — LoRA e QLoRA](18-lora-e-qlora.md)

## 1. Objetivo da aula

- Entender o que o SFT muda no modelo e o que não muda.
- Entender a **máscara de loss** (*completion-only*) e por que ela importa.
- Percorrer as 9 etapas do pipeline de treino do ALCHAT.
- Entender o esquecimento catastrófico.

## 2. Pré-requisitos

- Aulas [02](02-tokens-e-tokenizers.md), [15](15-loss-e-gradient-descent.md) e [16](16-datasets.md).

## 3. Explicação teórica

### 3.1 SFT é pré-treino com dados escolhidos

O SFT usa a mesma loss do pré-treino (entropia cruzada do próximo token), mas sobre conversas curadas, e com uma diferença: só as respostas do assistente contam.

$$
\mathcal{L}_{\text{SFT}} = -\frac{1}{\sum_t m_t}\sum_t m_t \log P_\theta(x_t \mid x_{<t}), \qquad m_t = \begin{cases}1 & x_t \text{ pertence à resposta do assistant} \\ 0 & \text{caso contrário}\end{cases}
$$

### 3.2 Por que mascarar o prompt

Sem a máscara, o modelo também seria treinado a **prever o system prompt e a pergunta do usuário**. Três problemas:

1. **Sinal diluído**: no dataset do ALCHAT, 55% dos tokens são prompt. A loss seria dominada por algo que não queremos ensinar.
2. **Comportamento errado**: o modelo aprende a "inventar perguntas de usuário".
3. **Memorização do system prompt**, que se repete igual em todos os exemplos e derrubaria a loss artificialmente.

### 3.3 A máscara do ALCHAT por offsets (ADR-006)

O TRL 0.18 tem `completion_only_loss`, mas ele espera um formato prompt/completion, e o ALCHAT trabalha com conversas multi-turno. A solução do projeto:

1. renderizar a conversa com o chat template;
2. encontrar, em **caracteres**, os intervalos de cada resposta do assistant: do fim de `<|im_start|>assistant\n` (pulando o `<think>\n\n</think>\n\n` vazio) até o `<|im_end|>`, **inclusive**, para que o modelo aprenda a parar;
3. tokenizar com `return_offsets_mapping` e marcar $m_t = 1$ nos tokens cujo início cai dentro de um intervalo;
4. entregar `input_ids` + `completion_mask` já prontos ao TRL. Com `completion_only_loss=True`, o *collator* zera os rótulos onde a máscara é 0.

Verificação concreta (teste de integração e `check_compat.py`): para "2+2?" → "4", os tokens com máscara decodificam exatamente para `'4<|im_end|>'`.

### 3.4 O que o SFT ensina bem e mal

| Bem | Mal |
|---|---|
| Formato (listas, "Resumo:", JSON) | Fatos novos de forma confiável |
| Tom e estilo | Raciocínio que o modelo base não tem |
| Seguir um tipo de instrução | Corrigir alucinações em geral |
| Recusar fora do escopo | Conhecimento que muda com frequência |

### 3.5 Esquecimento catastrófico

Ajustar os pesos para uma tarefa pode degradar outras. O LoRA mitiga (os pesos originais ficam intactos e a mudança é de posto baixo), mas não elimina. No experimento do ALCHAT, o adaptador acertou o formato em 100% das perguntas, mas algumas respostas ficaram **menos corretas** que as do modelo base. É um sinal compatível com especialização excessiva em 24 exemplos curtos.

### 3.6 O pipeline de 9 etapas

| Etapa | O que acontece | Onde |
|---|---|---|
| 1 | Modelo base e dispositivo | `trainer.run_sft` |
| 2 | Dataset: treino/validação da versão congelada | worker lê os JSONL |
| 3 | Validação de cada exemplo | `validate_example` |
| 4 | Tokenização + máscara; estatísticas e truncamento | `build_tokenized_dataset` |
| 5 | Hiperparâmetros: batch efetivo, total de passos | `TrainConfig` |
| 6 | Modelo + LoRA (ou QLoRA em GPU) | `get_peft_model` |
| 7 | Treino com callbacks de progresso e cancelamento | `SFTTrainer` |
| 8 | Métricas finais: loss, perplexidade | reaproveita a última avaliação |
| 9 | Salvar só o adaptador + `alchat_meta.json` | `save_pretrained` |

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| SFT | Treino supervisionado em conversas |
| Máscara de loss | Define quais tokens contam |
| Completion-only | Só a resposta conta |
| Offset mapping | Posição em caracteres de cada token |
| Esquecimento catastrófico | Perda de capacidades anteriores |
| Collator | Monta o lote e os rótulos |

## 5. Exemplos práticos

Para o exemplo "O que é uma LLM?", o texto renderizado tem system + user + assistant. Só os tokens de "Uma LLM (Large Language Model) é … Resumo: modelo que prevê o próximo token em textos.<|im_end|>" recebem $m_t = 1$.

## 6. Diagrama

```mermaid
flowchart LR
  C[conversa] --> T["apply_chat_template<br/>(enable_thinking=False)"]
  T --> S["assistant_spans<br/>intervalos em caracteres"]
  T --> K["tokenizer + offsets"]
  S & K --> M["completion_mask<br/>0 0 0 … 1 1 1 1"]
  M --> TRL["SFTTrainer<br/>completion_only_loss=True"]
  TRL --> L["loss só nas respostas"]
```

## 7. Exemplo de código

O núcleo real da máscara ([tokenization.py](../../training/alchat_training/tokenization.py)):

```python
def tokenize_example(tokenizer, messages, max_length):
    text = render_conversation(tokenizer, messages)          # template com enable_thinking=False
    spans = assistant_spans(text)                             # [(início, fim), ...] em caracteres
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    mask = [0] * len(input_ids)
    span_idx = 0
    for i, (char_start, _char_end) in enumerate(enc["offset_mapping"]):
        while span_idx < len(spans) and char_start >= spans[span_idx][1]:
            span_idx += 1
        if span_idx < len(spans) and spans[span_idx][0] <= char_start < spans[span_idx][1]:
            mask[i] = 1
    truncated = len(input_ids) > max_length
    return TokenizedExample(input_ids[:max_length], mask[:max_length], truncated)
```

## 8. Explicação linha a linha

| Linha | Explicação |
|---|---|
| `render_conversation` | O mesmo template da inferência; treino e uso precisam ver o mesmo formato |
| `assistant_spans(text)` | Procura `<\|im_start\|>assistant\n`, pula o bloco de pensamento vazio, vai até `<\|im_end\|>` inclusive |
| `return_offsets_mapping=True` | Cada token sabe de que caractere começa |
| `while ... >= spans[span_idx][1]` | Avança para o próximo intervalo quando o token já passou do atual. Funciona em conversas multi-turno com um único passe, O(tokens + intervalos) |
| `spans[i][0] <= char_start < spans[i][1]` | O token pertence à resposta se começa dentro do intervalo |
| `truncated` | Reportado nas estatísticas. Exemplos sem nenhum token de resposta após o corte são descartados |

## 9. Relação com o ALCHAT

- [training/alchat_training/tokenization.py](../../training/alchat_training/tokenization.py) e [trainer.py](../../training/alchat_training/trainer.py).
- [backend/app/workers/tasks.py](../../backend/app/workers/tasks.py) — `run_training_job`: checa a RAM livre (`TRAINING_MIN_FREE_RAM_GB`), grava métricas e logs, registra o adaptador.
- Treino e inferência são **processos separados**: o worker treina e o backend serve. O pacote `alchat_training` não importa FastAPI.
- O treino **nunca** começa sozinho: só por `POST /training/jobs` com a chave de administrador.

## 10. Erros comuns

1. **Template diferente no treino e na inferência** (por exemplo, treinar sem o bloco de pensamento vazio e inferir com ele).
2. **Não incluir `<|im_end|>` na máscara**: o modelo não aprende a parar.
3. **Mascarar errado em multi-turno** e treinar só no último turno, ou em todos sem querer.
4. **Esperar que SFT ensine fatos.**
5. **Treinar no mesmo processo que serve o chat**: disputa de RAM e risco de derrubar o serviço.

## 11. Exercícios práticos

1. Rode `python training/scripts/check_compat.py` e leia a linha da máscara.
2. Tokenize um exemplo multi-turno (2 perguntas e 2 respostas) e imprima os tokens com máscara 1.
3. Na tela Treino, abra os logs do job e identifique cada uma das 9 etapas.

## 12. Desafio de fixação

Treine com a máscara **desligada** (todos os $m_t = 1$, num fork local do `tokenization.py`) com os mesmos hiperparâmetros e `max_steps` = 12. Compare a loss de validação (atenção: as losses não são diretamente comparáveis, explique por quê) e as respostas da avaliação.

## 13. Perguntas para verificar o aprendizado

1. Qual a única diferença de loss entre SFT e pré-treino?
2. Dê três motivos para mascarar o prompt.
3. Por que o `<|im_end|>` entra na máscara?
4. Como o ALCHAT encontra os tokens da resposta sem depender de um formato do TRL?
5. Que evidência de esquecimento ou especialização excessiva apareceu no experimento?

## 14. Referências oficiais

- Ouyang et al., *InstructGPT* (2022): https://arxiv.org/abs/2203.02155
- TRL, `SFTTrainer`: https://huggingface.co/docs/trl/main/en/sft_trainer
- Luo et al., *An Empirical Study of Catastrophic Forgetting in LLMs During Continual Fine-tuning* (2023): https://arxiv.org/abs/2308.08747
- Tokenizers, offsets: https://huggingface.co/docs/tokenizers/api/encoding
