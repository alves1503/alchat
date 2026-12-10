# Aula 11 — Context Window e KV Cache

> Módulo 2 — Engenharia de modelos · Anterior: [Aula 10](10-carregamento-de-modelos.md) · Próxima: [Aula 12 — Otimização de inferência](12-otimizacao-de-inferencia.md)

## 1. Objetivo da aula

- Entender o que é a **janela de contexto** e por que ela é um orçamento a dividir.
- Entender o **KV cache**: o que guarda, quanto ocupa e por que acelera a geração.
- Entender as fases de **prefill** e **decode**.
- Conhecer a estratégia de corte de histórico do ALCHAT.

## 2. Pré-requisitos

- [Aula 05](05-self-attention.md): Q, K, V e o custo quadrático.

## 3. Explicação teórica

### 3.1 A janela de contexto é um orçamento

A janela $W$ é o número máximo de tokens que o modelo processa de uma vez: **prompt + resposta**. Num chat, o prompt contém system prompt, trechos de RAG, histórico e a pergunta atual. O orçamento disponível para o prompt é:

$$
\text{orçamento} = W - \text{max\_new\_tokens}
$$

Se o prompt não cabe, algo precisa sair. O modelo **não "lembra"** nada fora da janela: o que não foi enviado não existe para ele.

### 3.2 Prefill e decode

```mermaid
sequenceDiagram
  participant P as Prompt (T tokens)
  participant M as Modelo
  participant C as KV cache
  P->>M: prefill: os T tokens em paralelo
  M->>C: grava K,V das T posições (28 camadas)
  M-->>P: 1º token (TTFT)
  loop decode
    M->>C: lê K,V de todas as posições anteriores
    M->>C: acrescenta K,V do novo token
    M-->>P: próximo token
  end
```

- **Prefill**: processa o prompt inteiro numa passada paralela. É limitado por **cálculo** e cresce com $T^2$ na atenção. Determina o **tempo até o primeiro token** (TTFT).
- **Decode**: gera um token por vez. É limitado por **memória**: lê todos os pesos e todo o cache a cada passo. Determina os **tokens/s**.

### 3.3 Por que o cache existe

Sem cache, gerar o token $t$ exige recalcular K e V de todos os $t-1$ anteriores. O custo total de gerar $N$ tokens seria $O(N^2)$ passadas de projeção. Mas K e V de um token **não mudam** depois de calculados, graças à máscara causal: tokens futuros não alteram o passado. Então basta guardá-los.

Tamanho do cache:

$$
\text{bytes} = 2 \times L \times n_{kv} \times d_h \times T \times b
$$

- 2: K e V; $L = 28$ camadas; $n_{kv} = 8$ cabeças KV; $d_h = 128$; $T$ tokens; $b$ bytes por número (2 em bf16).

Para o Qwen3-0.6B, são **112 KiB por token**:

| Tokens no contexto | KV cache (bf16) |
|---|---|
| 1 024 | 112 MiB |
| 4 096 (padrão do ALCHAT) | 448 MiB |
| 8 192 (máximo configurado no ALCHAT) | 896 MiB |
| 32 768 (nativo do modelo) | 3,5 GiB |

### 3.4 Estratégias quando o contexto não cabe

| Estratégia | Como | Prós | Contras |
|---|---|---|---|
| **Janela deslizante** (ALCHAT) | Descarta as mensagens mais antigas | Simples, exata | Perde fatos antigos |
| Resumo | Um LLM resume o histórico antigo | Preserva a essência | Custa geração extra; pode distorcer |
| Recuperação (memória longa) | Busca vetorial sobre conversas antigas | Escala | Complexo; pode trazer o irrelevante |
| Truncar documentos | Corta trechos de RAG | Barato | Perde evidência |

### 3.5 O algoritmo do ALCHAT (`TokenBudgetContextManager`)

1. Monta o essencial: system prompt (+ trechos de RAG) + pergunta atual.
2. Se o essencial não cabe no orçamento, **descarta o trecho de RAG menos relevante** e tenta de novo. Se nem sem RAG cabe, recusa com um erro claro, dizendo quantos tokens a mensagem ocupa.
3. Adiciona o histórico **do mais novo para o mais antigo** enquanto couber.
4. Remove uma resposta do assistente "órfã" no início, para o histórico não começar sem a pergunta correspondente.
5. Registra `prompt_tokens` e as fontes usadas. A interface mostra os dois.

A contagem usa o **tokenizer real** com o template aplicado, não uma estimativa por caracteres.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Janela de contexto | Máximo de tokens por chamada (prompt + resposta) |
| Prefill | Processar o prompt; define o TTFT |
| Decode | Gerar token a token; define os tokens/s |
| KV cache | K e V guardados das posições anteriores |
| TTFT | Tempo até o primeiro token |
| Janela deslizante | Descartar o histórico mais antigo |

## 5. Exemplos práticos

- Numa conversa longa no ALCHAT, observe `prompt_tokens` na telemetria crescer a cada turno, até estabilizar perto do orçamento. A partir daí, as mensagens antigas estão saindo da janela.
- Peça para o modelo lembrar um nome no primeiro turno, converse muito e depois pergunte o nome. Com uma janela pequena (por exemplo 1 024), ele "esquece".

## 6. Diagrama: composição do prompt

```mermaid
flowchart LR
  subgraph Janela["context_window = 4 096"]
    S[system + RAG] --- H[histórico: mais novo → mais antigo] --- Q[pergunta] --- R["reservado: max_new_tokens"]
  end
  H -.->|não coube| X[descartado]
```

## 7. Exemplo de código

Decode com KV cache explícito, comparado ao laço sem cache da Aula 01:

```python
import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.bfloat16).eval()
ids = tok("Explique em uma frase o que é um KV cache.", return_tensors="pt").input_ids

with torch.inference_mode():
    t0 = time.perf_counter()
    out = model(ids, use_cache=True)                   # prefill
    past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    ttft = time.perf_counter() - t0
    gerados = [int(nxt)]
    for _ in range(30):                                # decode: 1 token por passo
        out = model(nxt, past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        gerados.append(int(nxt))
    total = time.perf_counter() - t0

print(tok.decode(gerados))
print(f"TTFT={ttft:.2f}s  tokens/s={30/(total-ttft):.1f}")
k0 = past[0][0] if isinstance(past, tuple) else past.key_cache[0]
print("K da camada 0:", tuple(k0.shape))               # (1, 8, T, 128)
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `model(ids, use_cache=True)` | Prefill: processa o prompt todo e devolve `past_key_values` |
| `out.logits[:, -1].argmax` | Greedy sobre a última posição |
| `model(nxt, past_key_values=past)` | Decode: entra **só 1 token**; K/V antigos vêm do cache |
| `ttft` | Tempo do prefill + o primeiro token |
| `K da camada 0: (1, 8, T, 128)` | 8 cabeças KV (GQA) × T posições × 128 dimensões |

## 9. Relação com o ALCHAT

- [backend/app/services/memory/context.py](../../backend/app/services/memory/context.py) — `TokenBudgetContextManager`, o algoritmo da seção 3.5.
- [backend/app/services/inference/params.py](../../backend/app/services/inference/params.py) — `context_window` limitado por `MAX_CONTEXT_WINDOW` (8 192) e pelo modelo.
- O `model.generate()` do provedor usa o cache automaticamente.
- Telemetria: "1º token" = TTFT (prefill), "tok/s" = decode.

## 10. Erros comuns

1. **Usar a janela máxima do modelo "porque cabe"**: 32 k tokens = 3,5 GiB de cache, mais lento e arriscado em 12 GB.
2. **Esquecer de reservar espaço para a resposta**: o modelo corta no meio.
3. **Contar contexto em caracteres.**
4. **Achar que o modelo lembra de conversas anteriores**: só se o histórico for reenviado.
5. **Medir velocidade sem separar TTFT e decode**: as duas fases têm gargalos diferentes.

## 11. Exercícios práticos

1. Calcule o KV cache para 2 000 tokens em fp32.
2. Rode o código da seção 7 com prompts de 50, 500 e 2 000 tokens e anote TTFT e tokens/s.
3. No ALCHAT, defina `context_window = 1024` e verifique quando o histórico começa a ser cortado.
4. Leia o teste de unidade do context manager em `backend/tests/test_units.py` e explique o orçamento usado.

## 12. Desafio de fixação

Implemente um `SummarizingContextManager` que, quando o histórico não couber, gere um resumo das mensagens descartadas com o próprio Qwen3 e o injete no system prompt. Ele deve implementar o mesmo protocolo `ContextManager` de [backend/app/domain/interfaces.py](../../backend/app/domain/interfaces.py). Compare a "memória" da conversa e o custo em tempo.

## 13. Perguntas para verificar o aprendizado

1. Por que o orçamento do prompt é $W - \text{max\_new\_tokens}$?
2. Qual fase define o TTFT e qual define os tokens/s?
3. Por que K e V de tokens antigos podem ser reaproveitados?
4. Calcule o KV cache do Qwen3-0.6B para 4 096 tokens.
5. O que o ALCHAT descarta primeiro quando falta espaço, e por quê?

## 14. Referências oficiais

- Pope et al., *Efficiently Scaling Transformer Inference* (2022): https://arxiv.org/abs/2211.05102
- Hugging Face, *KV cache strategies*: https://huggingface.co/docs/transformers/main/en/kv_cache
- Kwon et al., *PagedAttention / vLLM* (2023): https://arxiv.org/abs/2309.06180
- Liu et al., *Lost in the Middle* (2023): https://arxiv.org/abs/2307.03172
