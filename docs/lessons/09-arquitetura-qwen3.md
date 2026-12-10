# Aula 09 — Arquitetura do Qwen3 0.6B

> Módulo 2 — Engenharia de modelos · Anterior: [Aula 08](08-hugging-face.md) · Próxima: [Aula 10 — Carregamento e execução](10-carregamento-de-modelos.md)

## 1. Objetivo da aula

- Conhecer em detalhe o modelo que o ALCHAT executa: configuração, componentes e decisões de design.
- Entender o **modo de raciocínio híbrido** (`enable_thinking`) e como ele aparece no template e no streaming.
- Saber onde o Qwen3-0.6B é forte e onde é fraco, com evidências medidas no projeto.

## 2. Pré-requisitos

- Aulas [04](04-arquitetura-transformer.md) e [05](05-self-attention.md).

## 3. Explicação teórica

### 3.1 Ficha técnica (lida do `config.json` no ALCHAT)

| Campo | Valor | Comentário |
|---|---|---|
| `model_type` | qwen3 | Exige transformers ≥ 4.51 |
| Parâmetros | 596 049 920 | 440 M nos blocos + 155,6 M de embedding |
| `num_hidden_layers` | 28 | Profundo para o tamanho |
| `hidden_size` ($d$) | 1 024 | |
| `num_attention_heads` | 16 | Cabeças de consulta |
| `num_key_value_heads` | 8 | GQA 2:1 |
| `head_dim` | 128 | ≠ 1 024/16 |
| `intermediate_size` | 3 072 | MLP SwiGLU, 3× $d$ |
| `hidden_act` | silu | |
| `rms_norm_eps` | 1e-6 | |
| `rope_theta` | 1 000 000 | Base alta do RoPE, para contexto longo |
| `max_position_embeddings` | 40 960 | 32 768 de contexto nativo + margem para a geração (cartão do modelo) |
| `tie_word_embeddings` | true | Entrada e saída compartilham $E$ |
| `attention_bias` | false | Projeções sem viés |
| `vocab_size` | 151 936 | |
| dtype publicado | bfloat16 | |

### 3.2 Decisões de design e o porquê

1. **Profundidade × largura.** 28 camadas estreitas ($d=1024$) em vez de poucas camadas largas. A literatura de modelos pequenos indica que profundidade ajuda o raciocínio composicional com o mesmo orçamento de parâmetros.
2. **GQA 16:8.** Corta o KV cache pela metade (Aula 05).
3. **QK-Norm.** RMSNorm sobre $\mathbf q$ e $\mathbf k$ de cada cabeça antes do RoPE. Evita que os logits de atenção cresçam sem controle no treino. Substitui o viés nas projeções Q/K/V do Qwen2.
4. **RoPE com $\theta = 10^6$.** Com base alta, as frequências de rotação ficam menores, e o ângulo entre posições distantes não "dá a volta" tão cedo. Isso ajuda em contextos longos. A rotação de cada par de dimensões $(2m, 2m+1)$ na posição $p$ usa o ângulo

$$
\phi_{p,m} = p \cdot \theta^{-2m/d_h}
$$

   - $p$ é a posição do token; $m$ é o índice do par; $d_h = 128$;
   - pares com $m$ pequeno giram rápido (posição local), e pares com $m$ grande giram devagar (posição global).
5. **Tied embeddings.** Em modelos pequenos, o embedding é uma fração grande dos parâmetros (26%). Compartilhar entrada e saída economiza 155 M.

### 3.3 Modo de raciocínio híbrido

O Qwen3 foi treinado para dois modos no **mesmo** modelo:

- **Com raciocínio**: gera `<think> … </think>` com o passo a passo e depois a resposta.
- **Sem raciocínio**: responde direto.

O controle está no **chat template**. Com `enable_thinking=False`, o template insere no prompt um bloco de pensamento **vazio**:

```text
<|im_start|>assistant
<think>

</think>

```

O modelo, condicionado a ver o raciocínio "já feito e vazio", vai direto à resposta. Com `enable_thinking=True`, o prompt termina em `<|im_start|>assistant\n` e o modelo começa a gerar com `<think>`.

O template também **remove o raciocínio de turnos anteriores** do histórico. Só a resposta final de cada turno volta ao contexto, o que economiza tokens. O ALCHAT faz o mesmo: o `DbConversationMemory` não reenvia o campo `thinking` das mensagens salvas.

### 3.4 Pontos fortes e fracos, com evidência do projeto

| Observação | Evidência no ALCHAT |
|---|---|
| Responde em português fluente | Chat real persistido na conversa de teste; respostas da avaliação |
| Aritmética simples correta | Teste de integração: "2+2" → "4" |
| Segue o formato só parcialmente | Base: "Resumo:" nas 6 respostas, mas sempre no meio do parágrafo |
| Entra em repetição no greedy | Base: laço na pergunta sobre multi-head attention |
| Conteúdo técnico às vezes impreciso | Base: "softmax … distribuição uniforme" (errado) |
| Aprende formato com 24 exemplos | Adaptador: 6 de 6 respostas no formato, em perguntas fora do treino |

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| QK-Norm | Normalização de $\mathbf q, \mathbf k$ por cabeça |
| `rope_theta` | Base das frequências do RoPE |
| Contexto nativo | Comprimento usado no treino (32 768) |
| Raciocínio híbrido | Um modelo, dois modos controlados pelo template |
| `enable_thinking` | Argumento repassado ao template Jinja |

## 5. Exemplos práticos

- **Ver o raciocínio no ALCHAT**: ative "Raciocínio (thinking)" nos parâmetros. A resposta mostra um bloco recolhível "Raciocínio" separado da resposta. O parser de streaming faz a separação.
- **Custo do raciocínio**: com o modo ligado, o modelo pode gastar centenas de tokens pensando. A 5 tokens/s, isso são **minutos**. Na CPU, deixe desligado para perguntas simples.

## 6. Diagrama

```mermaid
flowchart LR
  subgraph Template
    S[system] --> U[user] --> A{"enable_thinking?"}
    A -->|False| E["assistant + &lt;think&gt;&lt;/think&gt; vazio"]
    A -->|True| T["assistant (modelo gera &lt;think&gt;…)"]
  end
  E --> R[Resposta direta]
  T --> P[ThinkingParser separa raciocínio e resposta]
```

## 7. Exemplo de código

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)

msgs = [{"role": "user", "content": "Quanto é 17 × 3?"}]
for thinking in (False, True):
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    ids = tok(prompt, return_tensors="pt")
    out = model.generate(**ids, max_new_tokens=300, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
    texto = tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"--- enable_thinking={thinking} ({out.shape[1] - ids.input_ids.shape[1]} tokens)\n{texto}")

print(model.model.layers[0].self_attn)
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `enable_thinking=thinking` | Argumento extra repassado ao template Jinja; não é parâmetro do modelo |
| `temperature=0.6, top_p=0.95, top_k=20` | Recomendação do cartão para o modo com raciocínio |
| `out[0, ids.input_ids.shape[1]:]` | Descarta o prompt e fica só com os tokens novos |
| `skip_special_tokens=True` | Remove `<\|im_end\|>`, mas mantém `<think>` (não é "especial") |
| `self_attn` | Mostra `q_proj (1024→2048)`, `k_proj (1024→1024)`, `q_norm`, `k_norm` |

## 9. Relação com o ALCHAT

- [backend/app/infrastructure/database/seed.py](../../backend/app/infrastructure/database/seed.py): registra o modelo com os parâmetros recomendados para cada modo.
- [backend/app/services/inference/thinking.py](../../backend/app/services/inference/thinking.py): `ThinkingParser` separa `<think>` durante o streaming, mesmo quando a tag chega quebrada entre dois pedaços.
- [backend/app/services/memory/context.py](../../backend/app/services/memory/context.py): o histórico não inclui o raciocínio de turnos anteriores.
- A tela Modelos exibe a ficha técnica da seção 3.1 a partir do modelo carregado.

## 10. Erros comuns

1. **Raciocínio ligado em CPU para perguntas triviais**: minutos de espera.
2. **Greedy no modo de raciocínio**: laços.
3. **Reenviar o `<think>` antigo no histórico**: desperdiça contexto e foge do formato de treino.
4. **Esperar conhecimento enciclopédico** de um modelo de 0,6 B.

## 11. Exercícios práticos

1. Rode o código da seção 7 e compare o número de tokens nos dois modos.
2. No ALCHAT, faça a mesma pergunta de lógica com e sem raciocínio. Compare o tempo total na telemetria.
3. Calcule $\phi_{p,m}$ para $p = 1000$, $m = 0$ e $m = 63$.
4. Confira a ficha técnica na tela Modelos com o `config.json` do cache.

## 12. Desafio de fixação

Meça a acurácia do Qwen3-0.6B em 20 problemas de aritmética de 2 dígitos (multiplicação) com e sem raciocínio, usando a API do ALCHAT (`POST /api/v1/chat/completions` com `enable_thinking`). Registre acurácia, tokens médios e tempo médio. Vale o custo?

## 13. Perguntas para verificar o aprendizado

1. Por que `head_dim` é 128 e qual o efeito no tamanho de `q_proj`?
2. O que é QK-Norm e que problema resolve?
3. Como `enable_thinking=False` desliga o raciocínio sem mudar o modelo?
4. Por que o template remove o raciocínio de turnos anteriores?
5. Que evidências do projeto mostram as limitações do 0,6 B?

## 14. Referências oficiais

- Qwen3 Technical Report: https://arxiv.org/abs/2505.09388
- Blog Qwen3: https://qwenlm.github.io/blog/qwen3/
- Cartão do modelo: https://huggingface.co/Qwen/Qwen3-0.6B
- Código `modeling_qwen3.py`: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py
- Dehghani et al., *Scaling Vision Transformers to 22B* (QK-Norm, 2023): https://arxiv.org/abs/2302.05442
