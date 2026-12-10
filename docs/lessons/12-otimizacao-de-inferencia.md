# Aula 12 — Otimização de inferência

> Módulo 2 — Engenharia de modelos · Anterior: [Aula 11](11-context-window-e-kv-cache.md) · Próxima: [Aula 13 — Fundamentos de Machine Learning](13-fundamentos-de-ml.md)

## 1. Objetivo da aula

- Saber **medir** antes de otimizar: TTFT, tokens/s, memória e concorrência.
- Entender o modelo de desempenho *roofline* e por que a geração é limitada pela banda de memória.
- Conhecer as alavancas: dtype, quantização, threads, batching, decodificação especulativa, compilação e servidores especializados.
- Interpretar a otimização real feita no ALCHAT: de 1,14 para 6,31 tokens/s.

## 2. Pré-requisitos

- Aulas [07](07-quantizacao-e-modelos-pequenos.md), [10](10-carregamento-de-modelos.md) e [11](11-context-window-e-kv-cache.md).

## 3. Explicação teórica

### 3.1 Intensidade aritmética e roofline

Uma operação é limitada por **cálculo** ou por **memória**, dependendo da intensidade aritmética:

$$
I = \frac{\text{operações de ponto flutuante}}{\text{bytes lidos da memória}}
$$

O desempenho máximo atingível é:

$$
\text{desempenho} = \min\big(\text{pico de FLOP/s},\ I \times \text{banda (bytes/s)}\big)
$$

No **decode** com lote 1, cada peso (2 bytes em bf16) é usado em ~2 operações: $I \approx 1$ FLOP/byte. A CPU poderia fazer muito mais operações, mas fica esperando a memória. Por isso:

$$
\text{tokens/s}_{\max} \approx \frac{\text{banda de memória}}{\text{bytes dos pesos}}
$$

No **prefill**, cada peso é reutilizado para todos os $T$ tokens do prompt, então $I \approx T$, e o limite passa a ser o cálculo.

Isso tem uma consequência medida no ALCHAT. Como o prefill é limitado por cálculo, o que importa é **quão rápido a CPU multiplica** naquele formato. O Zen 2 não tem bf16 nativo:

| dtype | Prefill de 692 tokens | Geração com esse contexto |
|---|---|---|
| bf16 | 73,3 s (9 tok/s) | 2,66 tok/s |
| fp32 | 25,9 s (27 tok/s) | 1,79 tok/s |

A mesma troca que ajuda o decode (menos bytes) atrapalha o prefill (conversão extra). No chat com RAG, o tempo até o primeiro token em bf16 foi de 43 a 48 s. Otimizar exige saber **qual fase domina a sua carga**: perguntas curtas → decode → bf16; RAG e históricos longos → prefill → fp32.

### 3.2 A otimização real do ALCHAT

Durante o desenvolvimento, a primeira versão gerava **1,14 tokens/s** e levava **280 s** para o primeiro carregamento. O processo, sempre medindo:

| Passo | Mudança | Resultado medido |
|---|---|---|
| 0 | fp32, pesos em pasta do Windows, threads padrão | 1,14 tok/s; carga de 118–280 s |
| 1 | Pesos para volume Docker nomeado | carga fp32: 10,6 s |
| 2 | fp32 → **bf16** | ~1,7× mais tokens/s; carga 3,6 s |
| 3 | Threads: 4 → **2** (núcleos físicos da VM) | melhor que 4 |
| Final | bf16 + 2 threads + volume | **4,7 a 6,3 tok/s**; carga 3,6 s |

Lições:

1. o maior ganho veio de **onde** os pesos estavam e de **quantos bytes** eles têm, não de mexer no modelo;
2. mais threads pioraram: o gargalo era a memória.

### 3.3 Alavancas de otimização

| Técnica | Atua em | Ganho típico | Custo | No ALCHAT |
|---|---|---|---|---|
| bf16 em vez de fp32 | bytes por peso | ~1,7–2× no decode | ~3× **mais lento** no prefill sem bf16 nativo | **sim** (padrão; fp32 para RAG) |
| Quantização int8/int4 | bytes por peso | 2–4× | qualidade | via Ollama (opcional) |
| Ajuste de threads | contenção | variável | — | **sim** (configurável) |
| Mesclar o LoRA | operações extras | elimina o overhead do adaptador | sem troca a quente | **sim** no chat |
| KV cache | recomputação | enorme | memória | sim (padrão) |
| Batching estático | intensidade $I$ | throughput ×B | latência por usuário | não (um usuário) |
| Continuous batching | ocupação da GPU | throughput muito maior | servidor dedicado | não (vLLM, TGI) |
| Decodificação especulativa | nº de passadas do modelo grande | 1,5–3× | modelo rascunho | não |
| `torch.compile` | overhead do Python, fusão de kernels | 10–30% | compilação lenta | não medido |
| FlashAttention | leituras na atenção | grande em contexto longo | GPU | não (CPU) |

### 3.4 Batching: throughput × latência

Com $B$ requisições no mesmo lote, os pesos são lidos uma vez para $B$ tokens: $I \approx B$. Em GPU, isso multiplica o **throughput**. Mas cada usuário espera mais, e a memória do KV cache cresce $B$ vezes. Servidores como vLLM fazem *continuous batching*: requisições entram e saem do lote a cada passo.

O ALCHAT é monousuário e roda em CPU. Por isso usa **uma geração por vez**, com um lock e timeout: uma segunda requisição recebe `429` com uma mensagem clara, em vez de duas gerações disputando a mesma banda de memória. A decisão está na ADR da arquitetura.

### 3.5 Decodificação especulativa

Um modelo **rascunho** pequeno propõe $k$ tokens; o modelo grande verifica os $k$ numa única passada (como um prefill). Os tokens aceitos saem "de graça". Com taxa de aceitação $\alpha$, o número esperado de tokens por passada do modelo grande é:

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

Não se aplica ao ALCHAT: o 0,6 B já é o menor modelo da família.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Intensidade aritmética | FLOPs por byte lido |
| Roofline | Limite de desempenho = min(cálculo, banda × I) |
| Throughput × latência | Tokens/s do sistema × espera de cada usuário |
| Continuous batching | Lote dinâmico renovado a cada passo |
| Decodificação especulativa | Rascunho + verificação em paralelo |
| TTFT, TPOT | Tempo ao 1º token; tempo por token seguinte |

## 5. Exemplos práticos

O **Painel** do ALCHAT mostra, para cada resposta registrada em `inference_logs`, os tokens/s e a latência (1º token e total) em gráficos. Use-o para comparar configurações: mude uma variável por vez, mande 5 mensagens iguais e compare.

## 6. Diagrama: o roofline do decode em CPU

```mermaid
flowchart LR
  D["Decode lote 1<br/>I ≈ 1 FLOP/byte"] -->|limitado por| B[Banda de memória]
  P["Prefill T tokens<br/>I ≈ T"] -->|limitado por| C[Pico de cálculo]
  B --> O1[bf16 / int4: menos bytes]
  C --> O2[threads, SIMD, compilação]
```

## 7. Exemplo de código

Benchmark mínimo, controlando as variáveis:

```python
import statistics, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def medir(dtype, threads, n=3, novos=64):
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=dtype).eval()
    ids = tok("Explique o que é aprendizado de máquina.", return_tensors="pt")
    tps = []
    with torch.inference_mode():
        model.generate(**ids, max_new_tokens=4)                                   # aquecimento
        for _ in range(n):
            t0 = time.perf_counter()
            out = model.generate(**ids, max_new_tokens=novos, min_new_tokens=novos, do_sample=False)
            tps.append((out.shape[1] - ids.input_ids.shape[1]) / (time.perf_counter() - t0))
    return statistics.median(tps)

for dtype in (torch.bfloat16, torch.float32):
    for threads in (1, 2, 4):
        print(dtype, threads, f"{medir(dtype, threads):.2f} tok/s")
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `torch.set_num_threads(threads)` | Fixa as threads antes da medição |
| aquecimento | A primeira execução paga o mmap e alocações; não entra na conta |
| `min_new_tokens=novos` | Força o mesmo número de tokens em todas as rodadas |
| `do_sample=False` | Elimina a variação de comprimento por sorte |
| `statistics.median` | A mediana é robusta a uma rodada ruim (outro processo usou CPU) |
| Inclui o prefill | Aqui medimos tokens/s ponta a ponta; para separar, use o código da Aula 11 |

## 9. Relação com o ALCHAT

- [backend/app/infrastructure/transformers/provider.py](../../backend/app/infrastructure/transformers/provider.py): dtype e threads configuráveis por `.env`.
- [backend/app/services/inference/manager.py](../../backend/app/services/inference/manager.py): `generation_slot` com lock e `generation_lock_timeout_s`.
- [docs/architecture/ARCHITECTURE.md](../architecture/ARCHITECTURE.md), seção 8: a tabela de desempenho medida.
- Tabela `inference_logs`: cada resposta registra TTFT, latência total, tokens e tokens/s.

## 10. Erros comuns

1. **Otimizar sem medir** ou medir uma vez só.
2. **Medir com outro processo usando CPU.** Aconteceu no ALCHAT: uma verificação rodou durante a 1ª pergunta da avaliação, e isso está registrado no relatório.
3. **Comparar tokens/s de respostas com tamanhos diferentes**: o prefill dilui de forma diferente.
4. **Aplicar técnicas de GPU em CPU** (FlashAttention, batching grande) esperando o mesmo ganho.
5. **Esquecer a latência percebida**: streaming não acelera o modelo, mas melhora a experiência (Aula 25).

## 11. Exercícios práticos

1. Rode o benchmark da seção 7 e monte a tabela dtype × threads da sua máquina.
2. Estime a banda de memória da sua máquina a partir dos tokens/s em bf16 e do tamanho dos pesos.
3. No Painel do ALCHAT, compare a curva de tokens/s antes e depois de mudar `TORCH_NUM_THREADS`.

## 12. Desafio de fixação

Teste `torch.compile(model)` no benchmark e meça o ganho real em CPU, incluindo o tempo de compilação. Escreva uma ADR curta (problema, alternativas, decisão, prós, contras, escalabilidade) recomendando adotar ou não no ALCHAT.

## 13. Perguntas para verificar o aprendizado

1. Por que o decode com lote 1 é limitado pela memória?
2. Qual foi a mudança de maior impacto na otimização real do ALCHAT?
3. Por que mais threads pioraram o desempenho?
4. Por que o ALCHAT não usa batching?
5. Quando a decodificação especulativa ajuda?

## 14. Referências oficiais

- Williams et al., *Roofline: An Insightful Visual Performance Model* (2009): https://doi.org/10.1145/1498765.1498785
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2023): https://arxiv.org/abs/2211.17192
- vLLM: https://docs.vllm.ai
- PyTorch, `torch.compile`: https://pytorch.org/docs/stable/torch.compiler.html
- Hugging Face, otimização de inferência em CPU: https://huggingface.co/docs/transformers/main/en/perf_infer_cpu
