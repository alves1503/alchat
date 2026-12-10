# Aula 07 — Quantização e Modelos Pequenos

> Módulo 1 — Fundamentos de LLMs · Anterior: [Aula 06](06-inferencia-e-sampling.md) · Próxima: [Aula 08 — Hugging Face](08-hugging-face.md)

## 1. Objetivo da aula

- Entender os formatos numéricos usados em LLMs: fp32, fp16, bf16, int8, int4.
- Entender como a **quantização** reduz memória e por que isso acelera a geração em CPU.
- Ler os números medidos no ALCHAT: bf16 × fp32, e a escolha entre Transformers e Ollama (GGUF).
- Saber o que se perde ao usar um modelo pequeno e quantizado.

## 2. Pré-requisitos

- [Aula 04](04-arquitetura-transformer.md): o modelo tem 596 M parâmetros e a geração é limitada pela memória.

## 3. Explicação teórica

### 3.1 Representação de números reais

Um número em ponto flutuante tem **sinal**, **expoente** (alcance) e **mantissa** (precisão):

| Formato | Bits | Expoente | Mantissa | Alcance aproximado | Uso |
|---|---|---|---|---|---|
| fp32 | 32 | 8 | 23 | $10^{\pm 38}$ | Treino clássico, referência |
| fp16 | 16 | 5 | 10 | $6{,}5 \times 10^{4}$ | GPUs; risco de *overflow* |
| **bf16** | 16 | **8** | 7 | $10^{\pm 38}$ | Mesmo alcance do fp32, menos precisão |
| int8 | 8 | — | — | 256 níveis | Quantização |
| int4 | 4 | — | — | 16 níveis | Quantização agressiva |

O **bf16** mantém o expoente do fp32. Por isso valores muito grandes ou muito pequenos não estouram, e ele virou o padrão para LLMs. Os pesos do Qwen3 são publicados em bf16.

### 3.2 Quantização linear

Mapeia um intervalo de reais em inteiros com uma **escala** $s$ e um **ponto zero** $z$:

$$
q = \operatorname{round}\!\left(\frac{w}{s}\right) + z, \qquad \hat{w} = s\,(q - z)
$$

- $w$ é o peso real; $q$ é o inteiro armazenado; $\hat w$ é o valor reconstruído;
- na forma simétrica, $s = \max|w| / (2^{b-1}-1)$ e $z = 0$, com $b$ o número de bits;
- o erro $|w - \hat w|$ é no máximo $s/2$.

Um único peso muito grande (*outlier*) estica $s$ e destrói a precisão de todos os outros. A solução é quantizar em **blocos** pequenos (32 ou 64 pesos), cada um com sua própria escala. É o que fazem os formatos `Q4_K_M` do llama.cpp/Ollama e o NF4 do QLoRA (Aula 18).

### 3.3 NF4 (QLoRA)

Pesos de redes treinadas têm distribuição aproximadamente normal. O **NormalFloat 4** coloca os 16 níveis nos quantis de uma normal padrão, não em intervalos uniformes. Assim cada nível representa a mesma fração dos pesos, o que é ótimo em termos de informação para dados normais.

### 3.4 Por que menos bits acelera em CPU

Na geração, cada token exige ler **todos** os pesos (Aula 04). Com banda de memória $B$ (bytes/s) e tamanho dos pesos $M$:

$$
\text{tokens/s} \lesssim \frac{B}{M}
$$

Metade dos bytes, até o dobro da velocidade. Medido no ALCHAT (Ryzen 7 5700U, mesmo prompt, 2 threads):

| dtype dos pesos | Memória dos pesos | Tokens/s medido |
|---|---|---|
| fp32 | 2,38 GB | ~2,8 |
| **bf16** | 1,19 GB | **4,7 a 6,3** |

O ganho medido (~1,7×) fica perto da teoria (2×). Mas há um porém que só apareceu com prompts longos: o Ryzen 5700U (Zen 2) **não tem multiplicação bf16 nativa**. Cada peso bf16 é convertido para fp32 antes de multiplicar. Na geração token a token isso quase não pesa, porque a CPU passa a maior parte do tempo esperando a memória. No processamento do prompt (*prefill*), que é limitado por cálculo, a conversão domina:

| dtype | Prefill de 692 tokens (chat com RAG) | Geração com esse contexto |
|---|---|---|
| bf16 | 73,3 s (9 tok/s) | 2,66 tok/s |
| fp32 | 25,9 s (27 tok/s) | 1,79 tok/s |

Conclusão prática: **menos bytes não é sempre mais rápido**. O formato ideal depende do gargalo da etapa e do que a CPU sabe fazer em hardware. O ALCHAT mantém bf16 como padrão (conversas curtas) e documenta `float32` para RAG. CPUs com AVX512-BF16 ou AMX não têm esse problema.

### 3.5 Modelos pequenos: o que se ganha e o que se perde

| Ganha | Perde |
|---|---|
| Roda em notebook, sem GPU | Conhecimento factual (alucina mais) |
| Treina em minutos com LoRA | Raciocínio em várias etapas |
| Latência previsível | Seguir instruções longas e combinadas |
| Privacidade: nada sai da máquina | Robustez em idiomas menos representados |

Modelos pequenos são excelentes para: aprender como tudo funciona, tarefas estreitas (classificar, extrair, reformatar) e **especialização por fine-tuning**, como o formato "Resumo:" do experimento do ALCHAT.

### 3.6 Transformers × Ollama no ALCHAT

| | Transformers (padrão) | Ollama (perfil opcional) |
|---|---|---|
| Formato | safetensors bf16 (1,19 GB de pesos) | GGUF quantizado `qwen3:0.6b` (~520 MB) |
| Acesso aos pesos | Total: treino, LoRA, perplexidade | Nenhum: só geração via HTTP |
| Velocidade em CPU | Medida: 4,7–6,3 tok/s | Tipicamente maior (int4 + llama.cpp); **não medida neste projeto** |
| Por que existe no ALCHAT | Treino e avaliação precisam dos pesos | Mostrar a abstração `ModelProvider` com um segundo backend |

O provedor Ollama foi implementado e coberto por código, mas **não foi executado** nesta máquina por falta de espaço em disco. Para testar: `docker compose --profile ollama up -d`.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Precisão numérica | Bits usados por número |
| bf16 | 16 bits com o expoente do fp32 |
| Quantização | Representar pesos com menos bits via escala |
| Escala por bloco | Uma escala para cada grupo de pesos |
| Outlier | Valor extremo que piora a quantização |
| NF4 | 4 bits com níveis nos quantis da normal |
| GGUF | Formato de arquivo do llama.cpp/Ollama |
| Limite por banda | Velocidade limitada por ler pesos, não por calcular |

## 5. Exemplos práticos

Memória dos pesos do Qwen3-0.6B (596 M parâmetros):

| Formato | Conta | Memória |
|---|---|---|
| fp32 | 596 M × 4 B | 2,38 GB |
| bf16 | 596 M × 2 B | 1,19 GB |
| int8 | 596 M × 1 B + escalas | ~0,6 GB |
| int4 | 596 M × 0,5 B + escalas | ~0,35 GB |

Um modelo de 7 B em int4 (~4 GB) cabe nos 12 GB desta máquina; em bf16 (14 GB), não.

## 6. Diagrama

```mermaid
flowchart LR
  W["Pesos bf16<br/>1,19 GB"] -->|lidos a cada token| C[CPU]
  RAM[(RAM: banda ~ dezenas de GB/s)] --> W
  C --> T["~5 tokens/s"]
  W2["Pesos int4<br/>~0,35 GB"] -.->|menos bytes por token| C
```

## 7. Exemplo de código

Quantização simétrica int8 por blocos, com medida do erro:

```python
import torch

def quantizar(w: torch.Tensor, bits: int = 8, bloco: int = 64):
    w = w.flatten().float()
    pad = (-len(w)) % bloco
    w = torch.cat([w, torch.zeros(pad)]).view(-1, bloco)
    qmax = 2 ** (bits - 1) - 1
    escala = w.abs().amax(dim=1, keepdim=True) / qmax
    q = torch.clamp(torch.round(w / escala), -qmax, qmax).to(torch.int8)
    return q, escala

def reconstruir(q, escala):
    return (q.float() * escala).flatten()

torch.manual_seed(0)
w = torch.randn(4096) * 0.02
w[7] = 1.5                                   # um outlier
for bloco in (4096, 64):
    for bits in (8, 4):
        q, s = quantizar(w, bits, bloco)
        erro = (reconstruir(q, s)[: len(w)] - w).abs().mean()
        print(f"bloco={bloco:<5} bits={bits}  erro médio={erro:.6f}")
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `view(-1, bloco)` | Agrupa os pesos em blocos, cada um com sua escala |
| `qmax = 2**(bits-1)-1` | 127 para int8, 7 para int4 |
| `escala = max|w| / qmax` | Quantização simétrica (seção 3.2) |
| `round(w / escala)` | Arredonda para o inteiro mais próximo |
| `w[7] = 1.5` | Cria um outlier ~75× maior que o desvio típico |
| `bloco=4096` × `64` | Com um bloco único, o outlier arruína a escala de todos os pesos; com blocos de 64, ele afeta só o próprio bloco |

## 9. Relação com o ALCHAT

- `TRANSFORMERS_DTYPE=bfloat16` no [.env.example](../../.env.example), com o motivo medido no comentário.
- O avaliador ([training/alchat_training/eval_runner.py](../../training/alchat_training/eval_runner.py)) usa bf16 para base e adaptador. Comparar dtypes diferentes seria injusto.
- O treino em CPU usa **fp32** ([trainer.py](../../training/alchat_training/trainer.py)): gradientes em bf16 perdem precisão, e o 0.6B cabe em fp32 com folga. É por isso que a perplexidade do treino (11,96) e a da avaliação (12,20) diferem um pouco.
- QLoRA está configurado em `training/configs/gpu-qlora.yaml`, mas não foi executado (exige CUDA).

## 10. Erros comuns

1. **fp16 em CPU ou para treino sem *loss scaling***: overflow e NaN. Prefira bf16.
2. **Comparar velocidade entre formatos** sem fixar threads e prompt.
3. **Achar que int4 é "grátis".** A perplexidade sobe; tarefas exatas (código, matemática) sofrem primeiro.
4. **Contar só os pesos**: o KV cache e as ativações também ocupam RAM (Aula 11).
5. **Quantizar e depois tentar treinar normalmente**: é preciso QLoRA, com pesos congelados quantizados e adaptadores em alta precisão.

## 11. Exercícios práticos

1. Rode o código da seção 7 e explique a diferença de erro entre os blocos.
2. Calcule os tokens/s teóricos de um modelo de 1,19 GB numa RAM de 25 GB/s. Compare com os 4,7–6,3 medidos.
3. Mude `TRANSFORMERS_DTYPE` para `float32`, reinicie o backend e compare tokens/s e memória na tela Modelos.
4. Se tiver espaço, suba o perfil Ollama e compare a velocidade com o mesmo prompt.

## 12. Desafio de fixação

Quantize **de verdade** as camadas `mlp.down_proj` do Qwen3 para int8 por blocos (simulado: quantize e reconstrua em bf16), mantendo o resto intacto. Meça a perplexidade no split de validação do dataset `alchat-tutor-ptbr` com `alchat_training.evaluation.perplexity` antes e depois. Repita com int4. Qual a perda?

## 13. Perguntas para verificar o aprendizado

1. Por que bf16 é preferido a fp16 para LLMs?
2. Escreva a fórmula da quantização simétrica e o erro máximo.
3. Por que blocos pequenos reduzem o problema dos outliers?
4. Por que reduzir bits acelera a geração em CPU?
5. Por que o ALCHAT usa Transformers por padrão, mesmo o Ollama sendo provavelmente mais rápido?
6. Quanta memória ocuparia um modelo de 7 B em bf16 e em int4?
7. Por que o bf16 foi ~3× mais lento que o fp32 no prefill de 692 tokens, mas mais rápido na geração?

## 14. Referências oficiais

- Dettmers et al., *LLM.int8()* (2022): https://arxiv.org/abs/2208.07339
- Dettmers et al., *QLoRA* (NF4, 2023): https://arxiv.org/abs/2305.14314
- Frantar et al., *GPTQ* (2022): https://arxiv.org/abs/2210.17323
- Formato GGUF: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Hugging Face, quantização: https://huggingface.co/docs/transformers/main/en/quantization/overview
- Ollama, `qwen3`: https://ollama.com/library/qwen3
