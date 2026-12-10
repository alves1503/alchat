# Aula 10 — Carregamento e execução de modelos

> Módulo 2 — Engenharia de modelos · Anterior: [Aula 09](09-arquitetura-qwen3.md) · Próxima: [Aula 11 — Context Window e KV Cache](11-context-window-e-kv-cache.md)

## 1. Objetivo da aula

- Entender o que acontece entre `from_pretrained` e o primeiro token.
- Entender **mmap**, `low_cpu_mem_usage`, dtype e threads, e por que o local do arquivo muda tudo.
- Entender a mesclagem de adaptadores LoRA no carregamento.
- Medir memória de forma correta (e não pela RSS).

## 2. Pré-requisitos

- Aulas [07](07-quantizacao-e-modelos-pequenos.md) e [08](08-hugging-face.md).

## 3. Explicação teórica

### 3.1 As etapas do carregamento

1. **Resolver arquivos**: procurar no cache (`HF_HOME`) e baixar o que faltar.
2. **Tokenizer**: ler vocabulário, fusões e template (rápido, poucos MB).
3. **Construir a arquitetura**: com `low_cpu_mem_usage=True`, os módulos são criados no dispositivo *meta* (sem alocar memória), evitando ter **duas** cópias dos pesos ao mesmo tempo: uma aleatória e uma carregada.
4. **Ler os tensores** do safetensors, via mmap.
5. **Converter dtype**, se o pedido for diferente do arquivo. bf16 → bf16 é cópia zero; bf16 → fp32 exige converter 596 M números.
6. **`model.eval()`**: desliga o dropout.

### 3.2 mmap e o "carregamento instantâneo"

Com mmap, o sistema operacional mapeia o arquivo no espaço de endereços do processo. As páginas só são lidas do disco quando acessadas. Consequências:

- `from_pretrained` em bf16 **retorna rápido**, e parte do custo de leitura aparece no primeiro *forward*;
- a **RSS** (memória residente) logo após o carregamento **subestima** o uso real. Medido no ALCHAT: a RSS cresceu só ~0,17 GB, embora os pesos tenham 1,19 GB;
- a métrica correta de memória dos pesos é $\sum_{\text{tensores}} \text{numel} \times \text{element\_size}$, e é a que o ALCHAT mostra.

### 3.3 O local do arquivo importa: medição real

No Windows com Docker Desktop, uma pasta do Windows montada no container (*bind mount*) passa por uma camada de compartilhamento de arquivos (9P/virtiofs) muito mais lenta que um volume nativo da VM Linux. Tempos medidos no ALCHAT para carregar o Qwen3-0.6B:

| Origem dos pesos | dtype | Tempo de carregamento |
|---|---|---|
| Pasta do Windows (`./models` bind mount) | fp32 | **118 s** |
| Volume Docker nomeado | fp32 | 10,6 s |
| Volume Docker nomeado | **bf16** | **3,6 s** |

Por isso o `docker-compose.yml` usa o volume nomeado `models_data` para `/models`. A decisão está documentada no README.

### 3.4 Threads

O PyTorch paraleliza as multiplicações de matriz com OpenMP. Mais threads nem sempre é melhor:

- a geração é limitada pela banda de memória (Aula 12): mais threads disputam o mesmo barramento;
- na VM do Docker, 4 vCPUs correspondem a **2 núcleos físicos** com SMT. Medido: 2 threads foram mais rápidos que 4.

O ALCHAT deixa `TORCH_NUM_THREADS=0` (automático: o PyTorch usa os núcleos físicos) e permite sobrescrever.

### 3.5 Adaptadores: mesclar ou não mesclar

O LoRA (Aula 18) adiciona $\Delta W = \frac{\alpha}{r} B A$ a cada matriz-alvo. Há duas formas de usar:

| | Separado (PeftModel) | Mesclado (`merge_and_unload`) |
|---|---|---|
| Custo por token | Multiplicações extras em cada módulo-alvo | **Igual ao modelo base** |
| Trocar/desligar adaptador | Instantâneo (`disable_adapter()`) | Exige recarregar |
| Uso no ALCHAT | Avaliação: base e adaptador no mesmo processo | Chat |

Medido na avaliação de 2026-12-10: base 4,93 tok/s, adaptador **separado** 3,89 tok/s. No chat, o ALCHAT mescla ($W' = W + \frac{\alpha}{r}BA$) **em memória**, e o arquivo original nunca é alterado.

### 3.6 Carregar sem travar a API

Carregar leva segundos (ou minutos na primeira vez, com o download). O `InferenceManager` carrega numa **thread de fundo** e expõe o estado (`unloaded → loading → loaded | error`) em `GET /models/status`, que a interface consulta periodicamente. Enquanto isso, a API continua respondendo: histórico, datasets e saúde dos serviços.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| mmap | Mapear o arquivo na memória e ler sob demanda |
| Dispositivo meta | Tensores sem dados, só forma e dtype |
| `low_cpu_mem_usage` | Evita a cópia dupla dos pesos no carregamento |
| RSS | Memória residente do processo; enganosa com mmap |
| Bind mount × volume | Pasta do host × armazenamento gerenciado pelo Docker |
| Mesclagem LoRA | Somar $\Delta W$ aos pesos em memória |

## 5. Exemplos práticos

- Na tela **Modelos**, o card do modelo carregado mostra "Pesos em memória: 1,19 GB", o tempo de carregamento e a variação de RSS. A diferença entre os dois números é o efeito do mmap.
- Carregue um adaptador (`adapter-80b2c89a`) e compare o tempo com o do modelo base: a diferença é o custo de ler o adaptador e mesclar.

## 6. Diagrama: estados do InferenceManager

```mermaid
stateDiagram-v2
  [*] --> unloaded
  unloaded --> loading: POST /models/load (202)
  loading --> loaded: thread terminou
  loading --> error: exceção (sem RAM, sem rede)
  loaded --> loading: carregar outro (descarrega antes)
  loaded --> unloaded: POST /models/unload
  error --> loading: tentar de novo
```

## 7. Exemplo de código

```python
import os, time, psutil, torch
from transformers import AutoModelForCausalLM

proc = psutil.Process(os.getpid())
for dtype in (torch.bfloat16, torch.float32):
    rss0, t0 = proc.memory_info().rss, time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=dtype, low_cpu_mem_usage=True)
    t_load = time.perf_counter() - t0
    pesos = sum(p.numel() * p.element_size() for p in model.parameters())
    rss_load = proc.memory_info().rss - rss0
    with torch.inference_mode():
        model(torch.tensor([[151644]]))                # 1º forward: toca todas as páginas
    rss_fwd = proc.memory_info().rss - rss0
    print(f"{dtype}: {t_load:.1f}s  pesos={pesos/1e9:.2f}GB  ΔRSS carga={rss_load/1e9:.2f}GB  após forward={rss_fwd/1e9:.2f}GB")
    del model
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `low_cpu_mem_usage=True` | Arquitetura no dispositivo meta; os pesos vão direto para o lugar certo |
| `p.numel() * p.element_size()` | Bytes exatos de cada tensor (2 em bf16, 4 em fp32) |
| `rss_load` | Em bf16 tende a ser pequeno (mmap); em fp32 é grande (houve conversão e alocação) |
| `model(torch.tensor([[151644]]))` | Um forward com um token já lê todas as camadas e faz a RSS subir |
| `del model` | Libera para a próxima medição. O ALCHAT chama `gc.collect()` no `unload` |

## 9. Relação com o ALCHAT

- [backend/app/infrastructure/transformers/provider.py](../../backend/app/infrastructure/transformers/provider.py), método `load`: threads, dtype, `low_cpu_mem_usage`, mesclagem do adaptador e o cálculo de memória exato (com a explicação no comentário).
- [backend/app/services/inference/manager.py](../../backend/app/services/inference/manager.py): `start_load` em thread, estado e lock.
- [backend/app/services/models/service.py](../../backend/app/services/models/service.py): `spec_for` resolve se o modelo é base ou adaptador e qual caminho carregar.

## 10. Erros comuns

1. **Medir memória pela RSS logo após o carregamento.**
2. **Pesos numa pasta do Windows montada no Docker**: 10× mais lento.
3. **Carregar em fp32 por padrão** sem necessidade.
4. **Mais threads = mais rápido**: não em CPU limitada por banda.
5. **Carregar na thread da requisição HTTP**: o cliente estoura o timeout e o servidor fica preso.
6. **Esquecer `model.eval()`**: o dropout ativo deixa a saída aleatória.

## 11. Exercícios práticos

1. Rode o código da seção 7 e preencha uma tabela com os resultados.
2. Mude `TORCH_NUM_THREADS` para 1, 2 e 4 e meça tokens/s no chat com o mesmo prompt.
3. Carregue o modelo base e depois o adaptador na tela Modelos. Compare tempos e memória.

## 12. Desafio de fixação

Implemente no ALCHAT um "pré-aquecimento" opcional: logo após carregar, o backend faz um forward de 1 token, para que a primeira mensagem do usuário não pague o custo do mmap. Meça o "1º token" da primeira mensagem com e sem o pré-aquecimento.

## 13. Perguntas para verificar o aprendizado

1. O que `low_cpu_mem_usage` evita?
2. Por que a RSS mente logo após carregar pesos em bf16?
3. Por que o bind mount do Windows é lento?
4. Quando usar o adaptador separado e quando mesclado?
5. Por que o ALCHAT carrega o modelo numa thread de fundo?

## 14. Referências oficiais

- `from_pretrained` e carregamento de modelos grandes: https://huggingface.co/docs/transformers/main/en/big_models
- PEFT, `merge_and_unload`: https://huggingface.co/docs/peft/main/en/developer_guides/lora#merge-lora-weights-into-the-base-model
- PyTorch, threads em CPU: https://pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html
- Docker Desktop, desempenho de bind mounts no WSL2: https://docs.docker.com/desktop/features/wsl/best-practices/
