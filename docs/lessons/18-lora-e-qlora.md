# Aula 18 — LoRA e QLoRA

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 17](17-supervised-fine-tuning.md) · Próxima: [Aula 19 — Hiperparâmetros de treinamento](19-hiperparametros.md)

## 1. Objetivo da aula

- Entender a hipótese de **posto baixo** e a matemática do LoRA.
- Calcular exatamente os parâmetros treináveis do adaptador do ALCHAT.
- Entender o papel de $r$, $\alpha$, dropout e módulos-alvo.
- Entender o QLoRA: base em 4 bits (NF4), adaptadores em alta precisão.
- Saber mesclar, trocar e versionar adaptadores sem tocar no modelo original.

## 2. Pré-requisitos

- Aulas [04](04-arquitetura-transformer.md), [07](07-quantizacao-e-modelos-pequenos.md), [14](14-redes-neurais-e-backpropagation.md) e [17](17-supervised-fine-tuning.md).

## 3. Explicação teórica

### 3.1 A ideia

O fine-tuning completo aprende uma atualização $\Delta W$ do mesmo tamanho de $W$. A hipótese do LoRA: para adaptar um modelo pré-treinado a uma tarefa, $\Delta W$ tem **posto intrinsecamente baixo**. Poucas "direções" de mudança bastam. Então parametrizamos:

$$
W' = W + \Delta W = W + \frac{\alpha}{r} B A, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}},\ B \in \mathbb{R}^{d_{\text{out}} \times r},\ r \ll \min(d_{\text{in}}, d_{\text{out}})
$$

- $W$ fica **congelada** (sem gradiente, sem estado do otimizador);
- só $A$ e $B$ são treinadas;
- $r$ é o **posto**; $\alpha$ é um fator de escala;
- o forward vira $\mathbf h = W\mathbf x + \frac{\alpha}{r} B(A\mathbf x)$. Calcular $A\mathbf x$ primeiro custa $O(r(d_{\text{in}} + d_{\text{out}}))$.

### 3.2 Inicialização

$A$ começa aleatória (Kaiming) e $B$ começa com **zeros**. Logo, no passo 0, $BA = 0$ e o modelo é **exatamente** o original: o treino parte do comportamento pré-treinado e se afasta aos poucos.

### 3.3 Por que $\alpha / r$

Sem o fator, aumentar $r$ aumentaria a magnitude inicial das atualizações e exigiria reajustar o lr. Com $\alpha/r$, mudar $r$ mantém a escala aproximadamente constante. Regra prática comum: $\alpha = 2r$ (o ALCHAT usou $r = 16$, $\alpha = 32$, escala 2).

### 3.4 Conta exata do ALCHAT

Por módulo, os parâmetros são $r(d_{\text{in}} + d_{\text{out}})$. Com $r = 16$:

| Módulo | $d_{\text{in}} \to d_{\text{out}}$ | $16 \times (d_{\text{in}} + d_{\text{out}})$ |
|---|---|---|
| q_proj | 1 024 → 2 048 | 49 152 |
| k_proj | 1 024 → 1 024 | 32 768 |
| v_proj | 1 024 → 1 024 | 32 768 |
| o_proj | 2 048 → 1 024 | 49 152 |
| gate_proj | 1 024 → 3 072 | 65 536 |
| up_proj | 1 024 → 3 072 | 65 536 |
| down_proj | 3 072 → 1 024 | 65 536 |
| **Por bloco** | | **360 448** |

$$
28 \times 360\,448 = 10\,092\,544
$$

É **exatamente** o número registrado pelo ALCHAT no log `[6/9] LoRA aplicado: 10,092,544 parâmetros treináveis de 606,142,464 (1.665%)`. Com $r = 8$, metade: 5 046 272, o valor do teste de fumaça.

Em disco: 10,09 M × 4 bytes (fp32) ≈ 40 MB. O adaptador salvo tem 39 MB, contra os ~1,5 GB do modelo.

### 3.5 Dropout e módulos-alvo

- `lora_dropout` aplica dropout na entrada do ramo $A$: regularização contra overfitting.
- **Módulos-alvo**: o artigo original adaptava só Q e V. Trabalhos posteriores (incluindo o QLoRA) mostram que adaptar **todos** os módulos lineares rende mais com o mesmo número de parâmetros. O ALCHAT usa os 7.

### 3.6 QLoRA

1. Base quantizada em **NF4** (4 bits, Aula 07), com **dupla quantização** das escalas.
2. No forward, cada bloco é dequantizado para bf16 na hora do cálculo.
3. Adaptadores LoRA em bf16, treinados normalmente.
4. **Paged optimizers** para picos de memória na GPU.

Resultado: modelos de 7 B treináveis em GPUs de 16 GB, e de 65 B numa única GPU de 48 GB. No 0,6 B a economia é pequena. O ALCHAT **prepara** o QLoRA (`use_qlora`, `training/configs/gpu-qlora.yaml`, `prepare_model_for_kbit_training`), mas bloqueia em CPU com uma mensagem clara: o bitsandbytes exige CUDA. **Não foi executado.**

### 3.7 Mesclar, trocar, versionar

- **Mesclar**: $W' = W + \frac{\alpha}{r}BA$ uma vez, e a inferência fica sem custo extra (Aula 10).
- **Trocar**: o mesmo modelo base com vários adaptadores; cada adaptador tem dezenas de MB.
- **Versionar**: o ALCHAT salva cada adaptador num diretório próprio com `alchat_meta.json` (config, checksum do dataset, métricas, hardware) e o registra em `registered_models` com `base_model_id` apontando para o modelo base.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Posto (rank) | Dimensão do espaço gerado pelas colunas da matriz |
| LoRA | $\Delta W = \frac{\alpha}{r}BA$ com $W$ congelada |
| $r$ | Capacidade do adaptador |
| $\alpha$ | Escala da atualização |
| Módulos-alvo | Camadas que recebem adaptadores |
| QLoRA | LoRA sobre base NF4 |
| Merge | Somar $\Delta W$ aos pesos |

## 5. Exemplos práticos

| Configuração | Parâmetros treináveis | % do modelo |
|---|---|---|
| r = 8, só q e v | 28 × 8 × (3 072 + 2 048) = 1 146 880 | 0,19% |
| r = 8, 7 módulos (fumaça) | 5 046 272 | 0,84% |
| r = 16, 7 módulos (experimento) | 10 092 544 | 1,67% |
| r = 64, 7 módulos | 40 370 176 | 6,8% |

## 6. Diagrama

```mermaid
flowchart LR
  x((x)) --> W["W congelada<br/>(d_out × d_in)"]
  x --> D[dropout] --> A["A (r × d_in)<br/>treinável"] --> B["B (d_out × r)<br/>treinável, inicia em 0"] --> S["× α/r"]
  W --> P((+))
  S --> P
  P --> h((h))
```

## 7. Exemplo de código

```python
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.float32)
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
peft_model = get_peft_model(model, cfg)
peft_model.print_trainable_parameters()

q = peft_model.base_model.model.model.layers[0].self_attn.q_proj
print(q.lora_A["default"].weight.shape, q.lora_B["default"].weight.shape)   # (16, 1024) (2048, 16)
print(float(q.lora_B["default"].weight.abs().max()))                         # 0.0: começa idêntico ao base

x = torch.randn(1, 1024)
with torch.no_grad():
    manual = q.base_layer(x) + (32 / 16) * (x @ q.lora_A["default"].weight.T @ q.lora_B["default"].weight.T)
    print(torch.allclose(q(x), manual, atol=1e-5))
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `LoraConfig(r=16, lora_alpha=32, ...)` | Os mesmos valores do experimento |
| `task_type="CAUSAL_LM"` | Faz o PEFT envolver o modelo corretamente para geração |
| `print_trainable_parameters()` | Deve mostrar 10 092 544 |
| `lora_A ... (16, 1024)`, `lora_B ... (2048, 16)` | As formas da tabela 3.4 para `q_proj` |
| `lora_B.max() == 0` | Inicialização da seção 3.2 |
| `q.base_layer(x) + (α/r)·BAx` | Reproduz manualmente o forward do módulo LoRA. O dropout não atua em modo de inferência, então o resultado coincide |

## 9. Relação com o ALCHAT

- [training/alchat_training/trainer.py](../../training/alchat_training/trainer.py): etapa 6 (`LoraConfig`, `get_peft_model`, QLoRA condicional) e etapa 9 (`save_pretrained` salva só A e B).
- [backend/app/services/models/service.py](../../backend/app/services/models/service.py): `register_adapter` e `scan_adapters` (registra adaptadores copiados de fora, como os treinados em GPU).
- [backend/app/infrastructure/transformers/provider.py](../../backend/app/infrastructure/transformers/provider.py): `merge_and_unload` em memória ao carregar no chat.
- O arquivo do modelo original no cache **nunca é alterado**. Adaptadores ficam em `training/adapters/`.

## 10. Erros comuns

1. **Aumentar $r$ esperando "mais qualidade"**: com poucos dados, só aumenta o overfitting.
2. **lr de fine-tuning completo** (1e-5) no LoRA: aprende quase nada. O LoRA costuma usar 1e-4 a 3e-4.
3. **Carregar um adaptador sobre outro modelo base**: as formas podem até bater, mas o resultado é lixo.
4. **Mesclar sobre pesos quantizados** e salvar: perde precisão.
5. **Esquecer `task_type`**.

## 11. Exercícios práticos

1. Rode o código da seção 7 e confira os números.
2. Calcule os parâmetros para r = 4 só em `q_proj` e `v_proj`.
3. Carregue `adapter-80b2c89a` no chat e compare com o modelo base na mesma pergunta.

## 12. Desafio de fixação

Faça a SVD de $\Delta W = \frac{\alpha}{r}BA$ do `q_proj` da camada 14 do adaptador treinado (carregue `adapter_model.safetensors` com `safetensors.torch.load_file`). Quantos valores singulares concentram 90% da energia? O posto efetivo usado é menor que 16?

## 13. Perguntas para verificar o aprendizado

1. Escreva a fórmula do LoRA e diga o que é treinado.
2. Por que $B$ começa em zero?
3. Derive o número 10 092 544.
4. O que muda no QLoRA e por que ele não roda nesta máquina?
5. Quais as vantagens de mesclar o adaptador para inferência?

## 14. Referências oficiais

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021): https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA* (2023): https://arxiv.org/abs/2305.14314
- PEFT, LoRA: https://huggingface.co/docs/peft/main/en/conceptual_guides/lora
- bitsandbytes: https://huggingface.co/docs/bitsandbytes
- Aghajanyan et al., *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning* (2020): https://arxiv.org/abs/2012.13255
