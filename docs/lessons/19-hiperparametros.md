# Aula 19 — Hiperparâmetros de treinamento

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 18](18-lora-e-qlora.md) · Próxima: [Aula 20 — Overfitting e Generalização](20-overfitting-e-generalizacao.md)

## 1. Objetivo da aula

- Conhecer cada hiperparâmetro exposto na tela Treino do ALCHAT: o que faz, faixa típica e efeito colateral.
- Entender as interações entre eles: lr × batch, $r$ × $\alpha$, épocas × tamanho do dataset.
- Saber planejar uma busca de hiperparâmetros com orçamento de CPU.

## 2. Pré-requisitos

- Aulas [15](15-loss-e-gradient-descent.md) e [18](18-lora-e-qlora.md).

## 3. Explicação teórica

### 3.1 Tabela de referência

As explicações abaixo são as mesmas exibidas na interface. A fonte única é `HYPERPARAMETER_DOCS` em [config.py](../../training/alchat_training/config.py), servida por `GET /api/v1/training/hyperparameters`.

| Hiperparâmetro | Padrão | Experimento | Faixa típica (LoRA) | Efeito ao aumentar |
|---|---|---|---|---|
| `learning_rate` | 2e-4 | 3e-4 | 5e-5 – 3e-4 | Aprende mais rápido; acima disso oscila ou diverge |
| `batch_size` | 1 | 1 | 1–2 em CPU | Mais memória de ativações |
| `gradient_accumulation_steps` | 8 | 4 | 4–32 | Batch efetivo maior, gradiente menos ruidoso, menos passos |
| `epochs` | 3 | 4 | 1–3 em datasets pequenos | Mais ajuste; overfitting |
| `max_seq_length` | 512 | 256 | ≥ maior exemplo | Memória e tempo ~quadráticos |
| `lora_r` | 8 | 16 | 4–64 | Mais capacidade e parâmetros |
| `lora_alpha` | 16 | 32 | ≈ 2r | Atualização maior: lr efetivo maior |
| `lora_dropout` | 0,05 | 0,05 | 0–0,1 | Mais regularização |
| `weight_decay` | 0 | 0 | 0–0,01 | Pesos LoRA menores |
| `warmup_ratio` | 0,05 | 0,1 | 0,03–0,1 | Início mais suave |
| `lr_scheduler` | cosine | cosine | cosine/linear | — |
| `seed` | 42 | 42 | — | Reprodutibilidade |
| `gradient_checkpointing` | não | não | — | −memória, ~+30% de tempo |
| `use_qlora` | não | não | só GPU | Base em 4 bits |
| `max_steps` | −1 | −1 | — | >0 corta o treino (testes) |

### 3.2 Número de passos

$$
\text{passos} = \left\lceil \frac{N_{\text{treino}}}{\text{batch\_size} \times \text{grad\_accum}} \right\rceil \times \text{épocas}
$$

Experimento: $\lceil 24 / 4 \rceil \times 4 = 24$ passos. Cada passo levou ~30 s em CPU (12 min / 24).

### 3.3 Interações importantes

1. **lr × batch efetivo.** Batches maiores dão gradientes menos ruidosos e toleram lr maior. Uma heurística é a regra da raiz: ao multiplicar o batch por $k$, multiplique o lr por $\sqrt{k}$. É um ponto de partida, não uma lei.
2. **$\alpha/r$ × lr.** A atualização efetiva escala com $\eta \cdot \alpha / r$. Dobrar $\alpha$ é como dobrar o lr do adaptador.
3. **Épocas × tamanho do dataset.** O número de vezes que o modelo vê **cada** exemplo é o que leva à memorização. Com 24 exemplos, 4 épocas = 4 exposições, e isso já bastou para o overfitting.
4. **max_seq_length × dados.** Escolha olhando o maior exemplo (as estatísticas da etapa 4 mostram `max_tokens` e `truncated`). Margem demais desperdiça memória; de menos, trunca respostas.

### 3.4 Busca com orçamento de CPU

Cada execução completa custa ~12 minutos. Estratégia sugerida:

1. **Fumaça** (`max_steps: 3`, ~1 min): o pipeline funciona?
2. **Um eixo por vez**, começando pelo de maior impacto: lr → épocas → r.
3. **Comparar na tela Treino** com "Comparar experimentos" (as curvas de loss lado a lado) e depois na tela Avaliação.
4. Para buscas maiores, use GPU na nuvem ([tutorial](../tutorials/treino-gpu-nuvem.md)).

A busca aleatória costuma superar a busca em grade com o mesmo orçamento (Bergstra & Bengio): poucos hiperparâmetros importam muito, e a grade desperdiça tentativas nos que não importam.

### 3.5 Lendo o experimento real

| Escolha | Avaliação a posteriori |
|---|---|
| lr 3e-4 | Topo da faixa; aprendeu rápido o formato |
| 4 épocas | **Demais**: mínimo de validação na época 2 |
| r = 16 | Capacidade de sobra para formato; r = 8 provavelmente bastaria |
| max_seq_length 256 | Correto: maior exemplo com 132, nada truncado |
| warmup 0,1 | ~3 passos de warmup em 24; razoável |

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Hiperparâmetro | Configuração fixa durante o treino |
| Batch efetivo | batch × acumulação |
| Passos totais | Atualizações do otimizador |
| Busca aleatória | Amostrar combinações em vez de uma grade |
| Ablação | Mudar uma variável e manter o resto |

## 5. Exemplos práticos

Três configurações para o dataset do ALCHAT, por objetivo:

| Objetivo | Configuração |
|---|---|
| Testar o pipeline | `cpu-smoke.yaml`: r 8, 3 passos |
| Formato com pouco overfitting | r 8, α 16, lr 2e-4, 2 épocas, acumulação 4 |
| Reproduzir o experimento | `cpu-tutor.yaml` |

## 6. Diagrama: o que cada hiperparâmetro controla

```mermaid
flowchart TB
  subgraph Quanto muda
    LR[learning_rate] --- AL[lora_alpha / r]
  end
  subgraph Quanto pode mudar
    R[lora_r] --- TM[target_modules]
  end
  subgraph Quantas vezes
    EP[epochs] --- GA[grad accumulation] --- BS[batch_size]
  end
  subgraph Freios
    DO[lora_dropout] --- WD[weight_decay] --- WU[warmup]
  end
```

## 7. Exemplo de código

Criar um job pela API com hiperparâmetros explícitos (a chave fica no `.env`; nunca a cole em scripts versionados):

```python
import os, httpx

API = "http://localhost:8000/api/v1"
headers = {"X-API-Key": os.environ["ADMIN_API_KEY"]}

docs = httpx.get(f"{API}/training/hyperparameters").json()
print(docs["epochs"]["help"])

job = httpx.post(f"{API}/training/jobs", headers=headers, json={
    "name": "tutor-r8-2ep",
    "dataset_version_id": 1,
    "notes": "Menos épocas para reduzir o overfitting",
    "hyperparameters": {"epochs": 2, "lora_r": 8, "lora_alpha": 16, "learning_rate": 2e-4,
                        "gradient_accumulation_steps": 4, "max_seq_length": 256},
}).json()
print(job["id"], job["status"])
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `os.environ["ADMIN_API_KEY"]` | A chave vem do ambiente; endpoints de treino exigem `X-API-Key` |
| `GET /training/hyperparameters` | Público: as mesmas explicações da interface |
| `hyperparameters: {...}` | Valores omitidos usam os padrões de `TrainConfig`. Chaves desconhecidas são rejeitadas com 422 |
| resposta `queued` | O job foi gravado no banco **e depois** enfileirado no Redis. O worker o pegará |

## 9. Relação com o ALCHAT

- [training/alchat_training/config.py](../../training/alchat_training/config.py): `TrainConfig.validate()` recusa valores fora das faixas; `from_dict` recusa chaves desconhecidas.
- [backend/app/services/training/service.py](../../backend/app/services/training/service.py): só um job ativo por vez (a CPU não comporta dois).
- Tela Treino: formulário gerado a partir de `HYPERPARAMETER_DOCS`, com a explicação de cada campo.
- `training/configs/*.yaml`: as mesmas chaves para os scripts de linha de comando.

## 10. Erros comuns

1. **Mudar vários hiperparâmetros ao mesmo tempo** e não saber o que causou a mudança.
2. **Escolher pela loss de treino.**
3. **Copiar hiperparâmetros de um artigo com 100 mil exemplos** para um dataset de 30.
4. **Esquecer a seed** ao comparar.
5. **max_seq_length enorme "por garantia"**.

## 11. Exercícios práticos

1. Calcule os passos para 100 exemplos, batch 2, acumulação 8, 3 épocas.
2. Rode a configuração "formato com pouco overfitting" da seção 5 e compare a curva com o experimento original na tela Treino.
3. Para o mesmo job, compare a ajuda da interface de cada campo com esta aula.

## 12. Desafio de fixação

Faça uma busca aleatória de 4 execuções com `max_steps` = 12 (lr em [1e-4, 3e-4] log-uniforme, r ∈ {4, 8, 16}, épocas fixas pelo max_steps), escolha a melhor pela loss de validação e depois avalie **só a vencedora** com `estilo-alchat`. Explique por que avaliar todas no conjunto de teste seria um erro.

## 13. Perguntas para verificar o aprendizado

1. Como se calcula o número de passos?
2. Como $\alpha$ e $r$ interagem com o lr?
3. Por que a busca aleatória é eficiente?
4. Qual hiperparâmetro do experimento foi claramente excessivo, segundo os dados?
5. Por que o ALCHAT aceita só um job de treino ativo?

## 14. Referências oficiais

- Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization* (2012): https://jmlr.org/papers/v13/bergstra12a.html
- Smith, *A disciplined approach to neural network hyper-parameters* (2018): https://arxiv.org/abs/1803.09820
- Transformers, `TrainingArguments`: https://huggingface.co/docs/transformers/main/en/main_classes/trainer#transformers.TrainingArguments
- PEFT, `LoraConfig`: https://huggingface.co/docs/peft/main/en/package_reference/lora
