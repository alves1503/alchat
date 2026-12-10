# Treinar o ALCHAT numa GPU na nuvem

O ALCHAT treina em CPU, mas devagar: o experimento `tutor-resumo-r16-4ep` (24 exemplos, 4 épocas, 24 passos) levou **12 minutos** num Ryzen 7 5700U. Com milhares de exemplos ou modelos maiores, a CPU deixa de ser viável. Este tutorial mostra como treinar numa GPU alugada **sem reconstruir a aplicação**: o mesmo pacote `training/alchat_training` roda lá, e o adaptador volta para a sua máquina.

> **Status:** este fluxo foi **preparado, não executado** neste projeto. A máquina de desenvolvimento não tem GPU. O código de GPU (bf16/fp16 automático, QLoRA com bitsandbytes) é o mesmo caminho do trainer usado em CPU, com outras flags. Os scripts `train_lora.py`, `evaluate.py` e `check_compat.py` foram validados em CPU.

## Duas formas de usar a GPU

| Forma | Quando usar | O que muda |
|---|---|---|
| **A. Script avulso** (este tutorial) | Experimentos pontuais, Colab, Kaggle, RunPod | Nada na aplicação. Você copia o adaptador de volta |
| **B. Worker remoto** | GPU ligada por muito tempo | Um worker RQ na máquina da GPU escutando só a fila `training` (veja a nota no fim) |

## A. Script avulso, passo a passo

### 1. Escolha a máquina

Para o Qwen3-0.6B, qualquer GPU NVIDIA com 8 GB ou mais serve: T4 (Colab grátis ou Kaggle), L4 ou A10. QLoRA só compensa a partir de modelos de ~7B.

### 2. Leve só a pasta `training/`

```bash
# na sua máquina
cd allchat
tar czf training.tgz training/alchat_training training/scripts training/configs \
    training/datasets training/evaluations training/requirements*.txt
# envie training.tgz para a máquina remota (scp, upload no Colab, etc.)
```

Não envie `training/adapters` nem `training/checkpoints`. Também não envie `.env` ou outras credenciais: o treino não precisa delas. O Qwen3-0.6B é público e baixa do Hugging Face sem token.

### 3. Instale as dependências

```bash
tar xzf training.tgz && cd training
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-gpu.txt
python scripts/check_compat.py        # precisa terminar com "CUDA disponível: True"
```

`check_compat.py` baixa só o `config.json` e o tokenizer (poucos MB). Ele confirma a arquitetura `qwen3`, os parâmetros do TRL e a máscara de loss: só os tokens da resposta são treinados.

### 4. Treine

```bash
python scripts/train_lora.py --config configs/gpu-lora.yaml \
    --dataset datasets/alchat_tutor_ptbr.jsonl --output adapters/tutor-gpu
```

O log mostra as 9 etapas e uma linha JSON por passo (`loss`, `learning_rate`, `epoch`). No fim, a pasta do adaptador contém:

```
adapters/tutor-gpu/
├── adapter_config.json          # r, alpha, módulos-alvo, modelo base
├── adapter_model.safetensors    # só os pesos LoRA (39 MB medidos para r=16 em 7 módulos)
├── alchat_meta.json             # hiperparâmetros, métricas, hardware, checksum do dataset
└── README.md                    # model card gerado pelo PEFT
```

Os checkpoints intermediários ficam em `checkpoints/`. Eles incluem o estado do otimizador (263 MB medidos no experimento local) e podem ser apagados depois que o adaptador final estiver salvo.

Para QLoRA, troque para `configs/gpu-qlora.yaml`. Isso exige `bitsandbytes`, que já está em `requirements-gpu.txt`.

### 5. (Opcional) Avalie lá mesmo

```bash
python scripts/evaluate.py --adapter adapters/tutor-gpu \
    --prompt-set evaluations/prompt_sets/estilo-alchat.json --out avaliacao.json
```

### 6. Traga o adaptador de volta

Copie a pasta `adapters/tutor-gpu/` para `allchat/training/adapters/tutor-gpu/` na sua máquina. Em seguida, abra **Modelos** e clique em **Procurar adaptadores**, ou chame `POST /api/v1/models/adapters/scan`. O adaptador aparece com a chave `adapter-tutor-gp` e pode ser carregado no chat e comparado na tela **Avaliação**, como qualquer outro.

O modelo original nunca é alterado: o adaptador é aplicado em memória no carregamento.

## Custos e cuidados

- **Desligue a instância** ao terminar; GPU parada continua cobrando.
- **Mesmas versões**: os arquivos `requirements*.txt` fixam as versões testadas. Mudar `transformers`, `peft` ou `trl` pode mudar o formato do adaptador ou o comportamento da máscara de loss.
- **Dados**: envie só datasets que você pode enviar a terceiros. O dataset de exemplo foi escrito para este projeto e não contém dados pessoais.
- **Reprodutibilidade**: o `seed` está no YAML, e `alchat_meta.json` guarda o checksum do dataset. Em GPU, a ordem de operações em ponto flutuante pode variar, então espere números parecidos, mas não idênticos.

## B. Nota sobre o worker remoto

As filas RQ são separadas (`training`, `evaluation`, `ingestion`). Por isso, uma máquina com GPU pode rodar `python -m app.workers.worker` escutando só `training`, apontando para o mesmo Redis e MySQL. Isso exige expor Redis e MySQL na rede **com TLS e senha**, ou usar um túnel/VPN. Por segurança, este projeto não faz isso por padrão: as portas desses serviços não são publicadas fora da rede interna do Docker.
