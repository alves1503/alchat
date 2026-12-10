# Aula 16 — Datasets e preparação dos dados

> Módulo 3 — Machine Learning e treinamento · Anterior: [Aula 15](15-loss-e-gradient-descent.md) · Próxima: [Aula 17 — Supervised Fine-Tuning](17-supervised-fine-tuning.md)

## 1. Objetivo da aula

- Entender o formato de dados de conversa para SFT e por que cada regra de validação existe.
- Saber escrever, importar, validar, versionar e dividir um dataset no ALCHAT.
- Entender qualidade × quantidade, diversidade, vazamento e cuidados legais e de privacidade.

## 2. Pré-requisitos

- Aulas [02](02-tokens-e-tokenizers.md) e [13](13-fundamentos-de-ml.md).

## 3. Explicação teórica

### 3.1 O formato de mensagens

Cada exemplo é uma conversa, no mesmo formato que o chat template espera:

```json
{"messages": [
  {"role": "system", "content": "Você é o tutor do ALCHAT. Responda em português, em até três frases, e termine sempre com uma linha 'Resumo:' de no máximo dez palavras."},
  {"role": "user", "content": "O que é uma LLM?"},
  {"role": "assistant", "content": "Uma LLM (Large Language Model) é uma rede neural treinada em grandes volumes de texto para prever o próximo token. ...\nResumo: modelo que prevê o próximo token em textos."}
]}
```

O JSONL (um JSON por linha) permite processar arquivos grandes linha a linha e localizar erros pelo número da linha.

### 3.2 Regras de validação e por quê

| Regra (em [data.py](../../training/alchat_training/data.py)) | Motivo |
|---|---|
| Papéis só `system`, `user`, `assistant` | O template do Qwen3 serializa esses papéis |
| `system` só na primeira posição | É assim que o template e o modelo foram treinados |
| Pelo menos uma resposta `assistant` | A loss é calculada só nela; sem ela o exemplo não ensina nada |
| Termina em `assistant` | Um `user` no fim é uma pergunta sem resposta: desperdício |
| Começa com `user`, e `user`/`assistant` alternam | O modelo aprende o padrão que verá no chat |
| Conteúdo não vazio e ≤ 20 000 caracteres | Vazios são ruído; gigantes seriam truncados |
| Sem campos extras | Evita supor suporte a coisas que o pipeline ignora (por exemplo `tool_calls`) |

A validação **nunca lança exceção**: devolve a lista de erros por exemplo. A interface mostra os erros por linha, e o exemplo fica marcado como inválido até ser corrigido.

### 3.3 Qualidade, quantidade e diversidade

Para ensinar **formato e estilo**, dezenas a centenas de exemplos de alta qualidade funcionam (o experimento do ALCHAT: 24 de treino). Para ensinar **conhecimento**, fine-tuning é ineficiente e arriscado; prefira RAG (Aula 29).

| Dimensão | Por que importa |
|---|---|
| Correção | O modelo imita **tudo**, inclusive erros. No experimento, respostas de treino curtas demais podem ter incentivado simplificações erradas |
| Consistência | Formatos conflitantes confundem o modelo |
| Diversidade | Perguntas variadas evitam que o modelo decore frases |
| Cobertura | Casos difíceis e fronteiras (perguntas fora do escopo, ambíguas) |
| Tamanho das respostas | Define o comprimento que o modelo vai produzir |

### 3.4 Divisão e versionamento

O ALCHAT trata uma **versão** como um artefato imutável:

1. revalida todos os exemplos no momento do congelamento, porque as regras podem ter mudado desde a importação;
2. embaralha com semente fixa e separa a validação (`validation_ratio` entre 0 e 0,5, com pelo menos 1 exemplo);
3. grava `train.jsonl` e `validation.jsonl` em `storage/datasets/<id>/v<N>/`;
4. calcula um **checksum SHA-256** do conteúdo e o registra no banco e no `alchat_meta.json` do adaptador.

Assim, um adaptador sempre aponta para os dados **exatos** com que foi treinado, mesmo que o dataset seja editado depois.

### 3.5 Vazamento de dados

Se a validação contém exemplos muito parecidos com os de treino, a loss de validação mede memorização, não generalização. No ALCHAT, o conjunto de avaliação `estilo-alchat` usa perguntas que **não estão** no dataset, justamente para medir generalização do formato.

### 3.6 Privacidade e licença

- Nunca use dados pessoais ou sensíveis em datasets de demonstração. O `alchat_tutor_ptbr.jsonl` foi escrito para o projeto e não contém nenhum.
- Modelos podem **memorizar e regurgitar** dados de treino, inclusive com poucos exemplos e muitas épocas.
- Respeite as licenças de datasets de terceiros: muitos proíbem uso comercial ou exigem atribuição.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| JSONL | Um objeto JSON por linha |
| Formato de mensagens | Lista de `{role, content}` |
| Versão de dataset | Divisão congelada + checksum |
| Checksum | Impressão digital do conteúdo (SHA-256) |
| Vazamento | Informação do conjunto de avaliação presente no treino |
| Fertilidade de tokens | Impacta o `max_seq_length` necessário |

## 5. Exemplos práticos

Estatísticas reais da versão 1 do `alchat-tutor-ptbr` após a tokenização:

| | Exemplos | Tokens totais | Tokens treináveis | Maior exemplo | Truncados |
|---|---|---|---|---|---|
| Treino | 24 | 2 860 | 1 292 (45%) | 132 | 0 |
| Validação | 6 | 706 | 308 | 127 | 0 |

Mais da metade dos tokens é system prompt e pergunta, que **não** entram na loss. Com `max_seq_length = 256`, nada foi truncado: o valor foi escolhido olhando o maior exemplo (132).

## 6. Diagrama: ciclo de vida de um dataset no ALCHAT

```mermaid
flowchart LR
  F[Arquivo JSON/JSONL] -->|POST /datasets/{id}/import| R[(dataset_records<br/>válido / inválido + erros)]
  U[Edição na interface] --> R
  R -->|POST /datasets/{id}/versions| V[(dataset_versions<br/>v1, v2...)]
  V --> J[train.jsonl + validation.jsonl + checksum]
  J --> T[Job de treino]
  T --> A[adaptador + alchat_meta.json com o checksum]
```

## 7. Exemplo de código

```python
import json
from pathlib import Path
from alchat_training.data import parse_records, validate_example, split_train_validation, checksum_records

raw = Path("training/datasets/alchat_tutor_ptbr.jsonl").read_text(encoding="utf-8")
records = parse_records(raw, "alchat_tutor_ptbr.jsonl")

ruim = {"messages": [{"role": "user", "content": "Oi"}, {"role": "user", "content": "?"}]}
print(validate_example(ruim))

validos = [r for r in records if not validate_example(r)]
train, val = split_train_validation(validos, 0.2, seed=42)
print(len(train), len(val), checksum_records(train + val)[:8])
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `parse_records(raw, nome)` | Aceita JSON (lista) ou JSONL, com mensagens de erro que citam a linha |
| `validate_example(ruim)` | Devolve: sem resposta do assistant, termina em user, papéis não alternam |
| `split_train_validation(..., 0.2, seed=42)` | 24 / 6, igual à versão 1 do ALCHAT |
| `checksum_records(...)[:8]` | Deve coincidir com o checksum `7d34ee77…` da versão 1 |

Rode a partir da pasta `training/` com o pacote no `PYTHONPATH`, ou dentro do container do backend.

## 9. Relação com o ALCHAT

- [training/alchat_training/data.py](../../training/alchat_training/data.py): formato, validação, divisão e checksum. É código puro, sem FastAPI, e pode ser usado no worker, nos scripts e nos testes.
- [backend/app/services/datasets/service.py](../../backend/app/services/datasets/service.py): importação (com limite de tamanho), edição, versionamento.
- Tela **Datasets**: importar, ver e editar exemplos, ver erros por exemplo e criar versões.
- [training/datasets/README.md](../../training/datasets/README.md): origem e licença do dataset de exemplo.

## 10. Erros comuns

1. **Treinar no dataset "vivo"** sem versão: impossível reproduzir.
2. **Respostas de treino com erros factuais**: o modelo aprende os erros.
3. **Um único formato de pergunta**: o modelo não generaliza.
4. **Ignorar o truncamento**: a resposta cortada pode sumir da loss (o ALCHAT descarta e reporta `dropped_no_target`).
5. **Dados pessoais "só para testar"**.

## 11. Exercícios práticos

1. Rode o código da seção 7 e confira o checksum.
2. Crie 5 exemplos inválidos, um para cada regra, importe-os na tela Datasets e leia os erros.
3. Escreva 10 exemplos novos no estilo do dataset (perguntas diferentes) e crie uma versão 2.

## 12. Desafio de fixação

Implemente uma checagem de **quase-duplicatas** entre treino e validação: similaridade de cosseno dos embeddings das perguntas acima de 0,9, usando o `EmbeddingService`. Exiba um aviso na criação da versão.

## 13. Perguntas para verificar o aprendizado

1. Por que o exemplo precisa terminar com uma resposta do assistant?
2. O que uma versão de dataset garante que um dataset editável não garante?
3. Por que só 45% dos tokens foram treináveis?
4. O que é vazamento e como o `estilo-alchat` o evita?
5. Por que fine-tuning é ruim para ensinar conhecimento novo?

## 14. Referências oficiais

- Zhou et al., *LIMA: Less Is More for Alignment* (2023): https://arxiv.org/abs/2305.11206
- Hugging Face Datasets: https://huggingface.co/docs/datasets
- TRL, formatos de dataset: https://huggingface.co/docs/trl/main/en/dataset_formats
- Carlini et al., *Extracting Training Data from LLMs* (2021): https://arxiv.org/abs/2012.07805
- JSON Lines: https://jsonlines.org
