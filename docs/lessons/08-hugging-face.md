# Aula 08 — Hugging Face e o ecossistema de modelos

> Módulo 2 — Engenharia de modelos · Anterior: [Aula 07](07-quantizacao-e-modelos-pequenos.md) · Próxima: [Aula 09 — Arquitetura do Qwen3 0.6B](09-arquitetura-qwen3.md)

## 1. Objetivo da aula

- Entender o que é o **Hugging Face Hub** e o que existe dentro de um repositório de modelo.
- Conhecer o papel de cada biblioteca usada no ALCHAT: `transformers`, `tokenizers`, `datasets`, `peft`, `trl`, `accelerate`, `safetensors`, `sentence-transformers`.
- Entender o cache local, revisões, licenças e por que fixar versões.

## 2. Pré-requisitos

- Aulas 01–07. Python e `pip`.

## 3. Explicação teórica

### 3.1 O Hub é um conjunto de repositórios Git

Cada modelo no Hub é um repositório Git com LFS (arquivos grandes). O repositório `Qwen/Qwen3-0.6B` contém:

| Arquivo | Conteúdo | Quem usa |
|---|---|---|
| `config.json` | Arquitetura: camadas, cabeças, dimensões, `model_type: qwen3` | `AutoConfig` escolhe a classe Python |
| `model.safetensors` | Os pesos (~1,5 GB em bf16) | `from_pretrained` |
| `generation_config.json` | Parâmetros de geração padrão (temperatura, top-p, top-k, tokens de parada) | `generate()` |
| `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` | Vocabulário, fusões BPE, tokens especiais e o **chat template** (Jinja) | `AutoTokenizer` |
| `README.md` | Cartão do modelo: uso pretendido, limitações, licença, parâmetros recomendados | Pessoas |
| `LICENSE` | Apache-2.0 no caso do Qwen3 | Pessoas e jurídico |

### 3.2 As classes `Auto*`

`AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")`:

1. baixa o `config.json` e lê `model_type`;
2. procura no registro do `transformers` a classe correspondente (`Qwen3ForCausalLM`). Se a versão instalada não conhece `qwen3`, falha. Por isso o ALCHAT exige `transformers >= 4.51` e verifica isso em `check_compat.py`;
3. instancia a arquitetura e carrega os tensores do `safetensors`;
4. aplica o `generation_config.json`.

### 3.3 safetensors × pickle

Formatos antigos (`pytorch_model.bin`) usam *pickle*, que pode **executar código arbitrário** ao ser carregado. Carregar um modelo malicioso era, literalmente, rodar código de um estranho. O `safetensors` guarda só um cabeçalho JSON com nomes, formas e offsets, mais os bytes crus dos tensores:

- não executa código, então é seguro;
- permite **mmap**: o arquivo é mapeado na memória e lido sob demanda, o que torna o carregamento rápido (Aula 10).

O ALCHAT só carrega safetensors. O `register_adapter` aceita adaptadores com `adapter_model.safetensors`.

### 3.4 O ecossistema de bibliotecas

```mermaid
flowchart TB
  HUB[(Hub)] --> TF[transformers<br/>arquiteturas, generate]
  HUB --> TK[tokenizers<br/>BPE em Rust]
  HUB --> DS[datasets<br/>Arrow, map, splits]
  TF --> PEFT[peft<br/>LoRA, adaptadores]
  TF --> TRL[trl<br/>SFTTrainer]
  PEFT --> TRL
  TF --> ACC[accelerate<br/>dispositivos, low_cpu_mem_usage]
  TF --> ST[sentence-transformers<br/>embeddings]
  SAFE[safetensors] --> TF
```

| Biblioteca | Versão fixada no ALCHAT | Para quê |
|---|---|---|
| transformers | 4.52.4 | Modelo, tokenizer, `generate`, streamer |
| peft | 0.15.2 | LoRA: aplicar, salvar, carregar, mesclar |
| trl | 0.18.2 | `SFTTrainer` com `completion_only_loss` |
| datasets | 3.6.0 | `Dataset.from_list` para o treino |
| accelerate | 1.7.0 | Exigido por `low_cpu_mem_usage` e pelo Trainer |
| sentence-transformers | 4.1.0 | Embeddings do RAG |
| safetensors | 0.5.3 | Leitura e escrita de pesos |
| torch | 2.6.0+cpu | Tensores e autograd |

### 3.5 Cache, revisões e reprodutibilidade

- **Cache**: os downloads ficam em `$HF_HOME/hub`. No ALCHAT, `HF_HOME=/models/hf` aponta para o volume Docker `alchat_models_data`. O modelo é baixado uma vez e sobrevive a rebuilds.
- **Revisão**: `from_pretrained(..., revision="<commit>")` fixa uma versão exata do repositório. Sem isso, um *push* novo do autor muda o que você baixa.
- **Versões de biblioteca**: uma mudança de versão do TRL pode mudar nomes de parâmetros e o comportamento da máscara de loss. Verificamos isso: `assistant_only_loss` **não existe** no TRL 0.18.2, mas `completion_only_loss` existe. O ALCHAT fixa todas as versões em `requirements.txt` e checa em tempo de execução.

### 3.6 Licenças

| Artefato | Licença | Implicação |
|---|---|---|
| Qwen3-0.6B | Apache-2.0 | Uso comercial e modificação permitidos, mantendo o aviso de licença |
| paraphrase-multilingual-MiniLM-L12-v2 | Apache-2.0 | Idem |
| Dataset `alchat_tutor_ptbr` | Escrito para o projeto | Sem dados de terceiros nem pessoais |
| Adaptadores gerados | Derivados do Qwen3 | Herdam as obrigações da Apache-2.0 do modelo base |

Leia sempre o cartão e a licença **antes** de usar um modelo: muitos têm licenças restritivas (uso não comercial, limite de usuários, proibições de uso).

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Hub | Repositórios Git+LFS de modelos, datasets e Spaces |
| Cartão do modelo | README com uso, limitações e licença |
| `Auto*` | Fábricas que escolhem a classe pelo `config.json` |
| safetensors | Formato seguro e mapeável de tensores |
| `HF_HOME` | Diretório de cache |
| Revisão | Commit específico de um repositório |
| Chat template | Template Jinja no `tokenizer_config.json` |

## 5. Exemplos práticos

```bash
# dentro do container
ls /models/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/*/
python -c "from huggingface_hub import scan_cache_dir; print(scan_cache_dir().size_on_disk_str)"
```

## 6. Diagrama: do Hub ao ALCHAT

```mermaid
sequenceDiagram
  participant UI as Tela Modelos
  participant API as POST /models/load
  participant M as InferenceManager
  participant P as TransformersProvider
  participant C as /models/hf (volume)
  participant H as huggingface.co
  UI->>API: Carregar qwen3-0.6b
  API->>M: start_load (thread)
  M->>P: load("Qwen/Qwen3-0.6B")
  P->>C: existe no cache?
  alt primeira vez
    C->>H: baixar config, tokenizer, safetensors
  end
  P-->>M: LoadedModelInfo (memória, dtype, camadas)
  UI->>API: GET /models/status (polling)
```

## 7. Exemplo de código

```python
from huggingface_hub import hf_hub_download, model_info
import json

info = model_info("Qwen/Qwen3-0.6B")
print(info.sha, info.card_data.get("license"))
for s in info.siblings:
    print(s.rfilename)

cfg_path = hf_hub_download("Qwen/Qwen3-0.6B", "config.json")
cfg = json.load(open(cfg_path))
print(cfg["model_type"], cfg["num_hidden_layers"], cfg["head_dim"])

gen_path = hf_hub_download("Qwen/Qwen3-0.6B", "generation_config.json")
print(json.load(open(gen_path)))
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `model_info(...)` | Metadados do repositório sem baixar arquivos |
| `info.sha` | Commit atual: use em `revision=` para fixar |
| `card_data.get("license")` | Licença declarada no cartão |
| `siblings` | Lista de arquivos do repositório |
| `hf_hub_download(repo, arquivo)` | Baixa **um** arquivo para o cache e devolve o caminho local |
| `cfg["head_dim"]` | 128, o detalhe da Aula 04 |
| `generation_config.json` | Mostra os padrões de amostragem que o ALCHAT neutraliza no modo greedy |

## 9. Relação com o ALCHAT

- [backend/requirements.txt](../../backend/requirements.txt) fixa todas as versões.
- [training/scripts/check_compat.py](../../training/scripts/check_compat.py) baixa só `config.json` e o tokenizer, e confirma a compatibilidade antes de qualquer treino.
- [docker-compose.yml](../../docker-compose.yml): o volume `models_data:/models`, com `HF_HOME=/models/hf`.
- Ao tentar baixar o modelo de embeddings sem rede, o ALCHAT registrou uma falha de DNS transitória e seguiu com a cópia do cache. É o comportamento esperado do `huggingface_hub`.

## 10. Erros comuns

1. **`KeyError: 'qwen3'`**: versão antiga do `transformers`.
2. **Baixar `pytorch_model.bin` de fontes desconhecidas**: risco de execução de código.
3. **Cache dentro do container sem volume**: rebaixa tudo a cada rebuild.
4. **Ignorar a licença** de modelos derivados.
5. **Não fixar revisão nem versões**: o experimento de hoje não se reproduz amanhã.

## 11. Exercícios práticos

1. Rode o código da seção 7 e anote o `sha` atual do Qwen3-0.6B.
2. Abra o `tokenizer_config.json` e encontre o trecho do template que trata `enable_thinking`.
3. Liste o conteúdo do cache no container e calcule quanto cada modelo ocupa.
4. Escolha 3 modelos pequenos no Hub e compare as licenças.

## 12. Desafio de fixação

A tabela `registered_models` já tem a coluna `revision`, mas o `TransformersProvider.load` ainda não a usa. Faça o repasse (`from_pretrained(..., revision=...)` para tokenizer e modelo), exiba a revisão na tela Modelos e escreva um teste que confirme que a revisão chega ao provedor.

## 13. Perguntas para verificar o aprendizado

1. Que arquivos compõem um repositório de modelo e para que serve cada um?
2. Por que safetensors é mais seguro que pickle?
3. Como `AutoModelForCausalLM` sabe qual classe instanciar?
4. Para que serve `HF_HOME` e onde ele aponta no ALCHAT?
5. Que diferença de API do TRL o ALCHAT precisou verificar?
6. Quais obrigações a Apache-2.0 impõe a um adaptador treinado sobre o Qwen3?

## 14. Referências oficiais

- Hub: https://huggingface.co/docs/hub
- Transformers: https://huggingface.co/docs/transformers
- safetensors: https://huggingface.co/docs/safetensors
- PEFT: https://huggingface.co/docs/peft · TRL: https://huggingface.co/docs/trl
- Cache: https://huggingface.co/docs/huggingface_hub/guides/manage-cache
- Licença Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0
