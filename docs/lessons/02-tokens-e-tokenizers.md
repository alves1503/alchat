# Aula 02 — Tokens, Tokenizers e Vocabulário

> Módulo 1 — Fundamentos de LLMs · Anterior: [Aula 01](01-o-que-e-uma-llm.md) · Próxima: [Aula 03 — Embeddings](03-embeddings.md)

## 1. Objetivo da aula

- Entender por que modelos não leem caracteres nem palavras, e sim **tokens**.
- Saber como o algoritmo **BPE** (*Byte Pair Encoding*) constrói um vocabulário.
- Medir o custo real de tokens em português no tokenizer do Qwen3.
- Reconhecer **tokens especiais** e o papel deles no *chat template*.
- Entender por que a contagem de tokens governa custo, latência e janela de contexto.

## 2. Pré-requisitos

- [Aula 01](01-o-que-e-uma-llm.md): o modelo prevê o próximo **token**.
- Noção de Unicode e UTF-8: um caractere pode ocupar de 1 a 4 bytes.

## 3. Explicação teórica

### 3.1 O problema: transformar texto em números

Redes neurais operam sobre números. Precisamos de uma função que leve texto a uma sequência de inteiros (IDs) e volte:

$$
\text{encode}: \text{texto} \rightarrow (i_1, i_2, \dots, i_T), \quad i_t \in \{0, \dots, |V|-1\}
$$
$$
\text{decode}: (i_1, \dots, i_T) \rightarrow \text{texto}
$$

Existem três escolhas óbvias de unidade, cada uma com um problema:

| Unidade | Vocabulário | Problema |
|---|---|---|
| Caractere | ~100 a 150 mil símbolos Unicode (ou 256 bytes) | Sequências muito longas: o custo da atenção cresce com $T^2$ (Aula 05) |
| Palavra | Milhões (flexões, nomes, erros de digitação) | Palavras fora do vocabulário (*OOV*) viram `<unk>` e a informação se perde |
| **Subpalavra** | Dezenas de milhares | Equilíbrio: palavras comuns são 1 token, palavras raras se decompõem em pedaços conhecidos |

Os LLMs modernos usam **subpalavras**, quase sempre via BPE em nível de **bytes**.

### 3.2 O algoritmo BPE

O BPE começa com um vocabulário mínimo e **funde** repetidamente o par adjacente mais frequente num corpus de treino:

1. Vocabulário inicial: os 256 bytes possíveis. Qualquer texto é representável, então não existe `<unk>`.
2. Conte todos os pares adjacentes de símbolos no corpus.
3. Crie um novo símbolo para o par mais frequente (por exemplo, `"e" + "s"` → `"es"`) e registre a **regra de fusão**.
4. Substitua o par no corpus inteiro e volte ao passo 2.
5. Pare ao atingir o tamanho de vocabulário desejado.

Para **codificar** um texto novo, aplicam-se as regras de fusão na ordem em que foram aprendidas. Uma consequência importante: **o tokenizer reflete o corpus em que foi treinado**. Idiomas, domínios e formatações frequentes no corpus ganham tokens longos; o resto se fragmenta.

```mermaid
flowchart LR
  A["t o k e n i z a ç ã o<br/>(bytes)"] -->|"fusão: t+o"| B["to k e n ..."]
  B -->|"fusão: to+k"| C["tok e n ..."]
  C -->|"… muitas fusões"| D["token | ização"]
```

### 3.3 Medindo no tokenizer do Qwen3

Os números abaixo foram medidos no container do ALCHAT com `AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")`:

| Texto | Caracteres | Tokens | Divisão |
|---|---|---|---|
| `Hello, world!` | 13 | 4 | `Hello` `,` ` world` `!` |
| `Olá, mundo!` | 11 | 5 | `Ol` `á` `,` ` mundo` `!` |
| `tokenização` | 11 | 2 | `token` `ização` |
| `inconstitucionalissimamente` | 27 | 8 | `in` `const` `it` `uc` `ional` `iss` `im` `amente` |
| `2025 + 1 = 2026` | 15 | 13 | **cada dígito é um token** |
| `🙂` | 1 | 1 | um token para os 4 bytes UTF-8 |

E duas frases equivalentes:

- *"O ALCHAT é um laboratório local de engenharia de IA para estudar modelos de linguagem."* → **22 tokens**
- *"ALCHAT is a local AI engineering lab for studying language models."* → **13 tokens**

Em português, o mesmo conteúdo custou **~1,7× mais tokens** neste exemplo. Isso afeta diretamente três coisas no ALCHAT:

1. **Velocidade**: a 5 tokens/s, 70% a mais de tokens é 70% a mais de espera.
2. **Janela de contexto**: cabe menos conversa (Aula 11).
3. **Treino**: o `max_seq_length` limita tokens, não caracteres (Aula 19).

A separação de dígitos é uma decisão de design do Qwen: torna a representação de números consistente (todo número é uma sequência de dígitos), o que ajuda em aritmética, ao custo de sequências mais longas.

### 3.4 O "Ġ" e o "Ċ": BPE em nível de bytes

Na saída crua do tokenizer você verá símbolos como `Ġmundo` e `):Ċ`. É a convenção do BPE de bytes herdada do GPT-2: cada byte é mapeado para um caractere imprimível. `Ġ` representa o **espaço** e `Ċ` a **quebra de linha**. Por isso `" mundo"` (com espaço antes) e `"mundo"` são **tokens diferentes**: o espaço faz parte do token.

Os caracteres acentuados aparecem como `Ã¡` porque `á` ocupa 2 bytes em UTF-8 e cada byte foi mapeado separadamente. O `decode` reverte tudo corretamente.

### 3.5 Tamanho do vocabulário e tokens especiais

| Medida (Qwen3) | Valor | Origem |
|---|---|---|
| Tokens regulares (BPE) | 151 643 | `tokenizer.vocab_size` |
| Total com especiais | 151 669 | `len(tokenizer)`, com 26 tokens adicionados |
| Linhas da matriz de embedding | 151 936 | `config.vocab_size`: arredondado para cima por eficiência de hardware |

**Tokens especiais** nunca são produzidos pelo BPE a partir de texto comum. São inseridos pelo *chat template* para marcar estrutura:

| Token | ID | Função |
|---|---|---|
| `<\|im_start\|>` | 151644 | Início de uma mensagem; seguido do papel (`system`, `user`, `assistant`) |
| `<\|im_end\|>` | 151645 | Fim de uma mensagem. O modelo aprendeu a emiti-lo ao terminar e o ALCHAT o usa como parada |
| `<\|endoftext\|>` | 151643 | Fim de documento (pré-treino) e *padding* |
| `<think>` / `</think>` | 151667 / 151668 | Delimitam o raciocínio do Qwen3 |

O template real, medido no ALCHAT para um system prompt e uma pergunta:

```text
<|im_start|>system
Seja breve.<|im_end|>
<|im_start|>user
Oi<|im_end|>
<|im_start|>assistant
<think>

</think>

```

Com `enable_thinking=False`, o template já insere um bloco `<think>` **vazio**. O modelo "vê" que já pensou e vai direto à resposta.

### 3.6 Custo da tokenização na matemática do modelo

Cada token vira um vetor de dimensão $d$ (Aula 03), lido de uma matriz $E \in \mathbb{R}^{|V| \times d}$. No Qwen3-0.6B, $d = 1024$:

$$
|V| \times d = 151\,936 \times 1\,024 \approx 155{,}6 \text{ milhões de parâmetros}
$$

Isso é cerca de **26% dos parâmetros do modelo** só na tabela de embeddings. O Qwen3-0.6B usa *tied embeddings*: a mesma matriz serve na entrada e na projeção final para logits, o que economiza outros 155 milhões. Vocabulários grandes comprimem melhor o texto (menos tokens por frase), mas custam memória.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Token | Unidade da sequência de entrada/saída do modelo |
| Tokenizer | Par encode/decode + regras (fusões BPE, normalização, tokens especiais) |
| BPE | Algoritmo que constrói o vocabulário fundindo pares frequentes |
| Byte-level BPE | BPE que parte de bytes, então qualquer texto é representável |
| Vocabulário | Conjunto de tokens com ID |
| Token especial | Token reservado para estrutura (início/fim de mensagem, padding) |
| Chat template | Regra que serializa mensagens em texto com tokens especiais |
| Fertilidade | Tokens por palavra; maior em idiomas menos presentes no corpus do tokenizer |

## 5. Exemplos práticos

**Contar tokens antes de enviar.** O ALCHAT mostra `prompt_tokens` na telemetria de cada resposta. Esse número inclui o system prompt, o histórico e os trechos de RAG, não só a sua pergunta.

**Por que o modelo erra a contagem de letras.** Pergunte "quantas letras 'a' tem em 'tokenização'?". O modelo vê só 2 tokens (`token`, `ização`), não 11 letras. Ele não tem acesso direto aos caracteres, só ao que aprendeu sobre a composição de cada token.

**Espaços importam.** `"Paris"` e `" Paris"` são IDs diferentes. Prompts que terminam com espaço podem piorar a geração, porque o próximo token "natural" começaria com espaço.

## 6. Diagrama: do texto ao tensor

```mermaid
flowchart LR
  T["Texto do usuário"] --> CT["Chat template<br/>(adiciona tokens especiais)"]
  CT --> PRE["Pré-tokenização<br/>(regex: separa palavras, dígitos, pontuação)"]
  PRE --> BPE["Fusões BPE"]
  BPE --> IDS["IDs: [151644, 8948, 198, ...]"]
  IDS --> EMB["Embedding: matriz 151 936 × 1 024"]
```

## 7. Exemplo de código

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

texto = "Olá, mundo!"
enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
for tid, (ini, fim) in zip(enc.input_ids, enc.offset_mapping):
    print(f"{tid:>7}  {tok.convert_ids_to_tokens(tid)!r:<12} -> texto[{ini}:{fim}] = {texto[ini:fim]!r}")

assert tok.decode(enc.input_ids) == texto      # ida e volta sem perda

msgs = [{"role": "user", "content": "Oi"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
print(len(ids), "tokens no prompt completo")
print(tok.convert_ids_to_tokens(ids))
```

## 8. Explicação linha a linha

| Trecho | Explicação |
|---|---|
| `add_special_tokens=False` | Não adiciona tokens de início/fim automáticos; queremos ver só o texto |
| `return_offsets_mapping=True` | Para cada token, devolve o intervalo `[início, fim)` de **caracteres** no texto original. Só existe em tokenizers "rápidos" (implementados em Rust) |
| `convert_ids_to_tokens` | Mostra a forma interna do token (com `Ġ`, `Ã¡` etc.) |
| `texto[ini:fim]` | Recupera o trecho original. É assim que o ALCHAT descobre quais tokens pertencem à resposta do assistente no treino |
| `decode(...) == texto` | O BPE de bytes é **reversível**: não há perda de informação |
| `apply_chat_template(..., add_generation_prompt=True)` | Monta o prompt e termina com `<\|im_start\|>assistant\n`, sinalizando ao modelo que é a vez dele |

## 9. Relação com o ALCHAT

- **Máscara de loss por offsets.** [training/alchat_training/tokenization.py](../../training/alchat_training/tokenization.py) renderiza a conversa com o template, localiza em **caracteres** onde estão as respostas do assistente (`assistant_spans`) e usa `offset_mapping` para marcar quais **tokens** entram na loss. Isso é a ADR-006 em [ARCHITECTURE.md](../architecture/ARCHITECTURE.md). Ela é verificada pelo teste de integração e por `training/scripts/check_compat.py`, que confirma que a máscara decodifica para `'4<|im_end|>'` numa conversa "2+2? → 4".
- **Orçamento de contexto.** `TokenBudgetContextManager` ([backend/app/services/memory/context.py](../../backend/app/services/memory/context.py)) conta tokens com o tokenizer real e descarta histórico antigo quando a conversa não cabe na janela.
- **Parada da geração.** O provedor para quando o modelo emite `<|im_end|>`.
- **Raciocínio.** Como `<think>` não é marcado como "especial" para o `decode`, ele aparece no texto. O `ThinkingParser` ([backend/app/services/inference/thinking.py](../../backend/app/services/inference/thinking.py)) separa o raciocínio da resposta durante o streaming.

## 10. Erros comuns

1. **Estimar custo por palavras.** Em português, a razão tokens/palavra é maior que em inglês. Meça com o tokenizer.
2. **Truncar texto por caracteres** para caber no contexto. Trunque por tokens, ou a conta não fecha.
3. **Misturar tokenizers** entre treino e inferência. O adaptador LoRA assume o mesmo tokenizer do modelo base.
4. **Decodificar token a token e concatenar.** Um caractere multibyte pode estar dividido entre dois tokens; decodificar isoladamente gera `�`. O `TextIteratorStreamer` resolve isso acumulando até ter texto válido.
5. **Esquecer o espaço inicial** ao comparar tokens (`"mundo"` ≠ `" mundo"`).

## 11. Exercícios práticos

1. Tokenize um parágrafo de um texto seu em português e a tradução em inglês. Calcule a razão de tokens.
2. Encontre uma palavra em português que vire um único token e outra que vire 5 ou mais. O que elas têm de diferente?
3. Tokenize `"3.14159"` e `"três vírgula um quatro"`. Qual é mais "barato"?
4. Imprima o prompt completo de uma conversa de 3 turnos com `apply_chat_template(..., tokenize=False)` e identifique cada token especial.

## 12. Desafio de fixação

Implemente um BPE de brinquedo em Python puro: treine num corpus de 20 frases em português, com 30 fusões, e codifique a palavra "tokenização". Imprima as regras de fusão na ordem. Compare a fertilidade (tokens/palavra) do seu tokenizer com a do Qwen3 nas mesmas frases.

## 13. Perguntas para verificar o aprendizado

1. Por que o BPE de bytes nunca precisa de um token `<unk>`?
2. Por que `len(tokenizer)` (151 669) é diferente de `config.vocab_size` (151 936)?
3. O que `Ġ` significa num token e por que `" Paris"` ≠ `"Paris"`?
4. Como o ALCHAT descobre quais tokens pertencem à resposta do assistente?
5. Que efeito prático tem o português usar mais tokens que o inglês?
6. Por que o modelo tem dificuldade para contar letras?

## 14. Referências oficiais

- Sennrich, Haddow, Birch, *Neural Machine Translation of Rare Words with Subword Units* (BPE, 2016): https://arxiv.org/abs/1508.07909
- Hugging Face, curso de tokenizers (BPE): https://huggingface.co/learn/nlp-course/chapter6/5
- Hugging Face, *Chat templates*: https://huggingface.co/docs/transformers/main/en/chat_templating
- Biblioteca `tokenizers`: https://huggingface.co/docs/tokenizers
- Cartão do Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B
