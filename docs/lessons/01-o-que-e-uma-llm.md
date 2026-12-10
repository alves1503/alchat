# Aula 01 — O que é uma LLM e como funciona

> Módulo 1 — Fundamentos de LLMs · Próxima: [Aula 02 — Tokens, Tokenizers e Vocabulário](02-tokens-e-tokenizers.md)

## 1. Objetivo da aula

Ao final desta aula você será capaz de:

- explicar, sem metáforas vagas, o que um *Large Language Model* calcula: **uma distribuição de probabilidade sobre o próximo token**;
- descrever o laço autorregressivo que transforma essa distribuição em texto;
- distinguir **pré-treino**, **ajuste por instrução** e **inferência**;
- localizar cada uma dessas etapas no código do ALCHAT.

## 2. Pré-requisitos

- Python básico (funções, listas, dicionários).
- Noção de probabilidade: o que é uma distribuição e por que as probabilidades somam 1.
- Nenhum conhecimento prévio de redes neurais. A Aula 14 aprofunda esse tema.

## 3. Explicação teórica

### 3.1 Um modelo de linguagem é uma função de probabilidade

Um modelo de linguagem atribui probabilidade a sequências de texto. Pela **regra da cadeia** da probabilidade, a probabilidade de uma sequência de tokens $x_1, x_2, \dots, x_T$ se decompõe em fatores condicionais:

$$
P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

- $x_t$ é o token na posição $t$; tokens são pedaços de texto, assunto da Aula 02;
- $P(x_t \mid x_{<t})$ é a probabilidade do token $x_t$ dado tudo o que veio antes;
- o produtório $\prod$ multiplica esses fatores.

Isso não é uma aproximação: é uma identidade matemática. A ideia central das LLMs é **aprender cada fator** $P(x_t \mid x_{<t})$ com uma rede neural. O modelo recebe o prefixo e devolve um vetor de probabilidades com uma entrada para cada token do vocabulário. No Qwen3, são **151 936** entradas.

### 3.2 De onde vêm as probabilidades: logits e softmax

A rede não produz probabilidades diretamente. Ela produz **logits**, números reais sem restrição, um por token do vocabulário. A função **softmax** converte logits em probabilidades:

$$
P(x_t = i \mid x_{<t}) = \frac{e^{z_i}}{\sum_{j=1}^{|V|} e^{z_j}}
$$

- $z_i$ é o logit do token $i$;
- $|V|$ é o tamanho do vocabulário;
- a exponencial torna tudo positivo, e a divisão pela soma faz o total ser 1.

Um logit maior significa um token mais provável. A diferença entre logits importa mais do que o valor absoluto: somar a mesma constante a todos os $z_j$ não muda o resultado.

### 3.3 Geração autorregressiva

Para **gerar** texto, o modelo repete um laço:

1. calcula $P(\cdot \mid \text{prefixo})$;
2. escolhe um token dessa distribuição (greedy, amostragem, top-p etc., assunto da Aula 06);
3. anexa o token ao prefixo;
4. volta ao passo 1 até gerar um token de parada ou atingir o limite.

```mermaid
flowchart LR
  P[Prefixo: tokens já existentes] --> M[Transformer]
  M --> L[Logits: 151 936 números]
  L --> S[Softmax → probabilidades]
  S --> D{Escolher próximo token}
  D -->|anexa| P
  D -->|token de fim ou limite| F[Resposta pronta]
```

Cada token novo exige uma passada pelo modelo inteiro. Por isso gerar 200 tokens custa cerca de 200 vezes mais do que ler o prompt de uma vez. No ALCHAT, isso é a diferença entre **tempo até o primeiro token** (processar o prompt) e **tokens por segundo** (o laço). A Aula 11 mostra como o *KV cache* evita recalcular o prefixo a cada passo.

### 3.4 Como o modelo aprende: pré-treino

No pré-treino, o modelo lê trilhões de tokens de texto público e aprende a prever o próximo. A função de perda é a **entropia cruzada** (Aula 15):

$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})
$$

- $\theta$ são os parâmetros (pesos) da rede, cerca de 600 milhões no Qwen3-0.6B;
- $\log P_\theta(x_t \mid x_{<t})$ é o log da probabilidade que o modelo deu ao token **que realmente veio**;
- minimizar $\mathcal{L}$ é o mesmo que maximizar a probabilidade do texto real.

Nada no objetivo fala em "verdade", "raciocínio" ou "gramática". Essas habilidades **emergem** porque prever bem o próximo token em textos humanos exige, em algum grau, modelá-las. Daí também vêm as limitações: o modelo aprende o que é **plausível**, não o que é **verdadeiro**.

### 3.5 De preditor de texto a assistente: ajuste por instrução

Um modelo só pré-treinado continua textos; ele não "responde". Para virar assistente, passa por:

1. **SFT (Supervised Fine-Tuning)**: treino com pares pergunta→resposta num formato de conversa, o *chat template* (Aula 17);
2. **alinhamento por preferências** (RLHF, DPO e variantes): o modelo aprende a preferir respostas que humanos ou outros modelos julgaram melhores.

O Qwen3-0.6B que o ALCHAT usa já passou por essas etapas. O fine-tuning que você fará no ALCHAT é um **SFT pequeno adicional** com LoRA (Aula 18), para ajustar estilo e formato.

### 3.6 O "L" de *Large*

"Grande" é relativo. O Qwen3-0.6B tem ~0,6 bilhão de parâmetros; modelos de fronteira passam de centenas de bilhões. O que muda com a escala:

| | Qwen3-0.6B (ALCHAT) | Modelos de 70B+ |
|---|---|---|
| Memória para os pesos (bf16) | 1,19 GB (medido) | 140 GB ou mais |
| Roda em | CPU de notebook | Várias GPUs de datacenter |
| Conhecimento factual | Fraco, alucina com frequência | Bem mais amplo |
| Seguir instruções complexas | Limitado | Bom |

Usar um modelo pequeno é uma escolha didática: tudo roda e treina na sua máquina, e as limitações ficam **visíveis**, o que ajuda a entendê-las.

## 4. Conceitos fundamentais

| Conceito | Definição curta |
|---|---|
| Token | Unidade de texto que o modelo enxerga (palavra, parte de palavra, símbolo) |
| Vocabulário $V$ | Conjunto fixo de tokens que o modelo conhece |
| Logit | Pontuação não normalizada de cada token |
| Softmax | Função que transforma logits em probabilidades |
| Autorregressivo | Gera um token por vez, condicionado aos anteriores |
| Parâmetros $\theta$ | Números ajustados no treino; definem o comportamento do modelo |
| Pré-treino | Aprender a prever o próximo token em grande volume de texto |
| SFT | Ajuste supervisionado com exemplos de conversa |
| Inferência | Usar o modelo treinado para gerar texto, sem alterar os pesos |
| Alucinação | Texto plausível porém falso: consequência direta do objetivo de previsão |

## 5. Exemplos práticos

**Exemplo 1 — a distribuição do próximo token.** Para o prefixo "A capital da França é", um modelo bem treinado concentra a probabilidade em " Paris". Para "Meu animal favorito é o", a distribuição fica espalhada (" gato", " cachorro", " cavalo"...). A segunda distribuição tem **entropia** maior: há mais incerteza legítima.

**Exemplo 2 — determinismo.** Com escolha *greedy* (sempre o token mais provável), a mesma pergunta produz sempre a mesma resposta. Com amostragem (temperatura > 0), as respostas variam. No ALCHAT, a avaliação usa greedy para as respostas principais e temperatura 0,7 para medir consistência (Aula 21).

**Exemplo 3 — a resposta sai token a token.** Abra o chat do ALCHAT e envie uma pergunta. A resposta aparece aos pedaços porque o servidor envia cada token assim que ele é gerado (Aula 25). A linha de telemetria abaixo da resposta mostra, por exemplo, `112 tokens · 5,4 tok/s · 1º token 0,9 s`.

## 6. Diagrama: onde cada etapa acontece

```mermaid
flowchart TB
  subgraph Fora do ALCHAT
    PT[Pré-treino<br/>trilhões de tokens] --> IT[SFT + alinhamento<br/>feito pela equipe Qwen]
  end
  IT --> HF[(Pesos no Hugging Face<br/>Qwen/Qwen3-0.6B)]
  HF --> INF[Inferência no ALCHAT<br/>backend/app/infrastructure/transformers]
  HF --> FT[SFT com LoRA no ALCHAT<br/>training/alchat_training]
  FT --> AD[(Adaptador LoRA<br/>training/adapters)]
  AD --> INF
```

## 7. Exemplo de código

O código abaixo faz, de forma explícita, o que o `model.generate()` faz por dentro: o laço autorregressivo com escolha greedy. Rode-o dentro do container do backend (`docker compose exec backend python`); o modelo já está no cache em `/models/hf`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
model.eval()

messages = [{"role": "user", "content": "Em uma frase: o que é um token?"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(prompt, return_tensors="pt").input_ids          # (1, T)

with torch.no_grad():
    for _ in range(40):
        logits = model(ids).logits                          # (1, T, |V|)
        next_logits = logits[0, -1]                         # só a última posição importa
        probs = torch.softmax(next_logits.float(), dim=-1)
        next_id = int(torch.argmax(probs))                  # greedy
        if next_id == tok.convert_tokens_to_ids("<|im_end|>"):
            break
        ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
        top = torch.topk(probs, 3)
        print(repr(tok.decode([next_id])), [(tok.decode([int(i)]), round(float(p), 3)) for p, i in zip(top.values, top.indices)])
```

## 8. Explicação linha a linha

| Linha | O que faz e por quê |
|---|---|
| `AutoTokenizer.from_pretrained` | Baixa o tokenizer (vocabulário + regras de divisão) do mesmo repositório dos pesos. Tokenizer e modelo **precisam** ser do mesmo modelo |
| `torch_dtype=torch.bfloat16` | Carrega os pesos em 16 bits: metade da memória do fp32. Medido no ALCHAT: também foi o mais rápido em CPU (Aula 12) |
| `model.eval()` | Desliga dropout. Na inferência, o comportamento deve ser determinístico |
| `apply_chat_template(...)` | Converte a lista de mensagens no texto com marcadores `<\|im_start\|>`/`<\|im_end\|>` que o modelo viu no SFT. `enable_thinking=False` desliga o bloco de raciocínio do Qwen3 |
| `model(ids).logits` | Uma passada pela rede. Devolve logits para **todas** as posições, mas só a última prevê o próximo token |
| `torch.softmax(next_logits.float(), ...)` | Converte para probabilidades. `.float()` evita perda de precisão do bf16 na soma |
| `torch.argmax(probs)` | Escolha greedy. Trocar por `torch.multinomial(probs, 1)` vira amostragem |
| `if next_id == ... "<\|im_end\|>"` | O modelo aprendeu a emitir este token ao terminar o turno; é o critério de parada |
| `torch.cat([...])` | Anexa o token escolhido e repete. Esta versão **recalcula o prefixo inteiro** a cada passo, o que é lento de propósito. A Aula 11 mostra a versão com KV cache |
| `torch.topk(probs, 3)` | Mostra os 3 candidatos mais prováveis, para você ver a distribuição real |

## 9. Relação com o ALCHAT

- **Inferência**: [backend/app/infrastructure/transformers/provider.py](../../backend/app/infrastructure/transformers/provider.py) faz o mesmo laço com `model.generate()`, KV cache e um `TextIteratorStreamer` para enviar cada token assim que ele sai.
- **Chat template**: o `ContextManager` ([backend/app/services/memory/context.py](../../backend/app/services/memory/context.py)) monta a lista de mensagens (system + histórico + pergunta), e o provedor aplica o template.
- **Parada**: o motivo de término aparece no evento `done` do streaming como `stop` (o modelo emitiu `<|im_end|>`), `length` (atingiu `max_new_tokens`) ou `cancelled` (você clicou em parar).
- **Treino**: [training/alchat_training/trainer.py](../../training/alchat_training/trainer.py) minimiza a entropia cruzada da seção 3.4, mas só nos tokens da resposta (Aula 17).

## 10. Erros comuns

1. **"O modelo sabe / pensa / entende."** Ele calcula distribuições sobre tokens. Comportamentos complexos emergem disso, mas tratar a saída como fato verificado leva a confiar em alucinações.
2. **Usar o tokenizer de outro modelo.** Os IDs não correspondem e a saída vira lixo.
3. **Esquecer o chat template.** Mandar o texto cru para um modelo de instrução produz continuações estranhas em vez de respostas.
4. **Confundir pré-treino com fine-tuning.** Com 30 exemplos você ajusta estilo e formato. Não ensina conhecimento novo de forma confiável; para isso use RAG (Aula 29).
5. **Achar que temperatura 0 garante a resposta certa.** Greedy garante só **repetibilidade**.

## 11. Exercícios práticos

1. Rode o código da seção 7 e anote os 3 candidatos de cada passo. Em quais posições o modelo estava "em dúvida" (probabilidade do primeiro abaixo de 0,5)?
2. Troque `argmax` por `torch.multinomial(probs, 1)` e rode 3 vezes. As respostas mudam? Em que posição elas divergem?
3. Calcule à mão o softmax de logits `[2.0, 1.0, 0.1]`. Depois some 10 a todos e recalcule. O que acontece e por quê?
4. Envie a mesma pergunta no chat do ALCHAT com temperatura 0 e com temperatura 1,2. Compare.

## 12. Desafio de fixação

Modifique o laço da seção 7 para calcular a **log-probabilidade total** da resposta gerada ($\sum_t \log P(x_t \mid x_{<t})$) e a **perplexidade** $\exp(-\frac{1}{T}\sum_t \log P)$. Compare a perplexidade de uma resposta greedy com a de uma resposta amostrada com temperatura 1,2. Qual é menor e por quê? A Aula 21 usa exatamente essa métrica.

## 13. Perguntas para verificar o aprendizado

1. Escreva a fatoração da regra da cadeia para uma sequência de 3 tokens.
2. Por que o modelo produz logits e não probabilidades diretamente?
3. Qual é o custo de gerar $N$ tokens em relação a processar um prompt de $N$ tokens, e por quê?
4. O que o objetivo de pré-treino **não** otimiza, e qual consequência prática isso tem?
5. Qual a diferença entre o Qwen3-0.6B "base" e o que o ALCHAT carrega?
6. Em que arquivo do ALCHAT o laço autorregressivo é executado?

## 14. Referências oficiais

- Vaswani et al., *Attention Is All You Need* (2017): https://arxiv.org/abs/1706.03762
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019): https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Ouyang et al., *Training language models to follow instructions with human feedback* (2022): https://arxiv.org/abs/2203.02155
- Qwen Team, *Qwen3 Technical Report* (2025): https://arxiv.org/abs/2505.09388
- Hugging Face, documentação de geração de texto: https://huggingface.co/docs/transformers/main/en/llm_tutorial
