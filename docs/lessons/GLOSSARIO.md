# Glossário do curso ALCHAT

Termos em ordem alfabética. O número entre parênteses indica a aula principal. Onde o ALCHAT tem um valor real, ele aparece no fim do verbete.

| Termo | Definição |
|---|---|
| **Adaptador (LoRA)** (18) | Conjunto pequeno de pesos treinados que se soma ao modelo original sem alterá-lo. ALCHAT: 39 MB, r=16, 7 módulos. |
| **ADR** (22) | *Architecture Decision Record*: registro curto de uma decisão, do contexto e das alternativas. ALCHAT: ADR-001 a ADR-008. |
| **Agente** (31) | Sistema em que o LLM escolhe ações em laço até cumprir um objetivo. |
| **Alembic** (26) | Ferramenta de migrações de esquema para SQLAlchemy. |
| **AST** (32) | Árvore sintática abstrata: o código como estrutura, analisado sem ser executado. |
| **Atenção (self-attention)** (05) | Mecanismo em que cada token calcula pesos sobre os outros tokens: $\text{softmax}(QK^\top/\sqrt{d_k})V$. |
| **Backpropagation** (14) | Cálculo dos gradientes da loss em relação a cada parâmetro pela regra da cadeia. |
| **Batch size** (19) | Número de exemplos usados em um passo de otimização. |
| **Batching contínuo** (38) | Inserir e remover requisições do lote a cada passo de geração. |
| **bf16 (bfloat16)** (07) | Ponto flutuante de 16 bits com o expoente do fp32. ALCHAT: padrão; mais rápido na geração, mais lento no prefill em Zen 2. |
| **Bind mount** (30) | Pasta do host montada no container. Lenta para pesos no Windows (118 s). |
| **BPE** (02) | *Byte-Pair Encoding*: tokenização por fusão dos pares de símbolos mais frequentes. |
| **Checkpoint** (19) | Estado salvo do treino (pesos, otimizador). ALCHAT: 263 MB, guarda os 2 últimos. |
| **Chunk** (29) | Pedaço de documento indexado no RAG. ALCHAT: 800 caracteres com 120 de sobreposição. |
| **Chat template** (02) | Regra que transforma a lista de mensagens no texto com tokens especiais (`<|im_start|>`…). |
| **Commit-then-enqueue** (27) | Gravar no banco antes de enfileirar o job, para o worker sempre encontrar o registro. Bug real corrigido no ALCHAT. |
| **Consistência** (21) | Similaridade média entre várias respostas ao mesmo prompt. ALCHAT: 0,39. |
| **Context window** (11) | Número máximo de tokens que o modelo processa de uma vez. ALCHAT: 4.096 (até 8.192). |
| **Continuous batching** | Ver *batching contínuo*. |
| **Cross-entropy** (15) | Loss que mede $-\log p$ do token correto. |
| **Dataset versionado** (16) | Snapshot imutável com checksum e divisão treino/validação fixa. |
| **Decode** (12) | Fase de geração, um token por vez; limitada pela banda de memória. |
| **Docker Compose** (30) | Ferramenta que sobe vários containers a partir de um arquivo YAML. |
| **Dropout** (19) | Zerar aleatoriamente uma fração das ativações no treino para reduzir overfitting. |
| **dtype** (07) | Formato numérico dos tensores (fp32, bf16, fp16, int8…). |
| **Embedding** (03) | Vetor que representa um token ou um texto. ALCHAT: 1.024 dimensões no Qwen3; 384 no MiniLM do RAG. |
| **Época** (19) | Uma passagem completa pelo dataset de treino. |
| **eval_loss** (20) | Loss no conjunto de validação. ALCHAT: 2,437 → 2,404 → 2,463 → 2,482. |
| **Fail-open / fail-closed** (37) | Em caso de falha, permitir / negar. |
| **Fine-tuning** (17) | Continuar o treino de um modelo pré-treinado com dados específicos. |
| **fp32** (07) | Ponto flutuante de 32 bits. ALCHAT: usado no treino em CPU; mais rápido no prefill. |
| **GGUF** (07) | Formato de arquivo de modelos quantizados do llama.cpp, usado pelo Ollama. |
| **GQA** (05) | *Grouped-Query Attention*: várias cabeças de Q compartilham cabeças de K e V. Qwen3: 16 Q / 8 KV. |
| **Gradient accumulation** (19) | Somar gradientes de vários lotes antes de atualizar, simulando um lote maior. |
| **Guardrail** (37) | Verificação automática de entrada ou saída do modelo. |
| **Healthcheck** (30) | Comando que diz se um serviço está pronto. |
| **HNSW** (28) | Grafo hierárquico para busca aproximada de vizinhos mais próximos. |
| **Hugging Face Hub** (08) | Repositório de modelos e datasets com versionamento git. |
| **Idempotência** (28) | Repetir a operação dá o mesmo resultado. ALCHAT: IDs uuid5 no Qdrant. |
| **Inferência** (06) | Usar o modelo treinado para gerar saídas. |
| **Injeção de prompt** (37) | Instruções maliciosas no texto que o modelo lê. |
| **KV cache** (11) | Chaves e valores de atenção já calculados, guardados para não recalcular. ALCHAT: 112 KiB por token em bf16. |
| **Latência** (36) | Tempo de resposta. ALCHAT com RAG: 60–64 s. |
| **Learning rate** (19) | Tamanho do passo do otimizador. ALCHAT: pico de 3e-4 com warmup. |
| **LLM** (01) | *Large Language Model*: rede treinada para prever o próximo token. |
| **LLMOps** (36) | Práticas para operar sistemas com LLM: versionar, avaliar, monitorar. |
| **LoRA** (18) | *Low-Rank Adaptation*: treina $\Delta W = BA$ de posto $r$ em vez de $W$. |
| **Loss mask** (17) | Ignorar na loss os tokens que não são da resposta (rótulo −100). ADR-006. |
| **MCP** (33) | *Model Context Protocol*: protocolo aberto para conectar aplicações de IA a ferramentas e dados. |
| **Memória de longo prazo** (34) | Fatos guardados entre conversas e recuperados por relevância. ALCHAT: só interface. |
| **mmap** (10) | Mapear um arquivo na memória; as páginas só são lidas quando tocadas. |
| **Multi-agente** (35) | Vários agentes com papéis diferentes coordenados. |
| **Ollama** (07) | Servidor local de modelos GGUF. ALCHAT: provedor alternativo por perfil. |
| **Overfitting** (20) | O modelo decora o treino e piora na validação. ALCHAT: a partir da época 3. |
| **PEFT** (18) | Biblioteca de *parameter-efficient fine-tuning* (LoRA e outros). |
| **Perplexidade** (15) | $e^{\text{loss}}$: quantas opções o modelo "hesita" em média. ALCHAT: 25,6 (base) → 12,2 (adaptador) nas referências. |
| **Prefill** (12) | Processamento do prompt inteiro de uma vez; limitado por cálculo. ALCHAT: 692 tokens em 73 s (bf16) ou 26 s (fp32). |
| **Protocol** (22) | Tipagem estrutural do Python: uma classe satisfaz o contrato se tem os métodos certos. |
| **QLoRA** (18) | LoRA sobre o modelo base quantizado em 4 bits. ALCHAT: preparado, não executado (exige GPU). |
| **Qdrant** (28) | Banco de dados vetorial. ALCHAT: coleção `alchat_documents`, cosseno. |
| **Quantização** (07) | Representar pesos com menos bits. |
| **RAG** (29) | *Retrieval-Augmented Generation*: buscar trechos e colocá-los no prompt. |
| **Rate limit** (37) | Limite de requisições por janela de tempo. ALCHAT: 30 chat e 10 uploads por minuto. |
| **ReAct** (31) | Padrão de agente que alterna raciocínio e ação. |
| **Recall@k** (29) | Fração das perguntas cujo trecho certo está entre os $k$ primeiros. |
| **Redis** (27) | Armazenamento em memória; no ALCHAT, fila, cancelamento e rate limit. |
| **RMSNorm** (09) | Normalização pela raiz da média dos quadrados, sem subtrair a média. |
| **RoPE** (09) | *Rotary Position Embedding*: posição codificada como rotação de Q e K. Qwen3: θ = 1.000.000. |
| **RQ** (27) | *Redis Queue*: fila de jobs Python sobre Redis. ADR-002. |
| **safetensors** (10) | Formato de pesos sem código executável, carregável com mmap. |
| **Sampling** (06) | Escolher o próximo token a partir das probabilidades (temperatura, top-k, top-p). |
| **SFT** (17) | *Supervised Fine-Tuning*: treino com pares instrução → resposta. |
| **Softmax** (05) | $\text{softmax}(z)_i = e^{z_i} / \sum_j e^{z_j}$. |
| **SSE** (25) | *Server-Sent Events*: fluxo de eventos do servidor para o cliente via HTTP. ADR-004. |
| **SwiGLU** (09) | Bloco feed-forward com porta: $(\text{SiLU}(xW_1) \odot xW_3)W_2$. |
| **System prompt** (06) | Mensagem inicial que define o comportamento do assistente. |
| **Temperatura** (06) | Divide os logits antes do softmax; menor = mais determinístico. |
| **Thinking mode** (09) | Modo do Qwen3 que gera raciocínio em `<think>` antes da resposta. ADR-008: desligado por padrão. |
| **Token** (02) | Unidade de texto do modelo. Vocabulário do Qwen3: 151.669 entradas no tokenizer. |
| **Tool calling** (32) | O modelo gera um pedido estruturado para usar uma função. |
| **Top-p (nucleus)** (06) | Amostrar entre os tokens mais prováveis cuja soma chega a $p$. |
| **Transformer** (04) | Arquitetura de blocos de atenção + feed-forward com conexões residuais. |
| **TRL** (17) | Biblioteca da Hugging Face para SFT e alinhamento. |
| **TTFT** (36) | *Time to first token*: fila + prefill. |
| **Validação** (20) | Dados separados do treino para medir generalização. ALCHAT: 24 treino / 6 validação. |
| **Volume nomeado** (30) | Armazenamento gerenciado pelo Docker. ALCHAT: pesos, MySQL, Redis, Qdrant. |
| **Warmup** (19) | Aumentar o learning rate gradualmente no início do treino. |
| **Worker** (27) | Processo que executa jobs da fila fora da API. |
