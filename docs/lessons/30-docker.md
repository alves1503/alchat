# Aula 30 — Docker e Docker Compose para sistemas de IA

> Módulo 4 — Engenharia de sistemas de IA · Anterior: [Aula 29](29-embeddings-e-rag.md) · Próxima: [Aula 31 — AI Agents](31-ai-agents.md)

## 1. Objetivo da aula

- Entender imagem, container, volume, rede e healthcheck.
- Ler o `docker-compose.yml` do ALCHAT serviço por serviço.
- Entender por que onde os pesos ficam muda o tempo de carga em 11×.
- Configurar limites de memória e portas com segurança.

## 2. Pré-requisitos

- Linha de comando básica.
- [Aula 22 — Arquitetura de inferência do ALCHAT](22-arquitetura-de-inferencia-alchat.md).

## 3. Explicação teórica

### 3.1 Imagem e container

Uma **imagem** é um sistema de arquivos em camadas, somente leitura, mais metadados (comando, variáveis). Um **container** é um processo isolado rodando sobre uma imagem, com uma camada gravável por cima. Destruir o container apaga essa camada. Tudo que precisa sobreviver vai para **volumes**.

No Windows, o Docker Desktop roda os containers dentro de uma VM Linux (WSL2). Isso importa para desempenho, como veremos.

### 3.2 Camadas e cache de build

Cada instrução do Dockerfile gera uma camada. Se nada mudou numa instrução e nas anteriores, o Docker reaproveita a camada. Por isso o padrão é copiar primeiro só o `requirements.txt`, instalar as dependências e **depois** copiar o código: mudar uma linha de Python não reinstala o PyTorch.

Tamanhos medidos das imagens do ALCHAT:

| Imagem | Tamanho |
|---|---|
| alchat-backend | 2,44 GB (PyTorch CPU, Transformers, PEFT, TRL) |
| alchat-frontend | 75,7 MB (nginx + estáticos do Vite) |
| mysql:8.4 | 1,1 GB |
| qdrant v1.14.1 | 281 MB |
| redis:7-alpine | 58,5 MB |

O frontend usa **build multi-estágio**: um estágio com Node compila, o estágio final copia só o `dist/` para o nginx. O Node não vai para a imagem final.

### 3.3 Volume nomeado × bind mount

| | Volume nomeado | Bind mount |
|---|---|---|
| Onde fica | dentro da VM do Docker (ext4) | pasta do Windows (NTFS via 9P/virtiofs) |
| Desempenho no Windows | rápido | lento para muitos bytes |
| Visível no Explorer | não | sim |
| No ALCHAT | pesos, MySQL, Redis, Qdrant | uploads, adaptadores, checkpoints |

Medido no ALCHAT: carregar os 1,5 GB de pesos de uma pasta do Windows levou **118 s** (chegou a 280 s); do volume nomeado, **10,6 s** em fp32 e **3,6 s** em bf16. Por isso os pesos ficam no volume `models_data`, e os adaptadores (39 MB) ficam em bind mount, onde o usuário pode vê-los e copiá-los.

### 3.4 Redes e portas

Os serviços se encontram pelo nome (`mysql`, `redis`, `qdrant`) na rede `alchat`. **Só frontend e backend publicam portas**, e só em `127.0.0.1`:

```yaml
ports:
  - "127.0.0.1:8000:8000"
```

Sem o `127.0.0.1`, a porta ficaria aberta para toda a rede local. MySQL, Redis e Qdrant não têm porta publicada: só são acessíveis de dentro da rede do Compose.

### 3.5 Healthchecks e ordem de subida

`depends_on` sozinho só espera o container **iniciar**, não o serviço ficar pronto. Com `condition: service_healthy`, o Compose espera o healthcheck passar. No ALCHAT:

- backend espera MySQL e Redis saudáveis;
- o comando do backend roda `alembic upgrade head` antes do uvicorn;
- o worker espera o **backend** saudável, o que garante que as migrações já rodaram;
- o frontend espera o backend.

Detalhe real: a imagem do Qdrant não tem `curl` nem `wget`. O healthcheck usa `bash -c ':> /dev/tcp/127.0.0.1/6333'`.

### 3.6 Limites de memória

Com 12 GB de RAM (7,7 GB visíveis para a VM), um vazamento ou um treino grande poderia derrubar tudo. Limites:

| Serviço | Limite |
|---|---|
| backend | 4 GB (`BACKEND_MEMORY_LIMIT`) |
| worker | 5 GB (`WORKER_MEMORY_LIMIT`) |
| mysql | 768 MB |
| redis | `--maxmemory 256mb`, política `noeviction` |

`noeviction` é importante: com a fila no Redis, descartar chaves para liberar memória apagaria jobs. É melhor falhar com erro.

## 4. Conceitos fundamentais

| Conceito | Definição |
|---|---|
| Dockerfile | receita para construir uma imagem |
| Camada | resultado de uma instrução, reaproveitável no cache |
| Volume | armazenamento persistente gerenciado pelo Docker |
| Bind mount | pasta do host montada no container |
| Healthcheck | comando que diz se o serviço está pronto |
| Profile | grupo de serviços opcional (`--profile ollama`) |
| Âncora YAML (`&backend`, `<<: *backend`) | reaproveita a configuração entre backend e worker |

## 5. Exemplos práticos

```bash
docker compose up -d --build              # sobe a stack padrão
docker compose ps                          # estado e saúde
docker compose logs -f worker              # acompanha o worker
docker compose exec backend pytest -q      # roda os testes dentro do container
docker compose --profile ollama up -d      # adiciona o Ollama
docker stats --no-stream                   # memória real de cada container
docker compose down                        # para; volumes preservados
```

`docker compose down -v` apaga os volumes: o banco, a fila, os vetores e os pesos baixados. Use só quando quiser começar do zero.

## 6. Diagrama: serviços e armazenamento

```mermaid
flowchart TB
  subgraph Host[Windows — só 127.0.0.1]
    B5173[":5173"]
    B8000[":8000"]
    FS[(Pastas: storage/, training/adapters, training/checkpoints)]
  end
  subgraph Rede[Rede alchat]
    FE[frontend nginx] --> BE[backend FastAPI]
    BE --> MY[(mysql)]
    BE --> RE[(redis)]
    BE --> QD[(qdrant)]
    WK[worker RQ] --> MY
    WK --> RE
    WK --> QD
    OL[ollama — profile opcional]
  end
  B5173 --> FE
  B8000 --> BE
  FS -. bind mount .- BE
  FS -. bind mount .- WK
  V[(Volume models_data)] -. pesos .- BE
  V -. pesos .- WK
```

## 7. Exemplo de código

Trecho do [docker-compose.yml](../../docker-compose.yml):

```yaml
x-backend: &backend
  build: { context: ., dockerfile: backend/Dockerfile }
  env_file: .env
  volumes:
    - models_data:/models
    - ./storage:/storage
    - ./training/adapters:/training/adapters
  depends_on:
    mysql: { condition: service_healthy }
    redis: { condition: service_healthy }

services:
  backend:
    <<: *backend
    command: >
      sh -c "alembic upgrade head &&
             uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-graceful-shutdown 5"
    ports: ["127.0.0.1:8000:8000"]
  worker:
    <<: *backend
    command: python -m app.workers.worker
    depends_on:
      backend: { condition: service_healthy }
```

## 8. Explicação linha a linha

- `x-backend: &backend`: chaves que começam com `x-` são ignoradas pelo Compose. Servem para guardar um bloco reutilizável.
- `env_file: .env`: as variáveis (inclusive segredos) vêm de um arquivo fora do git. O repositório só tem o `.env.example`.
- `models_data:/models`: volume nomeado, rápido, para os pesos originais. Eles nunca são alterados.
- `<<: *backend`: o backend e o worker usam a **mesma imagem** e a mesma configuração; só o comando muda.
- `alembic upgrade head &&`: migrações antes de aceitar tráfego. Se falharem, o uvicorn não sobe.
- `--host 0.0.0.0` dentro do container é necessário para o Docker encaminhar a porta; a exposição real é controlada pelo `127.0.0.1` no `ports`.
- `--timeout-graceful-shutdown 5`: streams SSE abertos não seguram o `docker compose down` para sempre.
- `backend: { condition: service_healthy }` no worker: o worker só começa quando o banco já está migrado.

## 9. Relação com o ALCHAT

- Todo o ALCHAT sobe com um comando, o que torna o laboratório reproduzível.
- O aviso "volume `alchat_models_data` already exists but was not created by Docker Compose" é inofensivo: o volume foi criado manualmente durante a otimização.
- O treino em GPU **não** usa este Compose: roda o pacote `alchat_training` direto numa máquina com CUDA ([tutorial](../tutorials/treino-gpu-nuvem.md)).

## 10. Erros comuns

1. **Pesos em bind mount no Windows.** Medido: 11× mais lento.
2. **Publicar portas de banco.** Qualquer um na rede local alcançaria o MySQL.
3. **`depends_on` sem healthcheck.** O backend tenta conectar antes do MySQL aceitar conexões.
4. **Senhas no `docker-compose.yml`.** Use `${VAR}` e `.env` fora do git.
5. **`down -v` por engano.** Apaga dados.
6. **Esquecer o build cache.** No disco apertado desta máquina, `docker builder prune` liberou espaço significativo.

## 11. Exercícios práticos

1. Rode `docker stats --no-stream` com o modelo carregado e compare a memória do backend com os 1,19 GB de pesos em bf16. Por que é maior?
2. Remova o `127.0.0.1:` de uma porta em uma cópia do compose e veja com `docker compose ps` a diferença no endereço publicado. Depois desfaça.
3. Pare o Redis (`docker compose stop redis`) e veja o que acontece com `/system/health` e com o rate limit.

## 12. Desafio de fixação

Escreva um `docker-compose.gpu.yml` (override) que dê ao worker acesso a uma GPU NVIDIA com `deploy.resources.reservations.devices` e use uma imagem base CUDA. Explique quais partes do Dockerfile precisam mudar (índice do PyTorch, bitsandbytes) e por que não dá para testar nesta máquina.

## 13. Perguntas para verificar o aprendizado

1. Qual a diferença entre imagem e container?
2. Por que os pesos ficam num volume nomeado e os adaptadores num bind mount?
3. O que `condition: service_healthy` garante que `depends_on` sozinho não garante?
4. Por que o Redis usa `noeviction`?
5. Por que o worker depende do backend?
6. O que muda entre `--host 0.0.0.0` e `127.0.0.1:8000:8000`?

## 14. Referências oficiais

- Docker — documentação: https://docs.docker.com/
- Compose file reference: https://docs.docker.com/reference/compose-file/
- Docker Desktop e WSL2: https://docs.docker.com/desktop/features/wsl/
- Boas práticas de Dockerfile: https://docs.docker.com/build/building/best-practices/
