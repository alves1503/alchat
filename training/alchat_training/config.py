"""Configuração de treino LoRA e documentação de cada hiperparâmetro (Aula 19).

`HYPERPARAMETER_DOCS` é a fonte única das explicações exibidas na interface — a API a expõe em
`GET /api/v1/training/hyperparameters`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass(slots=True)
class TrainConfig:
    base_model: str = "Qwen/Qwen3-0.6B"
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    epochs: float = 3.0
    max_seq_length: int = 512
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    seed: int = 42
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    gradient_checkpointing: bool = False
    use_qlora: bool = False
    logging_steps: int = 1
    max_steps: int = -1  # >0 limita o treino (útil para testes rápidos em CPU)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Hiperparâmetros desconhecidos: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        import yaml

        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})

    def validate(self) -> None:
        checks = [
            (0 < self.learning_rate <= 1e-2, "learning_rate deve estar em (0, 0.01]."),
            (1 <= self.batch_size <= 64, "batch_size deve estar entre 1 e 64."),
            (1 <= self.gradient_accumulation_steps <= 256, "gradient_accumulation_steps entre 1 e 256."),
            (0 < self.epochs <= 50, "epochs deve estar em (0, 50]."),
            (32 <= self.max_seq_length <= 8192, "max_seq_length entre 32 e 8192."),
            (1 <= self.lora_r <= 256, "lora_r entre 1 e 256."),
            (1 <= self.lora_alpha <= 1024, "lora_alpha entre 1 e 1024."),
            (0 <= self.lora_dropout < 1, "lora_dropout em [0, 1)."),
            (0 <= self.weight_decay <= 1, "weight_decay em [0, 1]."),
            (0 <= self.warmup_ratio < 1, "warmup_ratio em [0, 1)."),
            (self.lr_scheduler in {"linear", "cosine", "constant", "constant_with_warmup"}, "lr_scheduler inválido."),
            (bool(self.target_modules), "target_modules não pode ser vazio."),
        ]
        errors = [msg for ok, msg in checks if not ok]
        if errors:
            raise ValueError("; ".join(errors))


HYPERPARAMETER_DOCS: dict[str, dict[str, Any]] = {
    "learning_rate": {
        "label": "Learning rate",
        "help": "Tamanho do passo do otimizador: θ ← θ − η·∇L. Em LoRA usa-se 1e-4 a 3e-4 (maior que no "
        "fine-tuning completo, pois só as matrizes pequenas A e B são atualizadas). Alto demais: loss oscila ou "
        "explode. Baixo demais: o modelo quase não muda.",
        "min": 1e-6, "max": 1e-2, "step": 1e-5,
    },
    "batch_size": {
        "label": "Batch size",
        "help": "Exemplos processados por passo forward/backward. Em CPU com 12 GB, mantenha 1–2: cada exemplo "
        "a mais aumenta a memória de ativações.",
        "min": 1, "max": 64, "step": 1,
    },
    "gradient_accumulation_steps": {
        "label": "Gradient accumulation",
        "help": "Soma gradientes de N mini-batches antes de atualizar os pesos. Batch efetivo = batch_size × N. "
        "Permite simular batches grandes sem a memória correspondente.",
        "min": 1, "max": 256, "step": 1,
    },
    "epochs": {
        "label": "Epochs",
        "help": "Quantas vezes o dataset inteiro é percorrido. Com dezenas de exemplos, o overfitting chega cedo: "
        "no experimento do ALCHAT (24 exemplos, r=16, lr 3e-4) a eval_loss foi mínima na época 2 e subiu nas "
        "épocas 3 e 4. Comece com 2–3 e observe a eval_loss.",
        "min": 0.1, "max": 50, "step": 0.5,
    },
    "max_seq_length": {
        "label": "Max sequence length",
        "help": "Tamanho máximo, em tokens, de cada exemplo. Exemplos maiores são truncados. O custo de atenção "
        "cresce ~O(n²) com o comprimento; 512 é um bom ponto de partida em CPU.",
        "min": 32, "max": 8192, "step": 32,
    },
    "lora_r": {
        "label": "LoRA rank (r)",
        "help": "Posto das matrizes A (r×k) e B (d×r): ΔW = B·A. r maior = mais capacidade e mais parâmetros "
        "treináveis. 8–16 é suficiente para ensinar estilo/formato; tarefas mais complexas podem pedir 32–64.",
        "min": 1, "max": 256, "step": 1,
    },
    "lora_alpha": {
        "label": "LoRA alpha",
        "help": "Escala da atualização: W' = W + (α/r)·B·A. A convenção comum é α = 2r. Aumentar α equivale a "
        "aumentar a taxa de aprendizado efetiva do adaptador.",
        "min": 1, "max": 1024, "step": 1,
    },
    "lora_dropout": {
        "label": "LoRA dropout",
        "help": "Probabilidade de zerar a entrada do ramo LoRA durante o treino — regularização contra overfitting "
        "em datasets pequenos. 0.05–0.1 é típico.",
        "min": 0, "max": 0.5, "step": 0.01,
    },
    "weight_decay": {
        "label": "Weight decay",
        "help": "Penalidade L2 desacoplada (AdamW) que puxa os pesos treináveis em direção a zero. Regularização "
        "leve; com LoRA geralmente 0 a 0.01.",
        "min": 0, "max": 0.1, "step": 0.001,
    },
    "warmup_ratio": {
        "label": "Warmup",
        "help": "Fração inicial dos passos em que a learning rate sobe linearmente de 0 até o valor configurado. "
        "Evita atualizações bruscas enquanto os estados do Adam ainda não têm estatística.",
        "min": 0, "max": 0.5, "step": 0.01,
    },
    "seed": {
        "label": "Seed",
        "help": "Semente dos geradores aleatórios (inicialização do LoRA, embaralhamento, dropout). Mesma semente + "
        "mesmos dados + mesmo hardware ≈ mesmo resultado: essencial para comparar experimentos.",
        "min": 0, "max": 2**31 - 1, "step": 1,
    },
    "lr_scheduler": {
        "label": "LR scheduler",
        "help": "Como a learning rate evolui após o warmup. 'cosine' decai suavemente até ~0; 'linear' decai em "
        "linha reta; 'constant' mantém fixa.",
        "options": ["cosine", "linear", "constant", "constant_with_warmup"],
    },
    "gradient_checkpointing": {
        "label": "Gradient checkpointing",
        "help": "Descarta ativações intermediárias no forward e as recalcula no backward: menos memória, ~30% mais "
        "lento. Útil para sequências longas.",
    },
    "use_qlora": {
        "label": "QLoRA (4-bit)",
        "help": "Carrega o modelo base quantizado em 4 bits (NF4) e treina LoRA por cima. Requer GPU NVIDIA + "
        "bitsandbytes. Não funciona em CPU — o treino falhará com uma mensagem explicativa.",
    },
    "max_steps": {
        "label": "Max steps",
        "help": "Se > 0, interrompe após N atualizações (ignora epochs). Use para testar o pipeline rapidamente.",
        "min": -1, "max": 100000, "step": 1,
    },
}
