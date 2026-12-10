// Tipos espelhando os schemas Pydantic do backend (backend/app/api/schemas).

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

export interface GenerationParams {
  temperature: number;
  top_p: number;
  top_k: number;
  max_new_tokens: number;
  repetition_penalty: number;
  context_window: number;
  enable_thinking: boolean;
  seed: number | null;
}

export interface Source {
  document_id: string;
  filename: string;
  chunk_index: number;
  text: string;
  score: number;
}

export interface MessageMeta {
  sources?: Source[];
  ttft_ms?: number | null;
  tokens_per_second?: number | null;
  finish_reason?: string | null;
  error?: string | null;
  params?: Partial<GenerationParams>;
}

export interface ChatMessage {
  id: number;
  role: "user" | "assistant" | "system";
  content: string;
  thinking: string | null;
  status: "complete" | "interrupted" | "error" | "streaming";
  model_key: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  latency_ms: number | null;
  meta: MessageMeta;
  created_at: string;
}

export interface Conversation {
  id: string;
  title: string;
  model_key: string | null;
  settings: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ConversationDetail extends Conversation {
  messages: ChatMessage[];
  has_more: boolean;
}

export interface RegisteredModel {
  id: number;
  key: string;
  display_name: string;
  provider: "transformers" | "ollama";
  kind: "base" | "adapter";
  source: string;
  revision: string | null;
  base_model_id: number | null;
  path: string | null;
  license: string | null;
  parameters: Record<string, unknown>;
  description: string | null;
  created_at: string;
  is_active: boolean;
}

export interface ModelStatus {
  status: "unloaded" | "loading" | "loaded" | "error";
  model_key: string | null;
  loading_model_key: string | null;
  loading_elapsed_s: number | null;
  provider: string | null;
  generating: boolean;
  error: string | null;
  default_provider: string;
  info: {
    key: string;
    provider: string;
    source: string;
    memory_bytes: number | null;
    load_seconds: number | null;
    details: Record<string, unknown>;
  } | null;
}

export interface DatasetVersion {
  id: number;
  version: number;
  record_count: number;
  train_count: number;
  val_count: number;
  validation_ratio: number;
  seed: number;
  checksum: string;
  notes: string | null;
  created_at: string;
}

export interface Dataset {
  id: string;
  name: string;
  description: string | null;
  source: string;
  license: string | null;
  created_at: string;
  updated_at: string;
  stats: { records: number; valid: number; invalid: number };
  versions: DatasetVersion[];
}

export interface Turn {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface DatasetRecord {
  id: number;
  messages: Turn[];
  source: string | null;
  is_valid: boolean;
  validation_errors: string[];
  created_at: string;
  updated_at: string;
}

export interface TrainingMetric {
  step: number;
  epoch: number | null;
  loss: number | null;
  eval_loss: number | null;
  learning_rate: number | null;
  grad_norm: number | null;
}

export interface JobLog {
  id: number;
  level: string;
  message: string;
  created_at: string;
}

export interface TrainingJob {
  id: string;
  name: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled" | "cancelling";
  base_model_id: number;
  dataset_version_id: number;
  hyperparameters: Record<string, unknown>;
  current_epoch: number | null;
  current_step: number | null;
  total_steps: number | null;
  last_loss: number | null;
  last_eval_loss: number | null;
  learning_rate: number | null;
  hardware: Record<string, unknown>;
  summary: Record<string, unknown>;
  output_dir: string | null;
  adapter_model_id: number | null;
  error: string | null;
  notes: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  base_model_key: string | null;
  dataset_name: string | null;
  dataset_version_number: number | null;
  adapter_key: string | null;
  eta_seconds: number | null;
}

export interface TrainingJobDetail extends TrainingJob {
  metrics: TrainingMetric[];
  logs: JobLog[];
}

export interface HyperparamDoc {
  label: string;
  help: string;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
}

export interface Experiment {
  id: string;
  name: string;
  status: string;
  date: string | null;
  base_model: string | null;
  dataset: string | null;
  dataset_version: number | null;
  dataset_checksum: string | null;
  hyperparameters: Record<string, unknown>;
  hardware: Record<string, unknown>;
  metrics: Record<string, number | null>;
  adapter_key: string | null;
  evaluations: { id: string; name: string; status: string; summary: Record<string, unknown> }[];
}

export interface EvaluationVariantSummary {
  mean_auto_score: number | null;
  mean_consistency: number | null;
  mean_latency_ms: number | null;
  tokens_per_second: number | null;
  prompts_evaluated: number;
  perplexity: { perplexity: number | null; tokens?: number; reason?: string };
}

export interface Evaluation {
  id: string;
  name: string;
  status: "queued" | "running" | "completed" | "failed";
  base_model_id: number;
  adapter_model_id: number | null;
  training_job_id: string | null;
  prompt_set: string;
  dataset_version_id: number | null;
  config: Record<string, unknown>;
  summary: Partial<Record<"base" | "adapter", EvaluationVariantSummary>>;
  error: string | null;
  created_at: string;
  finished_at: string | null;
}

export interface EvaluationResult {
  id: number;
  prompt_id: string;
  variant: "base" | "adapter";
  prompt: string;
  output: string;
  latency_ms: number | null;
  completion_tokens: number | null;
  checks: Record<string, boolean>;
  auto_score: number | null;
  consistency: number | null;
  human_score: number | null;
}

export interface EvaluationDetail extends Evaluation {
  results: EvaluationResult[];
  logs: JobLog[];
}

export interface RagDocument {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  sha256: string;
  status: "queued" | "processing" | "indexed" | "failed";
  chunk_count: number | null;
  char_count: number | null;
  chunk_size: number;
  chunk_overlap: number;
  embedding_model: string;
  error: string | null;
  created_at: string;
}

export interface ServiceCheck {
  ok: boolean;
  latency_ms: number | null;
  detail: string;
}

export interface Health {
  status: "ok" | "degraded";
  services: Record<string, ServiceCheck>;
  optional: string[];
}

export interface InferenceLogRow {
  id: number;
  created_at: string;
  model_key: string;
  provider: string;
  status: string;
  latency_ms: number | null;
  ttft_ms: number | null;
  tokens_per_second: number | null;
  completion_tokens: number | null;
  prompt_tokens: number | null;
  used_rag: boolean;
}

export interface Metrics {
  generated_at: string;
  uptime_s: number;
  model: ModelStatus;
  system: {
    ram_total_bytes: number;
    ram_available_bytes: number;
    ram_percent: number;
    cpu_percent: number;
    cpu_count: number;
    backend_rss_bytes: number;
    scope: string;
  };
  inference: {
    count: number;
    errors: number;
    avg_latency_ms: number | null;
    avg_ttft_ms: number | null;
    avg_tokens_per_second: number | null;
    total_completion_tokens: number;
    total_prompt_tokens: number;
    history: InferenceLogRow[];
  };
  counts: { conversations: number; messages: number; rag_documents: number; rag_vectors: number | null };
  training: {
    id: string;
    name: string;
    status: string;
    last_loss: number | null;
    last_eval_loss: number | null;
    created_at: string;
    current_step: number | null;
    total_steps: number | null;
  }[];
  unavailable: Record<string, string>;
}
