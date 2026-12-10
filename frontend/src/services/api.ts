// Cliente HTTP mínimo. Toda chamada passa por aqui: base URL, chave administrativa e erros padronizados.

import { getSettings } from "@/stores/settings";

export const API_BASE = "/api/v1";

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details?: unknown,
  ) {
    super(message);
  }
}

function headers(extra?: HeadersInit, json = true): Headers {
  const h = new Headers(extra);
  if (json && !h.has("Content-Type")) h.set("Content-Type", "application/json");
  const key = getSettings().apiKey;
  if (key) h.set("X-API-Key", key);
  return h;
}

export async function toApiError(res: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* corpo não-JSON */
  }
  const b = body as { error?: { code: string; message: string; details?: unknown }; detail?: unknown } | null;
  if (b?.error) return new ApiError(res.status, b.error.code, b.error.message, b.error.details);
  if (typeof b?.detail === "string") return new ApiError(res.status, "http_error", b.detail);
  if (Array.isArray(b?.detail)) {
    // Erro de validação do FastAPI/Pydantic
    const msgs = (b!.detail as { loc: unknown[]; msg: string }[]).map((d) => `${d.loc.slice(1).join(".")}: ${d.msg}`);
    return new ApiError(res.status, "validation_failed", msgs.join("; "), b!.detail);
  }
  return new ApiError(res.status, "http_error", `Erro HTTP ${res.status}`);
}

async function request<T>(method: string, path: string, body?: unknown, init?: RequestInit): Promise<T> {
  const isForm = body instanceof FormData;
  const res = await fetch(API_BASE + path, {
    method,
    headers: headers(init?.headers, !isForm),
    body: body === undefined ? undefined : isForm ? body : JSON.stringify(body),
    signal: init?.signal,
  });
  if (!res.ok) throw await toApiError(res);
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  get: <T>(path: string) => request<T>("GET", path),
  post: <T>(path: string, body?: unknown) => request<T>("POST", path, body ?? {}),
  put: <T>(path: string, body: unknown) => request<T>("PUT", path, body),
  patch: <T>(path: string, body: unknown) => request<T>("PATCH", path, body),
  del: (path: string) => request<void>("DELETE", path),
  upload: <T>(path: string, form: FormData) => request<T>("POST", path, form),
  authHeaders: () => headers(),
};

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 401) return "Esta ação exige a chave administrativa. Configure-a em Configurações.";
    return err.message;
  }
  if (err instanceof TypeError) return "Não foi possível falar com o backend. Ele está rodando?";
  return err instanceof Error ? err.message : String(err);
}
