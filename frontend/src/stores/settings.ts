// Preferências locais (localStorage) com um mini-store reativo baseado em useSyncExternalStore.
// Sem dependência extra: o estado é pequeno e só o navegador precisa dele.

import { useSyncExternalStore } from "react";
import type { GenerationParams } from "@/types/api";

export type Theme = "light" | "dark" | "system";

export interface LocalSettings {
  apiKey: string;
  theme: Theme;
  params: GenerationParams;
  systemPrompt: string;
  useRag: boolean;
  ragTopK: number;
  ragThreshold: number;
}

// Defaults do modo "non-thinking" recomendados no model card do Qwen3.
export const DEFAULT_PARAMS: GenerationParams = {
  temperature: 0.7,
  top_p: 0.8,
  top_k: 20,
  max_new_tokens: 512,
  repetition_penalty: 1.05,
  context_window: 4096,
  enable_thinking: false,
  seed: null,
};

const KEY = "alchat.settings";
const THEME_KEY = "alchat.theme";

function load(): LocalSettings {
  const base: LocalSettings = {
    apiKey: "",
    theme: (localStorage.getItem(THEME_KEY) as Theme) || "system",
    params: DEFAULT_PARAMS,
    systemPrompt: "",
    useRag: false,
    ragTopK: 4,
    ragThreshold: 0.35,
  };
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
    return { ...base, ...saved, params: { ...DEFAULT_PARAMS, ...(saved.params || {}) } };
  } catch {
    return base;
  }
}

let state = load();
const listeners = new Set<() => void>();

export function getSettings(): LocalSettings {
  return state;
}

export function updateSettings(patch: Partial<LocalSettings>): void {
  state = { ...state, ...patch };
  localStorage.setItem(KEY, JSON.stringify(state));
  if (patch.theme) {
    localStorage.setItem(THEME_KEY, patch.theme);
    applyTheme(patch.theme);
  }
  listeners.forEach((l) => l());
}

export function useSettings(): LocalSettings {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => state,
  );
}

export function applyTheme(theme: Theme): void {
  const dark = theme === "dark" || (theme === "system" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}
