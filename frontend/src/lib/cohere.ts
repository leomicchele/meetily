import { invoke } from '@tauri-apps/api/core';
import { DEFAULT_COHERE_MODEL } from '@/constants/modelDefaults';
import type { ModelStatus } from '@/lib/parakeet';

/** Provider id shared by saved config, import and retranscription. */
export const COHERE_PROVIDER = 'cohereTranscribe' as const;
export const COHERE_MODEL = DEFAULT_COHERE_MODEL;
export const COHERE_DISPLAY_NAME = 'Cohere Transcribe 2';

export interface CohereModelInfo {
  name: string;
  path: string;
  size_mb: number;
  status: ModelStatus;
  description?: string;
  /** Space used by an unfinished download */
  partial_mb: number;
}

const COHERE_LANGUAGES = new Set([
  'auto', 'ar', 'de', 'el', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'vi', 'zh',
]);

/** Languages the provider can be asked for. Only Cohere restricts the list. */
export function filterLanguagesForProvider<T extends { code: string }>(
  provider: string | undefined,
  languages: T[]
): T[] {
  return provider === COHERE_PROVIDER
    ? languages.filter(({ code }) => COHERE_LANGUAGES.has(code))
    : languages;
}

/** Cohere rejects unsupported languages, so those fall back to automatic detection. */
export function resolveTranscriptionLanguage(provider: string | undefined, language: string): string {
  return provider === COHERE_PROVIDER && !COHERE_LANGUAGES.has(language) ? 'auto' : language;
}

export class CohereAPI {
  static async init(): Promise<void> {
    await invoke('cohere_init');
  }

  static async getAvailableModels(): Promise<CohereModelInfo[]> {
    return await invoke('cohere_get_available_models');
  }

  static async isRuntimeAvailable(): Promise<boolean> {
    return await invoke('cohere_is_runtime_available');
  }

  static async downloadModel(modelName: string): Promise<void> {
    await invoke('cohere_download_model', { modelName });
  }

  static async cancelDownload(modelName: string): Promise<void> {
    await invoke('cohere_cancel_download', { modelName });
  }

  static async deleteModel(modelName: string): Promise<void> {
    await invoke('cohere_delete_model', { modelName });
  }
}
