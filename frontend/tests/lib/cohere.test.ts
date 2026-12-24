import { describe, expect, test } from 'bun:test';

import { LANGUAGES } from '../../src/constants/languages';
import {
  filterLanguagesForProvider,
  resolveTranscriptionLanguage,
} from '../../src/lib/cohere';

describe('Cohere language support', () => {
  test('offers automatic detection plus only the 14 supported languages', () => {
    const codes = filterLanguagesForProvider('cohereTranscribe', LANGUAGES).map(({ code }) => code);
    expect(codes[0]).toBe('auto');
    expect(codes.slice(1).sort()).toEqual([
      'ar', 'de', 'el', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'vi', 'zh',
    ]);
  });

  test('falls back to auto for languages Cohere cannot transcribe', () => {
    expect(resolveTranscriptionLanguage('cohereTranscribe', 'es')).toBe('es');
    expect(resolveTranscriptionLanguage('cohereTranscribe', 'auto')).toBe('auto');
    expect(resolveTranscriptionLanguage('cohereTranscribe', 'ru')).toBe('auto');
    expect(resolveTranscriptionLanguage('cohereTranscribe', 'auto-translate')).toBe('auto');
  });

  test('leaves other providers untouched', () => {
    for (const provider of ['localWhisper', 'whisper', 'parakeet', undefined]) {
      expect(filterLanguagesForProvider(provider, LANGUAGES)).toEqual(LANGUAGES);
      expect(resolveTranscriptionLanguage(provider, 'ru')).toBe('ru');
      expect(resolveTranscriptionLanguage(provider, 'auto-translate')).toBe('auto-translate');
    }
  });
});
