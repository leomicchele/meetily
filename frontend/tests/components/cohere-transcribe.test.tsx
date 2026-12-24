import React from 'react';
import { afterAll, afterEach, beforeEach, describe, expect, mock, test } from 'bun:test';
import { act, create, type ReactTestInstance, type ReactTestRenderer } from 'react-test-renderer';

const originals = await Promise.all([
  '@tauri-apps/api/core',
  '@tauri-apps/api/event',
  'sonner',
  'next/navigation',
  '../../src/components/Sidebar/SidebarProvider',
  '../../src/lib/analytics',
  '../../src/components/ui/select',
  '../../src/components/ui/dialog',
  '../../src/components/WhisperModelManager',
  '../../src/components/ParakeetModelManager',
].map(async path => [path, { ...await import(path) }] as const));
afterAll(() => { for (const [path, exports] of originals) mock.module(path, () => exports); });

const MODEL = 'cohere-transcribe-2.0-Q8_0';
const model = (status: unknown) => ({ name: MODEL, path: '', size_mb: 2243, status, description: '', partial_mb: 0 });

let responses: Record<string, unknown>;
const invoke = mock(async (command: string, _args?: Record<string, unknown>): Promise<unknown> => {
  const response = responses[command];
  if (response instanceof Error) throw response.message; // Tauri rejects with plain strings
  return response ?? null;
});
const handlers = new Map<string, Set<(event: { payload: any }) => void>>();
const emit = (name: string, payload: any) =>
  act(async () => { handlers.get(name)?.forEach(handler => handler({ payload })); });
mock.module('@tauri-apps/api/core', () => ({ invoke }));
mock.module('@tauri-apps/api/event', () => ({
  listen: async (name: string, handler: (event: { payload: any }) => void) => {
    if (!handlers.has(name)) handlers.set(name, new Set());
    handlers.get(name)!.add(handler);
    return () => handlers.get(name)!.delete(handler);
  },
}));
const notify = mock(() => {});
const customToast = mock((_render: () => React.ReactElement<any>, _options: unknown) => {});
mock.module('sonner', () => ({
  toast: { info: notify, error: notify, success: notify, warning: notify, custom: customToast, dismiss: notify },
}));
mock.module('../../src/lib/analytics', () => ({ default: { track: async () => {}, trackError: async () => {} } }));
mock.module('next/navigation', () => ({ useRouter: () => ({ push() {} }) }));
mock.module('../../src/components/Sidebar/SidebarProvider', () => ({ useSidebar: () => ({ refetchMeetings() {} }) }));
const Container = ({ children }: { children?: React.ReactNode }) => <div>{children}</div>;
const Select = ({ children, value, onValueChange }: any) => <div data-value={value} data-change={onValueChange}>{children}</div>;
const SelectItem = ({ children, value }: any) => <div data-option={value}>{children}</div>;
mock.module('../../src/components/ui/select', () => ({
  Select, SelectItem, SelectContent: Container, SelectTrigger: Container, SelectValue: () => null,
}));
mock.module('../../src/components/ui/dialog', () => ({
  Dialog: Container, DialogContent: Container, DialogDescription: Container,
  DialogFooter: Container, DialogHeader: Container, DialogTitle: Container,
}));
mock.module('../../src/components/WhisperModelManager', () => ({ ModelManager: () => 'whisper-manager' }));
mock.module('../../src/components/ParakeetModelManager', () => ({ ParakeetModelManager: () => 'parakeet-manager' }));

const { CohereModelManager } = await import('../../src/components/CohereModelManager');
const { TranscriptSettings } = await import('../../src/components/TranscriptSettings');
const { LanguageSelection } = await import('../../src/components/LanguageSelection');
const { RetranscribeDialog } = await import('../../src/components/MeetingDetails/RetranscribeDialog');
const { ImportAudioDialog } = await import('../../src/components/ImportAudio/ImportAudioDialog');
const { DownloadProgressToastProvider } = await import('../../src/components/shared/DownloadProgressToast');
const { ConfigProvider, useConfig } = await import('../../src/contexts/ConfigContext');
const { useModalState } = await import('../../src/hooks/useModalState');

let renderer: ReactTestRenderer;
const render = (element: React.ReactElement) => act(async () => { renderer = create(element); });
const textOf = (node: ReactTestInstance | string): string =>
  typeof node === 'string' ? node : node.children.map(textOf).join('');
const text = () => textOf(renderer.root);
const button = (label: string) =>
  renderer.root.findAllByType('button').find(node => textOf(node).trim() === label || node.props.title === label);
const click = (label: string) =>
  act(async () => { await button(label)!.props.onClick({ stopPropagation() {} }); });
const options = () => renderer.root.findAll(node => node.type === 'div' && 'data-option' in node.props)
  .map(node => node.props['data-option']);
const called = (command: string) => invoke.mock.calls.filter(([name]) => name === command).map(([, args]) => args);

const storage = new Map<string, string>();
const saved = ['window', 'localStorage'].map(name => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
beforeEach(() => {
  invoke.mockClear();
  handlers.clear();
  storage.clear();
  responses = {
    get_ollama_models: [],
    cohere_get_available_models: [model('Missing')],
    cohere_is_runtime_available: true,
  };
  Object.defineProperty(globalThis, 'window', { configurable: true, value: {} });
  Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: { getItem: (k: string) => storage.get(k) ?? null, setItem: (k: string, v: string) => storage.set(k, v) },
  });
});
afterEach(async () => {
  await act(async () => renderer.unmount());
  for (const [name, descriptor] of saved) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else Reflect.deleteProperty(globalThis, name);
  }
});

describe('CohereModelManager', () => {
  test('missing: downloads, shows progress, and becomes ready without switching engines', async () => {
    const onModelSelect = mock(() => {});
    responses.cohere_download_model = new Promise(() => {});
    await render(<CohereModelManager onModelSelect={onModelSelect} />);
    await act(async () => { button('Download')!.props.onClick({ stopPropagation() {} }); });
    expect(called('cohere_download_model')).toEqual([{ modelName: MODEL }]);
    expect(text()).toContain('0%');

    await emit('cohere-model-download-progress', { modelName: MODEL, progress: 42, status: 'downloading' });
    expect(text()).toContain('42%');
    await emit('cohere-model-download-complete', { modelName: MODEL });
    expect(text()).toContain('Ready');
    expect(onModelSelect).not.toHaveBeenCalled();
    expect(called('api_save_transcript_config')).toEqual([]);
  });

  test('downloading: resumes the reported progress and cancels', async () => {
    responses.cohere_get_available_models = [model({ Downloading: { progress: 17 } })];
    await render(<CohereModelManager />);
    expect(text()).toContain('17%');
    await click('Cancel');
    expect(called('cohere_cancel_download')).toEqual([{ modelName: MODEL }]);
    expect(text()).toContain('Cancelling');
    await emit('cohere-model-download-progress', { modelName: MODEL, progress: 0, status: 'cancelled' });
    expect(button('Download')).toBeDefined();
  });

  test('available: saves provider and model, then deletes', async () => {
    const onModelSelect = mock(() => {});
    responses.cohere_get_available_models = [model('Available')];
    await render(<CohereModelManager onModelSelect={onModelSelect} />);
    await act(async () => {
      await renderer.root.findByProps({ 'data-testid': 'cohere-model-card' }).props.onClick();
    });
    expect(called('api_save_transcript_config')).toEqual([{ provider: 'cohereTranscribe', model: MODEL, apiKey: null }]);
    expect(onModelSelect).toHaveBeenCalledWith(MODEL);

    responses.cohere_get_available_models = [model('Missing')];
    await click('Delete model to free up space');
    expect(called('cohere_delete_model')).toEqual([{ modelName: MODEL }]);
    expect(button('Download')).toBeDefined();
  });

  test('runtime unavailable: explains why and blocks download and selection', async () => {
    responses.cohere_is_runtime_available = false;
    await render(<CohereModelManager />);
    expect(text()).toContain("isn't available in this build");
    expect(button('Download')!.props.disabled).toBe(true);

    await act(async () => renderer.unmount());
    responses.cohere_get_available_models = [model('Available')];
    await render(<CohereModelManager />);
    await act(async () => {
      await renderer.root.findByProps({ 'data-testid': 'cohere-model-card' }).props.onClick();
    });
    expect(called('api_save_transcript_config')).toEqual([]);
  });

  test('failed and corrupted downloads can be retried', async () => {
    responses.cohere_download_model = new Error('Disk is full');
    await render(<CohereModelManager />);
    await click('Download');
    expect(text()).toContain('Disk is full');
    expect(button('Retry')).toBeDefined();

    await act(async () => renderer.unmount());
    responses.cohere_get_available_models = [model({ Corrupted: { file_size: 1, expected_min_size: 2 } })];
    await render(<CohereModelManager />);
    expect(button('Delete')).toBeDefined();
    expect(button('Re-download')).toBeDefined();
  });

  test('an unfinished download can be discarded', async () => {
    responses.cohere_get_available_models = [{ ...model('Missing'), partial_mb: 1143 }];
    await render(<CohereModelManager />);
    responses.cohere_get_available_models = [model('Missing')];
    const discard = renderer.root.findAllByType('button').find(node => textOf(node).startsWith('Discard partial download'));
    await act(async () => { await discard!.props.onClick(); });
    expect(called('cohere_delete_model')).toEqual([{ modelName: MODEL }]);
    expect(text()).not.toContain('Discard');
  });

  test('reports a failure to load the model list', async () => {
    responses.cohere_init = new Error('No models folder');
    await render(<CohereModelManager />);
    expect(text()).toContain('No models folder');
  });
});

test('settings list Cohere after the existing engines and never ask for an API key', async () => {
  await render(<TranscriptSettings
    transcriptModelConfig={{ provider: 'localWhisper', model: 'large-v3' }} setTranscriptModelConfig={() => {}} />);
  expect(options()).toEqual(['parakeet', 'localWhisper', 'cohereTranscribe']);
  expect(text()).toContain('Parakeet (Recommended');
  expect(text()).toContain('Cohere Transcribe 2 (High Accuracy)');
  expect(text()).toContain('whisper-manager');

  const select = renderer.root.find(node => node.type === 'div' && 'data-change' in node.props);
  await act(async () => select.props['data-change']('cohereTranscribe'));
  expect(button('Download')).toBeDefined();
  expect(text()).not.toContain('API Key');
  expect(called('api_get_transcript_api_key')).toEqual([]);
});

let config: ReturnType<typeof useConfig>;
function Language() {
  config = useConfig();
  return <LanguageSelection selectedLanguage={config.selectedLanguage}
    onLanguageChange={config.setSelectedLanguage} provider={config.transcriptModelConfig.provider} />;
}
const syncedLanguages = () => called('set_language_preference').map(args => args!.language);

describe('live recording language', () => {
  test('the engine never changes the language sent, because it may belong to a running recording', async () => {
    storage.set('primaryLanguage', 'ru');
    responses.api_get_transcript_config = { provider: 'localWhisper', model: 'large-v3' };
    await render(<ConfigProvider><Language /></ConfigProvider>);
    expect(syncedLanguages()).toEqual(['ru']);

    await act(async () => config.setTranscriptModelConfig({ provider: 'cohereTranscribe', model: MODEL }));
    expect(syncedLanguages()).toEqual(['ru']);
    const select = renderer.root.findByType('select');
    expect(select.props.value).toBe('auto');
    expect(select.findAllByType('option')).toHaveLength(15);
    expect(text()).toContain("Russian isn't supported");
    expect(storage.get('primaryLanguage')).toBe('ru');

    await act(async () => select.props.onChange({ target: { value: 'es' } }));
    expect([...new Set(syncedLanguages())]).toEqual(['ru', 'es']);
  });

  test('Whisper and Parakeet keep sending the stored language', async () => {
    storage.set('primaryLanguage', 'auto-translate');
    for (const provider of ['localWhisper', 'parakeet']) {
      invoke.mockClear();
      responses.api_get_transcript_config = { provider, model: 'model' };
      await render(<ConfigProvider><Language /></ConfigProvider>);
      expect(syncedLanguages()).toEqual(['auto-translate']);
      expect(renderer.root.findByType('select').findAllByType('option').length).toBe(provider === 'parakeet' ? 2 : 101);
      if (provider === 'localWhisper') await act(async () => renderer.unmount());
    }
  });
});

describe('retranscription', () => {
  const start = async (provider: string, models: Record<string, unknown>) => {
    storage.set('primaryLanguage', 'ru');
    Object.assign(responses, { api_get_transcript_config: { provider, model: MODEL }, ...models });
    // Load the saved configuration before opening the dialog, as in the app.
    const tree = (open: boolean) => <ConfigProvider><RetranscribeDialog open={open} onOpenChange={() => {}}
      meetingId="m" meetingFolderPath="/m" /></ConfigProvider>;
    await render(tree(false));
    await act(async () => renderer.update(tree(true)));
    const languages = options();
    await act(async () => {
      await renderer.root.findAllByType('button').find(node => textOf(node).includes('Start'))!.props.onClick();
    });
    return { languages, request: called('start_retranscription_command')[0] };
  };

  test('selects the configured Cohere model and falls back to automatic detection', async () => {
    const { languages, request } = await start('cohereTranscribe', {
      whisper_get_available_models: [{ name: 'small', size_mb: 1, status: 'Available' }],
      parakeet_get_available_models: [],
      cohere_get_available_models: [model('Available')],
    });
    expect(languages).toContain('es');
    expect(languages).not.toContain('ru');
    expect(languages).not.toContain('auto-translate');
    expect(languages).toContain(`cohereTranscribe:${MODEL}`);
    expect(request).toMatchObject({ provider: 'cohereTranscribe', model: MODEL, language: null });
  });

  test('keeps the first existing engine as fallback and its language', async () => {
    const { request } = await start('deepgram', {
      whisper_get_available_models: [{ name: 'small', size_mb: 1, status: 'Available' }],
      parakeet_get_available_models: [],
      cohere_get_available_models: [model('Available')],
    });
    expect(request).toMatchObject({ provider: 'whisper', model: 'small', language: 'ru' });
  });

  test('does not offer a Cohere model that is not downloaded', async () => {
    const { languages } = await start('localWhisper', {
      whisper_get_available_models: [], parakeet_get_available_models: [],
    });
    expect(languages.filter((value: string) => value.startsWith('cohereTranscribe'))).toEqual([]);
  });
});

test('import sends the Cohere provider and automatic detection for an unsupported language', async () => {
  storage.set('primaryLanguage', 'auto-translate');
  Object.assign(responses, {
    api_get_transcript_config: { provider: 'cohereTranscribe', model: MODEL },
    whisper_get_available_models: [], parakeet_get_available_models: [],
    cohere_get_available_models: [model('Available')],
    validate_audio_file_command: { path: '/a.wav', filename: 'a', duration_seconds: 1, size_bytes: 1, format: 'WAV' },
  });
  const tree = (open: boolean) => <ConfigProvider>
    <ImportAudioDialog open={open} onOpenChange={() => {}} preselectedFile="/a.wav" />
  </ConfigProvider>;
  await render(tree(false));
  await act(async () => renderer.update(tree(true)));
  await click('Advanced Options');
  expect(options()).not.toContain('auto-translate');
  expect(options()).toContain('es');
  await click('Import');
  expect(called('start_import_audio_command')[0])
    .toMatchObject({ provider: 'cohereTranscribe', model: MODEL, language: null });
});

test('download toasts cover Cohere and keep the Parakeet ones', async () => {
  await render(<DownloadProgressToastProvider />);
  for (const [engine, name, total] of [['parakeet', 'Parakeet', 670], ['cohere', 'Cohere', 2243]] as const) {
    await emit(`${engine}-model-download-progress`, { modelName: engine, progress: 10, status: 'downloading' });
    expect(customToast.mock.calls.at(-1)![0]().props.download).toMatchObject({
      displayName: `Transcription Model (${name})`, progress: 10, totalMb: total, status: 'downloading',
    });
    await emit(`${engine}-model-download-error`, { modelName: engine, error: 'disk full' });
    expect(customToast.mock.calls.at(-1)![0]().props.download).toMatchObject({
      status: 'error', error: 'Storage error - Check available disk space',
    });
    await emit(`${engine}-model-download-complete`, { modelName: engine });
    expect(customToast.mock.calls.at(-1)![0]().props.download).toMatchObject({ status: 'completed', progress: 100 });
  }
});

test('the setup modal closes when the configured Cohere model finishes downloading', async () => {
  let state: ReturnType<typeof useModalState>;
  const realSetTimeout = globalThis.setTimeout;
  function Modal({ provider }: { provider: 'cohereTranscribe' | 'localWhisper' }) {
    state = useModalState(React.useMemo(() => ({ provider, model: MODEL }), [provider]));
    return null;
  }
  try {
    globalThis.setTimeout = ((callback: () => void, delay?: number) =>
      delay === 1500 ? (callback(), 0) : realSetTimeout(callback, delay)) as any;
    await render(<Modal provider="localWhisper" />);
    await act(async () => state.showModal('modelSelector'));
    await emit('cohere-model-download-complete', { modelName: MODEL });
    expect(state!.modals.modelSelector).toBe(true);
    await act(async () => renderer.update(<Modal provider="cohereTranscribe" />));
    await emit('cohere-model-download-complete', { modelName: MODEL });
    expect(state!.modals.modelSelector).toBe(false);
  } finally {
    globalThis.setTimeout = realSetTimeout;
  }
});
