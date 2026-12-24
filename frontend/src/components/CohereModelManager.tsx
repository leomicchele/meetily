import React, { useState, useEffect } from 'react';
import { listen } from '@tauri-apps/api/event';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import { Trash2 } from 'lucide-react';
import {
  COHERE_DISPLAY_NAME,
  COHERE_MODEL,
  COHERE_PROVIDER,
  CohereAPI,
  type CohereModelInfo,
} from '@/lib/cohere';
import { formatFileSize, type ModelStatus, type ParakeetDownloadProgressEvent } from '@/lib/parakeet';

interface CohereModelManagerProps {
  selectedModel?: string;
  onModelSelect?: (modelName: string) => void;
}

// Tauri commands reject with plain strings
const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));

const loadModel = async (): Promise<CohereModelInfo> => {
  const model = (await CohereAPI.getAvailableModels()).find(({ name }) => name === COHERE_MODEL);
  if (!model) throw new Error(`${COHERE_MODEL} was not found`);
  return model;
};

const isDownloading = (status: ModelStatus | undefined) =>
  typeof status === 'object' && 'Downloading' in status;

/** Download result toasts come from the app-wide DownloadProgressToast. */
export function CohereModelManager({ selectedModel, onModelSelect }: CohereModelManagerProps) {
  const [model, setModel] = useState<CohereModelInfo | null>(null);
  // Status from download events; newer than the one in `model` when set
  const [liveStatus, setLiveStatus] = useState<ModelStatus | null>(null);
  const [runtimeAvailable, setRuntimeAvailable] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let disposed = false;
    const unlisteners: Array<() => void> = [];

    const subscribe = async <T extends { modelName: string }>(event: string, handler: (payload: T) => void) => {
      const unlisten = await listen<T>(event, ({ payload }) => {
        if (!disposed && payload.modelName === COHERE_MODEL) handler(payload);
      });
      if (disposed) unlisten();
      else unlisteners.push(unlisten);
    };

    // An interrupted download may leave a partial file behind
    const refreshModel = () => loadModel()
      .then(current => { if (!disposed) setModel(current); })
      .catch(err => console.error('Failed to refresh Cohere Transcribe:', err));

    const start = async () => {
      try {
        // Listen before loading so no status change is missed
        await subscribe<ParakeetDownloadProgressEvent>('cohere-model-download-progress', ({ progress, status }) => {
          if (status === 'cancelled') {
            setCancelling(false);
            refreshModel();
          }
          setLiveStatus(status === 'cancelled' ? 'Missing' : { Downloading: { progress } });
        });
        await subscribe('cohere-model-download-complete', () => {
          setCancelling(false);
          setLiveStatus('Available');
        });
        await subscribe<{ modelName: string; error: string }>('cohere-model-download-error', (payload) => {
          setCancelling(false);
          setLiveStatus({ Error: payload.error });
          refreshModel();
        });

        await CohereAPI.init();
        const [loadedModel, available] = await Promise.all([loadModel(), CohereAPI.isRuntimeAvailable()]);
        if (disposed) return;
        setRuntimeAvailable(available);
        setModel(loadedModel);
      } catch (err) {
        console.error('Failed to initialize Cohere Transcribe:', err);
        if (!disposed) setError(errorMessage(err));
      }
    };
    start();

    return () => {
      disposed = true;
      unlisteners.forEach(unlisten => unlisten());
    };
  }, []);

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded-lg p-4">
        <p className="text-sm text-red-800">Failed to load models</p>
        <p className="text-xs text-red-600 mt-1">{error}</p>
      </div>
    );
  }

  if (!model) {
    return <div className="animate-pulse h-20 bg-gray-100 rounded-lg" />;
  }

  const status = liveStatus ?? model.status;
  const isAvailable = status === 'Available';
  const isSelected = isAvailable && selectedModel === model.name;
  const canSelect = isAvailable && runtimeAvailable;
  const progress = typeof status === 'object' && 'Downloading' in status ? status.Downloading.progress : null;
  const downloadError = typeof status === 'object' && 'Error' in status ? status.Error : null;
  const isCorrupted = typeof status === 'object' && 'Corrupted' in status;

  const downloadModel = async () => {
    setLiveStatus({ Downloading: { progress: 0 } });
    try {
      await CohereAPI.downloadModel(model.name);
    } catch (err) {
      console.error('Cohere Transcribe download failed:', err);
      // Keep the outcome if an event already reported it
      setLiveStatus(current => (current && isDownloading(current) ? { Error: errorMessage(err) } : current));
      setCancelling(false);
    }
  };

  const cancelDownload = async () => {
    setCancelling(true);
    try {
      await CohereAPI.cancelDownload(model.name);
    } catch (err) {
      setCancelling(false);
      toast.error('Failed to cancel download', { description: errorMessage(err), duration: 4000 });
    }
  };

  const deleteModel = async () => {
    try {
      await CohereAPI.deleteModel(model.name);
      setModel(await loadModel());
      setLiveStatus(null);
      toast.success(`${COHERE_DISPLAY_NAME} deleted`, {
        description: 'Model removed to free up space',
        duration: 3000,
      });
    } catch (err) {
      toast.error(`Failed to delete ${COHERE_DISPLAY_NAME}`, { description: errorMessage(err), duration: 4000 });
    }
  };

  const selectModel = async () => {
    try {
      await invoke('api_save_transcript_config', { provider: COHERE_PROVIDER, model: model.name, apiKey: null });
      onModelSelect?.(model.name);
      toast.success(`Switched to ${COHERE_DISPLAY_NAME}`, { duration: 3000 });
    } catch (err) {
      toast.error('Failed to save model selection', { description: errorMessage(err), duration: 4000 });
    }
  };

  const buttonClass = 'text-white px-3 py-1.5 rounded-md text-sm font-medium transition-colors disabled:opacity-50 disabled:cursor-not-allowed';

  return (
    <div className="space-y-3">
      {!runtimeAvailable && (
        <div className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-amber-800">
          <p className="text-sm font-medium">{COHERE_DISPLAY_NAME} isn&apos;t available in this build</p>
          <p className="mt-1 text-xs">
            The transcribe-helper component is missing, so this model can&apos;t be downloaded or used. Your other transcription engines still work.
          </p>
        </div>
      )}

      <div
        data-testid="cohere-model-card"
        onClick={() => { if (canSelect) return selectModel(); }}
        className={`rounded-lg border-2 p-4 transition-all ${isSelected
          ? 'border-blue-500 bg-blue-50'
          : isAvailable ? 'border-gray-200 hover:border-gray-300 bg-white' : 'border-gray-200 bg-gray-50'
          } ${canSelect ? 'cursor-pointer' : 'cursor-default'}`}
      >
        <div className="flex items-start justify-between">
          <div className="flex-1">
            <div className="flex items-center gap-2 mb-1">
              <span className="text-2xl">🎯</span>
              <h3 className="font-semibold text-gray-900">{COHERE_DISPLAY_NAME}</h3>
              {isSelected && (
                <span className="bg-blue-600 text-white px-2 py-0.5 rounded-full text-xs font-medium">✓</span>
              )}
            </div>
            <p className="text-sm text-gray-600 ml-9">
              High accuracy • 14 languages • {formatFileSize(Math.round(model.size_mb))}
            </p>
          </div>

          <div className="ml-4 flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
            {isAvailable && (
              <>
                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                <span className="text-xs font-medium text-green-600">Ready</span>
                <button
                  onClick={deleteModel}
                  className="text-gray-400 hover:text-red-600 transition-colors p-1"
                  title="Delete model to free up space"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </>
            )}
            {isCorrupted && (
              <button onClick={deleteModel} className={`${buttonClass} bg-orange-600 hover:bg-orange-700`}>
                Delete
              </button>
            )}
            {!isAvailable && !isCorrupted && progress === null && model.partial_mb > 0 && (
              <button
                onClick={deleteModel}
                className="text-xs text-gray-600 hover:text-red-600 font-medium transition-colors px-2 py-1"
              >
                Discard partial download ({formatFileSize(model.partial_mb)})
              </button>
            )}
            {!isAvailable && progress === null && (
              <button
                onClick={downloadModel}
                disabled={!runtimeAvailable}
                className={`${buttonClass} ${downloadError !== null ? 'bg-red-600 hover:bg-red-700' : 'bg-blue-600 hover:bg-blue-700'}`}
              >
                {downloadError !== null ? 'Retry' : isCorrupted ? 'Re-download' : 'Download'}
              </button>
            )}
          </div>
        </div>

        {downloadError !== null && <p className="text-xs text-red-600 mt-2 ml-9">{downloadError}</p>}
        {isCorrupted && (
          <p className="text-xs text-orange-700 mt-2 ml-9">The model file is incomplete or damaged. Download it again.</p>
        )}

        {progress !== null && (
          <div className="mt-3 pt-3 border-t border-gray-200">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm font-medium text-blue-600">
                {cancelling ? 'Cancelling…' : progress >= 99 ? 'Verifying...' : `Downloading... ${Math.round(progress)}%`}
              </span>
              {!cancelling && (
                <button
                  onClick={cancelDownload}
                  className="text-xs text-gray-600 hover:text-red-600 font-medium transition-colors px-2 py-1 rounded hover:bg-red-50"
                >
                  Cancel
                </button>
              )}
            </div>
            <div className="w-full h-2 bg-gray-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-blue-500 to-blue-600 rounded-full transition-all duration-300"
                style={{ width: `${progress}%` }}
              />
            </div>
            <p className="text-xs text-gray-500 mt-1">
              {formatFileSize(Math.round(model.size_mb * progress / 100))} / {formatFileSize(Math.round(model.size_mb))}
            </p>
          </div>
        )}
      </div>

      {isSelected && (
        <p className="text-xs text-gray-500 text-center pt-2">Using {COHERE_DISPLAY_NAME} for transcription</p>
      )}
    </div>
  );
}
