import React, { useState } from 'react';
import { useAppDispatch, useAppSelector } from '../store/hooks';
import {
  resetInferenceConfig,
  selectInferenceConfig,
  selectInferenceConfigJson,
  updateInferenceField,
} from '../store/slices/inferenceSlice';
import { setDrawerOpen } from '../store/slices/uiSlice';

export const DeveloperDrawer: React.FC = () => {
  const dispatch = useAppDispatch();
  const isOpen = useAppSelector((state) => state.ui.isDrawerOpen);
  const config = useAppSelector(selectInferenceConfig);
  const configJson = useAppSelector(selectInferenceConfigJson);
  const [copiedJson, setCopiedJson] = useState(false);

  const handleCopyJson = async () => {
    try {
      await navigator.clipboard.writeText(configJson);
      setCopiedJson(true);
      setTimeout(() => setCopiedJson(false), 1600);
    } catch {
      // Clipboard fallback ignored
    }
  };

  return (
    <aside
      aria-hidden={!isOpen}
      className={`flex-shrink-0 flex flex-col bg-surface-container-low/95 backdrop-blur-2xl transition-[width,opacity] duration-300 ease-in-out z-30 shadow-2xl overflow-hidden border-l border-outline-variant/40 ${
        isOpen
          ? 'w-96 opacity-100 pointer-events-auto'
          : 'w-0 opacity-0 pointer-events-none border-l-0'
      }`}
    >
      <div className="w-96 h-full flex flex-col">
        {/* Drawer Header */}
        <div className="p-space-md flex flex-col gap-space-xs bg-surface-container/40 border-b border-surface-variant/40">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span className="material-symbols-outlined text-primary text-[20px]">
                tune
              </span>
              <h3 className="font-headline-md text-headline-md tracking-tight text-on-surface">
                Inference Config
              </h3>
            </div>
            <div className="flex items-center gap-1">
              <button
                className="px-2 py-1 rounded text-label-sm font-label-sm text-outline hover:text-on-surface hover:bg-surface-container transition-colors cursor-pointer"
                onClick={() => dispatch(resetInferenceConfig())}
                title="Reset hyperparameters to defaults"
                type="button"
              >
                Reset
              </button>
              <button
                aria-label="Close Config Panel"
                className="w-7 h-7 rounded hover:bg-surface-container text-outline hover:text-on-surface flex items-center justify-center transition-colors cursor-pointer"
                onClick={() => dispatch(setDrawerOpen(false))}
                title="Close Config Panel"
                type="button"
              >
                <span className="material-symbols-outlined text-[18px]">close</span>
              </button>
            </div>
          </div>
          <div className="flex items-center justify-between text-outline font-label-sm text-label-sm">
            <span className="font-code-inline text-[11px] text-primary">
              POST /api/v1/answers
            </span>
            <span className="px-1.5 py-0.5 rounded bg-primary/10 text-primary font-medium text-[10px]">
              Active Stream
            </span>
          </div>
        </div>

        {/* Controls Container */}
        <div className="flex-1 overflow-y-auto p-space-md space-y-space-md">
          {/* Hyperparameter Group 1: Retrieval & Filtering */}
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline">
                Vector Search (RAG)
              </span>
              <span className="font-label-sm text-[10px] text-primary">
                Hybrid Vector + FTS
              </span>
            </div>

            {/* top_k */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">top_k</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.top_k}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={25}
                min={1}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'top_k',
                      value: parseInt(e.target.value, 10),
                    })
                  )
                }
                step={1}
                type="range"
                value={config.top_k}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>1</span>
                <span>25</span>
              </div>
            </div>

            {/* retrieval_top_k */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">retrieval_top_k</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.retrieval_top_k}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={50}
                min={1}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'retrieval_top_k',
                      value: parseInt(e.target.value, 10),
                    })
                  )
                }
                step={1}
                type="range"
                value={config.retrieval_top_k}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>1</span>
                <span>50</span>
              </div>
            </div>

            {/* min_relevance_score */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">min_relevance_score</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.min_relevance_score.toFixed(2)}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={1}
                min={0}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'min_relevance_score',
                      value: parseFloat(e.target.value),
                    })
                  )
                }
                step={0.05}
                type="range"
                value={config.min_relevance_score}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>0.00</span>
                <span>1.00</span>
              </div>
            </div>
          </div>

          <div className="h-px bg-surface-variant/40" />

          {/* Hyperparameter Group 2: Generation Engine */}
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline">
                Generation Sampling
              </span>
              <span className="font-label-sm text-[10px] text-secondary">
                LLM Core
              </span>
            </div>

            {/* temperature */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">temperature</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.temperature.toFixed(2)}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={2}
                min={0}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'temperature',
                      value: parseFloat(e.target.value),
                    })
                  )
                }
                step={0.05}
                type="range"
                value={config.temperature}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>0.0 (Precise)</span>
                <span>2.0 (Creative)</span>
              </div>
            </div>

            {/* top_p */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">top_p</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.top_p.toFixed(2)}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={1.0}
                min={0.1}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'top_p',
                      value: parseFloat(e.target.value),
                    })
                  )
                }
                step={0.05}
                type="range"
                value={config.top_p}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>0.10</span>
                <span>1.00</span>
              </div>
            </div>

            {/* top_k_sampling */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">top_k_sampling</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.top_k_sampling}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={200}
                min={1}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'top_k_sampling',
                      value: parseInt(e.target.value, 10),
                    })
                  )
                }
                step={1}
                type="range"
                value={config.top_k_sampling}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>1</span>
                <span>200</span>
              </div>
            </div>

            {/* repeat_penalty */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">repeat_penalty</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.repeat_penalty.toFixed(2)}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={2.0}
                min={0.5}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'repeat_penalty',
                      value: parseFloat(e.target.value),
                    })
                  )
                }
                step={0.05}
                type="range"
                value={config.repeat_penalty}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>0.50</span>
                <span>2.00</span>
              </div>
            </div>

            {/* max_tokens */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-label-sm text-label-sm">
                <span className="text-on-surface-variant">max_tokens</span>
                <span className="font-code-inline tabular-nums text-on-surface font-semibold bg-surface-container px-2 py-0.5 rounded">
                  {config.max_tokens}
                </span>
              </div>
              <input
                className="w-full accent-primary h-1 bg-surface-container-highest rounded-lg appearance-none cursor-pointer"
                max={4096}
                min={64}
                onChange={(e) =>
                  dispatch(
                    updateInferenceField({
                      key: 'max_tokens',
                      value: parseInt(e.target.value, 10),
                    })
                  )
                }
                step={64}
                type="range"
                value={config.max_tokens}
              />
              <div className="flex justify-between text-outline text-[10px] font-code-inline">
                <span>64</span>
                <span>4,096</span>
              </div>
            </div>
          </div>

          <div className="h-px bg-surface-variant/40" />

          {/* Hyperparameter Group 3: Feature Toggles */}
          <div className="space-y-3">
            <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline">
              Pipeline Switches
            </span>

            {/* expand_parents */}
            <div className="flex items-center justify-between p-2.5 rounded-xl bg-surface-container/60 hover:bg-surface-container transition-colors">
              <div className="flex flex-col">
                <span className="font-label-md text-label-md text-on-surface">
                  expand_parents
                </span>
                <span className="font-label-sm text-[10px] text-outline">
                  Include hierarchy parent nodes
                </span>
              </div>
              <label className="relative inline-flex items-center cursor-pointer">
                <input
                  checked={config.expand_parents}
                  className="sr-only peer"
                  onChange={(e) =>
                    dispatch(
                      updateInferenceField({
                        key: 'expand_parents',
                        value: e.target.checked,
                      })
                    )
                  }
                  type="checkbox"
                />
                <div className="w-10 h-5 bg-surface-container-highest peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-primary" />
              </label>
            </div>

            {/* rerank */}
            <div className="flex items-center justify-between p-2.5 rounded-xl bg-surface-container/60 hover:bg-surface-container transition-colors">
              <div className="flex flex-col">
                <span className="font-label-md text-label-md text-on-surface">
                  rerank
                </span>
                <span className="font-label-sm text-[10px] text-outline">
                  Cross-encoder relevance scoring
                </span>
              </div>
              <label className="relative inline-flex items-center cursor-pointer">
                <input
                  checked={config.rerank}
                  className="sr-only peer"
                  onChange={(e) =>
                    dispatch(
                      updateInferenceField({
                        key: 'rerank',
                        value: e.target.checked,
                      })
                    )
                  }
                  type="checkbox"
                />
                <div className="w-10 h-5 bg-surface-container-highest peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-primary" />
              </label>
            </div>

            {/* enable_thinking */}
            <div className="flex items-center justify-between p-2.5 rounded-xl bg-surface-container/60 hover:bg-surface-container transition-colors">
              <div className="flex flex-col">
                <span className="font-label-md text-label-md text-on-surface">
                  enable_thinking
                </span>
                <span className="font-label-sm text-[10px] text-outline">
                  Extended reasoning trace stream
                </span>
              </div>
              <label className="relative inline-flex items-center cursor-pointer">
                <input
                  checked={config.enable_thinking}
                  className="sr-only peer"
                  onChange={(e) =>
                    dispatch(
                      updateInferenceField({
                        key: 'enable_thinking',
                        value: e.target.checked,
                      })
                    )
                  }
                  type="checkbox"
                />
                <div className="w-10 h-5 bg-surface-container-highest peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-primary" />
              </label>
            </div>
          </div>

          {/* Live Payload Preview */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline">
                Runtime Payload Preview
              </span>
              <button
                className="text-primary hover:text-primary-fixed text-label-sm font-label-sm cursor-pointer"
                onClick={handleCopyJson}
                type="button"
              >
                {copiedJson ? 'Copied!' : 'Copy JSON'}
              </button>
            </div>
            <div className="rounded-xl bg-surface-container-lowest p-3 font-code-block text-[11px] text-tertiary-fixed leading-relaxed overflow-x-auto shadow-inner border border-surface-variant/30">
              <pre>{configJson}</pre>
            </div>
          </div>

          {/* Backend Route Catalog */}
          <div className="space-y-2 pt-1 pb-4">
            <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline block">
              Backend Route Catalog
            </span>
            <div className="rounded-xl bg-surface-container/60 p-3 space-y-2 font-code-inline text-[11px]">
              <div className="flex items-center justify-between">
                <span className="text-on-surface-variant">POST /api/v1/answers</span>
                <span className="text-primary">RAG</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-on-surface-variant">POST /api/v1/documents/upload</span>
                <span className="text-secondary">Ingest</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-on-surface-variant">GET /api/v1/documents</span>
                <span className="text-tertiary">Corpus</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-on-surface-variant">POST /api/v1/auth/login</span>
                <span className="text-outline">Auth</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
};
