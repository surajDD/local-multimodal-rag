import React from 'react';
import { useAppDispatch, useAppSelector } from '../store/hooks';
import { setActiveCitation } from '../store/slices/chatSlice';

export const SourceInspectorModal: React.FC = () => {
  const dispatch = useAppDispatch();
  const citation = useAppSelector((state) => state.chat.activeCitation);

  if (!citation) return null;

  const handleClose = () => dispatch(setActiveCitation(null));

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-sm p-4"
      onClick={handleClose}
      role="dialog"
      aria-modal="true"
    >
      <div
        className="w-full max-w-xl rounded-2xl bg-surface-container border border-outline-variant/50 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 bg-surface-container-low flex items-center justify-between border-b border-surface-variant/40">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="material-symbols-outlined text-primary text-[20px]">
              auto_stories
            </span>
            <div className="min-w-0">
              <h3 className="font-headline-md text-headline-md text-on-surface truncate">
                {citation.docName}
              </h3>
              <p className="font-label-sm text-label-sm text-outline">
                {citation.pageOrSection} · Relevance{' '}
                <span className="text-primary tabular-nums">
                  {(citation.relevanceScore * 100).toFixed(0)}%
                </span>
              </p>
            </div>
          </div>
          <button
            aria-label="Close source chunk"
            className="w-8 h-8 rounded-lg hover:bg-surface-container-high text-outline hover:text-on-surface flex items-center justify-center transition-colors cursor-pointer"
            onClick={handleClose}
            type="button"
          >
            <span className="material-symbols-outlined text-[18px]">close</span>
          </button>
        </div>

        <div className="p-5 space-y-3">
          <div className="flex items-center justify-between text-outline font-label-sm text-label-sm">
            <span>Retrieved Context Chunk</span>
            <span className="font-code-inline text-[11px] text-secondary">
              {citation.label}
            </span>
          </div>
          <div className="p-4 rounded-xl bg-surface-container-lowest border border-surface-variant/40 text-on-surface font-body-md text-body-md leading-relaxed whitespace-pre-wrap max-h-72 overflow-y-auto">
            {citation.excerpt}
          </div>
        </div>
      </div>
    </div>
  );
};
