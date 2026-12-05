import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { ChatMessage } from '../types';
import { PROMPT_LIBRARY } from '../data/initialChat';
import {
  extractApiErrorMessage,
  useDeleteDocumentMutation,
  useGetDocumentsQuery,
  useLogoutMutation,
  useToggleDocumentMutation,
  useUploadDocumentMutation,
} from '../services/api';
import { useAppDispatch, useAppSelector } from '../store/hooks';
import { clearCredentials } from '../store/slices/authSlice';
import {
  resetThread,
  sendRagMessage,
  setActiveCitation,
  toggleLikeMessage,
  toggleThinkingTrace,
} from '../store/slices/chatSlice';
import { selectInferenceConfig } from '../store/slices/inferenceSlice';
import {
  patchIngestionJob,
  setDrawerOpen,
  setIngestionJob,
  setProfileMenuOpen,
  setPromptLibraryOpen,
  setSidebarOpen,
  setUploadError,
  toggleDrawer,
  toggleProfileMenu,
  togglePromptLibrary,
} from '../store/slices/uiSlice';
import { DeveloperDrawer } from './DeveloperDrawer';
import { SourceInspectorModal } from './SourceInspectorModal';

const SYNTHETIX_LOGO_URL =
  'https://lh3.googleusercontent.com/aida/ALJJyrAtkQhG_lGUIVLAxWUK-Br1zKnE7CoM6Zxlocc4LOZVxLb4STSGmsk0aJrfW3wUhbsQIeOYQnD4UuJ2397YYJagt38XsJEtmzxMDkv0ZrOb57xeYj-4LK5mbfEADdWgjYo5Bp8HK85tK1BqCVpRSloqxbRVp0THy7aTSNqqPkCdCUXDRnwkWwN5lLlIWk76hiLlVHOZ4NPRfpT_G5Ah2U-fZgOv3XKtOammS85lJm8Rjw';

const DEFAULT_AVATAR_URL =
  'https://lh3.googleusercontent.com/aida-public/AB6AXuDh3A9rbxoMVZgdcZIpSAx1EQYf6Hx_oaFCntXHt3ZmxnVBSclFV3nsgCA6pkqL4vMxCMX-wfCY4ztUAe2LWeBI5bZa-w5x1vYJOdUxjFZcPyCj3qKmIhPYRoG8bGOHQH8cjuGnoLuJfWhFrgNeMJleB-1TFe0j0yjlRZ4348p8-q8qiJ5-4drX4hn4ACWttJGH5XdcoY7jlKzQh0RD5mHbr53wAjeBmje0PTW-4FbA';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export const Workspace: React.FC = () => {
  const dispatch = useAppDispatch();

  // Redux Store Selectors
  const user = useAppSelector((state) => state.auth.user);
  const config = useAppSelector(selectInferenceConfig);
  const { messages, likedMessages, expandedThinking, isInferencing } = useAppSelector(
    (state) => state.chat
  );
  const {
    isDrawerOpen,
    isSidebarOpen,
    showPromptLibrary,
    showProfileMenu,
    ingestionJob,
    uploadError,
  } = useAppSelector((state) => state.ui);

  // RTK Query Hooks
  const {
    data: documents = [],
    isLoading: isLoadingDocs,
    error: docsError,
  } = useGetDocumentsQuery();
  const [toggleDocument] = useToggleDocumentMutation();
  const [deleteDocument] = useDeleteDocumentMutation();
  const [uploadDocument] = useUploadDocumentMutation();
  const [logout] = useLogoutMutation();

  useEffect(() => {
    if (
      docsError &&
      typeof docsError === 'object' &&
      'status' in docsError &&
      (docsError as { status?: unknown }).status === 401
    ) {
      dispatch(clearCredentials());
    }
  }, [dispatch, docsError]);

  // Local ephemeral UI state (unshared input draft & clipboard indicators)
  const [inputText, setInputText] = useState('');
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const [copiedCodeId, setCopiedCodeId] = useState<string | null>(null);
  const [logoFailed, setLogoFailed] = useState(false);
  const [avatarFailed, setAvatarFailed] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const activeUploadPromiseRef = useRef<{ abort: () => void } | null>(null);
  const uploadAbortedRef = useRef(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeDocs = useMemo(() => documents.filter((d) => d.active), [documents]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isInferencing, ingestionJob]);

  const userInitials = useMemo(() => {
    return (user?.name || 'EV')
      .split(' ')
      .filter(Boolean)
      .slice(0, 2)
      .map((n) => n[0]?.toUpperCase() || '')
      .join('');
  }, [user?.name]);

  if (!user) return null;

  const handleSignOut = async () => {
    try {
      await logout().unwrap();
    } catch {
      dispatch(clearCredentials());
    }
  };

  const handleToggleDocument = (docId: string, currentActive: boolean) => {
    void toggleDocument({ id: docId, active: !currentActive });
  };

  const handleDeleteDocument = (docId: string) => {
    void deleteDocument(docId);
  };

  const handleFileUpload = (file: File) => {
    dispatch(setUploadError(null));
    uploadAbortedRef.current = false;

    const jobId = `job-${Date.now()}`;
    const sizeLabel = formatBytes(file.size);

    dispatch(
      setIngestionJob({
        id: jobId,
        fileName: file.name,
        sizeLabel,
        progress: 18,
        stage: 'Reading file stream...',
      })
    );

    const reader = new FileReader();
    reader.onload = async () => {
      if (uploadAbortedRef.current) return;

      const dataUrl = reader.result as string;
      const base64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;

      dispatch(
        patchIngestionJob({
          id: jobId,
          progress: 54,
          stage: 'Extracting pages & semantic boundaries...',
        })
      );

      let simulatedProgress = 54;
      const timer = setInterval(() => {
        if (uploadAbortedRef.current || simulatedProgress >= 90) return;
        simulatedProgress = Math.min(92, simulatedProgress + 9);
        dispatch(
          patchIngestionJob({
            id: jobId,
            progress: simulatedProgress,
            stage: 'Extracting, Chunking & Embedding Vectors (1024-dim)...',
          })
        );
      }, 320);

      const uploadPromise = uploadDocument({
        name: file.name,
        mimeType: file.type,
        size: file.size,
        contentBase64: base64,
      });
      activeUploadPromiseRef.current = uploadPromise;

      try {
        const result = await uploadPromise.unwrap();
        clearInterval(timer);

        dispatch(
          patchIngestionJob({
            id: jobId,
            progress: 100,
            stage:
              result.document.chunkCount > 0
                ? `Indexed ${result.document.name} (${result.document.pageCount} page(s)) into active corpus.`
                : `Indexed ${result.document.name} into active corpus.`,
          })
        );

        setTimeout(() => {
          dispatch(setIngestionJob(null));
        }, 1100);
      } catch (err) {
        clearInterval(timer);
        if (!uploadAbortedRef.current) {
          dispatch(
            setUploadError(
              extractApiErrorMessage(err, `Failed to ingest ${file.name}.`)
            )
          );
        }
        dispatch(setIngestionJob(null));
      } finally {
        activeUploadPromiseRef.current = null;
      }
    };

    reader.onerror = () => {
      dispatch(setIngestionJob(null));
      dispatch(setUploadError('Unable to read the selected file.'));
    };

    reader.readAsDataURL(file);
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleFileUpload(file);
    }
    e.target.value = '';
  };

  const handleAbortUpload = () => {
    uploadAbortedRef.current = true;
    activeUploadPromiseRef.current?.abort();
    activeUploadPromiseRef.current = null;
    dispatch(setIngestionJob(null));
  };

  const dispatchQuery = (overrideQuery?: string) => {
    const queryText = (overrideQuery ?? inputText).trim();
    if (!queryText || isInferencing) return;

    if (activeDocs.length === 0) {
      dispatch(
        setUploadError(
          'Select at least one active document in the corpus or upload a file to run RAG inference.'
        )
      );
      return;
    }

    dispatch(setUploadError(null));
    if (!overrideQuery) {
      setInputText('');
      if (textareaRef.current) {
        textareaRef.current.style.height = 'auto';
      }
    }

    void dispatch(
      sendRagMessage({
        query: queryText,
        authorName: user.name || 'Lead Architect',
        activeDocumentIds: activeDocs.map((d) => d.id),
        config,
      })
    );
  };

  const handleRegenerateLast = () => {
    const lastUser = [...messages].reverse().find((m) => m.role === 'user');
    if (lastUser) {
      dispatchQuery(lastUser.content);
    }
  };

  const renderMessageContent = (msg: ChatMessage) => {
    const citations = msg.citations || [];
    const lines = msg.content.split('\n');

    return lines.map((line, lineIdx) => {
      const parts = line.split(
        /(\[Doc\s+\d+[^\]]*\]|\[[^\]]+\.(?:pdf|docx|xlsx|xls|json|txt|md)[^\]]*\])/gi
      );

      return (
        <p className={line.trim() === '' ? 'h-2' : ''} key={`${msg.id}-l-${lineIdx}`}>
          {parts.map((part, pIdx) => {
            if (!part) return null;
            const isCitation =
              /^\[Doc\s+\d+[^\]]*\]$/i.test(part) ||
              /^\[[^\]]+\.(?:pdf|docx|xlsx|xls|json|txt|md)[^\]]*\]$/i.test(part);

            if (isCitation) {
              const matched =
                citations.find((c) =>
                  part.toLowerCase().includes(c.label.slice(1, 6).toLowerCase())
                ) ||
                citations[0] ||
                null;

              return (
                <button
                  className="inline-flex items-center gap-1 px-2 py-0.5 mx-0.5 rounded bg-primary/10 text-primary font-label-sm text-label-sm cursor-pointer hover:bg-primary/20 transition-colors align-baseline"
                  key={`${msg.id}-c-${lineIdx}-${pIdx}`}
                  onClick={() => matched && dispatch(setActiveCitation(matched))}
                  title={
                    matched
                      ? `Inspect source chunk (${matched.docName})`
                      : 'Source reference'
                  }
                  type="button"
                >
                  <span className="material-symbols-outlined text-[14px]">
                    auto_stories
                  </span>
                  <span>{part}</span>
                </button>
              );
            }

            return (
              <React.Fragment key={`${msg.id}-t-${lineIdx}-${pIdx}`}>
                {part}
              </React.Fragment>
            );
          })}
        </p>
      );
    });
  };

  return (
    <div className="min-h-screen bg-surface font-body-md text-body-md text-on-surface antialiased flex">
      {/* ======================================================== */}
      {/* 1. LEFT SIDEBAR: Uploaded Documents Console              */}
      {/* ======================================================== */}
      <aside
        className={`fixed left-0 top-0 h-full bg-[#131822] z-50 flex flex-col justify-between py-space-md shadow-[0_1px_8px_rgba(0,0,0,0.04)] border-r border-[#3d4a44]/45 transition-[width,transform] duration-200 ${
          isSidebarOpen
            ? 'w-64 translate-x-0'
            : 'w-0 -translate-x-full overflow-hidden border-r-0'
        }`}
      >
        <div className="flex flex-col gap-space-md overflow-y-auto flex-1">
          <div className="px-space-md flex items-center justify-between">
            <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline">
              Workspace
            </span>
            <button
              aria-label="Collapse workspace sidebar"
              className="flex items-center justify-center w-7 h-7 rounded bg-surface-container hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface transition-colors cursor-pointer"
              onClick={() => dispatch(setSidebarOpen(false))}
              title="Collapse sidebar"
              type="button"
            >
              <span className="material-symbols-outlined text-[16px]">
                dock_to_right
              </span>
            </button>
          </div>

          <nav className="flex flex-col gap-space-xs px-space-sm">
            <button
              className="flex items-center gap-space-sm px-space-sm py-2 rounded transition-all bg-primary-container text-on-primary-container font-medium text-left cursor-pointer"
              onClick={() => chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })}
              type="button"
            >
              <span className="material-symbols-outlined text-[18px]">forum</span>
              <span className="font-body-md text-body-md">Document Chat</span>
            </button>
            <button
              className="flex items-center gap-space-sm px-space-sm py-1.5 rounded transition-all text-on-surface-variant hover:text-on-surface hover:bg-surface-container text-left cursor-pointer"
              onClick={() => dispatch(resetThread())}
              type="button"
            >
              <span className="material-symbols-outlined text-[18px]">add_comment</span>
              <span className="font-body-sm text-body-sm">Reset Thread</span>
            </button>
          </nav>

          <div className="px-space-md pt-space-xs">
            <div className="flex items-center justify-between mb-space-xs">
              <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline">
                Active Corpus
              </span>
              <span className="font-label-sm text-[10px] text-outline tabular-nums">
                {activeDocs.length}/{documents.length}
              </span>
            </div>

            <div className="flex flex-col gap-space-xs">
              {isLoadingDocs ? (
                <div className="space-y-2 py-1">
                  <div className="h-8 rounded bg-surface-container animate-pulse" />
                  <div className="h-8 rounded bg-surface-container animate-pulse" />
                </div>
              ) : documents.length === 0 ? (
                <div className="p-3 rounded-lg bg-surface-container/60 text-outline font-body-sm text-body-sm text-center">
                  No documents indexed. Upload a PDF, DOCX, XLSX, XLS, TXT, or Markdown file below.
                </div>
              ) : (
                documents.map((doc) => {
                  const isPrimary = doc.accent === 'primary';
                  return (
                    <div
                      className={`group flex items-center justify-between gap-space-xs px-2 py-1.5 rounded border transition-all cursor-pointer ${
                        doc.active
                          ? isPrimary
                            ? 'border-primary/40 bg-surface-container-high/80 text-on-surface'
                            : 'border-secondary/40 bg-surface-container-high/80 text-on-surface'
                          : 'border-surface-variant/40 bg-surface-container/40 text-outline opacity-60 hover:opacity-90'
                      } text-body-sm font-body-sm`}
                      key={doc.id}
                      onClick={() => handleToggleDocument(doc.id, doc.active)}
                    >
                      <div className="flex items-center gap-space-xs min-w-0 flex-1">
                        <span
                          className={`material-symbols-outlined text-[16px] flex-shrink-0 ${
                            doc.active
                              ? isPrimary
                                ? 'text-primary'
                                : 'text-secondary'
                              : 'text-outline'
                          }`}
                        >
                          {doc.active ? 'check_box' : 'check_box_outline_blank'}
                        </span>
                        <span className="truncate" title={doc.name}>
                          {doc.name}
                        </span>
                      </div>
                      <button
                        aria-label={`Delete ${doc.name}`}
                        className="p-1 rounded text-outline hover:text-error hover:bg-surface-variant/40 flex items-center justify-center transition-colors cursor-pointer"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDeleteDocument(doc.id);
                        }}
                        title="Delete file"
                        type="button"
                      >
                        <span className="material-symbols-outlined text-[16px]">
                          delete
                        </span>
                      </button>
                    </div>
                  );
                })
              )}

              <label className="group mt-1 flex items-center justify-center gap-2 px-3 py-2 rounded-lg border border-dashed border-outline-variant hover:border-primary/60 bg-surface-container-lowest/60 hover:bg-surface-container-high text-on-surface-variant hover:text-primary transition-all duration-150 cursor-pointer shadow-sm">
                <span className="material-symbols-outlined text-[16px] text-outline group-hover:text-primary transition-colors">
                  cloud_upload
                </span>
                <span className="font-label-md text-label-md font-medium tracking-wide">
                  + Upload Document
                </span>
                <input
                  accept=".pdf,.docx,.xlsx,.xls,.json,.txt,.md"
                  className="hidden"
                  onChange={handleFileInputChange}
                  type="file"
                />
              </label>
            </div>
          </div>
        </div>

        {/* Bottom Identity & Sign-out Strip */}
        <div className="px-space-md pt-3 border-t border-outline-variant/30 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-body-sm font-medium text-on-surface truncate">
              {user.name}
            </div>
            <div className="text-[11px] font-label-sm text-outline truncate">
              {user.role}
            </div>
          </div>
          <button
            className="p-1.5 rounded-lg text-outline hover:text-error hover:bg-surface-container transition-colors cursor-pointer flex items-center justify-center"
            onClick={handleSignOut}
            title="Sign out to Auth Gateway"
            type="button"
          >
            <span className="material-symbols-outlined text-[18px]">logout</span>
          </button>
        </div>
      </aside>

      {/* Main Column Wrapper */}
      <div
        className={`flex-1 flex flex-col min-w-0 transition-[padding] duration-200 ${
          isSidebarOpen ? 'pl-64' : 'pl-0'
        }`}
      >
        {/* TOP HEADER */}
        <header
          className={`fixed top-0 right-0 h-16 bg-surface-container-lowest/80 backdrop-blur-xl shadow-[0_1px_8px_rgba(0,0,0,0.04)] z-40 flex items-center justify-between px-gutter border-b border-surface-variant/30 transition-[left] duration-200 ${
            isSidebarOpen ? 'left-64' : 'left-0'
          }`}
        >
          <div className="flex items-center gap-space-md">
            {!isSidebarOpen && (
              <button
                aria-label="Open workspace sidebar"
                className="flex items-center justify-center w-8 h-8 rounded bg-surface-container hover:bg-surface-container-high text-on-surface-variant hover:text-on-surface transition-colors cursor-pointer"
                onClick={() => dispatch(setSidebarOpen(true))}
                title="Open sidebar"
                type="button"
              >
                <span className="material-symbols-outlined text-[18px]">
                  dock_to_left
                </span>
              </button>
            )}

            <div className="flex items-center gap-space-sm">
              {!logoFailed ? (
                <img
                  alt="Synthetix AI Logo"
                  className="h-8 w-auto object-contain rounded"
                  onError={() => setLogoFailed(true)}
                  referrerPolicy="no-referrer"
                  src={SYNTHETIX_LOGO_URL}
                />
              ) : (
                <div className="w-8 h-8 rounded bg-primary-container flex items-center justify-center text-on-primary-container">
                  <span className="material-symbols-outlined text-[18px]">hub</span>
                </div>
              )}
              <span className="font-headline-md text-headline-md tracking-tight text-on-surface whitespace-nowrap shrink-0">
                LOCAL RAG AI
              </span>
            </div>
            <div className="h-4 w-px bg-surface-variant" />
          </div>

          <div className="flex items-center gap-space-sm relative">
            <div className="h-4 w-px bg-surface-variant" />
            <button
              className={`flex items-center gap-space-xs px-space-sm py-1.5 rounded font-label-md text-label-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                isDrawerOpen
                  ? 'bg-primary text-on-primary'
                  : 'bg-primary-container text-on-primary-container hover:bg-primary'
              }`}
              onClick={() => dispatch(toggleDrawer())}
              type="button"
            >
              <span className="material-symbols-outlined text-[18px]">tune</span>
              <span>Developer Settings</span>
            </button>

            <button
              aria-label="User account menu"
              className="rounded-full focus:outline-none focus:ring-2 focus:ring-primary cursor-pointer"
              onClick={() => dispatch(toggleProfileMenu())}
              type="button"
            >
              {!avatarFailed ? (
                <img
                  alt={user.name}
                  className="w-8 h-8 rounded-full object-cover border border-outline-variant/60"
                  onError={() => setAvatarFailed(true)}
                  referrerPolicy="no-referrer"
                  src={user.avatarUrl || DEFAULT_AVATAR_URL}
                />
              ) : (
                <div className="w-8 h-8 rounded-full bg-secondary-container text-on-secondary-container flex items-center justify-center font-label-sm text-label-sm font-semibold">
                  {userInitials}
                </div>
              )}
            </button>

            {showProfileMenu && (
              <div className="absolute right-0 top-12 w-60 rounded-xl bg-surface-container border border-outline-variant/50 shadow-2xl p-2 z-50">
                <div className="px-3 py-2 border-b border-surface-variant/40">
                  <div className="font-body-md text-body-md font-medium text-on-surface truncate">
                    {user.name}
                  </div>
                  <div className="font-label-sm text-label-sm text-outline truncate">
                    {user.email}
                  </div>
                </div>
                <button
                  className="w-full mt-1 flex items-center gap-2 px-3 py-2 rounded-lg text-body-sm text-on-surface-variant hover:text-on-surface hover:bg-surface-container-high transition-colors cursor-pointer text-left"
                  onClick={() => {
                    dispatch(setProfileMenuOpen(false));
                    dispatch(setDrawerOpen(true));
                  }}
                  type="button"
                >
                  <span className="material-symbols-outlined text-[16px]">tune</span>
                  <span>Inference Hyperparameters</span>
                </button>
                <button
                  className="w-full flex items-center gap-2 px-3 py-2 rounded-lg text-body-sm text-error hover:bg-error-container/30 transition-colors cursor-pointer text-left"
                  onClick={() => {
                    dispatch(setProfileMenuOpen(false));
                    void handleSignOut();
                  }}
                  type="button"
                >
                  <span className="material-symbols-outlined text-[16px]">logout</span>
                  <span>Sign Out / Auth Gateway</span>
                </button>
              </div>
            )}
          </div>
        </header>

        {/* MAIN WORKSPACE BODY */}
        <main className="relative pt-16 bg-surface min-h-screen flex-1">
          <div
            className="flex flex-col w-full h-[calc(100vh-4rem)] overflow-hidden bg-surface-container-lowest text-on-surface relative"
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingFile(true);
            }}
            onDragLeave={() => setIsDraggingFile(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDraggingFile(false);
              const file = e.dataTransfer.files?.[0];
              if (file) handleFileUpload(file);
            }}
          >
            {/* Subtle Neural Ambient Background Glow */}
            <div className="absolute inset-0 pointer-events-none overflow-hidden opacity-30">
              <div className="absolute -top-32 left-1/3 w-[640px] h-[640px] rounded-full bg-primary/10 blur-[140px]" />
              <div className="absolute bottom-0 right-1/4 w-[480px] h-[480px] rounded-full bg-secondary-container/10 blur-[160px]" />
            </div>

            {isDraggingFile && (
              <div className="absolute inset-4 z-40 rounded-2xl border-2 border-dashed border-primary bg-surface/85 backdrop-blur-md flex flex-col items-center justify-center gap-2 pointer-events-none">
                <span className="material-symbols-outlined text-[42px] text-primary">
                  cloud_upload
                </span>
                <p className="font-headline-md text-headline-md text-on-surface">
                  Drop PDF, DOCX, XLSX, XLS, JSON, TXT, or Markdown to ingest into Active Corpus
                </p>
              </div>
            )}

            <div className="relative flex-1 flex w-full h-full overflow-hidden z-10">
              {/* ======================================================== */}
              {/* 2. CENTER MAIN CHAT STREAM (Fluid & Dynamic)            */}
              {/* ======================================================== */}
              <section className="flex-1 flex flex-col min-w-0 h-full relative overflow-hidden bg-surface-container-lowest">
                {/* Top Dynamic Context Strip */}
                <div className="h-11 px-gutter flex items-center justify-between bg-surface-container-low/50 backdrop-blur-md flex-shrink-0 z-10 border-b border-surface-variant/20">
                  <div className="flex items-center gap-2 overflow-x-auto min-w-0 pr-4">
                    <div className="flex items-center gap-1.5 text-outline font-label-sm text-[11px] uppercase tracking-wider flex-shrink-0">
                      <span className="material-symbols-outlined text-primary text-[15px]">
                        folder_supervised
                      </span>
                      <span>Active Sources:</span>
                      <span className="px-1.5 py-0.2 rounded bg-primary/20 text-primary font-mono text-[10px] font-bold tabular-nums">
                        {activeDocs.length}/{documents.length}
                      </span>
                    </div>

                    {documents.map((doc) => {
                      const isPrimary = doc.accent === 'primary';
                      const iconName =
                        doc.extension === 'pdf'
                          ? 'picture_as_pdf'
                          : doc.extension === 'xlsx' || doc.extension === 'xls'
                            ? 'table_chart'
                            : doc.extension === 'json'
                              ? 'data_object'
                              : 'description';

                      return (
                        <button
                          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-body-sm font-body-sm flex-shrink-0 transition-all cursor-pointer shadow-sm ${
                            doc.active
                              ? isPrimary
                                ? 'border-primary/50 bg-primary/10 text-primary'
                                : 'border-secondary/50 bg-secondary/10 text-secondary'
                              : 'border-surface-variant/40 bg-surface-container text-outline opacity-55 hover:opacity-85'
                          }`}
                          key={`pill-${doc.id}`}
                          onClick={() => handleToggleDocument(doc.id, doc.active)}
                          type="button"
                        >
                          <span className="material-symbols-outlined text-[14px]">
                            {doc.active ? 'check_circle' : 'radio_button_unchecked'}
                          </span>
                          <span className="material-symbols-outlined text-[14px]">
                            {iconName}
                          </span>
                          <span className="truncate max-w-[160px] font-code-inline text-[11px]">
                            {doc.name}
                          </span>
                          {doc.active && (
                            <span
                              className={`w-1.5 h-1.5 rounded-full ml-0.5 ${
                                isPrimary ? 'bg-primary animate-pulse' : 'bg-secondary'
                              }`}
                            />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Scrollable Message Stream */}
                <div className="flex-1 overflow-y-auto px-gutter py-space-lg flex flex-col items-center">
                  <div className="w-full max-w-3xl space-y-space-lg pb-6">
                    {messages.length === 0 && !isInferencing && (
                      <div className="py-10 px-6 rounded-2xl bg-surface-container/50 border border-surface-variant/30 text-center space-y-5">
                        <div className="w-12 h-12 rounded-2xl bg-primary/15 border border-primary/30 text-primary flex items-center justify-center mx-auto">
                          <span className="material-symbols-outlined text-[26px]">neurology</span>
                        </div>
                        <div className="space-y-1.5 max-w-lg mx-auto">
                          <h2 className="font-headline-md text-headline-md text-on-surface">
                            Synthetix Local Multimodal RAG
                          </h2>
                          <p className="font-body-sm text-body-sm text-on-surface-variant">
                            {documents.length === 0
                              ? 'Upload a PDF, DOCX, XLSX, or XLS document in the sidebar or click + Upload File below to index into PostgreSQL + pgvector.'
                              : `${activeDocs.length} of ${documents.length} source document(s) active. Ask any question grounded in your indexed corpus.`}
                          </p>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left pt-1">
                          {PROMPT_LIBRARY.map((item) => (
                            <button
                              className="p-3 rounded-xl bg-surface-container-low hover:bg-surface-container border border-surface-variant/30 transition-colors text-left cursor-pointer"
                              key={`starter-${item.title}`}
                              onClick={() => {
                                setInputText(item.prompt);
                                textareaRef.current?.focus();
                              }}
                              type="button"
                            >
                              <div className="font-label-sm text-label-sm text-primary font-semibold">
                                {item.title}
                              </div>
                              <div className="font-body-sm text-[12px] text-on-surface-variant line-clamp-2 mt-0.5">
                                {item.prompt}
                              </div>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                    {messages.map((msg) => {
                      if (msg.role === 'user') {
                        return (
                          <div
                            className="flex gap-space-md items-start justify-end"
                            key={msg.id}
                          >
                            <div className="flex flex-col items-end max-w-xl">
                              <div className="flex items-center gap-2 mb-1.5">
                                <span className="font-label-sm text-label-sm text-outline">
                                  {msg.authorName}
                                </span>
                                <span className="font-label-sm text-[10px] text-outline tabular-nums">
                                  {msg.timestamp}
                                </span>
                              </div>
                              <div className="p-space-md rounded-2xl rounded-tr-none bg-surface-container-high text-on-surface font-body-md text-body-md shadow-md select-text">
                                {msg.content}
                              </div>
                            </div>
                            <div className="w-9 h-9 rounded-full bg-secondary-container/40 flex items-center justify-center flex-shrink-0 text-secondary mt-5 shadow-sm">
                              <span className="material-symbols-outlined text-[20px]">
                                person
                              </span>
                            </div>
                          </div>
                        );
                      }

                      const isThinkingExpanded = Boolean(expandedThinking[msg.id]);

                      return (
                        <div className="flex gap-space-md items-start" key={msg.id}>
                          <div className="w-9 h-9 rounded-full bg-primary-container flex items-center justify-center flex-shrink-0 text-on-primary-container shadow-md mt-1">
                            <span className="material-symbols-outlined text-[20px]">
                              neurology
                            </span>
                          </div>
                          <div className="flex-1 min-w-0 flex flex-col max-w-2xl">
                            <div className="flex items-center gap-2 mb-1.5">
                              <span className="font-body-md text-body-md font-medium text-on-surface">
                                {msg.authorName}
                              </span>
                              {typeof msg.latencyMs === 'number' && (
                                <span className="font-label-sm text-[10px] text-outline tabular-nums">
                                  {msg.latencyMs} ms · {msg.retrievedChunksCount || 0} chunks
                                </span>
                              )}
                              <span className="font-label-sm text-[10px] text-outline ml-auto tabular-nums">
                                {msg.timestamp}
                              </span>
                            </div>

                            {/* Optional Reasoning Trace when enable_thinking is ON */}
                            {msg.reasoningTrace && (
                              <div className="mb-3 rounded-xl bg-surface-container/60 border border-surface-variant/40 overflow-hidden">
                                <button
                                  className="w-full px-3.5 py-2 flex items-center justify-between text-left font-label-sm text-label-sm text-secondary hover:bg-surface-container transition-colors cursor-pointer"
                                  onClick={() => dispatch(toggleThinkingTrace(msg.id))}
                                  type="button"
                                >
                                  <span className="flex items-center gap-1.5">
                                    <span className="material-symbols-outlined text-[15px]">
                                      psychology
                                    </span>
                                    Reasoning Trace
                                  </span>
                                  <span className="material-symbols-outlined text-[16px]">
                                    {isThinkingExpanded ? 'expand_less' : 'expand_more'}
                                  </span>
                                </button>
                                {isThinkingExpanded && (
                                  <div className="px-3.5 pb-3 pt-1 text-body-sm text-on-surface-variant leading-relaxed border-t border-surface-variant/30 whitespace-pre-wrap">
                                    {msg.reasoningTrace}
                                  </div>
                                )}
                              </div>
                            )}

                            {/* Message Body */}
                            <div
                              className={`space-y-2.5 font-body-md text-body-md leading-relaxed select-text ${
                                msg.error ? 'text-error' : 'text-on-surface'
                              }`}
                            >
                              {renderMessageContent(msg)}
                            </div>

                            {/* Key Metrics Bento Row */}
                            {msg.metrics && msg.metrics.length > 0 && (
                              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 my-3">
                                {msg.metrics.map((metric, idx) => {
                                  const accentClass =
                                    idx === 0
                                      ? 'text-primary'
                                      : idx === 1
                                        ? 'text-secondary'
                                        : 'text-tertiary';
                                  return (
                                      <div
                                        className="p-3 rounded-xl bg-surface-container border border-surface-variant/40 flex flex-col gap-1 min-w-0"
                                        key={`${msg.id}-m-${idx}`}
                                      >
                                        <span className="font-label-sm text-[11px] text-outline truncate">
                                          {metric.label}
                                        </span>
                                        <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5 min-w-0">
                                          <span
                                            className={`font-headline-lg text-[20px] font-semibold tabular-nums truncate max-w-full ${accentClass}`}
                                          >
                                            {metric.value}
                                          </span>
                                          {metric.delta && (
                                            <span className="font-label-sm text-[10px] text-on-surface-variant tabular-nums truncate max-w-full">
                                              {metric.delta}
                                            </span>
                                          )}
                                        </div>
                                      </div>
                                  );
                                })}
                              </div>
                            )}

                            {/* Syntax Highlighted Calculation Snippet */}
                            {msg.codeSnippet && msg.codeSnippet.code && (
                              <div className="rounded-xl overflow-hidden bg-surface-container-lowest my-2 shadow-lg border border-surface-variant/40">
                                <div className="px-3.5 py-2 bg-surface-container flex items-center justify-between border-b border-surface-variant/30">
                                  <div className="flex items-center gap-2">
                                    <span className="font-code-inline text-[11px] text-primary">
                                      {msg.codeSnippet.language}
                                    </span>
                                    <span className="text-outline text-[11px]">·</span>
                                    <span className="font-label-sm text-[11px] text-on-surface-variant">
                                      {msg.codeSnippet.title}
                                    </span>
                                  </div>
                                  <button
                                    className="text-outline hover:text-primary font-label-sm text-[11px] flex items-center gap-1 transition-colors cursor-pointer"
                                    onClick={async () => {
                                      await navigator.clipboard.writeText(
                                        msg.codeSnippet?.code || ''
                                      );
                                      setCopiedCodeId(msg.id);
                                      setTimeout(() => setCopiedCodeId(null), 1500);
                                    }}
                                    type="button"
                                  >
                                    <span className="material-symbols-outlined text-[14px]">
                                      {copiedCodeId === msg.id ? 'check' : 'content_copy'}
                                    </span>
                                    <span>
                                      {copiedCodeId === msg.id ? 'Copied' : 'Copy'}
                                    </span>
                                  </button>
                                </div>
                                <pre className="p-3.5 font-code-block text-code-block text-tertiary-fixed overflow-x-auto select-text">
                                  <code>{msg.codeSnippet.code}</code>
                                </pre>
                              </div>
                            )}

                            {/* Citations Chip Row */}
                            {msg.citations && msg.citations.length > 0 && (
                              <div className="flex flex-wrap items-center gap-1.5 pt-2">
                                {msg.citations.map((cit, cIdx) => (
                                  <button
                                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-surface-container hover:bg-surface-container-high border border-surface-variant/40 text-on-surface-variant hover:text-primary font-label-sm text-[11px] transition-colors cursor-pointer"
                                    key={`${msg.id}-cit-${cIdx}`}
                                    onClick={() => dispatch(setActiveCitation(cit))}
                                    type="button"
                                  >
                                    <span className="material-symbols-outlined text-[13px] text-primary">
                                      description
                                    </span>
                                    <span>{cit.docName}</span>
                                    <span className="text-outline">·</span>
                                    <span className="text-outline tabular-nums">
                                      {cit.pageOrSection} (
                                      {(cit.relevanceScore * 100).toFixed(0)}%)
                                    </span>
                                  </button>
                                ))}
                              </div>
                            )}

                            {/* Grounding Feedback Chips */}
                            <div className="flex items-center gap-2 pt-2">
                              <span className="text-outline font-label-sm text-[11px] truncate">
                                From{' '}
                                {msg.sourcesUsed?.join(', ') ||
                                  activeDocs.map((d) => d.name).join(', ')}
                              </span>
                              <div className="flex items-center gap-1 ml-auto text-outline">
                                <button
                                  aria-label="Copy response"
                                  className="p-1 rounded hover:bg-surface-container hover:text-on-surface transition-colors cursor-pointer"
                                  onClick={async () => {
                                    await navigator.clipboard.writeText(msg.content);
                                    setCopiedMessageId(msg.id);
                                    setTimeout(() => setCopiedMessageId(null), 1500);
                                  }}
                                  title="Copy response"
                                  type="button"
                                >
                                  <span className="material-symbols-outlined text-[16px]">
                                    {copiedMessageId === msg.id ? 'check' : 'content_copy'}
                                  </span>
                                </button>
                                <button
                                  aria-label="Mark response helpful"
                                  className={`p-1 rounded hover:bg-surface-container transition-colors cursor-pointer ${
                                    likedMessages[msg.id]
                                      ? 'text-primary'
                                      : 'hover:text-on-surface'
                                  }`}
                                  onClick={() => dispatch(toggleLikeMessage(msg.id))}
                                  title="Helpful"
                                  type="button"
                                >
                                  <span className="material-symbols-outlined text-[16px]">
                                    thumb_up
                                  </span>
                                </button>
                                <button
                                  aria-label="Regenerate response"
                                  className="p-1 rounded hover:bg-surface-container hover:text-on-surface transition-colors cursor-pointer"
                                  onClick={handleRegenerateLast}
                                  title="Regenerate"
                                  type="button"
                                >
                                  <span className="material-symbols-outlined text-[16px]">
                                    refresh
                                  </span>
                                </button>
                              </div>
                            </div>
                          </div>
                        </div>
                      );
                    })}

                    {/* Streaming / Thinking Loading State */}
                    {isInferencing && (
                      <div className="flex gap-space-md items-start">
                        <div className="w-9 h-9 rounded-full bg-primary-container flex items-center justify-center flex-shrink-0 text-on-primary-container shadow-md mt-1">
                          <span className="material-symbols-outlined text-[20px] animate-spin">
                            cyclone
                          </span>
                        </div>
                        <div className="flex-1 max-w-2xl p-space-md rounded-2xl bg-surface-container/70 border border-surface-variant/30 space-y-2">
                          <div className="flex items-center gap-2 text-primary font-label-sm text-label-sm">
                            <span className="w-1.5 h-1.5 rounded-full bg-primary animate-ping" />
                            <span>
                              Retrieving top_{config.top_k} chunks &amp; synthesizing
                              grounded response...
                            </span>
                          </div>
                          <div className="h-3 w-3/4 rounded bg-surface-container-high animate-pulse" />
                          <div className="h-3 w-1/2 rounded bg-surface-container-high animate-pulse" />
                        </div>
                      </div>
                    )}

                    <div ref={chatEndRef} />
                  </div>
                </div>

                {/* ======================================================== */}
                {/* BOTTOM CHAT INPUT BAR & ACTIVE UPLOAD INGESTION          */}
                {/* ======================================================== */}
                <div className="p-gutter pt-0 flex flex-col items-center bg-gradient-to-t from-surface-container-lowest via-surface-container-lowest to-transparent flex-shrink-0 z-20">
                  <div className="w-full max-w-3xl flex flex-col gap-2">
                    {uploadError && (
                      <div className="px-3.5 py-2 rounded-xl bg-error-container/40 border border-error/40 text-error font-body-sm text-body-sm flex items-center justify-between gap-2">
                        <span className="flex items-center gap-2">
                          <span className="material-symbols-outlined text-[16px]">
                            error
                          </span>
                          {uploadError}
                        </span>
                        <button
                          className="text-error hover:text-white cursor-pointer"
                          onClick={() => dispatch(setUploadError(null))}
                          type="button"
                        >
                          <span className="material-symbols-outlined text-[16px]">
                            close
                          </span>
                        </button>
                      </div>
                    )}

                    {/* Active File Ingestion Card */}
                    {ingestionJob && (
                      <div className="w-full rounded-2xl bg-surface-container-high/90 p-space-md shadow-2xl relative overflow-hidden">
                        <div className="absolute inset-0 bg-gradient-to-r from-transparent via-primary/5 to-transparent -translate-x-full animate-[shimmer_2s_infinite]" />
                        <div className="relative z-10 flex flex-col gap-3">
                          <div className="flex items-start justify-between">
                            <div className="flex items-center gap-3">
                              <div className="w-10 h-10 rounded-xl bg-primary/20 flex items-center justify-center text-primary flex-shrink-0">
                                <span className="material-symbols-outlined text-[24px] animate-spin">
                                  cyclone
                                </span>
                              </div>
                              <div>
                                <div className="flex items-center gap-2">
                                  <h4 className="font-body-md text-body-md font-semibold text-on-surface">
                                    {ingestionJob.fileName}
                                  </h4>
                                  <span className="font-label-sm text-[10px] px-2 py-0.5 rounded bg-surface-container-highest text-tertiary tabular-nums">
                                    {ingestionJob.sizeLabel}
                                  </span>
                                </div>
                              </div>
                            </div>
                            <div className="flex items-center gap-2">
                              <span className="font-headline-md text-headline-md font-semibold text-primary font-code-inline tabular-nums">
                                {ingestionJob.progress}%
                              </span>
                              <button
                                aria-label="Abort Ingestion"
                                className="p-1.5 rounded-lg bg-surface-container hover:bg-surface-container-highest text-outline hover:text-error transition-colors cursor-pointer"
                                onClick={handleAbortUpload}
                                title="Abort Ingestion"
                                type="button"
                              >
                                <span className="material-symbols-outlined text-[18px]">
                                  close
                                </span>
                              </button>
                            </div>
                          </div>
                          <div className="space-y-1.5">
                            <div className="w-full bg-surface-container-lowest h-2 rounded-full overflow-hidden p-[1px]">
                              <div
                                className="bg-gradient-to-r from-primary to-primary-fixed h-full rounded-full transition-all duration-300 relative"
                                style={{ width: `${ingestionJob.progress}%` }}
                              >
                                <div className="absolute right-0 top-0 bottom-0 w-2 bg-white/60 blur-[1px] animate-pulse" />
                              </div>
                            </div>
                            <div className="flex items-center justify-between text-outline font-label-sm text-label-sm">
                              <span className="flex items-center gap-1.5 text-on-surface-variant">
                                <span className="w-1.5 h-1.5 rounded-full bg-primary animate-ping" />
                                {ingestionJob.stage}
                              </span>
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Floating Input Enclosure */}
                    <div className="rounded-2xl bg-surface-container-high shadow-2xl p-space-sm flex flex-col gap-2 transition-all focus-within:bg-surface-container-highest relative">
                      {/* Prompt Library Popover */}
                      {showPromptLibrary && (
                        <div className="absolute bottom-full left-0 mb-2 w-full max-w-md rounded-2xl bg-surface-container border border-outline-variant/50 shadow-2xl p-3 z-30">
                          <div className="flex items-center justify-between pb-2 mb-2 border-b border-surface-variant/40">
                            <span className="font-label-sm text-label-sm uppercase tracking-wider text-outline">
                              Prompt Library
                            </span>
                            <button
                              className="text-outline hover:text-on-surface cursor-pointer"
                              onClick={() => dispatch(setPromptLibraryOpen(false))}
                              type="button"
                            >
                              <span className="material-symbols-outlined text-[16px]">
                                close
                              </span>
                            </button>
                          </div>
                          <div className="space-y-1.5">
                            {PROMPT_LIBRARY.map((item) => (
                              <button
                                className="w-full text-left p-2.5 rounded-xl bg-surface-container-low hover:bg-surface-container-high transition-colors cursor-pointer"
                                key={item.title}
                                onClick={() => {
                                  setInputText(item.prompt);
                                  dispatch(setPromptLibraryOpen(false));
                                  textareaRef.current?.focus();
                                }}
                                type="button"
                              >
                                <div className="font-label-md text-label-md text-primary">
                                  {item.title}
                                </div>
                                <div className="font-body-sm text-body-sm text-on-surface-variant line-clamp-2 mt-0.5">
                                  {item.prompt}
                                </div>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Context Strip Inside Input */}
                      {activeDocs.length > 0 && (
                        <div className="flex items-center gap-2 px-2 pt-1 overflow-x-auto">
                          <span className="font-label-sm text-[10px] text-outline uppercase tracking-wider flex-shrink-0">
                            Context:
                          </span>
                          {activeDocs.map((doc) => (
                            <span
                              className="font-code-inline text-[11px] text-primary/90 truncate max-w-[160px] flex-shrink-0"
                              key={`ctx-${doc.id}`}
                            >
                              @{doc.name}
                            </span>
                          ))}
                        </div>
                      )}

                      {/* Auto-expanding Textarea */}
                      <div className="px-2">
                        <textarea
                          className="w-full bg-transparent text-body-md font-body-md text-on-surface placeholder:text-outline/70 resize-none outline-none leading-relaxed max-h-40"
                          onChange={(e) => {
                            setInputText(e.target.value);
                            e.target.style.height = 'auto';
                            e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
                          }}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' && !e.shiftKey) {
                              e.preventDefault();
                              dispatchQuery();
                            }
                          }}
                          placeholder="Ask questions or extract insights from your uploaded documents... (Shift + Enter for new line)"
                          ref={textareaRef}
                          rows={2}
                          value={inputText}
                        />
                      </div>

                      {/* Input Toolbar */}
                      <div className="flex items-center justify-between px-2 pt-1 border-t border-surface-variant/30">
                        <div className="flex items-center gap-2">
                          <label className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-surface-container hover:bg-surface-bright text-on-surface cursor-pointer font-label-md text-label-md transition-all duration-150 shadow-sm hover:scale-[1.02] active:scale-[0.98]">
                            <span className="material-symbols-outlined text-primary text-[18px]">
                              cloud_upload
                            </span>
                            <span>+ Upload File</span>
                            <input
                              accept=".pdf,.docx,.xlsx,.xls,.json,.txt,.md"
                              className="hidden"
                              onChange={handleFileInputChange}
                              type="file"
                            />
                          </label>
                          <button
                            aria-label="Prompt Library"
                            className={`p-2 rounded-lg transition-colors cursor-pointer ${
                              showPromptLibrary
                                ? 'bg-surface-container text-primary'
                                : 'text-outline hover:text-on-surface hover:bg-surface-container'
                            }`}
                            onClick={() => dispatch(togglePromptLibrary())}
                            title="Prompt Library"
                            type="button"
                          >
                            <span className="material-symbols-outlined text-[18px]">
                              library_books
                            </span>
                          </button>
                        </div>

                        <div className="flex items-center gap-2">
                          <div className="flex items-center gap-1.5 px-2 py-1 rounded bg-surface-container text-outline font-label-sm text-label-sm">
                            <span className="w-1.5 h-1.5 rounded-full bg-primary" />
                            <span className="text-on-surface-variant">
                              Local File RAG
                            </span>
                          </div>
                          <button
                            aria-label="Dispatch Inference"
                            className="w-8 h-8 rounded-full bg-primary hover:bg-primary-fixed text-on-primary flex items-center justify-center transition-all duration-150 hover:scale-105 active:scale-95 shadow-md cursor-pointer disabled:opacity-45 disabled:hover:scale-100"
                            disabled={!inputText.trim() || isInferencing}
                            onClick={() => dispatchQuery()}
                            title="Dispatch Inference (POST /api/v1/answers)"
                            type="button"
                          >
                            <span className="material-symbols-outlined text-[18px] font-bold">
                              arrow_upward
                            </span>
                          </button>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between px-2 text-outline font-label-sm text-[11px]">
                      <span>
                        top_k={config.top_k} · rerank={String(config.rerank)} ·
                        thinking={String(config.enable_thinking)}
                      </span>
                      <span>Grounded via Ollama (qwen3.5:4b) · Local Corpus</span>
                    </div>
                  </div>
                </div>
              </section>

              {/* ======================================================== */}
              {/* 3. DEVELOPER OPTIONS SLIDING DRAWER / PANEL              */}
              {/* ======================================================== */}
              <DeveloperDrawer />
            </div>
          </div>
        </main>
      </div>

      {/* Citation Source Chunk Inspector */}
      <SourceInspectorModal />
    </div>
  );
};
