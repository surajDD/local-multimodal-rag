export interface AuthUser {
  id: string;
  name: string;
  email: string;
  provider: 'email' | 'google' | 'github' | 'demo';
  role: string;
  avatarUrl?: string;
}

export interface AuthResponse {
  user: AuthUser;
  token: string;
}

export interface AuthMeResponse {
  authenticated: boolean;
  user: AuthUser | null;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface SignupRequest {
  name: string;
  email: string;
  password: string;
}

export interface SsoRequest {
  provider: 'google' | 'github' | 'demo';
}

export interface DocumentChunk {
  id: string;
  docId: string;
  docName: string;
  pageOrSection: string;
  content: string;
  parentContent: string;
  tokenEstimate: number;
  score?: number;
}

export interface CorpusDocument {
  id: string;
  name: string;
  mimeType: string;
  extension: 'pdf' | 'docx' | 'xlsx' | 'xls' | 'json' | 'txt' | 'md';
  sizeBytes: number;
  sizeLabel: string;
  active: boolean;
  chunkCount: number;
  pageCount: number;
  uploadedAt: string;
  accent: 'primary' | 'secondary';
  summary: string;
}

export interface DocumentsListResponse {
  documents: CorpusDocument[];
}

export interface DocumentUploadRequest {
  name: string;
  mimeType: string;
  size: number;
  contentBase64: string;
}

export interface DocumentUploadResponse {
  document: CorpusDocument;
}

export interface ToggleDocumentRequest {
  id: string;
  active: boolean;
}

export interface InferenceConfig {
  top_k: number;
  retrieval_top_k: number;
  temperature: number;
  top_p: number;
  top_k_sampling: number;
  repeat_penalty: number;
  max_tokens: number;
  min_relevance_score: number;
  expand_parents: boolean;
  rerank: boolean;
  enable_thinking: boolean;
}

export interface MetricCardItem {
  label: string;
  value: string;
  delta?: string;
  tone?: 'primary' | 'secondary' | 'tertiary';
}

export interface CodeSnippetItem {
  language: string;
  title: string;
  code: string;
}

export interface CitationItem {
  label: string;
  docId: string;
  docName: string;
  pageOrSection: string;
  excerpt: string;
  relevanceScore: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  authorName: string;
  timestamp: string;
  content: string;
  metrics?: MetricCardItem[];
  codeSnippet?: CodeSnippetItem;
  citations?: CitationItem[];
  sourcesUsed?: string[];
  reasoningTrace?: string;
  latencyMs?: number;
  retrievedChunksCount?: number;
  error?: string;
}

export interface RagQueryRequest {
  query: string;
  activeDocumentIds: string[];
  config: InferenceConfig;
  history: Array<{ role: 'user' | 'assistant'; content: string }>;
}

export interface RagQueryResponse {
  answer: string;
  metrics?: MetricCardItem[];
  codeSnippet?: CodeSnippetItem;
  reasoningTrace?: string;
  citations?: CitationItem[];
  sourcesUsed?: string[];
  latencyMs: number;
  retrievedChunksCount: number;
}

export interface IngestionJob {
  id: string;
  fileName: string;
  sizeLabel: string;
  progress: number;
  stage: string;
  aborted?: boolean;
}

export interface ApiErrorPayload {
  error: string;
}
