import 'dotenv/config';
import express, { type NextFunction, type Request, type Response } from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '127.0.0.1';
const IS_PRODUCTION =
  process.env.NODE_ENV === 'production' || process.argv.includes('--prod');
const BACKEND_API_URL = (process.env.BACKEND_API_URL || 'http://127.0.0.1:8000/api/v1').replace(
  /\/+$/,
  ''
);
const BACKEND_REQUEST_TIMEOUT_MS = Number(process.env.BACKEND_REQUEST_TIMEOUT_MS || 300_000);
const SESSION_SECRET = process.env.SESSION_SECRET || crypto.randomBytes(32).toString('hex');

const NATIVE_EXTENSIONS = new Set(['.pdf', '.docx', '.xlsx', '.xls']);
const CONVERTIBLE_TEXT_EXTENSIONS = new Set(['.txt', '.md', '.json']);

const CANONICAL_MIME_BY_EXT: Record<string, string> = {
  '.pdf': 'application/pdf',
  '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  '.xls': 'application/vnd.ms-excel',
};

type CorpusExtension = 'pdf' | 'docx' | 'xlsx' | 'xls' | 'json' | 'txt' | 'md';

interface AuthUser {
  id: string;
  name: string;
  email: string;
  provider: 'email' | 'google' | 'github' | 'demo';
  role: string;
  avatarUrl?: string;
}

interface BackendUserResponse {
  id: string;
  email: string;
  full_name?: string | null;
  is_active: boolean;
  created_at: string;
}

interface BackendTokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in_seconds: number;
  user: BackendUserResponse;
}

interface BackendDocumentSummary {
  id: string;
  original_filename: string;
  mime_type: string;
  file_size_bytes: number;
  version: number;
  page_count: number;
  status: string;
  document_type_summary?: Record<string, unknown> | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

interface BackendUploadResponse {
  document_id: string;
  job_id: string;
  filename: string;
  mime_type: string;
  file_size_bytes: number;
  page_count: number;
  status: string;
  message: string;
}

interface BackendProgressResponse {
  job_id: string;
  document_id: string;
  status: string;
  current_stage: string;
  progress_percent: number;
  stage_details?: Record<string, unknown> | null;
  attempt_count: number;
  error_message?: string | null;
}

interface BackendCitationItem {
  document_id: string;
  document_name: string;
  page_start: number;
  page_end: number;
  chunk_id: string;
  evidence_type: string;
  extraction_method: string;
  extraction_confidence: number;
  is_approximate: boolean;
  heading_path?: string[];
}

interface BackendSupportingEvidence {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_start: number;
  page_end: number;
  chunk_type?: string;
  evidence_type?: string;
  is_approximate?: boolean;
  hybrid_score?: number | null;
  rerank_score?: number | null;
  excerpt?: string;
}

interface BackendAnswerResponse {
  answer: string;
  grounding_status: string;
  citations: BackendCitationItem[];
  supporting_evidence: BackendSupportingEvidence[];
  retrieval_statistics?: Record<string, unknown>;
  reranking_information?: Record<string, unknown>;
  cache_status?: Record<string, unknown>;
  guardrails?: Record<string, unknown>;
  generation_parameters?: Record<string, unknown>;
  insufficient_reason?: string | null;
  latency_ms: number;
}

interface UserSession {
  sessionId: string;
  user: AuthUser;
  accessToken: string;
  refreshToken: string;
  expiresAtMs: number;
  inactiveDocIds: Set<string>;
}

interface InferencePayload {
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

class HttpError extends Error {
  readonly statusCode: number;
  constructor(statusCode: number, message: string) {
    super(message);
    this.statusCode = statusCode;
    this.name = 'HttpError';
  }
}

const sessions = new Map<string, UserSession>();

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function signSessionToken(payload: { sessionId: string; userId: string; exp: number }): string {
  const body = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(body).digest('base64url');
  return `${body}.${sig}`;
}

function verifySessionToken(
  token: string
): { sessionId: string; userId: string; exp: number } | null {
  try {
    const [body, sig] = token.split('.');
    if (!body || !sig) return null;
    const expected = crypto.createHmac('sha256', SESSION_SECRET).update(body).digest('base64url');
    const sigBuf = Buffer.from(sig);
    const expBuf = Buffer.from(expected);
    if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
      return null;
    }
    const parsed = JSON.parse(Buffer.from(body, 'base64url').toString('utf8')) as {
      sessionId: string;
      userId: string;
      exp: number;
    };
    if (Date.now() > parsed.exp) return null;
    return parsed;
  } catch {
    return null;
  }
}

function extractRawTokenFromRequest(req: Request): string | null {
  const authHeader = req.headers.authorization;
  if (authHeader && authHeader.startsWith('Bearer ')) {
    const bearer = authHeader.slice(7).trim();
    if (bearer) return bearer;
  }
  const cookieHeader = req.headers.cookie;
  if (cookieHeader) {
    for (const part of cookieHeader.split(';')) {
      const idx = part.indexOf('=');
      if (idx > 0 && part.slice(0, idx).trim() === 'synthetix_session') {
        return decodeURIComponent(part.slice(idx + 1).trim());
      }
    }
  }
  return null;
}

function getSessionFromRequest(req: Request): UserSession | null {
  const raw = extractRawTokenFromRequest(req);
  if (!raw) return null;
  const verified = verifySessionToken(raw);
  if (!verified) return null;
  return sessions.get(verified.sessionId) ?? null;
}

function mapBackendUser(
  user: BackendUserResponse,
  provider: AuthUser['provider'],
  role = 'Workspace Architect'
): AuthUser {
  const fallbackName = user.email.split('@')[0] || 'Researcher';
  return {
    id: user.id,
    name: (user.full_name || '').trim() || fallbackName,
    email: user.email,
    provider,
    role,
  };
}

function createOrUpdateSession(
  res: Response,
  tokens: BackendTokenResponse,
  provider: AuthUser['provider'],
  role?: string
): { user: AuthUser; token: string } {
  const sessionId = crypto.randomUUID();
  const user = mapBackendUser(tokens.user, provider, role);
  const ttlMs = Math.max(60_000, (tokens.expires_in_seconds || 900) * 1000);

  sessions.set(sessionId, {
    sessionId,
    user,
    accessToken: tokens.access_token,
    refreshToken: tokens.refresh_token,
    expiresAtMs: Date.now() + ttlMs,
    inactiveDocIds: new Set<string>(),
  });

  const signed = signSessionToken({
    sessionId,
    userId: user.id,
    exp: Date.now() + 7 * 24 * 60 * 60 * 1000,
  });

  res.cookie('synthetix_session', signed, {
    httpOnly: true,
    sameSite: 'lax',
    maxAge: 7 * 24 * 60 * 60 * 1000,
  });

  return { user, token: signed };
}

function parseBackendError(status: number, bodyText: string): string {
  if (!bodyText) return `Backend request failed with HTTP ${status}.`;
  try {
    const parsed = JSON.parse(bodyText) as {
      message?: unknown;
      detail?: unknown;
      error?: unknown;
    };
    if (typeof parsed.message === 'string' && parsed.message.trim()) return parsed.message;
    if (typeof parsed.error === 'string' && parsed.error.trim()) return parsed.error;
    if (typeof parsed.detail === 'string' && parsed.detail.trim()) return parsed.detail;
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      return parsed.detail
        .map((item) => {
          if (typeof item === 'object' && item !== null && 'msg' in item) {
            const loc = Array.isArray((item as { loc?: unknown }).loc)
              ? (item as { loc: unknown[] }).loc.slice(1).join('.')
              : '';
            const msg = String((item as { msg: unknown }).msg);
            return loc ? `${loc}: ${msg}` : msg;
          }
          return String(item);
        })
        .join('; ');
    }
  } catch {
    // Plain text fallback
  }
  return bodyText.slice(0, 400);
}

async function fetchBackendRaw(
  apiPath: string,
  init: RequestInit & { timeoutMs?: number } = {}
): Promise<globalThis.Response> {
  const url = `${BACKEND_API_URL}${apiPath.startsWith('/') ? apiPath : `/${apiPath}`}`;
  const timeoutSignal = AbortSignal.timeout(init.timeoutMs ?? BACKEND_REQUEST_TIMEOUT_MS);
  const combinedSignal = init.signal
    ? AbortSignal.any([timeoutSignal, init.signal])
    : timeoutSignal;

  try {
    return await fetch(url, { ...init, signal: combinedSignal });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    const reason = err instanceof Error ? err.message : String(err);
    throw new HttpError(
      502,
      `Unable to reach FastAPI backend at ${BACKEND_API_URL} (${reason}). Ensure uvicorn is running.`
    );
  }
}

async function backendPublicJson<T>(
  apiPath: string,
  init: RequestInit & { timeoutMs?: number } = {}
): Promise<T> {
  const res = await fetchBackendRaw(apiPath, init);
  if (!res.ok) {
    const text = await res.text();
    throw new HttpError(res.status, parseBackendError(res.status, text));
  }
  return (await res.json()) as T;
}

async function refreshSessionTokens(session: UserSession): Promise<boolean> {
  if (!session.refreshToken) return false;
  try {
    const tokens = await backendPublicJson<BackendTokenResponse>('/auth/refresh', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh_token: session.refreshToken }),
      timeoutMs: 15_000,
    });
    session.accessToken = tokens.access_token;
    session.refreshToken = tokens.refresh_token;
    session.expiresAtMs = Date.now() + Math.max(60_000, (tokens.expires_in_seconds || 900) * 1000);
    return true;
  } catch {
    return false;
  }
}

async function backendAuthJson<T>(
  session: UserSession,
  apiPath: string,
  init: RequestInit & { timeoutMs?: number } = {},
  allowRetry = true
): Promise<T> {
  if (Date.now() >= session.expiresAtMs - 30_000) {
    await refreshSessionTokens(session);
  }

  const headers = new Headers(init.headers);
  headers.set('Authorization', `Bearer ${session.accessToken}`);

  const res = await fetchBackendRaw(apiPath, { ...init, headers });
  if (res.status === 401 && allowRetry) {
    const refreshed = await refreshSessionTokens(session);
    if (refreshed) {
      return backendAuthJson<T>(session, apiPath, init, false);
    }
    sessions.delete(session.sessionId);
    throw new HttpError(401, 'Session expired. Please sign in again.');
  }

  if (!res.ok) {
    const text = await res.text();
    throw new HttpError(res.status, parseBackendError(res.status, text));
  }

  return (await res.json()) as T;
}

function resolveExtension(filename: string): CorpusExtension {
  const ext = path.extname(filename).toLowerCase().replace('.', '');
  if (
    ext === 'pdf' ||
    ext === 'docx' ||
    ext === 'xlsx' ||
    ext === 'xls' ||
    ext === 'json' ||
    ext === 'txt' ||
    ext === 'md'
  ) {
    return ext;
  }
  return 'txt';
}

function mapDocumentToCorpus(
  doc: BackendDocumentSummary,
  session: UserSession,
  idx = 0
): Record<string, unknown> {
  const summary = (doc.document_type_summary ?? {}) as Record<string, unknown>;
  const ext = resolveExtension(doc.original_filename);
  const pageCount = Math.max(1, Number(doc.page_count || summary.page_count || 1));
  const chunkCount = Math.max(0, Number(summary.chunk_count ?? summary.chunks_stored ?? 0));

  const details: string[] = [
    `${ext.toUpperCase()} · ${pageCount} ${ext === 'xlsx' || ext === 'xls' ? 'sheet(s)' : 'page(s)'}`,
  ];
  if (typeof summary.table_count === 'number' && summary.table_count > 0) {
    details.push(`${summary.table_count} table(s)`);
  }
  if (typeof summary.chart_count === 'number' && summary.chart_count > 0) {
    details.push(`${summary.chart_count} chart(s)`);
  }
  if (doc.error_message) {
    details.push(`Error: ${doc.error_message}`);
  } else {
    details.push(`Status: ${doc.status}`);
  }

  return {
    id: doc.id,
    name: doc.original_filename,
    mimeType: doc.mime_type,
    extension: ext,
    sizeBytes: doc.file_size_bytes,
    sizeLabel: formatBytes(doc.file_size_bytes),
    active: doc.status === 'completed' && !session.inactiveDocIds.has(doc.id),
    chunkCount: chunkCount || pageCount,
    pageCount,
    uploadedAt: doc.created_at,
    accent: idx % 2 === 0 ? 'primary' : 'secondary',
    summary: details.join(' · '),
  };
}

/**
 * Packages plain text / Markdown / JSON uploads into a valid PDF 1.4 buffer so the
 * unchanged FastAPI binary pipeline (.pdf/.docx/.xlsx/.xls) ingests them seamlessly.
 */
function textToPdfBuffer(title: string, rawText: string): Buffer {
  const cleanBody = `${title ? `${title}\n${'='.repeat(Math.min(60, title.length))}\n\n` : ''}${rawText}`
    .replace(/\r\n/g, '\n')
    .replace(/[^\x20-\x7E\n\t]/g, ' ');

  const wrapLine = (line: string, maxCols = 86): string[] => {
    const normalized = line.replace(/\t/g, '  ');
    if (normalized.length <= maxCols) return [normalized];
    const wrapped: string[] = [];
    let remaining = normalized;
    while (remaining.length > maxCols) {
      let breakAt = remaining.lastIndexOf(' ', maxCols);
      if (breakAt <= 10) breakAt = maxCols;
      wrapped.push(remaining.slice(0, breakAt).trimEnd());
      remaining = remaining.slice(breakAt).trimStart();
    }
    if (remaining.length > 0) wrapped.push(remaining);
    return wrapped;
  };

  const allLines = cleanBody.split('\n').flatMap((line) => wrapLine(line));
  const linesPerPage = 48;
  const pages: string[][] = [];
  for (let i = 0; i < allLines.length; i += linesPerPage) {
    pages.push(allLines.slice(i, i + linesPerPage));
  }
  if (pages.length === 0) pages.push(['Empty document']);

  const escapePdfText = (s: string): string =>
    s.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)');

  const pageObjIds: number[] = [];
  const objects: Array<{ id: number; body: string }> = [];

  pages.forEach((lines, pageIdx) => {
    const pageId = 4 + pageIdx * 2;
    const contentId = pageId + 1;
    pageObjIds.push(pageId);

    const ops = ['BT', '/F1 11 Tf', '1 0 0 1 50 748 Tm', '14 TL'];
    lines.forEach((line, idx) => {
      const esc = escapePdfText(line);
      ops.push(idx === 0 ? `(${esc}) Tj` : `T* (${esc}) Tj`);
    });
    ops.push('ET');
    const streamData = ops.join('\n');

    objects.push({
      id: pageId,
      body: `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents ${contentId} 0 R >>`,
    });
    objects.push({
      id: contentId,
      body: `<< /Length ${Buffer.byteLength(streamData, 'latin1')} >>\nstream\n${streamData}\nendstream`,
    });
  });

  const ordered = [
    { id: 1, body: '<< /Type /Catalog /Pages 2 0 R >>' },
    {
      id: 2,
      body: `<< /Type /Pages /Kids [${pageObjIds.map((id) => `${id} 0 R`).join(' ')}] /Count ${pageObjIds.length} >>`,
    },
    { id: 3, body: '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>' },
    ...objects,
  ].sort((a, b) => a.id - b.id);

  const chunks: string[] = ['%PDF-1.4\n'];
  const offsets: number[] = [0];
  let cursor = Buffer.byteLength(chunks[0], 'latin1');

  for (const obj of ordered) {
    offsets.push(cursor);
    const chunk = `${obj.id} 0 obj\n${obj.body}\nendobj\n`;
    chunks.push(chunk);
    cursor += Buffer.byteLength(chunk, 'latin1');
  }

  const xrefStart = cursor;
  const totalObjects = ordered.length + 1;
  chunks.push(`xref\n0 ${totalObjects}\n0000000000 65535 f \n`);
  for (let i = 1; i < offsets.length; i += 1) {
    chunks.push(`${String(offsets[i]).padStart(10, '0')} 00000 n \n`);
  }
  chunks.push(`trailer\n<< /Size ${totalObjects} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`);

  return Buffer.from(chunks.join(''), 'latin1');
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function requireSession(req: Request): UserSession {
  const session = getSessionFromRequest(req);
  if (!session) {
    throw new HttpError(401, 'Authentication required. Please sign in.');
  }
  return session;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '70mb' }));

  // =========================================================================
  // HEALTH CHECK
  // =========================================================================
  app.get('/api/health', async (_req: Request, res: Response) => {
    try {
      const backendHealth = await backendPublicJson<Record<string, unknown>>('/health', {
        timeoutMs: 10_000,
      });
      res.json({
        ...backendHealth,
        status: 'ok',
        backendStatus: backendHealth.status,
        backendConnected: true,
        backendUrl: BACKEND_API_URL,
      });
    } catch (err) {
      res.status(503).json({
        status: 'degraded',
        backendConnected: false,
        backendUrl: BACKEND_API_URL,
        error: err instanceof Error ? err.message : 'Backend unreachable.',
      });
    }
  });

  // =========================================================================
  // AUTHENTICATION GATEWAY ROUTES -> FASTAPI /api/v1/auth/*
  // =========================================================================
  app.get('/api/v1/auth/me', async (req: Request, res: Response) => {
    const session = getSessionFromRequest(req);
    if (!session) {
      res.json({ authenticated: false, user: null });
      return;
    }
    if (Date.now() >= session.expiresAtMs - 30_000) {
      const ok = await refreshSessionTokens(session);
      if (!ok) {
        sessions.delete(session.sessionId);
        res.clearCookie('synthetix_session');
        res.json({ authenticated: false, user: null });
        return;
      }
    }
    res.json({ authenticated: true, user: session.user });
  });

  app.post('/api/v1/auth/signup', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const { name, email, password } = (req.body ?? {}) as {
        name?: string;
        email?: string;
        password?: string;
      };
      const cleanEmail = (email || '').trim().toLowerCase();
      const cleanName = (name || '').trim() || 'Synthetix Researcher';

      if (!cleanEmail || !cleanEmail.includes('@')) {
        throw new HttpError(400, 'Please provide a valid email address.');
      }
      if (!password || password.length < 8) {
        throw new HttpError(400, 'Password must be at least 8 characters.');
      }

      const tokens = await backendPublicJson<BackendTokenResponse>('/auth/signup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email: cleanEmail,
          password,
          full_name: cleanName,
        }),
        timeoutMs: 15_000,
      });

      const result = createOrUpdateSession(res, tokens, 'email', 'Workspace Architect');
      res.status(201).json(result);
    } catch (err) {
      next(err);
    }
  });

  app.post('/api/v1/auth/login', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const { email, password } = (req.body ?? {}) as { email?: string; password?: string };
      const cleanEmail = (email || '').trim().toLowerCase();

      if (!cleanEmail || !password) {
        throw new HttpError(400, 'Email and password are required.');
      }

      let tokens: BackendTokenResponse;
      try {
        tokens = await backendPublicJson<BackendTokenResponse>('/auth/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: cleanEmail, password }),
          timeoutMs: 15_000,
        });
      } catch (err) {
        // Bootstrap built-in demo account automatically if clicked via "Fill Demo Credentials"
        if (
          err instanceof HttpError &&
          err.statusCode === 401 &&
          cleanEmail === 'researcher@lab.synthetix.ai' &&
          password === 'synthetix2026'
        ) {
          tokens = await backendPublicJson<BackendTokenResponse>('/auth/signup', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              email: cleanEmail,
              password,
              full_name: 'Dr. Evelyn Vance',
            }),
            timeoutMs: 15_000,
          });
        } else {
          throw err;
        }
      }

      const result = createOrUpdateSession(res, tokens, 'email', 'Workspace Architect');
      res.json(result);
    } catch (err) {
      next(err);
    }
  });

  app.post('/api/v1/auth/sso', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const { provider } = (req.body ?? {}) as { provider?: 'google' | 'github' | 'demo' };
      const selected = provider || 'demo';

      const profiles: Record<
        'google' | 'github' | 'demo',
        { name: string; email: string; role: string; password: string }
      > = {
        google: {
          name: 'Dr. Evelyn Vance',
          email: 'evelyn.vance@synthetix.ai',
          role: 'Principal AI Researcher',
          password: process.env.SSO_DEMO_PASSWORD || 'SynthetixSso!2026',
        },
        github: {
          name: 'Evelyn Vance (@evance-dev)',
          email: 'evance@github.synthetix.ai',
          role: 'Systems Architect',
          password: process.env.SSO_DEMO_PASSWORD || 'SynthetixSso!2026',
        },
        demo: {
          name: 'Dr. Evelyn Vance',
          email: 'researcher@lab.synthetix.ai',
          role: 'Lead Architect',
          password: process.env.DEMO_USER_PASSWORD || 'synthetix2026',
        },
      };

      const profile = profiles[selected] || profiles.demo;
      let tokens: BackendTokenResponse;
      try {
        tokens = await backendPublicJson<BackendTokenResponse>('/auth/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email: profile.email, password: profile.password }),
          timeoutMs: 15_000,
        });
      } catch (err) {
        if (err instanceof HttpError && (err.statusCode === 401 || err.statusCode === 404)) {
          tokens = await backendPublicJson<BackendTokenResponse>('/auth/signup', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              email: profile.email,
              password: profile.password,
              full_name: profile.name,
            }),
            timeoutMs: 15_000,
          });
        } else {
          throw err;
        }
      }

      const result = createOrUpdateSession(res, tokens, selected, profile.role);
      res.json(result);
    } catch (err) {
      next(err);
    }
  });

  app.post('/api/v1/auth/logout', async (req: Request, res: Response) => {
    const session = getSessionFromRequest(req);
    if (session) {
      try {
        await backendAuthJson(
          session,
          '/auth/logout',
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ refresh_token: session.refreshToken }),
            timeoutMs: 10_000,
          },
          false
        );
      } catch {
        // Proceed clearing local BFF session
      }
      sessions.delete(session.sessionId);
    }
    res.clearCookie('synthetix_session');
    res.json({ ok: true });
  });

  // =========================================================================
  // DOCUMENT CORPUS ROUTES -> FASTAPI /api/v1/documents/*
  // =========================================================================
  app.get('/api/v1/documents', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const session = requireSession(req);
      const docs = await backendAuthJson<BackendDocumentSummary[]>(session, '/documents', {
        method: 'GET',
        timeoutMs: 20_000,
      });
      res.json({
        documents: docs.map((doc, idx) => mapDocumentToCorpus(doc, session, idx)),
      });
    } catch (err) {
      next(err);
    }
  });

  app.patch('/api/v1/documents/:id', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const session = requireSession(req);
      const docId = String(req.params.id);
      const { active } = (req.body ?? {}) as { active?: boolean };
      if (active === false) {
        session.inactiveDocIds.add(docId);
      } else if (active === true) {
        session.inactiveDocIds.delete(docId);
      }
      const doc = await backendAuthJson<BackendDocumentSummary>(
        session,
        `/documents/${encodeURIComponent(docId)}`,
        { method: 'GET', timeoutMs: 15_000 }
      );
      res.json({ document: mapDocumentToCorpus(doc, session) });
    } catch (err) {
      next(err);
    }
  });

  app.delete('/api/v1/documents/:id', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const session = requireSession(req);
      const docId = String(req.params.id);
      await backendAuthJson(session, `/documents/${encodeURIComponent(docId)}`, {
        method: 'DELETE',
        timeoutMs: 20_000,
      });
      session.inactiveDocIds.delete(docId);
      res.json({ deletedId: docId });
    } catch (err) {
      next(err);
    }
  });

  app.post('/api/v1/documents/upload', async (req: Request, res: Response, next: NextFunction) => {
    const abortController = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) {
        abortController.abort();
      }
    });

    try {
      const session = requireSession(req);
      const { name, mimeType, contentBase64 } = (req.body ?? {}) as {
        name?: string;
        mimeType?: string;
        size?: number;
        contentBase64?: string;
      };

      if (!name || !contentBase64) {
        throw new HttpError(400, 'File name and base64 content are required.');
      }

      const rawExt = path.extname(name).toLowerCase();
      let uploadName = path.basename(name);
      let uploadBuffer: Buffer = Buffer.from(contentBase64, 'base64');
      let uploadMime: string;

      if (NATIVE_EXTENSIONS.has(rawExt)) {
        uploadMime = CANONICAL_MIME_BY_EXT[rawExt] || mimeType || 'application/octet-stream';
      } else if (CONVERTIBLE_TEXT_EXTENSIONS.has(rawExt)) {
        let text = uploadBuffer.toString('utf8');
        if (rawExt === '.json') {
          try {
            text = JSON.stringify(JSON.parse(text), null, 2);
          } catch {
            // Preserve raw JSON text if unparseable
          }
        }
        if (!text.trim()) {
          throw new HttpError(422, 'Uploaded text file is empty.');
        }
        const stem = path.basename(name, rawExt) || 'document';
        uploadName = `${stem}.pdf`;
        uploadBuffer = textToPdfBuffer(name, text);
        uploadMime = 'application/pdf';
      } else {
        throw new HttpError(
          400,
          `Unsupported file extension '${rawExt || 'unknown'}'. Supported formats: .pdf, .docx, .xlsx, .xls, .txt, .md, .json.`
        );
      }

      const formData = new FormData();
      formData.append(
        'file',
        new Blob([new Uint8Array(uploadBuffer)], { type: uploadMime }),
        uploadName
      );

      const uploadRes = await backendAuthJson<BackendUploadResponse>(
        session,
        '/documents/upload',
        {
          method: 'POST',
          body: formData,
          timeoutMs: 120_000,
          signal: abortController.signal,
        }
      );

      let completed = uploadRes.status === 'completed';
      const maxAttempts = 900;
      for (
        let i = 0;
        i < maxAttempts && !completed && !abortController.signal.aborted;
        i += 1
      ) {
        await sleep(350);
        if (abortController.signal.aborted) break;

        const prog = await backendAuthJson<BackendProgressResponse>(
          session,
          `/documents/${uploadRes.document_id}/progress`,
          { method: 'GET', timeoutMs: 15_000, signal: abortController.signal }
        );
        if (prog.status === 'failed' || prog.current_stage === 'failed') {
          throw new HttpError(
            422,
            prog.error_message || 'Document ingestion failed in worker pipeline.'
          );
        }
        if (prog.status === 'completed' || prog.current_stage === 'completed') {
          completed = true;
        }
      }

      if (abortController.signal.aborted) {
        return;
      }
      if (!completed) {
        throw new HttpError(504, 'Timed out waiting for document ingestion worker to finish.');
      }

      const detail = await backendAuthJson<BackendDocumentSummary>(
        session,
        `/documents/${uploadRes.document_id}`,
        { method: 'GET', timeoutMs: 15_000 }
      );
      session.inactiveDocIds.delete(detail.id);
      res.status(201).json({ document: mapDocumentToCorpus(detail, session) });
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') return;
      next(err);
    }
  });

  // =========================================================================
  // RAG INFERENCE ENDPOINT -> FASTAPI POST /api/v1/answers
  // =========================================================================
  app.post('/api/v1/answers', async (req: Request, res: Response, next: NextFunction) => {
    const startTime = Date.now();
    const abortController = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortController.abort();
    });

    try {
      const session = requireSession(req);
      const { query, activeDocumentIds, config } = (req.body ?? {}) as {
        query?: string;
        activeDocumentIds?: string[];
        config?: Partial<InferencePayload>;
      };

      const question = (query || '').trim();
      if (question.length < 2) {
        throw new HttpError(400, 'Question must be at least 2 characters.');
      }
      if (question.length > 2000) {
        throw new HttpError(400, 'Question must be 2000 characters or fewer.');
      }

      const enableThinking = Boolean(config?.enable_thinking ?? false);
      const requestedMaxTokens = Math.round(clamp(Number(config?.max_tokens ?? 1024), 64, 4096));
      const effectiveMaxTokens = enableThinking
        ? Math.max(1536, requestedMaxTokens)
        : requestedMaxTokens;

      const payload: Record<string, unknown> = {
        question,
        top_k: Math.round(clamp(Number(config?.top_k ?? 3), 1, 25)),
        retrieval_top_k: Math.round(clamp(Number(config?.retrieval_top_k ?? 12), 1, 50)),
        temperature: clamp(Number(config?.temperature ?? 0.1), 0.0, 2.0),
        top_p: clamp(Number(config?.top_p ?? 0.9), 0.05, 1.0),
        top_k_sampling: Math.round(clamp(Number(config?.top_k_sampling ?? 40), 1, 200)),
        repeat_penalty: clamp(Number(config?.repeat_penalty ?? 1.05), 0.5, 2.0),
        max_tokens: effectiveMaxTokens,
        min_relevance_score: clamp(Number(config?.min_relevance_score ?? 0.25), 0.0, 1.0),
        expand_parents: Boolean(config?.expand_parents ?? true),
        rerank: Boolean(config?.rerank ?? true),
        enable_thinking: enableThinking,
        use_cache: true,
      };
      if (Array.isArray(activeDocumentIds) && activeDocumentIds.length > 0) {
        payload.document_ids = activeDocumentIds;
      }

      const data = await backendAuthJson<BackendAnswerResponse>(session, '/answers', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        timeoutMs: BACKEND_REQUEST_TIMEOUT_MS,
        signal: abortController.signal,
      });

      const evidenceById = new Map<string, BackendSupportingEvidence>();
      for (const ev of data.supporting_evidence ?? []) {
        evidenceById.set(String(ev.chunk_id), ev);
      }

      const citations = (data.citations ?? []).map((cit, idx) => {
        const ev = evidenceById.get(String(cit.chunk_id));
        const pageLabel =
          cit.page_end && cit.page_end !== cit.page_start
            ? `Page ${cit.page_start}-${cit.page_end}`
            : `Page ${cit.page_start}`;
        const section =
          Array.isArray(cit.heading_path) && cit.heading_path.length > 0
            ? `${pageLabel} · ${cit.heading_path[0]}`
            : `${pageLabel} · ${cit.evidence_type}`;
        const rawScore =
          typeof ev?.rerank_score === 'number'
            ? ev.rerank_score
            : typeof ev?.hybrid_score === 'number'
              ? ev.hybrid_score
              : cit.extraction_confidence;

        return {
          label: `[${cit.document_name}, ${pageLabel}]`,
          docId: cit.document_id,
          docName: cit.document_name,
          pageOrSection: section,
          excerpt:
            ev?.excerpt ||
            `[${cit.evidence_type} via ${cit.extraction_method}] Page ${cit.page_start}`,
          relevanceScore: Number(clamp(Number(rawScore || 0), 0, 1).toFixed(3)),
        };
      });

      const sourcesUsed = Array.from(new Set(citations.map((c) => c.docName)));
      let answer = data.answer || '';
      if (data.grounding_status === 'blocked_by_guardrail' && data.insufficient_reason) {
        answer = `${answer}\n\nGuardrail Notice: ${data.insufficient_reason}`.trim();
      }

      const retrievalStats = (data.retrieval_statistics ?? {}) as Record<string, unknown>;
      const rerankInfo = (data.reranking_information ?? {}) as Record<string, unknown>;
      const cacheInfo = (data.cache_status ?? {}) as Record<string, unknown>;
      const guardrailInfo = (data.guardrails ?? {}) as Record<string, unknown>;

      const topRerank =
        typeof rerankInfo.top_rerank_score === 'number' ? rerankInfo.top_rerank_score : null;

      const rerankBackend = String(rerankInfo.backend ?? 'none');
      const rerankBadge =
        rerankBackend === 'transformers_qwen3'
          ? 'qwen3-reranker'
          : rerankBackend === 'none'
            ? 'rerank off'
            : rerankBackend;

      const metrics = [
        {
          label: 'Grounding Status',
          value:
            data.grounding_status === 'grounded'
              ? 'Grounded'
              : data.grounding_status === 'insufficient_evidence'
                ? 'Insufficient'
                : data.grounding_status,
          delta: String(guardrailInfo.action ?? 'allowed'),
          tone: 'primary' as const,
        },
        {
          label: 'Top Rerank Score',
          value: topRerank !== null ? `${(topRerank * 100).toFixed(1)}%` : `${citations.length} cited`,
          delta: rerankBadge,
          tone: 'secondary' as const,
        },
        {
          label: 'Retrieval Pool',
          value: `${Number(retrievalStats.merged_returned ?? 0)} chunks`,
          delta: cacheInfo.hit ? 'cache hit' : 'live query',
          tone: 'tertiary' as const,
        },
      ];

      let reasoningTrace: string | undefined;
      if (payload.enable_thinking) {
        const lines = [
          `Grounding: ${data.grounding_status}`,
          `Retrieval: vector=${retrievalStats.vector_candidates ?? 0}, fts=${retrievalStats.fts_candidates ?? 0}, merged=${retrievalStats.merged_returned ?? 0}, retries=${retrievalStats.retry_count ?? 0}`,
        ];
        if (retrievalStats.rewritten_query) {
          lines.push(`Rewritten Query: ${String(retrievalStats.rewritten_query)}`);
        }
        if (retrievalStats.grade_reason) {
          lines.push(`Evidence Grade: ${String(retrievalStats.grade_reason)}`);
        }
        if (data.insufficient_reason) {
          lines.push(`Insufficient Reason: ${data.insufficient_reason}`);
        }
        reasoningTrace = lines.join('\n');
      }

      res.json({
        answer,
        metrics,
        reasoningTrace,
        citations,
        sourcesUsed:
          sourcesUsed.length > 0
            ? sourcesUsed
            : data.grounding_status === 'grounded'
              ? ['Active Corpus']
              : ['No verified citation matched'],
        latencyMs: Math.round(data.latency_ms ?? Date.now() - startTime),
        retrievedChunksCount: Number(
          data.supporting_evidence?.length || citations.length || 0
        ),
      });
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') return;
      next(err);
    }
  });

  // =========================================================================
  // VITE / STATIC SERVING
  // =========================================================================
  if (!IS_PRODUCTION) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('/{*splat}', (_req: Request, res: Response) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    }
  }

  app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    if (res.headersSent) return;
    if (err instanceof HttpError) {
      res.status(err.statusCode).json({ error: err.message });
      return;
    }
    console.error('Unhandled server error:', err);
    res.status(500).json({
      error: err instanceof Error ? err.message : 'Internal server error.',
    });
  });

  app.listen(PORT, HOST, () => {
    console.log(`Synthetix AI Local RAG Server listening on http://${HOST}:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
