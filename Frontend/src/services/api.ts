import { createApi, fetchBaseQuery } from '@reduxjs/toolkit/query/react';
import type { FetchBaseQueryError } from '@reduxjs/toolkit/query';
import type {
  ApiErrorPayload,
  AuthMeResponse,
  AuthResponse,
  CorpusDocument,
  DocumentsListResponse,
  DocumentUploadRequest,
  DocumentUploadResponse,
  LoginRequest,
  RagQueryRequest,
  RagQueryResponse,
  SignupRequest,
  SsoRequest,
  ToggleDocumentRequest,
} from '../types';

export function extractApiErrorMessage(
  err: unknown,
  fallback = 'An unexpected request error occurred.'
): string {
  if (!err) return fallback;
  if (typeof err === 'string') return err;
  if (typeof err === 'object') {
    const queryErr = err as FetchBaseQueryError & {
      data?: ApiErrorPayload;
      error?: string;
      message?: string;
    };
    if (queryErr.data && typeof queryErr.data === 'object' && 'error' in queryErr.data) {
      return String(queryErr.data.error);
    }
    if (typeof queryErr.error === 'string' && queryErr.error.length > 0) {
      return queryErr.error;
    }
    if (typeof queryErr.message === 'string' && queryErr.message.length > 0) {
      return queryErr.message;
    }
  }
  return fallback;
}

interface MinimalAuthState {
  auth?: {
    token: string;
  };
}

export const synthetixApi = createApi({
  reducerPath: 'synthetixApi',
  baseQuery: fetchBaseQuery({
    baseUrl: '/api/v1',
    credentials: 'include',
    prepareHeaders: (headers, { getState }) => {
      const state = getState() as MinimalAuthState;
      const token = state.auth?.token;
      if (token) {
        headers.set('Authorization', `Bearer ${token}`);
      }
      return headers;
    },
  }),
  tagTypes: ['Session', 'Documents'],
  endpoints: (builder) => ({
    // -----------------------------------------------------------------------
    // Authentication Endpoints
    // -----------------------------------------------------------------------
    getMe: builder.query<AuthMeResponse, void>({
      query: () => '/auth/me',
      providesTags: ['Session'],
    }),

    login: builder.mutation<AuthResponse, LoginRequest>({
      query: (body) => ({
        url: '/auth/login',
        method: 'POST',
        body,
      }),
      invalidatesTags: ['Session', 'Documents'],
    }),

    signup: builder.mutation<AuthResponse, SignupRequest>({
      query: (body) => ({
        url: '/auth/signup',
        method: 'POST',
        body,
      }),
      invalidatesTags: ['Session', 'Documents'],
    }),

    ssoLogin: builder.mutation<AuthResponse, SsoRequest>({
      query: (body) => ({
        url: '/auth/sso',
        method: 'POST',
        body,
      }),
      invalidatesTags: ['Session', 'Documents'],
    }),

    logout: builder.mutation<{ ok: boolean }, void>({
      query: () => ({
        url: '/auth/logout',
        method: 'POST',
      }),
      invalidatesTags: ['Session'],
    }),

    // -----------------------------------------------------------------------
    // Corpus Document Endpoints
    // -----------------------------------------------------------------------
    getDocuments: builder.query<CorpusDocument[], void>({
      query: () => '/documents',
      transformResponse: (response: DocumentsListResponse) => response.documents ?? [],
      providesTags: (result) =>
        result
          ? [
              ...result.map(({ id }) => ({ type: 'Documents' as const, id })),
              { type: 'Documents', id: 'LIST' },
            ]
          : [{ type: 'Documents', id: 'LIST' }],
    }),

    toggleDocument: builder.mutation<{ document: CorpusDocument }, ToggleDocumentRequest>({
      query: ({ id, active }) => ({
        url: `/documents/${id}`,
        method: 'PATCH',
        body: { active },
      }),
      async onQueryStarted({ id, active }, { dispatch, queryFulfilled }) {
        const patchResult = dispatch(
          synthetixApi.util.updateQueryData('getDocuments', undefined, (draft) => {
            const doc = draft.find((d) => d.id === id);
            if (doc) {
              doc.active = active;
            }
          })
        );
        try {
          await queryFulfilled;
        } catch {
          patchResult.undo();
        }
      },
      invalidatesTags: (_res, _err, { id }) => [{ type: 'Documents', id }],
    }),

    deleteDocument: builder.mutation<{ deletedId: string }, string>({
      query: (id) => ({
        url: `/documents/${id}`,
        method: 'DELETE',
      }),
      async onQueryStarted(id, { dispatch, queryFulfilled }) {
        const patchResult = dispatch(
          synthetixApi.util.updateQueryData('getDocuments', undefined, (draft) => {
            const idx = draft.findIndex((d) => d.id === id);
            if (idx !== -1) {
              draft.splice(idx, 1);
            }
          })
        );
        try {
          await queryFulfilled;
        } catch {
          patchResult.undo();
        }
      },
      invalidatesTags: [{ type: 'Documents', id: 'LIST' }],
    }),

    uploadDocument: builder.mutation<DocumentUploadResponse, DocumentUploadRequest>({
      query: (body) => ({
        url: '/documents/upload',
        method: 'POST',
        body,
      }),
      async onQueryStarted(_arg, { dispatch, queryFulfilled }) {
        try {
          const { data } = await queryFulfilled;
          dispatch(
            synthetixApi.util.updateQueryData('getDocuments', undefined, (draft) => {
              if (!draft.some((d) => d.id === data.document.id)) {
                draft.push(data.document);
              }
            })
          );
        } catch {
          // Error surfaced to caller
        }
      },
      invalidatesTags: [{ type: 'Documents', id: 'LIST' }],
    }),

    // -----------------------------------------------------------------------
    // RAG Inference Endpoint
    // -----------------------------------------------------------------------
    dispatchAnswer: builder.mutation<RagQueryResponse, RagQueryRequest>({
      query: (body) => ({
        url: '/answers',
        method: 'POST',
        body,
      }),
    }),
  }),
});

export const {
  useGetMeQuery,
  useLoginMutation,
  useSignupMutation,
  useSsoLoginMutation,
  useLogoutMutation,
  useGetDocumentsQuery,
  useToggleDocumentMutation,
  useDeleteDocumentMutation,
  useUploadDocumentMutation,
  useDispatchAnswerMutation,
} = synthetixApi;
