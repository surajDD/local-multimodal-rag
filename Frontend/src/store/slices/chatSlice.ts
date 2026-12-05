import { createAsyncThunk, createSlice, type PayloadAction } from '@reduxjs/toolkit';
import type { ChatMessage, CitationItem, InferenceConfig } from '../../types';
import { INITIAL_MESSAGES } from '../../data/initialChat';
import { synthetixApi, extractApiErrorMessage } from '../../services/api';

function formatTimeNow(): string {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

export interface ChatState {
  messages: ChatMessage[];
  likedMessages: Record<string, boolean>;
  expandedThinking: Record<string, boolean>;
  activeCitation: CitationItem | null;
  isInferencing: boolean;
}

const initialState: ChatState = {
  messages: INITIAL_MESSAGES,
  likedMessages: {},
  expandedThinking: {},
  activeCitation: null,
  isInferencing: false,
};

export interface SendRagMessageArgs {
  query: string;
  authorName: string;
  activeDocumentIds: string[];
  config: InferenceConfig;
}

export const sendRagMessage = createAsyncThunk<
  ChatMessage,
  SendRagMessageArgs,
  {
    state: { chat: ChatState };
    rejectValue: ChatMessage;
  }
>(
  'chat/sendRagMessage',
  async ({ query, authorName, activeDocumentIds, config }, { dispatch, getState, rejectWithValue }) => {
    const trimmed = query.trim();
    const historySnapshot = getState()
      .chat.messages.slice(-6)
      .map((m) => ({
        role: m.role,
        content: m.content,
      }));

    dispatch(
      addUserMessage({
        id: `msg-u-${Date.now()}`,
        role: 'user',
        authorName,
        timestamp: formatTimeNow(),
        content: trimmed,
      })
    );

    try {
      const response = await dispatch(
        synthetixApi.endpoints.dispatchAnswer.initiate({
          query: trimmed,
          activeDocumentIds,
          config,
          history: historySnapshot,
        })
      ).unwrap();

      return {
        id: `msg-a-${Date.now()}`,
        role: 'assistant',
        authorName: 'Document Agent',
        timestamp: formatTimeNow(),
        content: response.answer,
        metrics: response.metrics,
        codeSnippet: response.codeSnippet,
        citations: response.citations,
        sourcesUsed: response.sourcesUsed,
        reasoningTrace: response.reasoningTrace,
        latencyMs: response.latencyMs,
        retrievedChunksCount: response.retrievedChunksCount,
      };
    } catch (err) {
      const message = extractApiErrorMessage(
        err,
        'Inference request failed. Verify FastAPI backend and Ollama services are running.'
      );
      return rejectWithValue({
        id: `msg-err-${Date.now()}`,
        role: 'assistant',
        authorName: 'Document Agent',
        timestamp: formatTimeNow(),
        content: message,
        error: message,
      });
    }
  }
);

const chatSlice = createSlice({
  name: 'chat',
  initialState,
  reducers: {
    addUserMessage(state, action: PayloadAction<ChatMessage>) {
      state.messages.push(action.payload);
    },
    resetThread(state) {
      state.messages = INITIAL_MESSAGES;
      state.likedMessages = {};
      state.expandedThinking = {};
      state.activeCitation = null;
    },
    toggleLikeMessage(state, action: PayloadAction<string>) {
      const id = action.payload;
      state.likedMessages[id] = !state.likedMessages[id];
    },
    toggleThinkingTrace(state, action: PayloadAction<string>) {
      const id = action.payload;
      state.expandedThinking[id] = !state.expandedThinking[id];
    },
    setActiveCitation(state, action: PayloadAction<CitationItem | null>) {
      state.activeCitation = action.payload;
    },
  },
  extraReducers: (builder) => {
    builder
      .addCase(sendRagMessage.pending, (state) => {
        state.isInferencing = true;
      })
      .addCase(sendRagMessage.fulfilled, (state, action) => {
        state.isInferencing = false;
        state.messages.push(action.payload);
      })
      .addCase(sendRagMessage.rejected, (state, action) => {
        state.isInferencing = false;
        if (action.payload) {
          state.messages.push(action.payload);
        }
      });
  },
});

export const {
  addUserMessage,
  resetThread,
  toggleLikeMessage,
  toggleThinkingTrace,
  setActiveCitation,
} = chatSlice.actions;

export default chatSlice.reducer;
