import { createSlice, type PayloadAction } from '@reduxjs/toolkit';
import type { AuthUser } from '../../types';
import { synthetixApi, extractApiErrorMessage } from '../../services/api';

export const AUTH_TOKEN_STORAGE_KEY = 'synthetix_auth_token';

function readInitialToken(): string {
  try {
    return window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

export interface AuthState {
  user: AuthUser | null;
  token: string;
  initialized: boolean;
  error: string | null;
}

const initialState: AuthState = {
  user: null,
  token: readInitialToken(),
  initialized: false,
  error: null,
};

const authSlice = createSlice({
  name: 'auth',
  initialState,
  reducers: {
    setCredentials(
      state,
      action: PayloadAction<{ user: AuthUser; token: string }>
    ) {
      state.user = action.payload.user;
      state.token = action.payload.token;
      state.initialized = true;
      state.error = null;
    },
    clearCredentials(state) {
      state.user = null;
      state.token = '';
      state.initialized = true;
      state.error = null;
    },
    clearAuthError(state) {
      state.error = null;
    },
  },
  extraReducers: (builder) => {
    builder
      .addMatcher(synthetixApi.endpoints.getMe.matchFulfilled, (state, action) => {
        state.initialized = true;
        if (action.payload.authenticated && action.payload.user) {
          state.user = action.payload.user;
        } else {
          state.user = null;
          state.token = '';
        }
      })
      .addMatcher(synthetixApi.endpoints.getMe.matchRejected, (state) => {
        state.initialized = true;
        state.user = null;
      })
      .addMatcher(synthetixApi.endpoints.login.matchFulfilled, (state, action) => {
        state.user = action.payload.user;
        state.token = action.payload.token;
        state.initialized = true;
        state.error = null;
      })
      .addMatcher(synthetixApi.endpoints.login.matchRejected, (state, action) => {
        state.error = extractApiErrorMessage(action.payload, 'Sign in failed.');
      })
      .addMatcher(synthetixApi.endpoints.signup.matchFulfilled, (state, action) => {
        state.user = action.payload.user;
        state.token = action.payload.token;
        state.initialized = true;
        state.error = null;
      })
      .addMatcher(synthetixApi.endpoints.signup.matchRejected, (state, action) => {
        state.error = extractApiErrorMessage(action.payload, 'Account creation failed.');
      })
      .addMatcher(synthetixApi.endpoints.ssoLogin.matchFulfilled, (state, action) => {
        state.user = action.payload.user;
        state.token = action.payload.token;
        state.initialized = true;
        state.error = null;
      })
      .addMatcher(synthetixApi.endpoints.ssoLogin.matchRejected, (state, action) => {
        state.error = extractApiErrorMessage(action.payload, 'SSO sign-in failed.');
      })
      .addMatcher(synthetixApi.endpoints.logout.matchFulfilled, (state) => {
        state.user = null;
        state.token = '';
        state.error = null;
      });
  },
});

export const { setCredentials, clearCredentials, clearAuthError } = authSlice.actions;
export default authSlice.reducer;
