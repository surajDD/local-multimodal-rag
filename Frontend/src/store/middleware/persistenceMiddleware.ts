import { createListenerMiddleware, isAnyOf } from '@reduxjs/toolkit';
import {
  AUTH_TOKEN_STORAGE_KEY,
  clearCredentials,
  setCredentials,
} from '../slices/authSlice';
import {
  INFERENCE_CONFIG_STORAGE_KEY,
  resetInferenceConfig,
  setInferenceConfig,
  updateInferenceField,
} from '../slices/inferenceSlice';
import { resetWorkspaceUi } from '../slices/uiSlice';
import { synthetixApi } from '../../services/api';

interface PersistenceRootShape {
  auth: { token: string };
  inference: { config: unknown };
}

export const persistenceMiddleware = createListenerMiddleware();

// Sync auth token to localStorage whenever credentials change
persistenceMiddleware.startListening({
  matcher: isAnyOf(
    setCredentials,
    clearCredentials,
    synthetixApi.endpoints.login.matchFulfilled,
    synthetixApi.endpoints.signup.matchFulfilled,
    synthetixApi.endpoints.ssoLogin.matchFulfilled,
    synthetixApi.endpoints.logout.matchFulfilled,
    synthetixApi.endpoints.getMe.matchFulfilled
  ),
  effect: (_action, listenerApi) => {
    const state = listenerApi.getState() as PersistenceRootShape;
    try {
      if (state.auth.token) {
        window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, state.auth.token);
      } else {
        window.localStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
      }
    } catch {
      // Storage unavailable (private browsing / restricted iframe)
    }
  },
});

// Clean up workspace UI and cached API state on explicit sign out
persistenceMiddleware.startListening({
  matcher: isAnyOf(clearCredentials, synthetixApi.endpoints.logout.matchFulfilled),
  effect: (_action, listenerApi) => {
    listenerApi.dispatch(resetWorkspaceUi());
    listenerApi.dispatch(synthetixApi.util.resetApiState());
  },
});

// Sync inference hyperparameters to localStorage
persistenceMiddleware.startListening({
  matcher: isAnyOf(updateInferenceField, setInferenceConfig, resetInferenceConfig),
  effect: (_action, listenerApi) => {
    const state = listenerApi.getState() as PersistenceRootShape;
    try {
      window.localStorage.setItem(
        INFERENCE_CONFIG_STORAGE_KEY,
        JSON.stringify(state.inference.config)
      );
    } catch {
      // Ignore storage quota / restriction errors
    }
  },
});
