import { configureStore } from '@reduxjs/toolkit';
import { setupListeners } from '@reduxjs/toolkit/query';
import { synthetixApi } from '../services/api';
import authReducer from './slices/authSlice';
import inferenceReducer from './slices/inferenceSlice';
import chatReducer from './slices/chatSlice';
import uiReducer from './slices/uiSlice';
import { persistenceMiddleware } from './middleware/persistenceMiddleware';

export const store = configureStore({
  reducer: {
    auth: authReducer,
    inference: inferenceReducer,
    chat: chatReducer,
    ui: uiReducer,
    [synthetixApi.reducerPath]: synthetixApi.reducer,
  },
  middleware: (getDefaultMiddleware) =>
    getDefaultMiddleware({
      serializableCheck: {
        // Ignore RTK Query internal non-serializable abort/meta fields if any
        ignoredActionPaths: ['meta.baseQueryMeta', 'meta.arg.originalArgs'],
      },
    })
      .prepend(persistenceMiddleware.middleware)
      .concat(synthetixApi.middleware),
  devTools: import.meta.env.DEV,
});

setupListeners(store.dispatch);

export type RootState = ReturnType<typeof store.getState>;
export type AppDispatch = typeof store.dispatch;
