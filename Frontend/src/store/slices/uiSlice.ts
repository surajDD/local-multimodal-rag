import { createSlice, type PayloadAction } from '@reduxjs/toolkit';
import type { IngestionJob } from '../../types';

export interface UiState {
  isDrawerOpen: boolean;
  isSidebarOpen: boolean;
  showPromptLibrary: boolean;
  showProfileMenu: boolean;
  ingestionJob: IngestionJob | null;
  uploadError: string | null;
}

const initialState: UiState = {
  isDrawerOpen: false,
  isSidebarOpen: true,
  showPromptLibrary: false,
  showProfileMenu: false,
  ingestionJob: null,
  uploadError: null,
};

const uiSlice = createSlice({
  name: 'ui',
  initialState,
  reducers: {
    toggleDrawer(state) {
      state.isDrawerOpen = !state.isDrawerOpen;
    },
    setDrawerOpen(state, action: PayloadAction<boolean>) {
      state.isDrawerOpen = action.payload;
    },
    setSidebarOpen(state, action: PayloadAction<boolean>) {
      state.isSidebarOpen = action.payload;
    },
    togglePromptLibrary(state) {
      state.showPromptLibrary = !state.showPromptLibrary;
    },
    setPromptLibraryOpen(state, action: PayloadAction<boolean>) {
      state.showPromptLibrary = action.payload;
    },
    toggleProfileMenu(state) {
      state.showProfileMenu = !state.showProfileMenu;
    },
    setProfileMenuOpen(state, action: PayloadAction<boolean>) {
      state.showProfileMenu = action.payload;
    },
    setIngestionJob(state, action: PayloadAction<IngestionJob | null>) {
      state.ingestionJob = action.payload;
    },
    patchIngestionJob(
      state,
      action: PayloadAction<{ id: string; progress?: number; stage?: string }>
    ) {
      if (state.ingestionJob && state.ingestionJob.id === action.payload.id) {
        if (typeof action.payload.progress === 'number') {
          state.ingestionJob.progress = action.payload.progress;
        }
        if (typeof action.payload.stage === 'string') {
          state.ingestionJob.stage = action.payload.stage;
        }
      }
    },
    setUploadError(state, action: PayloadAction<string | null>) {
      state.uploadError = action.payload;
    },
    resetWorkspaceUi(state) {
      state.showPromptLibrary = false;
      state.showProfileMenu = false;
      state.ingestionJob = null;
      state.uploadError = null;
    },
  },
});

export const {
  toggleDrawer,
  setDrawerOpen,
  setSidebarOpen,
  togglePromptLibrary,
  setPromptLibraryOpen,
  toggleProfileMenu,
  setProfileMenuOpen,
  setIngestionJob,
  patchIngestionJob,
  setUploadError,
  resetWorkspaceUi,
} = uiSlice.actions;

export default uiSlice.reducer;
