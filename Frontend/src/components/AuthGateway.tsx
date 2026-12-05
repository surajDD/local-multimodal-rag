import React, { useState } from 'react';
import {
  useLoginMutation,
  useSignupMutation,
  useSsoLoginMutation,
} from '../services/api';
import { useAppDispatch, useAppSelector } from '../store/hooks';
import { clearAuthError } from '../store/slices/authSlice';

export const AuthGateway: React.FC = () => {
  const dispatch = useAppDispatch();
  const authError = useAppSelector((state) => state.auth.error);

  const [login, { isLoading: isLoggingIn }] = useLoginMutation();
  const [signup, { isLoading: isSigningUp }] = useSignupMutation();
  const [ssoLogin, { isLoading: isSsoLoading }] = useSsoLoginMutation();

  const [activeMode, setActiveMode] = useState<'login' | 'signup'>('signup');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [pendingProvider, setPendingProvider] = useState<'google' | 'github' | 'demo' | null>(null);

  const isSubmitting = isLoggingIn || isSigningUp;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    dispatch(clearAuthError());

    if (activeMode === 'signup') {
      await signup({ name, email, password });
    } else {
      await login({ email, password });
    }
  };

  const handleSso = async (provider: 'google' | 'github' | 'demo') => {
    dispatch(clearAuthError());
    setPendingProvider(provider);
    try {
      await ssoLogin({ provider }).unwrap();
    } catch {
      // Error surfaced via authSlice matcher
    } finally {
      setPendingProvider(null);
    }
  };

  const buttonLabel = isSubmitting
    ? activeMode === 'login'
      ? 'Validating Session...'
      : 'Generating Neural Key...'
    : activeMode === 'signup'
      ? 'Deploy Synthetix Identity'
      : 'Sign In to Synthetix';

  return (
    <main className="w-full min-h-screen bg-surface flex items-center justify-center relative overflow-hidden">
      <div className="flex flex-col w-full relative overflow-hidden py-12 px-4 sm:px-6 lg:px-8 items-center justify-center min-h-[90vh]">
        {/* Ambient Atmospheric Mesh Glows */}
        <div className="absolute -top-40 -left-40 w-96 h-96 bg-primary/10 rounded-full blur-[128px] pointer-events-none" />
        <div className="absolute top-1/2 -right-48 w-[28rem] h-[28rem] bg-primary-container/15 rounded-full blur-[140px] pointer-events-none" />
        <div className="absolute -bottom-32 left-1/3 w-80 h-80 bg-secondary-container/10 rounded-full blur-[120px] pointer-events-none" />

        {/* Central Authentication Canvas */}
        <div className="relative w-full max-w-md z-10 flex flex-col items-center">
          {/* Top Brand Indicator */}
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-surface-container-low shadow-sm mb-6">
            <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
            <span className="font-label-sm text-label-sm text-on-surface-variant uppercase tracking-wider">
              LOCAL RAG v1.0
            </span>
          </div>

          {/* Main Card Container */}
          <div className="w-full bg-surface-container rounded-xl shadow-2xl p-6 sm:p-8 relative backdrop-blur-xl">
            {/* Top Subtle Glow Line */}
            <div className="absolute inset-x-8 top-0 h-[1px] bg-gradient-to-r from-transparent via-primary/30 to-transparent" />

            {/* Header Typography */}
            <div className="text-center mb-6">
              <h1 className="font-headline-lg text-headline-lg text-on-surface font-semibold tracking-tight">
                Access RAG
              </h1>
              <p className="font-body-sm text-body-sm text-on-surface-variant mt-1">
                Authenticate identity for high-parameter conversational orchestration
              </p>
            </div>

            {/* Segmented Tab Switcher */}
            <div
              className="w-full bg-surface-container-lowest p-1 rounded-lg flex items-center justify-between mb-6 shadow-inner"
              id="auth-tabs"
            >
              <button
                className={`flex-1 py-2 text-center rounded font-label-md text-label-md transition-all duration-200 cursor-pointer ${
                  activeMode === 'login'
                    ? 'bg-surface-container-high text-primary shadow-sm font-medium'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
                onClick={() => {
                  setActiveMode('login');
                  dispatch(clearAuthError());
                }}
                type="button"
              >
                Sign In
              </button>
              <button
                className={`flex-1 py-2 text-center rounded font-label-md text-label-md transition-all duration-200 cursor-pointer ${
                  activeMode === 'signup'
                    ? 'bg-surface-container-high text-primary shadow-sm font-medium'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
                onClick={() => {
                  setActiveMode('signup');
                  dispatch(clearAuthError());
                }}
                type="button"
              >
                Create Account
              </button>
            </div>

            {/* Single Sign-On Group */}
            <div className="grid grid-cols-3 gap-2.5 mb-6">
              <button
                className="group flex items-center justify-center gap-2 py-2.5 px-3 rounded-lg bg-surface-container-high hover:bg-surface-variant text-on-surface font-label-sm text-label-sm transition-all duration-200 hover:shadow-md cursor-pointer disabled:opacity-60"
                disabled={isSsoLoading || isSubmitting}
                onClick={() => handleSso('google')}
                type="button"
              >
                <svg
                  className="w-4 h-4 fill-current text-on-surface group-hover:text-primary transition-colors flex-shrink-0"
                  viewBox="0 0 24 24"
                >
                  <path d="M12.48 10.92v3.28h7.84c-.24 1.84-.853 3.187-1.787 4.133-1.147 1.147-2.933 2.4-6.053 2.4-4.827 0-8.6-3.893-8.6-8.72s3.773-8.72 8.6-8.72c2.6 0 4.507 1.027 5.907 2.347l2.307-2.307C18.747 1.44 16.133 0 12.48 0 5.867 0 .307 5.387.307 12s5.56 12 12.173 12c3.573 0 6.267-1.173 8.373-3.36 2.16-2.16 2.84-5.213 2.84-7.667 0-.76-.053-1.467-.173-2.053H12.48z" />
                </svg>
                <span className="truncate">
                  {pendingProvider === 'google' ? 'Linking...' : 'Google'}
                </span>
              </button>

              <button
                className="group flex items-center justify-center gap-2 py-2.5 px-3 rounded-lg bg-surface-container-high hover:bg-surface-variant text-on-surface font-label-sm text-label-sm transition-all duration-200 hover:shadow-md cursor-pointer disabled:opacity-60"
                disabled={isSsoLoading || isSubmitting}
                onClick={() => handleSso('github')}
                type="button"
              >
                <svg
                  className="w-4 h-4 fill-current text-on-surface group-hover:text-primary transition-colors flex-shrink-0"
                  viewBox="0 0 24 24"
                >
                  <path
                    clipRule="evenodd"
                    d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
                    fillRule="evenodd"
                  />
                </svg>
                <span className="truncate">
                  {pendingProvider === 'github' ? 'Linking...' : 'GitHub'}
                </span>
              </button>

              <button
                className="group flex items-center justify-center gap-1.5 py-2.5 px-3 rounded-lg bg-surface-container-high hover:bg-surface-variant text-on-surface font-label-sm text-label-sm transition-all duration-200 hover:shadow-md cursor-pointer disabled:opacity-60"
                disabled={isSsoLoading || isSubmitting}
                onClick={() => handleSso('demo')}
                type="button"
              >
                <span className="material-symbols-outlined text-[16px] text-primary">
                  bolt
                </span>
                <span className="truncate">
                  {pendingProvider === 'demo' ? 'Mounting...' : 'Demo Pass'}
                </span>
              </button>
            </div>

            {/* Divider */}
            <div className="relative flex py-2 items-center mb-6">
              <div className="flex-grow h-[1px] bg-surface-container-highest" />
              <span className="flex-shrink mx-4 font-label-sm text-label-sm text-on-surface-variant/60 uppercase tracking-widest">
                OR EMAIL
              </span>
              <div className="flex-grow h-[1px] bg-surface-container-highest" />
            </div>

            {authError && (
              <div className="mb-4 px-3.5 py-2.5 rounded-lg bg-error-container/40 border border-error/40 text-error font-body-sm text-body-sm flex items-center gap-2">
                <span className="material-symbols-outlined text-[18px] flex-shrink-0">
                  error
                </span>
                <span>{authError}</span>
              </div>
            )}

            {/* Interactive Form Layer */}
            <form className="space-y-4" onSubmit={handleSubmit}>
              {/* Field: Full Name (Visible only on Sign Up) */}
              {activeMode === 'signup' && (
                <div className="flex-col gap-1.5 flex">
                  <div className="flex justify-between items-center">
                    <label
                      className="font-label-md text-label-md text-on-surface font-medium"
                      htmlFor="name-input"
                    >
                      Name
                    </label>
                    <span className="font-label-sm text-label-sm text-on-surface-variant">
                      Identity
                    </span>
                  </div>
                  <div className="relative">
                    <span className="material-symbols-outlined absolute left-3 top-1/2 -translate-y-1/2 text-outline-variant text-[18px]">
                      badge
                    </span>
                    <input
                      className="w-full bg-surface-container-lowest text-on-surface placeholder:text-outline/50 font-body-md text-body-md pl-10 pr-4 py-2.5 rounded-lg focus:outline-none focus:ring-1 focus:ring-primary shadow-inner transition-all"
                      id="name-input"
                      onChange={(e) => setName(e.target.value)}
                      placeholder="Dr. Evelyn Vance"
                      required
                      type="text"
                      value={name}
                    />
                  </div>
                </div>
              )}

              {/* Field: Email */}
              <div className="flex flex-col gap-1.5">
                <div className="flex justify-between items-center">
                  <label
                    className="font-label-md text-label-md text-on-surface font-medium"
                    htmlFor="email-input"
                  >
                    Email
                  </label>
                  <span className="font-label-sm text-label-sm text-on-surface-variant">
                    Work Email
                  </span>
                </div>
                <div className="relative">
                  <span className="material-symbols-outlined absolute left-3 top-1/2 -translate-y-1/2 text-outline-variant text-[18px]">
                    alternate_email
                  </span>
                  <input
                    className="w-full bg-surface-container-lowest text-on-surface placeholder:text-outline/50 font-body-md text-body-md pl-10 pr-4 py-2.5 rounded-lg focus:outline-none focus:ring-1 focus:ring-primary shadow-inner transition-all"
                    id="email-input"
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="researcher@lab.synthetix.ai"
                    required
                    type="email"
                    value={email}
                  />
                </div>
              </div>

              {/* Field: Password */}
              <div className="flex flex-col gap-1.5">
                <div className="flex justify-between items-center">
                  <label
                    className="font-label-md text-label-md text-on-surface font-medium"
                    htmlFor="password-input"
                  >
                    Password
                  </label>
                  {activeMode === 'login' && (
                    <button
                      className="font-label-sm text-label-sm text-primary/80 hover:text-primary transition-colors cursor-pointer"
                      onClick={() => {
                        setEmail('researcher@lab.synthetix.ai');
                        setPassword('synthetix2026');
                        dispatch(clearAuthError());
                      }}
                      type="button"
                    >
                      Fill Demo Credentials
                    </button>
                  )}
                </div>
                <div className="relative">
                  <span className="material-symbols-outlined absolute left-3 top-1/2 -translate-y-1/2 text-outline-variant text-[18px]">
                    lock
                  </span>
                  <input
                    className="w-full bg-surface-container-lowest text-on-surface placeholder:text-outline/50 font-body-md text-body-md pl-10 pr-10 py-2.5 rounded-lg focus:outline-none focus:ring-1 focus:ring-primary shadow-inner transition-all"
                    id="password-input"
                    minLength={activeMode === 'signup' ? 8 : 1}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={activeMode === 'signup' ? 'Min. 8 characters' : '••••••••••••••••'}
                    required
                    type={showPassword ? 'text' : 'password'}
                    value={password}
                  />
                  <button
                    aria-label={showPassword ? 'Hide password' : 'Show password'}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-outline-variant hover:text-on-surface transition-colors cursor-pointer"
                    onClick={() => setShowPassword((prev) => !prev)}
                    type="button"
                  >
                    <span className="material-symbols-outlined text-[18px]">
                      {showPassword ? 'visibility_off' : 'visibility'}
                    </span>
                  </button>
                </div>
              </div>

              {/* Submit Action Button */}
              <button
                className="group w-full mt-2 py-3 px-4 rounded-lg bg-primary hover:bg-primary-fixed-dim text-on-primary font-headline-md text-headline-md font-semibold tracking-wide flex items-center justify-center gap-2 transition-all duration-200 shadow-lg hover:shadow-primary/25 active:scale-[0.99] cursor-pointer disabled:opacity-75"
                disabled={isSubmitting || isSsoLoading}
                type="submit"
              >
                <span>{buttonLabel}</span>
                <span className="material-symbols-outlined text-[20px] transition-transform group-hover:translate-x-0.5">
                  arrow_forward
                </span>
              </button>
            </form>

            {/* Target Endpoint Strip */}
            <div className="mt-5 pt-4 border-t border-surface-container-highest/60 flex items-center justify-between text-outline font-label-sm text-label-sm">
              <span className="font-code-inline text-[11px] text-primary/90">
                {activeMode === 'signup' ? '/api/v1/auth/signup' : '/api/v1/auth/login'}
              </span>
              <span className="text-on-surface-variant/70">PostgreSQL JWT + Refresh</span>
            </div>
          </div>

          {/* Security & Fast-Pass Footer */}
          <div className="w-full mt-5 flex items-center justify-between gap-3 text-outline font-label-sm text-label-sm px-1">
            <span className="flex items-center gap-1.5">
              <span className="material-symbols-outlined text-[15px] text-primary">
                verified_user
              </span>
              Zero-Egress Corpus Isolation
            </span>
            <button
              className="text-primary hover:text-primary-fixed transition-colors cursor-pointer underline underline-offset-4"
              disabled={isSsoLoading || isSubmitting}
              onClick={() => handleSso('demo')}
              type="button"
            >
              Instant Workspace Entry
            </button>
          </div>
        </div>
      </div>
    </main>
  );
};
