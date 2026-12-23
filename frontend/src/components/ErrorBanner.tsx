import React from 'react';
import { AlertTriangle, RefreshCw, X } from 'lucide-react';

interface ErrorBannerProps {
  message: string;
  onRetry?: () => void;
  onDismiss?: () => void;
}

/**
 * The one place a failed request becomes visible.
 *
 * Without it a failure is indistinguishable from work in progress: the button
 * stays on "Searching…" and the page never fills.
 */
const ErrorBanner: React.FC<ErrorBannerProps> = ({ message, onRetry, onDismiss }) => (
  <div
    role="alert"
    className="flex items-start gap-3 p-4 rounded-xl border border-red-500/40 bg-red-500/10 text-sm"
  >
    <AlertTriangle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" aria-hidden="true" />
    <p className="flex-1 text-red-100 leading-relaxed">{message}</p>
    {onRetry && (
      <button
        type="button"
        onClick={onRetry}
        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-500/20 hover:bg-red-500/30 text-red-100 font-medium transition-colors"
      >
        <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" /> Réessayer
      </button>
    )}
    {onDismiss && (
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Masquer ce message"
        className="p-1 rounded-lg text-red-200/70 hover:text-red-100 hover:bg-red-500/20 transition-colors"
      >
        <X className="w-4 h-4" aria-hidden="true" />
      </button>
    )}
  </div>
);

export default ErrorBanner;
