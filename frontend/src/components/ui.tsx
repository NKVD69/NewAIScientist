import React from 'react';
import { Link } from 'react-router-dom';
import { useSession } from '../state/session';
import type { Hypothesis } from '../types';

export const Button = ({ secondary = false, className = '', ...props }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & { secondary?: boolean }) => (
  <button
    type="button"
    {...props}
    className={`min-h-12 rounded-lg px-5 py-2 font-semibold disabled:opacity-50 ${
      secondary ? 'border border-control bg-panel text-ink' : 'bg-accent text-on-accent'
    } ${className}`}
  />
);

export const NextStep = ({ to, children }: { to: string; children: React.ReactNode }) => (
  <Link to={to} className="flex min-h-12 items-center justify-center rounded-lg bg-accent px-5 py-2 text-center font-semibold text-on-accent">
    {children}
  </Link>
);

export const PageHeader = ({ title, children }: { title: string; children: React.ReactNode }) => (
  <header className="space-y-2">
    <h1 tabIndex={-1} className="text-3xl font-bold leading-tight tracking-tight text-balance">{title}</h1>
    <p className="max-w-[65ch] text-muted">{children}</p>
  </header>
);

/** The page's actions. On a phone the main one stays in reach at the bottom of the screen. */
export const Actions = ({ main, children }: { main: React.ReactNode; children?: React.ReactNode }) => (
  <div className="contents sm:flex sm:flex-wrap sm:items-center sm:gap-3">
    <div className="sticky bottom-0 z-10 -mx-5 grid border-t border-line bg-panel px-5 py-3 sm:static sm:m-0 sm:block sm:border-0 sm:bg-transparent sm:p-0">
      {main}
    </div>
    {children && <div className="flex flex-col gap-3 pt-4 sm:contents">{children}</div>}
  </div>
);

export const Blocked = ({ reason, to, label }: { reason: string; to: string; label: string }) => (
  <div className="panel space-y-4">
    <p>{reason}.</p>
    <Link to={to} className="link inline-flex min-h-11 items-center">{label}</Link>
  </div>
);

export const Warning = ({ children }: { children: React.ReactNode }) => (
  <p className="rounded-lg bg-warn-soft px-4 py-3 text-warn">{children}</p>
);

export const RatingBar = ({ hypothesis, all }: { hypothesis: Hypothesis; all: Hypothesis[] }) => {
  if (hypothesis.rating_matches === 0) {
    return <span className="text-sm text-muted">Pas encore comparée</span>;
  }
  const high = (h: Hypothesis) => h.elo_rating + 2 * h.rating_sigma;
  const min = Math.min(...all.map((h) => h.rating_conservative));
  const span = Math.max(...all.map(high)) - min || 1;
  const position = (value: number) => `${(100 * (value - min)) / span}%`;
  return (
    <span className="flex flex-col gap-2">
      <span aria-hidden="true" className="relative block h-3 rounded-full bg-line">
        <span
          className="absolute inset-y-0 rounded-full bg-range"
          style={{ left: position(hypothesis.rating_conservative), width: `${(400 * hypothesis.rating_sigma) / span}%` }}
        />
        <span className="absolute -inset-y-0.5 w-1 rounded-sm bg-accent" style={{ left: position(hypothesis.elo_rating) }} />
      </span>
      <span className="text-sm text-muted">
        Au moins {Math.round(hypothesis.rating_conservative)}, estimé à {Math.round(hypothesis.elo_rating)}
      </span>
    </span>
  );
};

export const HypothesisPicker = () => {
  const { hypotheses, selectedId, select, running } = useSession();
  return (
    <div>
      <label htmlFor="hypothesis" className="mb-1 block font-semibold">Hypothèse</label>
      <select id="hypothesis" className="field" value={selectedId} disabled={!!running}
        onChange={(e) => select(e.target.value)}>
        {hypotheses.map((h) => <option key={h.id} value={h.id}>{h.title}</option>)}
      </select>
    </div>
  );
};
