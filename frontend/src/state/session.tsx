import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { isAxiosError } from 'axios';
import { workflowApi } from '../services/api';
import type { Hypothesis, Paper, Results, Scoping, SessionState } from '../types';

interface Data {
  goal: SessionState['goal'];
  hypotheses: Hypothesis[];
  papers: Paper[];
  scoping: Scoping;
  results: Results;
}

const EMPTY: Data = {
  goal: null,
  hypotheses: [],
  papers: [],
  scoping: { state_of_art: {}, research_questions: [], conceptual_framework: {} },
  results: { protocols: {}, analyses: {}, manuscript: null },
};

interface Failure { title: string; detail: string }
interface Running { label: string; startedAt: number }

interface Session extends Data {
  status: 'loading' | 'ready' | 'error';
  loadError: string;
  running: Running | null;
  failure: Failure | null;
  dismissFailure: () => void;
  refresh: () => Promise<void>;
  /** Runs one server task at a time, then reloads the session. Resolves to true on success. */
  run: (label: string, task: () => Promise<unknown>) => Promise<boolean>;
  selectedId: string;
  select: (id: string) => void;
}

const describeError = (error: unknown): string => {
  if (!isAxiosError(error)) return "Une erreur inattendue s'est produite.";
  if (error.response?.status === 401) return "Le serveur a refusé la clé d'API. Saisissez-la avec le bouton « Clé d'API ».";
  const detail = error.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  return error.response
    ? `Le serveur a répondu par une erreur ${error.response.status}. Son journal en donne la cause.`
    : "Le serveur ne répond pas. Vérifiez qu'il est démarré.";
};

const SessionContext = createContext<Session | null>(null);

export const SessionProvider = ({ children }: { children: React.ReactNode }) => {
  const [data, setData] = useState<Data>(EMPTY);
  const [status, setStatus] = useState<Session['status']>('loading');
  const [loadError, setLoadError] = useState('');
  const [running, setRunning] = useState<Running | null>(null);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [selectedId, select] = useState('');
  const busy = useRef(false);

  const refresh = useCallback(async () => {
    try {
      const [state, hypotheses, papers, scoping, results] = await Promise.all([
        workflowApi.getState(), workflowApi.getHypotheses(), workflowApi.getPapers(),
        workflowApi.getScoping(), workflowApi.getResults(),
      ]);
      // A static host without the /api relay answers with its HTML page.
      if (typeof state.data !== 'object') throw new Error('not the API');
      setData({
        goal: state.data.goal,
        hypotheses: hypotheses.data,
        papers: papers.data,
        scoping: scoping.data,
        results: results.data,
      });
      select((current) => (
        hypotheses.data.some((h) => h.id === current) ? current : hypotheses.data[0]?.id ?? ''
      ));
      setLoadError('');
      setStatus('ready');
    } catch (error) {
      console.error('Loading the session failed', error);
      setLoadError(describeError(error));
      // Results already on screen stay there.
      setStatus((current) => (current === 'ready' ? 'ready' : 'error'));
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  const run = useCallback(async (label: string, task: () => Promise<unknown>) => {
    if (busy.current) return false;
    busy.current = true;
    setRunning({ label, startedAt: Date.now() });
    setFailure(null);
    let succeeded = true;
    try {
      await task();
    } catch (error) {
      console.error(label, error);
      setFailure({ title: `Échec : ${label.toLowerCase()}`, detail: describeError(error) });
      succeeded = false;
    }
    // A task that failed halfway can still have produced something.
    await refresh();
    busy.current = false;
    setRunning(null);
    return succeeded;
  }, [refresh]);

  const dismissFailure = useCallback(() => setFailure(null), []);

  return (
    <SessionContext.Provider value={{
      ...data, status, loadError, running, failure, dismissFailure, refresh, run, selectedId, select,
    }}>
      {children}
    </SessionContext.Provider>
  );
};

export const useSession = (): Session => {
  const session = useContext(SessionContext);
  if (!session) throw new Error('useSession must be used inside SessionProvider');
  return session;
};
