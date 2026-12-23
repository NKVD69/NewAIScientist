import React, { useEffect, useState } from 'react';
import { workflowApi, describeError } from '../services/api';

export const useHypotheses = () => {
  const [hypotheses, setHypotheses] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState('');
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [error, setError] = useState('');

  const reload = async () => {
    setStatus('loading');
    try {
      const { data } = await workflowApi.getHypotheses();
      setHypotheses(data);
      setSelectedId((current) => (
        data.some((h: any) => h.id === current) ? current : data[0]?.id ?? ''
      ));
      setStatus('ready');
    } catch (err) {
      // Say why the list is empty: "could not be loaded" alone leaves the
      // reader unable to tell a stopped server from an empty session.
      setError(describeError(err));
      setStatus('error');
    }
  };

  useEffect(() => { reload(); }, []);

  return { hypotheses, selectedId, setSelectedId, status, error, reload };
};

const HypothesisSelect = ({ hypotheses, selectedId, setSelectedId, status, error, reload, disabled = false }:
  ReturnType<typeof useHypotheses> & { disabled?: boolean }) => (
  <div className="glass-card p-6">
    <label htmlFor="hypothesis" className="block text-sm font-medium text-slate-400 mb-1">Hypothesis</label>
    {hypotheses.length > 0 ? (
      <select
        id="hypothesis"
        value={selectedId}
        disabled={disabled}
        onChange={(e) => setSelectedId(e.target.value)}
        className="w-full bg-slate-800/50 border border-slate-700 rounded-lg px-4 py-3 text-white focus:ring-2 focus:ring-sky-500 focus:outline-none disabled:opacity-50"
      >
        {hypotheses.map((h) => <option key={h.id} value={h.id}>{h.title}</option>)}
      </select>
    ) : (
      <p className="text-sm text-slate-400">
        {status === 'loading' && 'Loading hypotheses...'}
        {status === 'ready' && 'No hypothesis yet. Generate some in phase 3 first.'}
        {status === 'error' && (
          <>
            {error || 'Hypotheses could not be loaded.'}{' '}
            <button type="button" onClick={reload} className="text-sky-400 underline">Retry</button>
          </>
        )}
      </p>
    )}
  </div>
);

export default HypothesisSelect;
