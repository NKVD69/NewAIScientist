import React, { useEffect, useRef, useState } from 'react';
import { isAxiosError } from 'axios';
import { workflowApi } from '../services/api';
import { getApiKey, setApiKey, UNAUTHORIZED_EVENT } from '../services/apiKey';

const describeError = (error: unknown): string => {
  if (isAxiosError(error) && error.response?.status === 401) {
    // Without API_KEYS on the server, no key can work: show what it says.
    const detail = error.response.data?.detail;
    return typeof detail === 'string' && detail.includes('no API_KEYS')
      ? `Le serveur n'a aucune clé configurée : ${detail}`
      : 'Clé absente ou refusée par le serveur.';
  }
  return "Le serveur ne répond pas correctement. Vérifiez qu'il est démarré et que son adresse est la bonne.";
};

const ApiKeyDialog = ({ open, onOpen, onClose }: {
  open: boolean;
  onOpen: () => void;
  onClose: () => void;
}) => {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [key, setKey] = useState('');
  const [message, setMessage] = useState('');
  const [checking, setChecking] = useState(false);

  // Any request refused with a 401 opens the dialog.
  useEffect(() => {
    const handleUnauthorized = (event: Event) => {
      setMessage(describeError((event as CustomEvent).detail));
      onOpen();
    };
    window.addEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
  }, [onOpen]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (open && !dialog?.open) {
      setKey(getApiKey());
      dialog?.showModal();
    } else if (!open && dialog?.open) {
      dialog.close();
    }
  }, [open]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setApiKey(key);
    setChecking(true);
    setMessage('');
    try {
      await workflowApi.getState();
      onClose();
    } catch (error) {
      setMessage(describeError(error));
    } finally {
      setChecking(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      onClose={() => { setMessage(''); onClose(); }}
      aria-labelledby="api-key-title"
      className="m-auto w-full max-w-md p-6 rounded-2xl bg-slate-900 border border-slate-700 text-slate-200 backdrop:bg-slate-950/70"
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        <h3 id="api-key-title" className="text-lg font-semibold">Accès à l'API</h3>
        <div>
          <label htmlFor="api-key" className="block text-sm font-medium text-slate-400 mb-1">Clé d'API</label>
          <input
            id="api-key"
            type="password"
            autoComplete="off"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            className="w-full bg-slate-800/50 border border-slate-700 rounded-lg px-4 py-3 text-white focus:ring-2 focus:ring-sky-500 focus:outline-none"
          />
          <p className="text-xs text-slate-400 mt-2">
            Une des clés définies dans API_KEYS sur le serveur. Elle est oubliée à la fermeture de l'onglet.
          </p>
        </div>
        {message && <p role="alert" className="text-sm text-amber-300">{message}</p>}
        <div className="flex justify-end gap-3">
          <button type="button" onClick={onClose} className="px-4 py-2 text-slate-300 hover:bg-slate-800 rounded-lg">
            Annuler
          </button>
          <button type="submit" disabled={checking} className="px-4 py-2 bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white font-semibold rounded-lg">
            {checking ? 'Vérification…' : 'Enregistrer'}
          </button>
        </div>
      </form>
    </dialog>
  );
};

export default ApiKeyDialog;
