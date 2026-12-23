import React, { useEffect, useRef, useState } from 'react';
import { isAxiosError } from 'axios';
import { workflowApi } from '../services/api';
import { Button } from './ui';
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

const ApiKeyDialog = ({ open, onOpen, onClose, onSaved }: {
  open: boolean;
  onOpen: () => void;
  onClose: () => void;
  onSaved: () => void;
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
      onSaved();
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
      className="m-auto w-[calc(100%-2rem)] max-w-md rounded-xl border border-line bg-panel p-6 text-ink backdrop:bg-black/50"
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        <h3 id="api-key-title" className="text-lg font-semibold">Accès à l'API</h3>
        <div>
          <label htmlFor="api-key" className="mb-1 block font-semibold">Clé d'API</label>
          <input
            id="api-key"
            type="password"
            autoComplete="off"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            className="field"
          />
          <p className="mt-2 text-sm text-muted">
            Une des clés définies dans API_KEYS sur le serveur. Elle est oubliée à la fermeture de l'onglet.
          </p>
        </div>
        {message && <p role="alert" className="rounded-lg bg-warn-soft px-4 py-3 text-warn">{message}</p>}
        <div className="flex justify-end gap-3">
          <Button secondary onClick={onClose}>Annuler</Button>
          <Button type="submit" disabled={checking}>{checking ? 'Vérification…' : 'Enregistrer'}</Button>
        </div>
      </form>
    </dialog>
  );
};

export default ApiKeyDialog;
