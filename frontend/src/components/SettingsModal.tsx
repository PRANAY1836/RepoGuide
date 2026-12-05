import { useState, type FormEvent } from 'react'
import { getApiKey, isValidApiKey, setApiKey } from '../api/client'
import { ErrorBox, Modal } from './ui'

export default function SettingsModal({ onClose, onSaved }: { onClose: () => void; onSaved: () => void }) {
  const [key, setKey] = useState(getApiKey)
  const [error, setError] = useState('')

  const save = (value: string) => {
    if (!isValidApiKey(value.trim())) {
      setError('The API key contains unsupported characters.')
      return
    }
    try {
      setApiKey(value)
    } catch {
      setError('This browser blocks session storage.')
      return
    }
    onSaved()
    onClose()
  }

  return (
    <Modal
      title="Settings"
      onClose={onClose}
      footer={
        <>
          <button type="button" className="btn-secondary mr-auto" onClick={() => save('')}>Clear key</button>
          <button type="button" className="btn-secondary" onClick={onClose}>Cancel</button>
          <button type="submit" form="settings-form" className="btn-primary">Save</button>
        </>
      }
    >
      <form
        id="settings-form"
        onSubmit={(e: FormEvent) => { e.preventDefault(); save(key) }}
        className="flex flex-col gap-gutter-xs"
      >
        <label htmlFor="api-key" className="text-label-sm text-on-surface-panel">API key (X-API-Key)</label>
        <input id="api-key" type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} className="field font-mono text-mono-sm" />
        <p className="text-body-sm text-on-surface-muted">
          Needed only when the backend sets INGEST_API_KEY. Kept in this tab's session storage and sent
          only as a request header.
        </p>
      </form>
      {error && <ErrorBox message={error} />}
    </Modal>
  )
}
