import { useEffect, useState } from 'react';
import type { Incident } from '../../types';
import type { SettleOutcome } from '../../data/api';
import { Modal, INPUT_CLASS, LABEL_CLASS } from '../ui/Modal';
import { Button } from '../ui/Button';
import { IncidentPreview } from './IncidentPreview';

interface SettleModalProps {
  isOpen: boolean;
  onClose: () => void;
  incident: Incident | null;
  /** Saves the settlement; reject to keep the dialog open and show an error. */
  onConfirm: (outcome: SettleOutcome, notes: string) => Promise<void>;
}

const OUTCOMES: { value: SettleOutcome; label: string; hint: string }[] = [
  { value: 'resolved', label: 'Resolved', hint: 'Followed up and dealt with' },
  { value: 'dismissed', label: 'Dismissed', hint: 'No action needed after all' },
];

/** Settle an escalated clip, or edit its settlement when it already has one. */
export default function SettleModal({ isOpen, onClose, incident, onConfirm }: SettleModalProps) {
  const existing = incident?.settlement;
  const [outcome, setOutcome] = useState<SettleOutcome>('resolved');
  const [notes, setNotes] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  // Reset only when the dialog opens for a clip: the page refreshes its data
  // in the background, which must not wipe what the admin is typing.
  const resetKey = isOpen ? `${incident?.id}:${existing?.id ?? 'new'}` : '';
  useEffect(() => {
    if (!resetKey) return;
    setOutcome(existing ? (existing.outcome.toLowerCase() as SettleOutcome) : 'resolved');
    setNotes(existing?.notes ?? '');
    setError('');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetKey]);

  const handleConfirm = async () => {
    setSaving(true);
    setError('');
    try {
      await onConfirm(outcome, notes.trim());
      onClose();
    } catch {
      setError('Could not save. Check the API is running and try again.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      title={existing ? 'Edit settlement' : 'Settle escalation'}
      subtitle={existing ? 'The change is recorded with your name and the time.' : 'Closes the case and moves it to Recently settled.'}
      width="460px"
      footer={
        <>
          <Button variant="secondary" onClick={onClose}>Cancel</Button>
          <Button variant="primary" onClick={handleConfirm} disabled={saving}>
            {saving ? 'Saving…' : existing ? 'Save changes' : 'Settle'}
          </Button>
        </>
      }
    >
      {incident && (
        <div className="flex flex-col gap-[16px]">
          <IncidentPreview incident={incident} />

          <fieldset className="m-0 border-none p-0">
            <legend className={LABEL_CLASS}>Outcome <span className="text-danger">*</span></legend>
            <div className="flex flex-col gap-[6px]">
              {OUTCOMES.map((o) => (
                <label
                  key={o.value}
                  className={`flex cursor-pointer items-center gap-[10px] rounded-[6px] border px-[12px] py-[9px] text-[13px] transition-colors ${
                    outcome === o.value ? 'border-brand bg-brand-soft text-ink' : 'border-line text-ink-2 hover:bg-head'
                  }`}
                >
                  <input
                    type="radio"
                    name="settle-outcome"
                    value={o.value}
                    checked={outcome === o.value}
                    onChange={() => setOutcome(o.value)}
                    className="size-[14px] accent-[var(--color-brand)]"
                  />
                  <span className="font-medium">{o.label}</span>
                  <span className="text-[12px] text-muted">{o.hint}</span>
                </label>
              ))}
            </div>
          </fieldset>

          <div>
            <label htmlFor="settle-notes" className={LABEL_CLASS}>
              Notes <span className="font-normal text-faint">(optional)</span>
            </label>
            <textarea
              id="settle-notes"
              className={INPUT_CLASS}
              rows={3}
              placeholder="What was done, and by whom…"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
          </div>

          {error && <p role="alert" className="m-0 text-[12px] text-danger">{error}</p>}
        </div>
      )}
    </Modal>
  );
}
