import { useEffect, useState } from 'react';
import type { Incident } from '../../types';
import type { ReviewOutcome } from '../../data/api';
import { Modal, INPUT_CLASS, LABEL_CLASS } from '../ui/Modal';
import { Button } from '../ui/Button';
import { IncidentPreview } from './IncidentPreview';

interface EditReviewModalProps {
  isOpen: boolean;
  onClose: () => void;
  incident: Incident | null;
  /** Saves the change; reject to keep the dialog open and show an error. */
  onConfirm: (outcome: ReviewOutcome, notes: string) => Promise<void>;
}

const OUTCOMES: { value: ReviewOutcome; label: string }[] = [
  { value: 'accepted', label: 'Accepted' },
  { value: 'dismissed', label: 'Dismissed' },
  { value: 'escalated', label: 'Escalated' },
];

/** Change a saved review (API List #23). Settled incidents must stay escalated. */
export default function EditReviewModal({ isOpen, onClose, incident, onConfirm }: EditReviewModalProps) {
  const [outcome, setOutcome] = useState<ReviewOutcome>('accepted');
  const [notes, setNotes] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const settled = Boolean(incident?.settlement);

  const resetKey = isOpen ? incident?.id ?? '' : '';
  useEffect(() => {
    if (!resetKey || !incident) return;
    setOutcome(incident.outcome === 'Pending' ? 'accepted' : (incident.outcome.toLowerCase() as ReviewOutcome));
    setNotes(incident.remark ?? '');
    setError('');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetKey]);

  const confirm = async () => {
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
      title="Edit review"
      subtitle="The change is recorded with your name and the time."
      width="460px"
      footer={
        <>
          <Button variant="secondary" onClick={onClose}>Cancel</Button>
          <Button variant="primary" onClick={confirm} disabled={saving}>{saving ? 'Saving…' : 'Save changes'}</Button>
        </>
      }
    >
      {incident && (
        <div className="flex flex-col gap-[16px]">
          <IncidentPreview incident={incident} />

          <fieldset className="m-0 border-none p-0">
            <legend className={LABEL_CLASS}>Outcome</legend>
            <div className="flex gap-[6px]">
              {OUTCOMES.map((o) => {
                const locked = settled && o.value !== 'escalated';
                return (
                  <label
                    key={o.value}
                    className={`flex flex-1 items-center gap-[8px] rounded-[6px] border px-[12px] py-[9px] text-[13px] transition-colors ${
                      locked ? 'cursor-not-allowed opacity-50' : 'cursor-pointer'
                    } ${outcome === o.value ? 'border-brand bg-brand-soft text-ink' : 'border-line text-ink-2 hover:bg-head'}`}
                  >
                    <input
                      type="radio"
                      name="edit-review-outcome"
                      value={o.value}
                      checked={outcome === o.value}
                      disabled={locked}
                      onChange={() => setOutcome(o.value)}
                      className="size-[14px] accent-[var(--color-brand)]"
                    />
                    {o.label}
                  </label>
                );
              })}
            </div>
            {settled && <p className="m-0 mt-[6px] text-[12px] text-muted">An admin has settled this clip, so it stays escalated.</p>}
          </fieldset>

          <div>
            <label htmlFor="edit-review-notes" className={LABEL_CLASS}>
              Notes <span className="font-normal text-faint">(optional)</span>
            </label>
            <textarea id="edit-review-notes" className={INPUT_CLASS} rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} />
          </div>

          {error && <p role="alert" className="m-0 text-[12px] text-danger">{error}</p>}
        </div>
      )}
    </Modal>
  );
}
