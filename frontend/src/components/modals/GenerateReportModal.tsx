import { useState } from 'react';
import { Modal, INPUT_CLASS, LABEL_CLASS } from '../ui/Modal';
import { Button } from '../ui/Button';

interface GenerateReportModalProps {
  isOpen: boolean;
  onClose: () => void;
  /** Makes the report; reject to keep the dialog open and show an error. */
  onConfirm: (dateFrom: string, dateTo: string) => Promise<void>;
}

const iso = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;

function lastSevenDays(): [string, string] {
  const end = new Date();
  const start = new Date();
  start.setDate(end.getDate() - 6);
  return [iso(start), iso(end)];
}

/** Make a report for any date range (API List #50). */
export default function GenerateReportModal({ isOpen, onClose, onConfirm }: GenerateReportModalProps) {
  const [[from, to], setRange] = useState(lastSevenDays);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [today] = useState(() => iso(new Date()));
  const invalid = !from || !to || from > to || to > today;

  const close = () => { setError(''); onClose(); };

  const confirm = async () => {
    setSaving(true);
    setError('');
    try {
      await onConfirm(from, to);
      close();
    } catch {
      setError('Could not make the report. A report can cover up to 366 days, ending today at the latest.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      isOpen={isOpen}
      onClose={close}
      title="New report"
      subtitle="Works out the figures for any dates, both days included."
      width="420px"
      footer={
        <>
          <Button variant="secondary" onClick={close}>Cancel</Button>
          <Button variant="primary" onClick={confirm} disabled={invalid || saving}>{saving ? 'Making…' : 'Make report'}</Button>
        </>
      }
    >
      <div className="flex flex-col gap-[16px]">
        <div className="grid grid-cols-2 gap-[12px]">
          <div>
            <label htmlFor="report-from" className={LABEL_CLASS}>From</label>
            <input id="report-from" type="date" className={INPUT_CLASS} value={from} max={today} onChange={(e) => setRange([e.target.value, to])} />
          </div>
          <div>
            <label htmlFor="report-to" className={LABEL_CLASS}>To</label>
            <input id="report-to" type="date" className={INPUT_CLASS} value={to} max={today} onChange={(e) => setRange([from, e.target.value])} />
          </div>
        </div>
        {from > to && <p className="m-0 text-[12px] text-danger">From must be on or before To.</p>}
        {error && <p role="alert" className="m-0 text-[12px] text-danger">{error}</p>}
      </div>
    </Modal>
  );
}
