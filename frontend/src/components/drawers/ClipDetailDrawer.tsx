import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Play, Download, RefreshCw, Clock, Video, Timer, Pencil } from 'lucide-react';
import { SeverityBadge, OutcomeDot } from '../ui/Badge';
import { OUTCOME_DOT } from '../ui/tones';
import { Button } from '../ui/Button';
import { Drawer } from '../ui/Drawer';
import { BarMeter, ClipId, ClipThumb, FieldLabel } from '../ui/Primitives';
import EditReviewModal from '../modals/EditReviewModal';
import type { Incident } from '../../types';
import { MOCK_STAFF } from '../../data/mock';
import { clipLabel } from '../../data/clipId';
import {
  editReview,
  fetchIncident,
  fetchSimilarIncidents,
  requestVlmRerun,
  type ReviewOutcome,
  type SimilarIncident,
} from '../../data/api';

interface ClipDetailDrawerProps {
  inc: Incident | null;
  onClose: () => void;
  /** Called with the reloaded clip after its review is edited here. */
  onUpdated?: (inc: Incident) => void;
}

const STAFF_MAP: Record<string, string> = Object.fromEntries(MOCK_STAFF.map((s) => [s.id, s.name]));

const camLabel = (camId: string) => 'Cam ' + camId.replace('cam-', '').padStart(2, '0');

function formatDateTime(iso: string) {
  const d = new Date(iso);
  return `${d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' })}, ${d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })}`;
}

/** Approximate "reviewed at" = incident time + 3 min */
function reviewedAt(iso: string) {
  return new Date(new Date(iso).getTime() + 3 * 60 * 1000).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
}

/**
 * Save the evidence clip (#17) under a name with its clip ID. Checks first
 * (one byte) so a missing file shows a message instead of saving an error page.
 */
async function downloadClip(inc: Incident): Promise<boolean> {
  if (!inc.clipUrl) return false;
  const probe = await fetch(inc.clipUrl, { headers: { Range: 'bytes=0-0' } });
  if (!probe.ok) return false;
  const link = document.createElement('a');
  link.href = inc.clipUrl;
  link.download = `clip-${clipLabel(inc.id).replace('#', '')}.mp4`;
  link.click();
  return true;
}

export default function ClipDetailDrawer({ inc, onClose, onUpdated }: ClipDetailDrawerProps) {
  const navigate = useNavigate();
  // Each is tagged with the clip it belongs to, so a stale one is ignored.
  const [similar, setSimilar] = useState<{ apiId: number; items: SimilarIncident[] } | null>(null);
  const [rerun, setRerun] = useState<{ apiId: number; at: string } | null>(null);
  const [rerunBusy, setRerunBusy] = useState(false);
  const [rerunError, setRerunError] = useState('');
  const [editing, setEditing] = useState(false);
  // The clip whose video file could not be downloaded, if any.
  const [clipError, setClipError] = useState<number | null>(null);
  const apiId = inc?.apiId;

  // Look-alike past clips (#19).
  useEffect(() => {
    if (apiId === undefined) return;
    const controller = new AbortController();
    fetchSimilarIncidents(apiId, controller.signal)
      .then((items) => setSimilar({ apiId, items }))
      .catch(() => {});
    return () => controller.abort();
  }, [apiId]);

  if (!inc) return null;

  const similarItems = similar && similar.apiId === apiId ? similar.items : null;
  const rerunAt = rerun && rerun.apiId === apiId ? rerun.at : inc.rerunRequestedAt;
  const assignee = inc.reviewedBy ?? (inc.assignedTo ? STAFF_MAP[inc.assignedTo] ?? '—' : '—');
  const reviewTime = inc.reviewedAt
    ? new Date(inc.reviewedAt).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })
    : reviewedAt(inc.dateTime);
  const confidence = Math.round(inc.confidence * 100);

  let remarkText: string | null = null;
  if (inc.remark) remarkText = inc.outcome === 'Accepted' ? inc.remark : `“${inc.remark}”`;
  else if (inc.outcome === 'Accepted') remarkText = 'Logged as an incident. No remark needed.';

  // Ask the AI to check the clip again (#20).
  async function askAgain() {
    if (apiId === undefined) return;
    setRerunBusy(true);
    setRerunError('');
    try {
      setRerun({ apiId, at: await requestVlmRerun(apiId) });
    } catch {
      setRerunError('Could not send the request. Check the API is running.');
    } finally {
      setRerunBusy(false);
    }
  }

  // Change the saved review (#23), then reload the clip so everything matches.
  async function saveReview(outcome: ReviewOutcome, notes: string) {
    if (!inc?.reviewId || apiId === undefined) return;
    await editReview(inc.reviewId, outcome, notes);
    onUpdated?.(await fetchIncident(apiId));
  }

  return (
    <Drawer
      isOpen
      onClose={onClose}
      title={`${inc.type} · ${inc.location}`}
      titleAdornment={<><ClipId id={inc.id} variant="chip" /><SeverityBadge severity={inc.severity} /></>}
      footer={
        <>
          <Button
            variant="secondary"
            className="flex-1"
            icon={<Download size={16} strokeWidth={1.75} />}
            disabled={!inc.clipUrl}
            onClick={() => {
              downloadClip(inc)
                .then((ok) => setClipError(ok ? null : apiId ?? null))
                .catch(() => setClipError(apiId ?? null));
            }}
          >
            Download clip
          </Button>
          <Button
            variant="secondary"
            className="flex-1"
            icon={<RefreshCw size={16} strokeWidth={1.75} />}
            disabled={apiId === undefined || rerunBusy || Boolean(rerunAt)}
            onClick={askAgain}
            title={rerunAt ? `Requested ${formatDateTime(rerunAt)}; the AI will check it shortly` : 'Send the clip back to the AI for another look'}
          >
            {rerunAt ? 'AI re-check requested' : 'Ask AI to check again'}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-[20px]">
        {/* Video: the incident's own clip when the API has one */}
        {inc.clipUrl ? (
          <video
            key={inc.clipUrl}
            src={inc.clipUrl}
            poster={inc.thumbnailUrl}
            controls
            loop
            muted
            playsInline
            className="aspect-[16/9] w-full rounded-[6px] bg-dark object-contain"
          />
        ) : (
        <ClipThumb seed={inc.id.length} src={inc.thumbnailUrl} className="aspect-[16/9] w-full rounded-[6px]" iconSize={0}>
          <span className="absolute top-[10px] left-[10px] rounded-[4px] bg-[rgba(27,35,52,0.75)] px-[8px] py-[4px] text-[11px] font-medium text-white">
            {camLabel(inc.camId).toUpperCase()} · {clipLabel(inc.id)}
          </span>
          <button
            type="button"
            aria-label="Play clip"
            className="flex size-[48px] cursor-pointer items-center justify-center rounded-full border-none bg-[rgba(27,35,52,0.8)] text-white transition-transform hover:scale-105"
          >
            <Play size={20} fill="currentColor" className="ml-[2px]" />
          </button>
        </ClipThumb>
        )}

        {clipError !== null && clipError === apiId && (
          <p role="alert" className="-mt-[12px] m-0 text-[12px] text-danger">This clip's video file is not available to download.</p>
        )}

        {/* Facts */}
        <div className="flex flex-wrap gap-x-[20px] gap-y-[6px] text-[12px] text-ink-2">
          <span className="flex items-center gap-[6px]"><Video size={14} />{camLabel(inc.camId)}</span>
          <span className="flex items-center gap-[6px]"><Clock size={14} />{formatDateTime(inc.dateTime)}</span>
          <span className="flex items-center gap-[6px]"><Timer size={14} />{inc.duration ?? '—'}</span>
        </div>

        <div className="flex flex-col gap-[6px] border-t border-line-soft pt-[16px]">
          <FieldLabel>Description</FieldLabel>
          <p className="m-0 text-[13px] leading-[1.5] text-ink">{inc.description}</p>
          {inc.verdict && <p className="m-0 text-[12px] text-muted">{inc.verdict}</p>}
          {rerunAt && <p className="m-0 text-[12px] font-medium text-brand">AI re-check requested {formatDateTime(rerunAt)}</p>}
          {rerunError && <p role="alert" className="m-0 text-[12px] text-danger">{rerunError}</p>}
        </div>

        <div className="flex items-center gap-[10px]">
          <FieldLabel>AI confidence</FieldLabel>
          <BarMeter pct={confidence} className="w-[80px]" />
          <span className="text-[12px] font-semibold text-brand">{confidence}%</span>
        </div>

        {/* Outcome */}
        <div className="flex flex-col gap-[8px] rounded-[8px] border border-line bg-head px-[16px] py-[14px]">
          <div className="flex items-center gap-[8px]">
            <span className="size-[7px] shrink-0 rounded-full" style={{ backgroundColor: OUTCOME_DOT[inc.outcome] }} />
            <span className="text-[13px] font-medium text-ink">{inc.outcome}</span>
            <span className="h-px flex-1 bg-line" />
            {assignee !== '—' && <span className="text-[12px] text-muted">{assignee} at {reviewTime}</span>}
            {inc.reviewId !== undefined && (
              <button
                type="button"
                onClick={() => setEditing(true)}
                className="flex cursor-pointer items-center gap-[4px] border-none bg-transparent p-0 text-[12px] font-medium text-brand hover:underline"
              >
                <Pencil size={12} /> Edit
              </button>
            )}
          </div>
          {remarkText && <p className="m-0 text-[13px] leading-[1.5] text-ink-2">{remarkText}</p>}
          {inc.outcome === 'Escalated' && !inc.settlement && <p className="m-0 text-[12px] font-medium text-brand">Open · waiting on admin</p>}
          {inc.settlement && (
            <div className="flex flex-col gap-[4px] border-t border-line pt-[8px]">
              <p className="m-0 text-[12px] font-medium text-ink">
                Settled · {inc.settlement.outcome}
                <span className="font-normal text-muted">
                  {' '}by {inc.settlement.settledBy}, {formatDateTime(inc.settlement.settledAt)}
                  {inc.settlement.editedAt ? ' · edited' : ''}
                </span>
              </p>
              {inc.settlement.notes && <p className="m-0 text-[13px] leading-[1.5] text-ink-2">“{inc.settlement.notes}”</p>}
            </div>
          )}
        </div>

        {/* Similar clips (#19) */}
        {apiId !== undefined && (
          <div className="flex flex-col gap-[8px]">
            <FieldLabel>Similar past clips</FieldLabel>
            {similarItems === null && <p className="m-0 text-[12px] text-muted">Looking for similar clips…</p>}
            {similarItems?.length === 0 && <p className="m-0 text-[12px] text-muted">None found yet. Clips are compared once the AI has looked at them.</p>}
            {similarItems?.map((s) => (
              <button
                key={s.apiId}
                type="button"
                onClick={() => navigate(`/incidents/${s.apiId}`)}
                className="flex w-full cursor-pointer items-center gap-[10px] rounded-[6px] border border-line-soft bg-transparent p-[6px] text-left transition-colors hover:bg-head"
              >
                <ClipThumb seed={s.apiId} src={s.thumbnailUrl} className="h-[36px] w-[56px] shrink-0 rounded-[4px]" iconSize={12} />
                <span className="min-w-0 flex-1">
                  <span className="flex items-center gap-[6px] text-[12px] font-medium text-ink">
                    <ClipId id={s.id} />
                    <span className="truncate">{s.type} · {s.location}</span>
                  </span>
                  <span className="flex items-center gap-[8px] text-[11px] text-muted">
                    {formatDateTime(s.dateTime)}
                    <OutcomeDot outcome={s.outcome} className="text-[11px]" />
                  </span>
                </span>
                <span className="shrink-0 text-[12px] font-semibold text-brand">{Math.round(s.similarity * 100)}%</span>
              </button>
            ))}
          </div>
        )}
      </div>

      <EditReviewModal isOpen={editing} incident={inc} onClose={() => setEditing(false)} onConfirm={saveReview} />
    </Drawer>
  );
}
