import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { CircleCheck, CircleMinus, MapPin, Clock, UserRound, Play, ArrowRight, Sparkles, MessageSquareQuote, Inbox, Pencil, Camera as CameraIcon } from 'lucide-react';
import { AppLayout } from '../../components/layout/AppLayout';
import { StatusPill } from '../../components/ui/Badge';
import { SEVERITY_TONE, SEVERITY_DOT } from '../../components/ui/tones';
import { Button } from '../../components/ui/Button';
import { BarMeter, ClipId, ClipThumb, FieldLabel, Kpi, SectionTitle } from '../../components/ui/Primitives';
import { INPUT_CLASS } from '../../components/ui/Modal';
import { MOCK_CAMERAS, MOCK_STAFF } from '../../data/mock';
import { clipLabel } from '../../data/clipId';
import { editSettlement, settleIncident, type SettleOutcome } from '../../data/api';
import { useEscalations } from '../../data/useEscalations';
import SettleModal from '../../components/modals/SettleModal';
import type { Incident } from '../../types';
import { EditWidgetsButton, PanelCloseButton, SidePanel, ViewAll, WidgetEditor, WidgetSection } from '../../components/ui/Widgets';
import { useWidgetLayout, type WidgetConfig, type WidgetMeta } from '../../components/ui/useWidgetLayout';

const STAFF_MAP: Record<string, string> = Object.fromEntries(MOCK_STAFF.map((s) => [s.id, s.name]));
const camLabel = (camId: string) => 'Cam ' + camId.replace('cam-', '').padStart(2, '0');
const fmtDate = (iso: string) => new Date(iso).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' });
const fmtTime = (iso: string) => new Date(iso).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });

const REPORTS = [
  { label: '5–11 Oct', dates: '5 Oct – 11 Oct 2026' },
  { label: '1–4 Oct', dates: '1 Oct – 4 Oct 2026' },
];

type WidgetId = 'escalated' | 'resolved' | 'reports' | 'cameras';

const WIDGET_META: WidgetMeta<WidgetId> = {
  escalated: { label: 'Escalated cases',   hint: 'Cases staff sent to you' },
  resolved:  { label: 'Recently resolved', hint: 'Cases closed in the last day' },
  reports:   { label: 'Workload reports',  hint: 'Weekly summaries for your team' },
  cameras:   { label: 'Camera status',     hint: 'Cameras that are offline' },
};

const DEFAULT_LAYOUT: WidgetConfig<WidgetId>[] = [
  { id: 'escalated', visible: true },
  { id: 'resolved', visible: true },
  { id: 'reports', visible: true },
  { id: 'cameras', visible: false },
];

const LAYOUT_KEY = 'insight.adminHomeWidgets';

export default function AdminHomePage() {
  const navigate = useNavigate();
  const escalations = useEscalations();
  const live = escalations.source === 'live';
  // Demo mode only: cases settled on this page, since there is no API to save them.
  const [demoSettled, setDemoSettled] = useState<Incident[]>([]);
  const open = live ? escalations.open : escalations.open.filter((i) => !demoSettled.some((d) => d.id === i.id));
  const resolved = live ? escalations.settled.slice(0, 4) : [...demoSettled, ...escalations.settled].slice(0, 4);
  const [settleTarget, setSettleTarget] = useState<Incident | null>(null);
  const [selectedId, setSelectedId] = useState('');
  const [assignments, setAssignments] = useState<Record<string, string>>({});
  const [panelOpen, setPanelOpen] = useState(true);
  const [editing, setEditing] = useState(false);
  const [layout, setLayout] = useWidgetLayout(LAYOUT_KEY, DEFAULT_LAYOUT, WIDGET_META);

  const visibleWidgets = layout.filter((w) => w.visible);
  const offlineCams = MOCK_CAMERAS.filter((c) => c.status === 'offline');
  const closeBtn = <PanelCloseButton onClick={() => setPanelOpen(false)} />;

  const current = open.find((i) => i.id === selectedId) ?? open[0] ?? null;

  // Settle a case (#25) or edit an existing settlement (#26).
  async function saveSettlement(outcome: SettleOutcome, notes: string) {
    const target = settleTarget;
    if (!target) return;
    if (live && target.apiId !== undefined) {
      if (target.settlement) await editSettlement(target.settlement.id, outcome, notes);
      else await settleIncident(target.apiId, outcome, notes);
      await escalations.refresh();
    } else if (!target.settlement) {
      setDemoSettled((d) => [target, ...d]);
    }
    if (target.id === current?.id) {
      const idx = open.findIndex((i) => i.id === target.id);
      const next = open.filter((i) => i.id !== target.id);
      setSelectedId(next[Math.min(idx, next.length - 1)]?.id ?? '');
    }
  }

  return (
    <AppLayout role="admin" activePath="/admin/home" variant="bare">
      <section className="thin-scroll flex min-w-0 flex-1 flex-col gap-[16px] overflow-y-auto px-[28px] pt-[20px] pb-[24px]">
        <div className="flex w-full shrink-0 items-start border-b border-line-soft pb-[16px]">
          <Kpi first value={String(live ? escalations.counts.open : open.length)} label="Escalated to you" trend="up-bad" note={live ? 'Waiting to be settled' : '1 more than yesterday'} />
          {live ? (
            <Kpi value={String(escalations.counts.settled)} label="Escalations settled" trend="up-good" note="Resolved or dismissed by an admin" />
          ) : (
            <Kpi value="9" label="Dismissed this week" trend="up-bad" note="2 more than last week" />
          )}
          <Kpi value="6" extra="/ 8" label="Cameras online" trend="down-bad" note="2 offline since 6:12 PM" />
        </div>

        {current ? (
          <>
            <div className="flex w-full shrink-0 items-center gap-[10px]">
              <h1 className="m-0 truncate text-[22px] font-medium text-ink">{current.type} · {current.location}</h1>
              <ClipId id={current.id} variant="chip" className="text-[12px]" />
              <StatusPill tone={SEVERITY_TONE[current.severity]}>{current.severity}</StatusPill>
              <StatusPill tone={assignments[current.id] ? 'blue' : 'neutral'}>
                {assignments[current.id] ? `Assigned · ${STAFF_MAP[assignments[current.id]]}` : 'Unassigned'}
              </StatusPill>
              <div className="flex-1" />
              <Button variant="primary" icon={<CircleCheck size={16} strokeWidth={1.75} />} onClick={() => setSettleTarget(current)}>Settle</Button>
            </div>

            <div className="flex w-full shrink-0 flex-wrap items-center gap-x-[20px] gap-y-[6px] text-[12px] text-brand-faded">
              <span className="flex items-center gap-[6px]"><MapPin size={14} />{current.location} · {camLabel(current.camId)}</span>
              <span className="flex items-center gap-[6px]"><Clock size={14} />{fmtDate(current.dateTime)}, {fmtTime(current.dateTime)} · {current.duration ?? '—'}</span>
              <span className="flex items-center gap-[6px]"><UserRound size={14} />Escalated by {current.reviewedBy ?? (current.assignedTo ? STAFF_MAP[current.assignedTo] : 'staff')}</span>
            </div>

            {current.clipUrl ? (
              <video
                key={current.clipUrl}
                src={current.clipUrl}
                poster={current.thumbnailUrl}
                controls
                loop
                muted
                playsInline
                className="aspect-[16/9] w-full shrink-0 rounded-[6px] bg-dark object-contain"
              />
            ) : (
            <ClipThumb seed={current.id.length} className="aspect-[16/9] w-full shrink-0 rounded-[6px]" iconSize={0}>
              <span className="absolute top-[12px] left-[12px] rounded-[4px] bg-[rgba(27,35,52,0.75)] px-[8px] py-[4px] text-[11px] font-medium text-white">
                {camLabel(current.camId).toUpperCase()} · {fmtTime(current.dateTime)} · {clipLabel(current.id)}
              </span>
              <button type="button" aria-label="Play clip" className="flex size-[56px] cursor-pointer items-center justify-center rounded-full border-none bg-[rgba(27,35,52,0.8)] text-white transition-transform hover:scale-105">
                <Play size={22} fill="currentColor" className="ml-[3px]" />
              </button>
            </ClipThumb>
            )}

            <div className="flex w-full shrink-0 items-start gap-[32px] border-t border-line-soft pt-[16px]">
              <div className="flex min-w-0 flex-1 flex-col gap-[6px]">
                <div className="flex items-center gap-[6px]">
                  <Sparkles size={12} className="shrink-0 text-brand" aria-hidden />
                  <FieldLabel>Description</FieldLabel>
                  <span className="ml-[4px] inline-flex items-center gap-[8px] rounded-full bg-brand-soft px-[10px] py-[4px]">
                    <BarMeter pct={current.confidence * 100} tone="soft" className="w-[44px]" />
                    <span className="text-[11px] font-semibold text-brand">{Math.round(current.confidence * 100)}% confidence</span>
                  </span>
                </div>
                <p className="m-0 text-[13px] text-ink">{current.description}</p>
                {current.remark && (
                  <p className="m-0 mt-[4px] flex items-start gap-[6px] text-[12px] text-ink-2">
                    <MessageSquareQuote size={14} className="mt-[1px] shrink-0 text-muted" />“{current.remark}”
                  </p>
                )}
              </div>
              <div className="flex w-[260px] shrink-0 flex-col gap-[6px]">
                <label htmlFor="assign-staff"><FieldLabel>Assign to staff</FieldLabel></label>
                <select
                  id="assign-staff"
                  className={INPUT_CLASS}
                  value={assignments[current.id] ?? ''}
                  onChange={(e) => setAssignments((a) => ({ ...a, [current.id]: e.target.value }))}
                >
                  <option value="">Select staff…</option>
                  {MOCK_STAFF.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
                </select>
              </div>
            </div>
          </>
        ) : (
          <div className="flex flex-1 flex-col items-center justify-center gap-[8px] py-[80px] text-center">
            <Inbox size={28} className="text-faint" />
            <p className="m-0 text-[15px] font-medium text-ink">No open escalations</p>
            <p className="m-0 text-[13px] text-muted">Cases your staff escalate will show here.</p>
          </div>
        )}
      </section>

      <SidePanel open={panelOpen} onOpenChange={setPanelOpen} badge={open.length}>
        {editing ? (
          <WidgetEditor layout={layout} meta={WIDGET_META} onChange={setLayout} onReset={() => setLayout(DEFAULT_LAYOUT)} onDone={() => setEditing(false)} />
        ) : (
          <>
            {visibleWidgets.length === 0 && (
              <div className="flex items-center justify-between">
                <p className="m-0 text-[12px] text-muted">No widgets shown.</p>
                {closeBtn}
              </div>
            )}
            {visibleWidgets.map((w, wi) => (
              <WidgetSection key={w.id} index={wi}>
                {w.id === 'escalated' && (
                  <>
                    <div className="pb-[4px]"><SectionTitle meta={`${open.length} open`} action={wi === 0 ? closeBtn : undefined}>Escalated cases</SectionTitle></div>
                    {open.length === 0 && <p className="m-0 py-[4px] text-[12px] text-muted">Nothing open.</p>}
                    {open.map((inc, i) => {
                      const selected = inc.id === current?.id;
                      return (
                        <button
                          key={inc.id}
                          type="button"
                          onClick={() => setSelectedId(inc.id)}
                          aria-current={selected ? 'true' : undefined}
                          className={`flex w-full cursor-pointer items-center gap-[10px] rounded-[8px] border p-[8px] text-left transition-colors ${selected ? 'border-brand bg-white' : 'border-transparent bg-transparent hover:bg-white'}`}
                        >
                          <ClipThumb seed={i} className="h-[42px] w-[60px] shrink-0 rounded-[4px]" iconSize={14} />
                          <span className="flex min-w-0 flex-1 flex-col gap-[3px]">
                            <span className="truncate text-[12px] font-medium text-ink">{inc.type} · {inc.location}</span>
                            <span className="flex items-center gap-[6px] text-[11px] text-muted">
                              <span className="size-[7px] shrink-0 rounded-full" style={{ backgroundColor: SEVERITY_DOT[inc.severity] }} />
                              <ClipId id={inc.id} />
                              <span className="truncate">{camLabel(inc.camId)} · {fmtDate(inc.dateTime)} · {Math.round(inc.confidence * 100)}%</span>
                            </span>
                          </span>
                        </button>
                      );
                    })}
                  </>
                )}

                {w.id === 'resolved' && (
                  <>
                    <div className="pb-[4px]"><SectionTitle meta={live ? `${escalations.counts.settled} settled` : undefined} action={wi === 0 ? closeBtn : undefined}>Recently settled</SectionTitle></div>
                    {resolved.length === 0 && <p className="m-0 py-[4px] text-[12px] text-muted">Nothing settled yet.</p>}
                    {resolved.map((inc) => (
                      <div key={inc.id} className="group flex items-center gap-[10px] px-[8px] py-[2px]">
                        {inc.settlement?.outcome === 'Dismissed'
                          ? <CircleMinus size={15} className="shrink-0 text-neutral" />
                          : <CircleCheck size={15} className="shrink-0 text-success" />}
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-[12px] font-medium text-ink">{inc.type} · {inc.location}</span>
                          <span className="flex items-center gap-[6px] text-[11px] text-muted">
                            <ClipId id={inc.id} />
                            <span className="truncate">
                              {inc.settlement
                                ? `· ${inc.settlement.outcome} by ${inc.settlement.settledBy} · ${fmtDate(inc.settlement.settledAt)}${inc.settlement.editedAt ? ' · edited' : ''}`
                                : `· ${fmtDate(inc.dateTime)}`}
                            </span>
                          </span>
                          {inc.settlement?.notes && <span className="block truncate text-[11px] text-ink-2">“{inc.settlement.notes}”</span>}
                        </span>
                        {live && inc.settlement && (
                          <button
                            type="button"
                            aria-label={`Edit settlement for clip ${clipLabel(inc.id)}`}
                            title="Edit settlement"
                            onClick={() => setSettleTarget(inc)}
                            className="flex size-[26px] shrink-0 cursor-pointer items-center justify-center rounded-[6px] border-none bg-transparent text-muted transition-colors hover:bg-white hover:text-ink"
                          >
                            <Pencil size={13} />
                          </button>
                        )}
                      </div>
                    ))}
                  </>
                )}

                {w.id === 'reports' && (
                  <>
                    <div className="pb-[4px]">
                      <SectionTitle action={<span className="flex items-center gap-[12px]"><ViewAll onClick={() => navigate('/admin/workload')} />{wi === 0 && closeBtn}</span>}>
                        Workload reports
                      </SectionTitle>
                    </div>
                    {REPORTS.map((r) => (
                      <button
                        key={r.label}
                        type="button"
                        onClick={() => navigate('/admin/workload')}
                        className="flex w-full cursor-pointer items-center gap-[10px] rounded-[6px] border-none bg-transparent px-[8px] py-[6px] text-left transition-colors hover:bg-white"
                      >
                        <span className="min-w-0 flex-1">
                          <span className="block text-[12px] font-medium text-ink">{r.label}</span>
                          <span className="block text-[11px] text-muted">{r.dates}</span>
                        </span>
                        <ArrowRight size={14} className="text-brand" />
                      </button>
                    ))}
                  </>
                )}

                {w.id === 'cameras' && (
                  <>
                    <div className="pb-[4px]">
                      <SectionTitle
                        meta={`${MOCK_CAMERAS.length - offlineCams.length} of ${MOCK_CAMERAS.length} online`}
                        action={<span className="flex items-center gap-[12px]"><ViewAll onClick={() => navigate('/admin/cameras')} />{wi === 0 && closeBtn}</span>}
                      >
                        Camera status
                      </SectionTitle>
                    </div>
                    {offlineCams.length === 0 ? (
                      <p className="m-0 text-[12px] text-muted">All cameras are online.</p>
                    ) : (
                      offlineCams.map((c) => (
                        <button key={c.id} type="button" onClick={() => navigate('/admin/cameras')} className="flex w-full cursor-pointer items-center gap-[8px] border-none bg-transparent px-[8px] py-[2px] text-left">
                          <CameraIcon size={14} className="shrink-0 text-danger" />
                          <span className="min-w-0 flex-1 truncate text-[12px] text-ink">{c.name} · {c.location}</span>
                          <span className="shrink-0 text-[11px] text-muted">Offline</span>
                        </button>
                      ))
                    )}
                  </>
                )}
              </WidgetSection>
            ))}

            <EditWidgetsButton onClick={() => setEditing(true)} />
          </>
        )}
      </SidePanel>

      <SettleModal isOpen={settleTarget !== null} incident={settleTarget} onClose={() => setSettleTarget(null)} onConfirm={saveSettlement} />
    </AppLayout>
  );
}
