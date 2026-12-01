import { useEffect, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { ArrowUp, Download, FilePlus2, Lock, Sparkles } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { AppLayout } from '../../components/layout/AppLayout';
import { Button } from '../../components/ui/Button';
import { FilterSelect } from '../../components/ui/FilterSelect';
import { BarMeter, ClipId, EmptyState, PageHeader } from '../../components/ui/Primitives';
import { OutcomeDot } from '../../components/ui/Badge';
import GenerateReportModal from '../../components/modals/GenerateReportModal';
import {
  eventTypeLabel,
  fetchReport,
  fetchReports,
  generateReport,
  reportDownloadUrl,
  type Report,
  type ReportListItem,
  type ReportSummary,
} from '../../data/api';
import type { IncidentOutcome } from '../../types';

// Demo figures, shown when the API is not running.
const DEMO_DAILY = [
  { day: 'Tue', real: 9, false: 3 },
  { day: 'Wed', real: 10, false: 5 },
  { day: 'Thu', real: 7, false: 3 },
  { day: 'Fri', real: 13, false: 6 },
  { day: 'Sat', real: 10, false: 5 },
  { day: 'Sun', real: 8, false: 4 },
  { day: 'Mon', real: 6, false: 2 },
];
const DEMO_TYPES = [
  { type: 'Smoking', count: 30 },
  { type: 'Littering', count: 26 },
  { type: 'Loitering', count: 25 },
  { type: 'Unattended item', count: 16 },
];
const DEMO_ALERTS = { real: 68, dismissed: 29, pending: 7 };

// Hex values mirror the theme tokens (SVG attributes can't read CSS vars reliably)
const C_BRAND = '#0041c0';
const C_BRAND_MID = '#9db5ea';
const C_MUTED = '#667089';
const C_LINE = '#e8ecf3';

const KIND_LABEL = { daily: 'Daily', weekly: 'Weekly', custom: 'Custom' } as const;

const day = (iso: string, opts: Intl.DateTimeFormatOptions) => new Date(`${iso}T00:00:00Z`).toLocaleDateString('en-GB', { timeZone: 'UTC', ...opts });

function periodLabel(r: ReportListItem): string {
  if (r.periodStart === r.periodEnd) return day(r.periodStart, { day: 'numeric', month: 'short', year: 'numeric' });
  return `${day(r.periodStart, { day: 'numeric', month: 'short' })} – ${day(r.periodEnd, { day: 'numeric', month: 'short', year: 'numeric' })}`;
}

function duration(seconds: number | null): string {
  if (seconds === null) return '—';
  if (seconds < 60) return `${seconds} s`;
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

function downloadCsv(report: Report) {
  const s = report.summary;
  const lines = [
    ['Day', 'Real', 'False alarm', 'Pending'],
    ...s.per_day.map((d) => [d.date, d.real, d.false, d.pending]),
    [],
    ['Type', 'Incidents'],
    ...s.by_type.map((t) => [eventTypeLabel(t.event_type), t.count]),
    [],
    ['Camera', 'Incidents'],
    ...s.by_camera.map((c) => [c.camera_id, c.count]),
  ];
  const csv = lines.map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(',')).join('\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  link.download = `${report.kind}-report-${report.periodStart}-${report.periodEnd}.csv`;
  link.click();
  URL.revokeObjectURL(link.href);
}

export default function WorkloadSummaryPage() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const [reports, setReports] = useState<ReportListItem[] | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [failed, setFailed] = useState(false);
  const [generating, setGenerating] = useState(false);

  const requested = Number(params.get('report')) || null;
  const selectedId = requested ?? reports?.[0]?.id ?? null;

  useEffect(() => {
    const controller = new AbortController();
    fetchReports(controller.signal)
      .then(setReports)
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (selectedId === null) return;
    const controller = new AbortController();
    fetchReport(selectedId, controller.signal)
      .then(setReport)
      .catch(() => {});
    return () => controller.abort();
  }, [selectedId]);

  const live = reports !== null && !failed;
  const shown = live && report?.id === selectedId ? report : null;

  async function makeReport(dateFrom: string, dateTo: string) {
    const made = await generateReport(dateFrom, dateTo);
    setReports((list) => [made, ...(list ?? [])]);
    setReport(made);
    setParams({ report: String(made.id) });
  }

  const options = (reports ?? []).map((r) => ({ value: String(r.id), label: `${KIND_LABEL[r.kind]} · ${periodLabel(r)}` }));

  return (
    <AppLayout role="admin" activePath="/admin/workload">
      <PageHeader
        title="Workload summary"
        subtitle="How much footage the AI screened and how your team handled it."
        actions={
          live ? (
            <>
              {options.length > 0 && (
                <FilterSelect label="Report" value={String(selectedId)} onChange={(v) => setParams({ report: v })} options={options} />
              )}
              <Button variant="secondary" icon={<FilePlus2 size={16} strokeWidth={1.75} />} onClick={() => setGenerating(true)}>New report</Button>
              <Button
                variant="secondary"
                icon={<Download size={16} strokeWidth={1.75} />}
                disabled={!shown}
                onClick={() => { if (shown) window.location.href = reportDownloadUrl(shown.id); }}
              >
                Download PDF
              </Button>
              <Button variant="secondary" icon={<Download size={16} strokeWidth={1.75} />} disabled={!shown} onClick={() => shown && downloadCsv(shown)}>Export CSV</Button>
            </>
          ) : (
            <>
              <FilterSelect label="Period" value="5-11" onChange={() => {}} options={[{ value: '5-11', label: '5–11 Oct' }]} />
              <Button variant="secondary" icon={<Download size={16} strokeWidth={1.75} />} onClick={() => window.print()}>Export PDF</Button>
            </>
          )
        }
      />

      {live && (
        <p className="-mt-[8px] flex items-center gap-[6px] text-[12px] text-muted">
          <Lock size={12} />
          Downloaded PDFs open with your staff ID followed by your date of birth as DDMMYYYY. Daily and weekly reports are made each morning.
        </p>
      )}

      {live && reports.length === 0 && (
        <EmptyState>No reports yet. Daily and weekly ones appear here each morning, or make one for any dates with New report.</EmptyState>
      )}

      {shown ? <ReportBody report={shown} onOpenIncident={(id) => navigate(`/incidents/${id}`)} /> : !live && <DemoBody />}

      <GenerateReportModal isOpen={generating} onClose={() => setGenerating(false)} onConfirm={makeReport} />
    </AppLayout>
  );
}

function ReportBody({ report, onOpenIncident }: { report: Report; onOpenIncident: (id: number) => void }) {
  const s: ReportSummary = report.summary;
  const real = s.outcomes.accepted + s.outcomes.escalated;
  const days = s.per_day.length;
  const daily = s.per_day.map((d) => ({
    day: days <= 7 ? day(d.date, { weekday: 'short' }) : day(d.date, { day: 'numeric', month: 'short' }),
    real: d.real,
    false: d.false,
    pending: d.pending,
  }));
  const types = s.by_type.map((t) => ({ type: eventTypeLabel(t.event_type), count: t.count }));

  return (
    <>
      <div className="flex items-start gap-[10px] rounded-[8px] bg-brand-soft px-[16px] py-[12px] text-[13px] leading-[1.5] text-ink">
        <Sparkles size={16} className="mt-[2px] shrink-0 text-brand" />
        <p className="m-0">
          {periodLabel(report)}: <strong className="font-semibold">{s.incidents} clips flagged</strong> from {s.footage_hours} hours of footage.{' '}
          {real + s.outcomes.dismissed} reviewed: <strong className="font-semibold">{real} real incidents</strong>, {s.outcomes.dismissed} false alarms
          {s.outcomes.pending > 0 && `, ${s.outcomes.pending} still waiting`}.
          {s.median_review_seconds !== null && <> Median time to review <strong className="font-semibold">{duration(s.median_review_seconds)}</strong>.</>}
        </p>
      </div>

      <div className="flex w-full items-start border-b border-line-soft pb-[16px]">
        <Stat first label="Footage recorded" value={`${s.footage_hours.toLocaleString()} h`} foot={<span className="text-[11px] text-muted">{s.cameras_recording} cameras · {days} {days === 1 ? 'day' : 'days'}</span>} />
        <Stat label="Alerts raised" value={String(s.incidents)} foot={<AlertSplit real={real} dismissed={s.outcomes.dismissed} pending={s.outcomes.pending} />} />
        <Stat label="Escalated cases" value={String(s.escalations.total)} foot={<span className="text-[11px] text-muted">{s.escalations.open} open · {s.escalations.resolved} resolved · {s.escalations.dismissed} dismissed</span>} />
        <Stat label="Confirmed real" value={s.confirmed_real_pct === null ? '—' : `${Math.round(s.confirmed_real_pct)}%`} foot={<span className="text-[11px] text-muted">Of reviewed clips</span>} />
      </div>

      <Charts daily={daily} types={types} />

      <div className="flex flex-col gap-[8px]">
        <p className="m-0 text-[14px] font-medium text-ink">Critical incidents</p>
        {s.critical_incidents.length === 0 && <p className="m-0 text-[12px] text-muted">None in this period.</p>}
        {s.critical_incidents.map((c) => (
          <button
            key={c.id}
            type="button"
            onClick={() => onOpenIncident(c.id)}
            className="flex w-full cursor-pointer items-center gap-[12px] rounded-[6px] border border-line-soft bg-transparent px-[12px] py-[8px] text-left transition-colors hover:bg-head"
          >
            <ClipId id={String(c.id)} />
            <span className="min-w-0 flex-1 truncate text-[13px] text-ink">{eventTypeLabel(c.event_type)} · {c.camera_id}</span>
            <span className="text-[12px] text-muted">{new Date(c.first_anomaly_at).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' })}</span>
            <OutcomeDot outcome={(c.outcome.charAt(0).toUpperCase() + c.outcome.slice(1)) as IncidentOutcome} />
            {c.settlement && <span className="text-[12px] text-muted">· {c.settlement}</span>}
          </button>
        ))}
      </div>
    </>
  );
}

function DemoBody() {
  const total = DEMO_ALERTS.real + DEMO_ALERTS.dismissed + DEMO_ALERTS.pending;
  return (
    <>
      <div className="flex items-start gap-[10px] rounded-[8px] bg-brand-soft px-[16px] py-[12px] text-[13px] leading-[1.5] text-ink">
        <Sparkles size={16} className="mt-[2px] shrink-0 text-brand" />
        <p className="m-0">
          This week <strong className="font-semibold">22 of 1,344 hours</strong> were flagged for review (1.6%). 97 clips reviewed:
          <strong className="font-semibold"> 68 real incidents</strong>, 29 false alarms. Most false alarms were people waiting in Corridor 2.
          Median review time <strong className="font-semibold">42 s</strong>.
        </p>
      </div>
      <div className="flex w-full items-start border-b border-line-soft pb-[16px]">
        <Stat first label="Footage recorded" value="1,344 h" foot={<span className="text-[11px] text-muted">8 cameras · 7 days</span>} />
        <Stat label="Alerts raised" value={String(total)} foot={<AlertSplit {...DEMO_ALERTS} />} />
        <Stat label="Escalated cases" value="12" foot={<Trend good={false}>2 more than last week</Trend>} />
        <Stat label="Confirmed real" value="70%" foot={<Trend good>Up from 55% last week</Trend>} />
      </div>
      <Charts daily={DEMO_DAILY} types={DEMO_TYPES} />
    </>
  );
}

function AlertSplit({ real, dismissed, pending }: { real: number; dismissed: number; pending: number }) {
  const total = Math.max(1, real + dismissed + pending);
  return (
    <span className="flex w-full flex-col gap-[6px]">
      <span className="flex h-[5px] w-full gap-[2px] overflow-hidden rounded-[2.5px] bg-track">
        <span className="bg-success" style={{ width: `${(real / total) * 100}%` }} />
        <span className="bg-neutral" style={{ width: `${(dismissed / total) * 100}%` }} />
        <span className="bg-warning-bar" style={{ width: `${(pending / total) * 100}%` }} />
      </span>
      <span className="flex flex-wrap gap-x-[10px] text-[11px] text-muted">
        <Dot c="var(--color-success)">{real} real</Dot>
        <Dot c="var(--color-neutral)">{dismissed} dismissed</Dot>
        <Dot c="var(--color-warning-bar)">{pending} pending</Dot>
      </span>
    </span>
  );
}

function Charts({ daily, types }: { daily: { day: string; real: number; false: number }[]; types: { type: string; count: number }[] }) {
  const max = Math.max(1, ...types.map((t) => t.count));
  return (
    <div className="grid grid-cols-1 gap-[32px] lg:grid-cols-[3fr_2fr]">
      <div className="flex min-w-0 flex-col gap-[12px]">
        <div className="flex items-center gap-[16px]">
          <p className="m-0 text-[14px] font-medium text-ink">Alerts per day</p>
          <div className="flex-1" />
          <Dot c={C_BRAND} square>Real incident</Dot>
          <Dot c={C_BRAND_MID} square>False alarm</Dot>
        </div>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={daily} barCategoryGap="32%">
            <CartesianGrid vertical={false} stroke={C_LINE} />
            <XAxis dataKey="day" tick={{ fontSize: 11, fill: C_MUTED }} axisLine={false} tickLine={false} />
            <YAxis tick={{ fontSize: 11, fill: C_MUTED }} axisLine={false} tickLine={false} width={28} allowDecimals={false} />
            <Tooltip
              cursor={{ fill: '#f4f6fb' }}
              contentStyle={{ fontSize: 12, borderRadius: 6, border: '1px solid #dde3ee', boxShadow: 'none', fontFamily: 'inherit' }}
              formatter={(v, name) => [v, name === 'real' ? 'Real incident' : 'False alarm']}
            />
            <Bar dataKey="real" stackId="a" fill={C_BRAND} />
            <Bar dataKey="false" stackId="a" fill={C_BRAND_MID} radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="flex min-w-0 flex-col gap-[12px]">
        <p className="m-0 text-[14px] font-medium text-ink">Alerts by type</p>
        <div className="flex flex-col gap-[14px] pt-[6px]">
          {types.length === 0 && <p className="m-0 text-[12px] text-muted">No alerts in this period.</p>}
          {types.map(({ type, count }) => (
            <div key={type} className="flex items-center gap-[12px]">
              <span className="w-[110px] shrink-0 text-[12px] text-ink-2">{type}</span>
              <BarMeter pct={(count / max) * 100} className="flex-1" />
              <span className="w-[24px] shrink-0 text-right text-[12px] font-medium text-ink">{count}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value, foot, first = false }: { label: string; value: string; foot?: React.ReactNode; first?: boolean }) {
  return (
    <div className={`flex min-w-0 flex-1 flex-col gap-[4px] pr-[16px] ${first ? '' : 'border-l border-line-soft pl-[20px]'}`}>
      <span className="text-[12px] font-medium text-ink-2">{label}</span>
      <span className="text-[24px] font-semibold text-ink">{value}</span>
      {foot}
    </div>
  );
}

function Trend({ good, children }: { good: boolean; children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-[3px] text-[11px] text-muted">
      <ArrowUp size={10} strokeWidth={3} style={{ color: good ? 'var(--color-success)' : 'var(--color-danger)' }} />
      {children}
    </span>
  );
}

function Dot({ c, children, square = false }: { c: string; children: React.ReactNode; square?: boolean }) {
  return (
    <span className="flex items-center gap-[5px] text-[11px] text-muted">
      <span className={`size-[8px] ${square ? 'rounded-[2px]' : 'rounded-full'}`} style={{ backgroundColor: c }} />
      {children}
    </span>
  );
}
