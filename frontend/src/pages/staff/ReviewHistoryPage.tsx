import { useEffect, useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Search as SearchIcon } from 'lucide-react';
import { AppLayout } from '../../components/layout/AppLayout';
import { SeverityBadge, OutcomeDot, OutcomeTabs } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { FilterSelect } from '../../components/ui/FilterSelect';
import { ClipId, ClipThumb, EmptyState, PageHeader } from '../../components/ui/Primitives';
import { MOCK_CAMERAS, MOCK_INCIDENTS, MOCK_STAFF } from '../../data/mock';
import { matchesClipId } from '../../data/clipId';
import {
  fetchIncident,
  fetchReviewHistory,
  fetchReviewHistoryCounts,
  reviewHistoryExportUrl,
  type ReviewHistoryCounts,
  type ReviewHistoryQuery,
  type ReviewOutcome,
} from '../../data/api';
import type { Incident, IncidentOutcome } from '../../types';
import ClipDetailDrawer from '../../components/drawers/ClipDetailDrawer';

type Tab = 'All' | Exclude<IncidentOutcome, 'Pending'>;

const TABS: Tab[] = ['All', 'Accepted', 'Dismissed', 'Escalated'];
const PAGE_SIZE = 25;
const PERIOD_DAYS: Record<string, number | undefined> = { '7d': 7, '30d': 30, '90d': 90, all: undefined };

const STAFF_MAP: Record<string, string> = Object.fromEntries(MOCK_STAFF.map((s) => [s.id, s.name]));

// Each camera stands for one location until the API has location names.
const LOCATIONS = MOCK_CAMERAS.map((c) => ({ value: c.id, label: c.location }));

const fmtDate = (iso: string) => new Date(iso).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' });
const fmtTime = (iso: string) => new Date(iso).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
const camLabel = (camId: string) => 'Cam ' + camId.replace('cam-', '').padStart(2, '0');
// "cam-01" -> "camera_01", the API's camera id.
const apiCameraId = (camId: string) => camId.replace(/^cam-/, 'camera_');

/** First day of the last `days` days, as YYYY-MM-DD in local time. */
function firstDay(days: number): string {
  const d = new Date();
  d.setDate(d.getDate() - (days - 1));
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

// Column widths from Figma: History table
const COLS = 'grid grid-cols-[52px_84px_minmax(0,1fr)_80px_170px_100px_100px_150px] gap-[16px]';

export default function ReviewHistoryPage() {
  const [activeTab, setActiveTab] = useState<Tab>('All');
  const [severity, setSeverity] = useState('all');
  const [location, setLocation] = useState('all');
  const [period, setPeriod] = useState('7d');
  const [searchText, setSearchText] = useState('');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [selectedInc, setSelectedInc] = useState<Incident | null>(null);

  const [source, setSource] = useState<'live' | 'demo'>('demo');
  const [rows, setRows] = useState<Incident[]>([]);
  const [total, setTotal] = useState(0);
  const [counts, setCounts] = useState<ReviewHistoryCounts | null>(null);
  // Bumped after a review is edited in the drawer, to reload the table.
  const [reloads, setReloads] = useState(0);

  // Any filter change starts again from the first page.
  function onFilter<T>(set: (value: T) => void) {
    return (value: T) => {
      set(value);
      setPage(1);
    };
  }

  // Wait for typing to pause before searching.
  useEffect(() => {
    const t = setTimeout(() => {
      setSearch(searchText.trim());
      setPage(1);
    }, 300);
    return () => clearTimeout(t);
  }, [searchText]);

  const query = useMemo<ReviewHistoryQuery>(() => {
    const days = PERIOD_DAYS[period];
    return {
      outcome: activeTab === 'All' ? undefined : (activeTab.toLowerCase() as ReviewOutcome),
      severity: severity === 'all' ? undefined : (severity.toLowerCase() as ReviewHistoryQuery['severity']),
      cameraId: location === 'all' ? undefined : apiCameraId(location),
      dateFrom: days ? firstDay(days) : undefined,
      search: search || undefined,
      page,
      pageSize: PAGE_SIZE,
    };
  }, [activeTab, severity, location, period, search, page]);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([fetchReviewHistory(query, controller.signal), fetchReviewHistoryCounts(query, controller.signal)])
      .then(([history, tabCounts]) => {
        setRows(history.incidents);
        setTotal(history.total);
        setCounts(tabCounts);
        setSource('live');
      })
      .catch(() => {
        if (!controller.signal.aborted) setSource('demo');
      });
    return () => controller.abort();
  }, [query, reloads]);

  // Demo data, filtered here, for when the API is not running.
  const demoReviewed = MOCK_INCIDENTS.filter((i) => i.outcome !== 'Pending');
  const demoFiltered = demoReviewed.filter((inc) => {
    if (activeTab !== 'All' && inc.outcome !== activeTab) return false;
    if (severity !== 'all' && inc.severity !== severity) return false;
    if (location !== 'all' && inc.camId !== location) return false;
    if (search) {
      const q = search.toLowerCase();
      const text = `${inc.type} ${inc.location} ${inc.description} ${inc.remark ?? ''}`.toLowerCase();
      if (!text.includes(q) && !matchesClipId(inc.id, search)) return false;
    }
    return true;
  });

  const live = source === 'live';
  const shown = live ? rows : demoFiltered;
  const tabCounts: Partial<Record<Tab, number>> = live && counts
    ? { All: counts.all, Accepted: counts.accepted, Dismissed: counts.dismissed, Escalated: counts.escalated }
    : {
        All: demoReviewed.length,
        Accepted: demoReviewed.filter((i) => i.outcome === 'Accepted').length,
        Dismissed: demoReviewed.filter((i) => i.outcome === 'Dismissed').length,
        Escalated: demoReviewed.filter((i) => i.outcome === 'Escalated').length,
      };
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  function openRow(inc: Incident) {
    setSelectedInc(inc);
    // The table row is a summary; load the full clip details for the drawer.
    if (inc.apiId !== undefined) {
      fetchIncident(inc.apiId)
        .then((full) => setSelectedInc((cur) => (cur?.id === full.id ? full : cur)))
        .catch(() => {});
    }
  }

  function exportPdf() {
    if (live) window.location.href = reviewHistoryExportUrl(query);
    else window.print();
  }

  return (
    <AppLayout role="staff" activePath="/staff/review-history">
      <PageHeader
        title="Review history"
        subtitle="Every clip your team has reviewed, with its outcome."
        actions={<Button variant="secondary" icon={<Download size={16} strokeWidth={1.75} />} onClick={exportPdf}>Export PDF</Button>}
      />

      {/* Filters */}
      <div className="-mt-[2px] flex w-full flex-wrap items-center gap-[8px]">
        <OutcomeTabs<Tab> tabs={TABS} active={activeTab} counts={tabCounts} onChange={onFilter(setActiveTab)} />
        <div className="flex-1" />
        <label className="relative inline-flex items-center">
          <SearchIcon size={14} className="pointer-events-none absolute left-[10px] text-muted" aria-hidden />
          <input
            type="search"
            aria-label="Search review history"
            placeholder="Clip ID, camera, notes…"
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            className="w-[200px] rounded-[6px] border border-line bg-white py-[7px] pr-[10px] pl-[30px] text-[12px] text-ink outline-none transition-colors placeholder:text-faint hover:border-faint focus:border-brand"
          />
        </label>
        <FilterSelect
          label="Severity"
          value={severity}
          onChange={onFilter(setSeverity)}
          options={[{ value: 'all', label: 'All' }, { value: 'Critical', label: 'Critical' }, { value: 'Moderate', label: 'Moderate' }, { value: 'Minor', label: 'Minor' }]}
        />
        <FilterSelect
          label="Location"
          value={location}
          onChange={onFilter(setLocation)}
          options={[{ value: 'all', label: 'All locations' }, ...LOCATIONS]}
        />
        <FilterSelect
          label="Date"
          value={period}
          onChange={onFilter(setPeriod)}
          options={[{ value: '7d', label: 'Last 7 days' }, { value: '30d', label: 'Last 30 days' }, { value: '90d', label: 'Last 90 days' }, { value: 'all', label: 'All time' }]}
        />
      </div>

      {/* Table */}
      <div className="w-full overflow-x-auto" role="table" aria-label="Review history">
        <div className="min-w-[960px]">
          <div role="row" className={`${COLS} border-b border-line pb-[8px] text-[11px] font-medium text-muted`}>
            <span role="columnheader">ID</span>
            <span role="columnheader">Clip</span>
            <span role="columnheader">Incident</span>
            <span role="columnheader">Camera</span>
            <span role="columnheader">Date &amp; time</span>
            <span role="columnheader">Severity</span>
            <span role="columnheader">Outcome</span>
            <span role="columnheader">Reviewed by</span>
          </div>

          {shown.map((inc, idx) => {
            const reviewer = inc.reviewedBy ?? (inc.assignedTo ? STAFF_MAP[inc.assignedTo] ?? '—' : '—');
            return (
              <div
                key={inc.id}
                role="row"
                tabIndex={0}
                onClick={() => openRow(inc)}
                onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openRow(inc); } }}
                className={`${COLS} cursor-pointer items-center border-b border-line-soft py-[10px] transition-colors hover:bg-head focus-visible:bg-head ${selectedInc?.id === inc.id ? 'bg-head' : ''}`}
              >
                <span role="cell"><ClipId id={inc.id} /></span>
                <span role="cell"><ClipThumb seed={idx} src={inc.thumbnailUrl} className="h-[44px] w-[72px] rounded-[4px]" iconSize={14} /></span>
                <span role="cell" className="flex min-w-0 flex-col gap-[2px]">
                  <span className="truncate text-[13px] font-medium text-ink">{inc.type} · {inc.location}</span>
                  <span className="truncate text-[12px] text-muted">{inc.description}</span>
                </span>
                <span role="cell" className="text-[12px] text-ink-2">{camLabel(inc.camId)}</span>
                <span role="cell" className="text-[12px] text-ink-2">{fmtDate(inc.dateTime)}, {fmtTime(inc.dateTime)}</span>
                <span role="cell"><SeverityBadge severity={inc.severity} /></span>
                <span role="cell"><OutcomeDot outcome={inc.outcome} /></span>
                <span role="cell" className="truncate text-[12px] text-ink-2">
                  {reviewer}
                  {reviewer !== '—' && inc.reviewedAt ? ` · ${fmtTime(inc.reviewedAt)}` : ''}
                </span>
              </div>
            );
          })}

          {shown.length === 0 && <EmptyState>No reviewed clips match these filters.</EmptyState>}
        </div>
      </div>

      {/* Pages */}
      {live && total > PAGE_SIZE && (
        <div className="flex w-full items-center justify-end gap-[8px] text-[12px] text-muted">
          <span>
            {(page - 1) * PAGE_SIZE + 1}–{Math.min(page * PAGE_SIZE, total)} of {total}
          </span>
          <Button variant="secondary" size="sm" aria-label="Previous page" icon={<ChevronLeft size={14} />} disabled={page <= 1} onClick={() => setPage((p) => p - 1)} />
          <Button variant="secondary" size="sm" aria-label="Next page" icon={<ChevronRight size={14} />} disabled={page >= pages} onClick={() => setPage((p) => p + 1)} />
        </div>
      )}

      <ClipDetailDrawer
        inc={selectedInc}
        onClose={() => setSelectedInc(null)}
        onUpdated={(full) => { setSelectedInc(full); setReloads((n) => n + 1); }}
      />
    </AppLayout>
  );
}
