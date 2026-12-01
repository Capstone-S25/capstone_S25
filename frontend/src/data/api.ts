// Live incidents from the dashboard API (data-pipeline, /api/v1/incidents).
// In development Vite proxies /api to the API server; see vite.config.ts.
import type { Incident, IncidentOutcome, IncidentType, Settlement, SettlementOutcome, Severity } from '../types';
import { MOCK_CAMERAS } from './mock';

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? '';

const TYPE_LABEL: Record<string, IncidentType> = {
  smoking: 'Smoking',
  littering: 'Littering',
  loitering: 'Loitering',
  unattended_item: 'Unattended item',
  unattended_items: 'Unattended item',
  rough_sleeping: 'Rough sleeping',
};

interface ApiVerdict {
  assessment: 'confirmed' | 'rejected' | 'uncertain';
  confidence: number | null;
  description: string | null;
  model_version: string;
}

interface ApiListItem {
  id: number;
  camera_id: string;
  event_type: string;
  severity: string;
  first_anomaly_at: string;
  last_anomaly_at: string;
  review_outcome?: string | null;
  card?: ApiIncidentCard | null;
}

interface ApiIncidentCard {
  evidence_start_at: string;
  review_notes?: string | null;
  screening?: ApiVerdict | null;
  confirmation?: ApiVerdict | null;
  review_count?: number;
  confirmation_count?: number;
}

interface ApiDetail {
  id: number;
  camera: { id: string; name: string | null };
  location: { id: number | null; name: string | null };
  event_type: string;
  severity: string;
  first_anomaly_at: string;
  last_anomaly_at: string;
  evidence_start_at: string;
  evidence_end_at: string;
  vlm_verdict: ApiVerdict | null;
  vlm_history?: ApiVerdict[];
  review: { id: number; outcome: string; notes: string | null; reviewer_id: number; created_at: string } | null;
  vlm_rerun_requested_at?: string | null;
  settlement?: ApiSettlement | null;
}

interface ApiSettlement {
  id: number;
  outcome: 'resolved' | 'dismissed';
  notes: string | null;
  settled_by: number;
  created_at: string;
  updated_at: string | null;
}

// User names arrive with Person A's users table; until then show the id.
const userLabel = (id: number) => `User ${id}`;

function toSettlement(s: ApiSettlement): Settlement {
  return {
    id: s.id,
    outcome: capitalize<SettlementOutcome>(s.outcome),
    notes: s.notes ?? undefined,
    settledBy: userLabel(s.settled_by),
    settledAt: s.created_at,
    editedAt: s.updated_at ?? undefined,
  };
}

function typeLabel(eventType: string): IncidentType {
  return TYPE_LABEL[eventType] ?? capitalize<IncidentType>(eventType.replace(/_/g, ' '));
}

function cameraLocation(camId: string): string | undefined {
  return MOCK_CAMERAS.find((c) => c.id === camId)?.location;
}

function capitalize<T extends string>(value: string): T {
  return (value.charAt(0).toUpperCase() + value.slice(1)) as T;
}

// "camera_01" -> "cam-01", the id format the camera pages use.
export function cameraKey(cameraId: string): string {
  const digits = cameraId.match(/(\d+)\s*$/);
  return digits ? `cam-${digits[1].padStart(2, '0')}` : cameraId;
}

function duration(startIso: string, endIso: string): string {
  const seconds = Math.max(0, Math.round((Date.parse(endIso) - Date.parse(startIso)) / 1000));
  return `${Math.floor(seconds / 60)} min ${String(seconds % 60).padStart(2, '0')} s`;
}

function cardFromDetail(detail: ApiDetail): ApiIncidentCard {
  const history = detail.vlm_history ?? (detail.vlm_verdict ? [detail.vlm_verdict] : []);
  // The screening classifier supplies the score (confidence set); Gemma
  // supplies a verdict and description (confidence null). An incident can be
  // reviewed by Gemma several times as it continues, with screening results
  // in between, so look at all of Gemma's reviews rather than the last entry.
  const scored = [...history].reverse().find((v) => v.confidence !== null);
  const reviews = history.filter((v) => v.confidence === null);
  const confirming = [...reviews].reverse().find((v) => v.assessment === 'confirmed');
  const shown = confirming ?? reviews[reviews.length - 1];
  return {
    evidence_start_at: detail.evidence_start_at,
    review_notes: detail.review?.notes,
    screening: scored,
    confirmation: shown,
    review_count: reviews.length,
    confirmation_count: reviews.filter((v) => v.assessment === 'confirmed').length,
  };
}

function describe(card: ApiIncidentCard): { description: string; screeningReason?: string; confidence: number; verdict: string } {
  const { screening: scored, confirmation: shown, review_count = 0, confirmation_count = 0 } = card;
  const times = review_count === 1 ? '1 review' : `${review_count} reviews`;
  let verdict = 'No model verdict yet';
  if (shown && confirmation_count > 0) {
    verdict = `Gemma confirmed this in ${confirmation_count} of ${times} (${shown.model_version})`;
  } else if (shown) {
    const text = shown.assessment === 'rejected' ? 'Gemma did not confirm this' : 'Gemma could not tell';
    verdict = `${text} (${times}, ${shown.model_version})`;
  } else if (scored) {
    verdict = 'Flagged by the screening classifier; Gemma has not reviewed it yet';
  }
  return {
    description: shown?.description ?? scored?.description ?? 'No description yet.',
    screeningReason: scored?.description ?? undefined,
    confidence: scored?.confidence ?? 0,
    verdict,
  };
}

/** A failed API call; status is the HTTP status code. */
export class ApiError extends Error {
  readonly status: number;

  constructor(path: string, status: number) {
    super(`${path} returned ${status}`);
    this.status = status;
  }
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${BASE}${path}`, { signal, headers: { Accept: 'application/json' } });
  if (!response.ok) throw new ApiError(path, response.status);
  return (await response.json()) as T;
}

function toIncident(item: ApiListItem, card: ApiIncidentCard, location?: string | null): Incident {
  const camId = cameraKey(item.camera_id);
  const camera = MOCK_CAMERAS.find((c) => c.id === camId);
  const { description, screeningReason, confidence, verdict } = describe(card);
  return {
    id: `inc-${String(item.id).padStart(3, '0')}`,
    camId,
    location: location ?? camera?.location ?? item.camera_id,
    type: TYPE_LABEL[item.event_type] ?? capitalize<IncidentType>(item.event_type.replace(/_/g, ' ')),
    severity: capitalize<Severity>(item.severity),
    dateTime: item.first_anomaly_at,
    outcome: item.review_outcome ? capitalize<IncidentOutcome>(item.review_outcome) : 'Pending',
    confidence,
    description,
    screeningReason,
    remark: card.review_notes ?? undefined,
    duration: duration(card.evidence_start_at, item.last_anomaly_at),
    thumbnailUrl: `${BASE}/api/v1/incidents/${item.id}/thumbnail`,
    clipUrl: `${BASE}/api/v1/incidents/${item.id}/clip`,
    verdict,
    live: true,
    apiId: item.id,
  };
}

async function withCards(items: ApiListItem[], signal?: AbortSignal): Promise<Incident[]> {
  return Promise.all(items.map(async (item) => {
    if (item.card) return toIncident(item, item.card);
    // Older API deployments ignore include_card.
    const detail = await getJson<ApiDetail>(`/api/v1/incidents/${item.id}`, signal);
    return toIncident(
      { ...item, review_outcome: detail.review?.outcome },
      cardFromDetail(detail),
      detail.location.name ?? detail.camera.name,
    );
  }));
}

/** One incident from its full detail (#16), with review, settlement and re-run state. */
function detailIncident(detail: ApiDetail): Incident {
  return {
    ...toIncident(
      {
        id: detail.id,
        camera_id: detail.camera.id,
        event_type: detail.event_type,
        severity: detail.severity,
        first_anomaly_at: detail.first_anomaly_at,
        last_anomaly_at: detail.last_anomaly_at,
        review_outcome: detail.review?.outcome,
      },
      cardFromDetail(detail),
      detail.location.name ?? cameraLocation(cameraKey(detail.camera.id)) ?? detail.camera.name,
    ),
    reviewedBy: detail.review ? userLabel(detail.review.reviewer_id) : undefined,
    reviewedAt: detail.review?.created_at,
    settlement: detail.settlement ? toSettlement(detail.settlement) : undefined,
    reviewId: detail.review?.id,
    rerunRequestedAt: detail.vlm_rerun_requested_at ?? undefined,
  };
}

/** A look-alike past incident (#19); similarity runs from 1 (identical) down. */
export interface SimilarIncident {
  apiId: number;
  id: string;
  type: IncidentType;
  location: string;
  severity: Severity;
  dateTime: string;
  outcome: IncidentOutcome;
  similarity: number;
  thumbnailUrl: string;
}

interface ApiSimilar {
  id: number;
  camera_id: string;
  event_type: string;
  severity: string;
  first_anomaly_at: string;
  review_outcome: string | null;
  similarity: number;
}

/** Past incidents whose clips look most like this one, most similar first (#19). */
export async function fetchSimilarIncidents(apiId: number, signal?: AbortSignal, limit = 5): Promise<SimilarIncident[]> {
  const items = await getJson<ApiSimilar[]>(`/api/v1/incidents/${apiId}/similar?limit=${limit}`, signal);
  return items.map((s) => ({
    apiId: s.id,
    id: `inc-${String(s.id).padStart(3, '0')}`,
    type: typeLabel(s.event_type),
    location: cameraLocation(cameraKey(s.camera_id)) ?? s.camera_id,
    severity: capitalize<Severity>(s.severity),
    dateTime: s.first_anomaly_at,
    outcome: s.review_outcome ? capitalize<IncidentOutcome>(s.review_outcome) : 'Pending',
    similarity: s.similarity,
    thumbnailUrl: `${BASE}/api/v1/incidents/${s.id}/thumbnail`,
  }));
}

/** Ask the AI to check the clip again (#20); returns when the request was recorded. */
export async function requestVlmRerun(apiId: number): Promise<string> {
  const body = await sendJson<{ requested_at: string }>('POST', `/api/v1/incidents/${apiId}/rerun-vlm`, {});
  return body.requested_at;
}

/** Change a saved review's outcome or notes (#23). 409 means the incident is settled, so it must stay escalated. */
export async function editReview(reviewId: number, outcome: ReviewOutcome, notes: string): Promise<void> {
  await sendJson('PATCH', `/api/v1/reviews/${reviewId}`, { outcome, notes: notes || null });
}

/** One incident with everything the clip drawer shows (#16). */
export async function fetchIncident(apiId: number, signal?: AbortSignal): Promise<Incident> {
  return detailIncident(await getJson<ApiDetail>(`/api/v1/incidents/${apiId}`, signal));
}

// Escalations need the settlement and reviewer, which only the detail has.
async function withDetails(items: { id: number }[], signal?: AbortSignal): Promise<Incident[]> {
  const details = await Promise.all(
    items.map((item) => getJson<ApiDetail>(`/api/v1/incidents/${item.id}`, signal)),
  );
  return details.map(detailIncident);
}

/** Newest incidents with their model verdicts. Throws when the API is down. */
export async function fetchIncidents(signal?: AbortSignal, limit = 50): Promise<Incident[]> {
  const page = await getJson<{ items: ApiListItem[] }>(`/api/v1/incidents?page_size=${limit}&include_card=true`, signal);
  return withCards(page.items, signal);
}

/**
 * Incidents waiting for review (API List #21), most urgent first: critical,
 * then moderate, then minor, longest waiting first within each.
 */
export async function fetchReviewQueue(signal?: AbortSignal, limit = 50): Promise<Incident[]> {
  const page = await getJson<{ items: ApiListItem[] }>(`/api/v1/reviews/queue?page_size=${limit}&include_card=true`, signal);
  return withCards(page.items, signal);
}

/** A flagged YOLO box: seconds from the start of the clip, corners as CSS percentages. */
export interface FlaggedBox {
  t: number;
  label: string;
  box: { left: string; top: string; width: string; height: string };
}

interface ApiDetection {
  offset_ms: number;
  class_label: string;
  bbox: { x1: number; y1: number; x2: number; y2: number };
}

/** Flagged boxes to draw over the clip (#18), in time order. */
export async function fetchFlaggedBoxes(apiId: number, signal?: AbortSignal): Promise<FlaggedBox[]> {
  const detections = await getJson<ApiDetection[]>(`/api/v1/incidents/${apiId}/detections`, signal);
  const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
  return detections.map((d) => ({
    t: d.offset_ms / 1000,
    label: d.class_label,
    box: { left: pct(d.bbox.x1), top: pct(d.bbox.y1), width: pct(d.bbox.x2 - d.bbox.x1), height: pct(d.bbox.y2 - d.bbox.y1) },
  }));
}

export type ReviewOutcome = 'accepted' | 'dismissed' | 'escalated';

/** Save the review for an incident (#22). Throws ApiError; 409 means already reviewed. */
export async function submitReview(apiId: number, outcome: ReviewOutcome, notes: string): Promise<void> {
  const path = `/api/v1/incidents/${apiId}/review`;
  const response = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify({ outcome, notes: notes || null }),
  });
  if (!response.ok) throw new ApiError(path, response.status);
}

async function sendJson<T>(method: 'POST' | 'PATCH', path: string, body: unknown): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    method,
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new ApiError(path, response.status);
  return (await response.json()) as T;
}

// ── Review history (#27-#29) ───────────────────────────────────────────────

/** Filters shared by the review history table, tab counts and export. */
export interface ReviewHistoryQuery {
  outcome?: ReviewOutcome;
  severity?: 'critical' | 'moderate' | 'minor';
  /** API camera id, e.g. "camera_01". */
  cameraId?: string;
  /** First day to include, YYYY-MM-DD. */
  dateFrom?: string;
  search?: string;
  page?: number;
  pageSize?: number;
}

interface ApiHistoryItem {
  id: number;
  camera_id: string;
  location_id: number | null;
  event_type: string;
  corrected_type: string | null;
  severity: string;
  first_anomaly_at: string;
  description: string | null;
  outcome: string;
  notes: string | null;
  reviewer_id: number;
  reviewed_at: string;
}

export interface ReviewHistoryCounts {
  all: number;
  accepted: number;
  dismissed: number;
  escalated: number;
}

function historyParams(query: ReviewHistoryQuery, withOutcome: boolean): string {
  const params = new URLSearchParams();
  if (withOutcome && query.outcome) params.set('outcome', query.outcome);
  if (query.severity) params.set('severity', query.severity);
  if (query.cameraId) params.set('camera_id', query.cameraId);
  if (query.dateFrom) params.set('date_from', query.dateFrom);
  if (query.search?.trim()) params.set('search', query.search.trim());
  if (query.page) params.set('page', String(query.page));
  if (query.pageSize) params.set('page_size', String(query.pageSize));
  return params.toString();
}

function historyIncident(item: ApiHistoryItem): Incident {
  const camId = cameraKey(item.camera_id);
  return {
    id: `inc-${String(item.id).padStart(3, '0')}`,
    camId,
    location: cameraLocation(camId) ?? item.camera_id,
    type: typeLabel(item.event_type),
    severity: capitalize<Severity>(item.severity),
    dateTime: item.first_anomaly_at,
    outcome: capitalize<IncidentOutcome>(item.outcome),
    confidence: 0,
    description: item.description ?? 'No description yet.',
    remark: item.notes ?? undefined,
    thumbnailUrl: `${BASE}/api/v1/incidents/${item.id}/thumbnail`,
    clipUrl: `${BASE}/api/v1/incidents/${item.id}/clip`,
    live: true,
    apiId: item.id,
    reviewedBy: userLabel(item.reviewer_id),
    reviewedAt: item.reviewed_at,
  };
}

/** One page of reviewed incidents, newest first (#27). */
export async function fetchReviewHistory(
  query: ReviewHistoryQuery,
  signal?: AbortSignal,
): Promise<{ incidents: Incident[]; total: number }> {
  const page = await getJson<{ items: ApiHistoryItem[]; total: number }>(
    `/api/v1/review-history?${historyParams(query, true)}`,
    signal,
  );
  return { incidents: page.items.map(historyIncident), total: page.total };
}

/** Counts for the All / Accepted / Dismissed / Escalated tabs (#28). */
export async function fetchReviewHistoryCounts(query: ReviewHistoryQuery, signal?: AbortSignal): Promise<ReviewHistoryCounts> {
  const { page: _page, pageSize: _size, ...filters } = query;
  return getJson<ReviewHistoryCounts>(`/api/v1/review-history/counts?${historyParams(filters, false)}`, signal);
}

/** Link that downloads the filtered review history as a PDF (#29). */
export function reviewHistoryExportUrl(query: ReviewHistoryQuery): string {
  const { page: _page, pageSize: _size, ...filters } = query;
  return `${BASE}/api/v1/review-history/export?${historyParams(filters, true)}`;
}

// ── Escalations (#24-#26), admin only ──────────────────────────────────────

export interface EscalationFeed {
  incidents: Incident[];
  counts: { open: number; settled: number };
}

/** Open escalations (most urgent first) or settled ones (latest first) (#24). */
export async function fetchEscalations(
  status: 'open' | 'settled',
  signal?: AbortSignal,
  limit = 50,
): Promise<EscalationFeed> {
  const page = await getJson<{ items: ApiListItem[]; counts: EscalationFeed['counts'] }>(
    `/api/v1/escalations?status=${status}&page_size=${limit}`,
    signal,
  );
  return { incidents: await withDetails(page.items, signal), counts: page.counts };
}

export type SettleOutcome = 'resolved' | 'dismissed';

/** Settle an escalated incident (#25). Throws ApiError; 409 means already settled or not escalated. */
export async function settleIncident(apiId: number, outcome: SettleOutcome, notes: string): Promise<Settlement> {
  return toSettlement(
    await sendJson<ApiSettlement>('POST', `/api/v1/incidents/${apiId}/settle`, { outcome, notes: notes || null }),
  );
}

/** Edit a settlement's outcome and notes (#26). */
export async function editSettlement(settlementId: number, outcome: SettleOutcome, notes: string): Promise<Settlement> {
  return toSettlement(
    await sendJson<ApiSettlement>('PATCH', `/api/v1/settlements/${settlementId}`, { outcome, notes: notes || null }),
  );
}

// ── Alerts (#30-#32) ───────────────────────────────────────────────────────

export interface Alert {
  id: number;
  kind: 'critical_incident' | 'escalation';
  createdAt: string;
  acknowledgedAt: string | null;
  incident: {
    id: number;
    cameraId: string;
    location: string;
    type: IncidentType;
    severity: Severity;
    firstSeenAt: string;
  };
}

interface ApiAlert {
  id: number;
  kind: Alert['kind'];
  created_at: string;
  acknowledged_at: string | null;
  incident: { id: number; camera_id: string; event_type: string; severity: string; first_anomaly_at: string };
}

/** Turn an alert from the API (list or stream) into the dashboard's shape. */
export function toAlert(a: ApiAlert): Alert {
  const camId = cameraKey(a.incident.camera_id);
  return {
    id: a.id,
    kind: a.kind,
    createdAt: a.created_at,
    acknowledgedAt: a.acknowledged_at,
    incident: {
      id: a.incident.id,
      cameraId: a.incident.camera_id,
      location: cameraLocation(camId) ?? a.incident.camera_id,
      type: typeLabel(a.incident.event_type),
      severity: capitalize<Severity>(a.incident.severity),
      firstSeenAt: a.incident.first_anomaly_at,
    },
  };
}

/** Your alerts, unacknowledged first (#30), with how many are unacknowledged. */
export async function fetchAlerts(signal?: AbortSignal, limit = 30): Promise<{ alerts: Alert[]; unacknowledged: number }> {
  const page = await getJson<{ items: ApiAlert[]; unacknowledged: number }>(`/api/v1/alerts?page_size=${limit}`, signal);
  return { alerts: page.items.map(toAlert), unacknowledged: page.unacknowledged };
}

/** Mark an alert as seen (#31). */
export async function acknowledgeAlert(alertId: number): Promise<Alert> {
  return toAlert(await sendJson<ApiAlert>('POST', `/api/v1/alerts/${alertId}/acknowledge`, {}));
}

/** Server-Sent Events URL for new alerts (#32); open with EventSource. */
export const ALERT_STREAM_URL = `${BASE}/api/v1/alerts/stream`;

// ── Desktop popups (#33-#34) ───────────────────────────────────────────────

/** The server's popup key, or null when popups are not set up there. */
export async function fetchVapidPublicKey(): Promise<string | null> {
  try {
    return (await getJson<{ public_key: string }>('/api/v1/notifications/vapid-public-key')).public_key;
  } catch (error) {
    if (error instanceof ApiError && error.status === 503) return null;
    throw error;
  }
}

/** Save this browser's push subscription (#33). */
export async function savePushSubscription(subscription: PushSubscriptionJSON): Promise<void> {
  await sendJson('POST', '/api/v1/notifications/subscribe', subscription);
}

/** Forget this browser's push subscription (#34). */
export async function deletePushSubscription(endpoint: string): Promise<void> {
  const path = '/api/v1/notifications/subscribe';
  const response = await fetch(`${BASE}${path}`, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ endpoint }),
  });
  if (!response.ok) throw new ApiError(path, response.status);
}

// ── Reports (#47-#50), admin only ──────────────────────────────────────────

export type ReportKind = 'daily' | 'weekly' | 'custom';

export interface ReportListItem {
  id: number;
  kind: ReportKind;
  periodStart: string;
  periodEnd: string;
  createdAt: string;
  incidents: number;
}

/** A report's figures, as worked out by the API (repositories/reports.py). */
export interface ReportSummary {
  incidents: number;
  outcomes: { accepted: number; dismissed: number; escalated: number; pending: number };
  confirmed_real_pct: number | null;
  escalations: { total: number; open: number; resolved: number; dismissed: number };
  by_severity: Record<'critical' | 'moderate' | 'minor', number>;
  by_type: { event_type: string; count: number }[];
  by_camera: { camera_id: string; count: number }[];
  per_day: { date: string; real: number; false: number; pending: number }[];
  footage_hours: number;
  cameras_recording: number;
  median_review_seconds: number | null;
  critical_incidents: { id: number; event_type: string; camera_id: string; first_anomaly_at: string; outcome: string; settlement: string | null }[];
}

export interface Report extends ReportListItem {
  summary: ReportSummary;
}

interface ApiReport {
  id: number;
  kind: ReportKind;
  period_start: string;
  period_end: string;
  created_at: string;
  incidents: number;
  summary?: ReportSummary;
}

function toReportItem(r: ApiReport): ReportListItem {
  return { id: r.id, kind: r.kind, periodStart: r.period_start, periodEnd: r.period_end, createdAt: r.created_at, incidents: r.incidents };
}

/** Event type as the dashboard names it, e.g. "unattended_items" -> "Unattended item". */
export const eventTypeLabel = typeLabel;

/** Daily, weekly and custom reports, latest period first (#47). */
export async function fetchReports(signal?: AbortSignal, limit = 50): Promise<ReportListItem[]> {
  const page = await getJson<{ items: ApiReport[] }>(`/api/v1/reports?page_size=${limit}`, signal);
  return page.items.map(toReportItem);
}

/** One report with its figures (#48). */
export async function fetchReport(id: number, signal?: AbortSignal): Promise<Report> {
  const r = await getJson<ApiReport>(`/api/v1/reports/${id}`, signal);
  return { ...toReportItem(r), summary: r.summary as ReportSummary };
}

/** Link that downloads your own password-locked PDF of a report (#49). */
export function reportDownloadUrl(id: number): string {
  return `${BASE}/api/v1/reports/${id}/download`;
}

/** Make a report for a date range, both days inclusive, YYYY-MM-DD (#50). */
export async function generateReport(dateFrom: string, dateTo: string): Promise<Report> {
  const r = await sendJson<ApiReport>('POST', '/api/v1/reports/generate', { date_from: dateFrom, date_to: dateTo });
  return { ...toReportItem(r), summary: r.summary as ReportSummary };
}
