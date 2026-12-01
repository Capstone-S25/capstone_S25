import { useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { AppLayout } from '../components/layout/AppLayout';
import { EmptyState, PageHeader } from '../components/ui/Primitives';
import ClipDetailDrawer from '../components/drawers/ClipDetailDrawer';
import { ApiError, fetchIncident } from '../data/api';
import type { Incident } from '../types';

/**
 * One incident, opened from a link: alert popups, emails and report PDFs
 * all point here (/incidents/:id). Closing it goes to Review history.
 */
export default function IncidentPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [incident, setIncident] = useState<Incident | null>(null);
  const [loadError, setError] = useState('');
  const apiId = Number(id);
  const valid = Number.isInteger(apiId) && apiId > 0;
  const error = valid ? loadError : 'That is not a clip ID.';

  useEffect(() => {
    if (!valid) return;
    const controller = new AbortController();
    fetchIncident(apiId, controller.signal)
      .then(setIncident)
      .catch((e) => {
        if (controller.signal.aborted) return;
        setError(e instanceof ApiError && e.status === 404 ? 'This clip no longer exists.' : 'Could not load this clip. Check the API is running.');
      });
    return () => controller.abort();
  }, [apiId, valid]);

  return (
    <AppLayout role="staff" activePath="">
      <PageHeader title={`Clip #${String(id).padStart(3, '0')}`} subtitle="Opened from a link." />
      {error ? <EmptyState>{error}</EmptyState> : !incident && <EmptyState>Loading clip…</EmptyState>}
      <ClipDetailDrawer inc={incident} onClose={() => navigate('/staff/review-history')} onUpdated={setIncident} />
    </AppLayout>
  );
}
