import { useCallback, useEffect, useState } from 'react';
import { ALERT_STREAM_URL, acknowledgeAlert, fetchAlerts, toAlert, type Alert } from './api';

export interface AlertsState {
  alerts: Alert[];
  unacknowledged: number;
  /** 'live' once the API has answered; 'demo' while loading or when it is down. */
  source: 'live' | 'demo';
  /** The latest alert that arrived while the page was open, for a toast. */
  latest: Alert | null;
  acknowledge: (alertId: number) => Promise<void>;
  acknowledgeAll: () => Promise<void>;
}

// Re-read the list now and then, to pick up acknowledgements made in another tab.
const RESYNC_MS = 60_000;

/** Your alerts (#30), updated live from the alert stream (#32). */
export function useAlerts(): AlertsState {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [unacknowledged, setUnacknowledged] = useState(0);
  const [source, setSource] = useState<'live' | 'demo'>('demo');
  const [latest, setLatest] = useState<Alert | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let stream: EventSource | null = null;

    const load = async () => {
      try {
        const page = await fetchAlerts(controller.signal);
        setAlerts(page.alerts);
        setUnacknowledged(page.unacknowledged);
        setSource('live');
        return true;
      } catch {
        return false;
      }
    };

    load().then((ok) => {
      if (!ok || controller.signal.aborted) return;
      // EventSource reconnects by itself and resumes from the last alert it saw.
      stream = new EventSource(ALERT_STREAM_URL);
      stream.addEventListener('alert', (event) => {
        const alert = toAlert(JSON.parse((event as MessageEvent<string>).data));
        setAlerts((current) => (current.some((a) => a.id === alert.id) ? current : [alert, ...current]));
        if (!alert.acknowledgedAt) setUnacknowledged((n) => n + 1);
        setLatest(alert);
      });
    });
    const timer = setInterval(load, RESYNC_MS);

    return () => {
      controller.abort();
      stream?.close();
      clearInterval(timer);
    };
  }, []);

  const markSeen = (updated: Alert) => {
    setAlerts((current) => current.map((a) => (a.id === updated.id ? updated : a)));
  };

  const acknowledge = useCallback(
    async (alertId: number) => {
      const wasNew = alerts.some((a) => a.id === alertId && !a.acknowledgedAt);
      const updated = await acknowledgeAlert(alertId);
      markSeen(updated);
      if (wasNew) setUnacknowledged((n) => Math.max(0, n - 1));
    },
    [alerts],
  );

  const acknowledgeAll = useCallback(async () => {
    const waiting = alerts.filter((a) => !a.acknowledgedAt);
    const updated = await Promise.all(waiting.map((a) => acknowledgeAlert(a.id)));
    updated.forEach(markSeen);
    setUnacknowledged((n) => Math.max(0, n - updated.length));
  }, [alerts]);

  return { alerts, unacknowledged, source, latest, acknowledge, acknowledgeAll };
}
