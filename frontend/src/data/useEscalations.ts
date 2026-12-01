import { useCallback, useEffect, useRef, useState } from 'react';
import type { Incident } from '../types';
import { fetchEscalations } from './api';
import { MOCK_INCIDENTS } from './mock';

export interface EscalationsState {
  open: Incident[];
  settled: Incident[];
  counts: { open: number; settled: number };
  /** 'live' once the API has answered; 'demo' while loading or when it is down. */
  source: 'live' | 'demo';
  /** Fetch again now, e.g. right after settling. */
  refresh: () => Promise<void>;
}

const DEMO_OPEN = MOCK_INCIDENTS.filter((i) => i.outcome === 'Escalated');
const DEMO_SETTLED = MOCK_INCIDENTS.filter((i) => i.outcome === 'Accepted').slice(0, 2);

/** Open and settled escalations for the admin home (API List #24), refreshed every refreshMs. */
export function useEscalations(refreshMs = 5000): EscalationsState {
  const [state, setState] = useState<Omit<EscalationsState, 'refresh'>>({
    open: DEMO_OPEN,
    settled: DEMO_SETTLED,
    counts: { open: DEMO_OPEN.length, settled: DEMO_SETTLED.length },
    source: 'demo',
  });
  const controller = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => {
    const signal = controller.current?.signal;
    try {
      const [open, settled] = await Promise.all([
        fetchEscalations('open', signal),
        fetchEscalations('settled', signal, 10),
      ]);
      if (signal?.aborted) return;
      setState({ open: open.incidents, settled: settled.incidents, counts: open.counts, source: 'live' });
    } catch {
      // Keep the last live data if the API blips; stay on demo data if it never answered.
    }
  }, []);

  useEffect(() => {
    controller.current = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const loop = async () => {
      await refresh();
      if (!controller.current?.signal.aborted) timer = setTimeout(loop, refreshMs);
    };
    loop();
    return () => {
      controller.current?.abort();
      if (timer) clearTimeout(timer);
    };
  }, [refresh, refreshMs]);

  return { ...state, refresh };
}
