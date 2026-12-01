import { useEffect, useRef, useState } from 'react';
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom';
import { logout } from '../../data/auth';
import { useSessionUser } from './session';
import { Search, Bell, BellRing, ChevronDown, LogOut, MonitorSmartphone, UserRound, X } from 'lucide-react';
import { UserRole } from '../../types';
import { Toggle } from '../ui/Toggle';
import { useAlerts } from '../../data/useAlerts';
import type { Alert } from '../../data/api';
import { clipLabel } from '../../data/clipId';
import { popupState, turnPopupsOff, turnPopupsOn, type PopupState } from '../../data/push';

const POPUP_HINT: Record<PopupState | 'busy', string> = {
  on: 'Critical incidents pop up even when this tab is closed',
  off: 'Turn on to get popups when this tab is closed',
  blocked: 'Blocked in your browser settings for this site',
  unavailable: 'Not set up on the server yet',
  unsupported: 'This browser cannot show popups',
  busy: 'Checking…',
};

function timeAgo(iso: string): string {
  const minutes = Math.round((Date.now() - Date.parse(iso)) / 60000);
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
}

// Figma: v2/Top bar — global search, notifications and account.

// Shown only outside the signed-in pages (RequireAuth supplies the real user).
const USER_BY_ROLE: Record<UserRole, { initials: string; name: string; email: string; role: string }> = {
  staff: { initials: 'JT', name: 'Jane Tan', email: 'jane.tan@towera.sg', role: 'Staff' },
  admin: { initials: 'SL', name: 'Sam Lee', email: 'sam.lee@towera.sg', role: 'Admin' },
};

interface Notification {
  id: number;
  bold: string;
  text: string;
  time: string;
  unread: boolean;
}

const NOTIFICATIONS: Record<UserRole, Notification[]> = {
  staff: [
    { id: 1, bold: 'New alert: ', text: 'Smoking · Carpark B2', time: '2 min ago', unread: true },
    { id: 2, bold: 'Sam Lee ', text: 'resolved your escalation · Smoking · Staircase B', time: '1 h ago', unread: true },
    { id: 3, bold: 'Cam 08 · Pantry L3 ', text: 'went offline', time: '6:12 PM', unread: false },
  ],
  admin: [
    { id: 1, bold: 'Jane Tan ', text: 'escalated Smoking · Carpark B2', time: '4 min ago', unread: true },
    { id: 2, bold: 'Cam 08 · Pantry L3 ', text: 'went offline', time: '6:12 PM', unread: true },
    { id: 3, bold: 'Weekly report ', text: 'is ready to view', time: 'Mon 9:00 AM', unread: false },
  ],
};

function useOutsideClose(open: boolean, close: () => void, refs: React.RefObject<HTMLElement | null>[]) {
  useEffect(() => {
    if (!open) return;
    function onDown(e: MouseEvent) {
      if (refs.some((r) => r.current?.contains(e.target as Node))) return;
      close();
    }
    function onKey(e: KeyboardEvent) { if (e.key === 'Escape') close(); }
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => { document.removeEventListener('mousedown', onDown); document.removeEventListener('keydown', onKey); };
  }, [open, close, refs]);
}

export function TopBar({ role }: { role: UserRole }) {
  const navigate = useNavigate();
  const location = useLocation();
  const [params] = useSearchParams();
  const session = useSessionUser();
  const user = session
    ? {
        initials: session.name.split(/\s+/).map((part) => part[0]).join('').slice(0, 2).toUpperCase(),
        name: session.name,
        email: session.email,
        role: session.role === 'admin' ? 'Admin' : 'Staff',
      }
    : USER_BY_ROLE[role];
  const onSearchPage = location.pathname === '/staff/search';

  const [query, setQuery] = useState(onSearchPage ? params.get('q') ?? '' : '');
  const [demoNotifs, setDemoNotifs] = useState(NOTIFICATIONS[role]);
  const [bellOpen, setBellOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  const alertFeed = useAlerts();
  const live = alertFeed.source === 'live';
  const [dismissedToast, setDismissedToast] = useState<number | null>(null);
  const toast = alertFeed.latest && alertFeed.latest.id !== dismissedToast ? alertFeed.latest : null;
  const closeToast = () => setDismissedToast(alertFeed.latest?.id ?? null);
  const [popups, setPopups] = useState<PopupState | 'busy'>('busy');

  const bellRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  useOutsideClose(bellOpen, () => setBellOpen(false), [bellRef]);
  useOutsideClose(menuOpen, () => setMenuOpen(false), [menuRef]);

  // A toast for each alert that arrives while the page is open, for 8 s.
  useEffect(() => {
    const id = alertFeed.latest?.id;
    if (id === undefined) return;
    const t = setTimeout(() => setDismissedToast(id), 8000);
    return () => clearTimeout(t);
  }, [alertFeed.latest]);

  // Popup state is only needed once the bell is opened.
  useEffect(() => {
    if (!bellOpen || !live) return;
    popupState().then(setPopups).catch(() => setPopups('unavailable'));
  }, [bellOpen, live]);

  async function togglePopups() {
    const turnOn = popups !== 'on';
    setPopups('busy');
    try {
      setPopups(await (turnOn ? turnPopupsOn() : turnPopupsOff()));
    } catch {
      setPopups(await popupState().catch(() => 'unavailable' as const));
    }
  }

  function openAlert(alert: Alert) {
    setBellOpen(false);
    closeToast();
    if (!alert.acknowledgedAt) alertFeed.acknowledge(alert.id).catch(() => {});
    navigate(`/incidents/${alert.incident.id}`);
  }

  const notifs: Notification[] = live
    ? alertFeed.alerts.map((a) => ({
        id: a.id,
        bold: a.kind === 'critical_incident' ? 'Critical: ' : 'Escalated: ',
        text: `${a.incident.type} · ${a.incident.location} · ${clipLabel(String(a.incident.id))}`,
        time: timeAgo(a.createdAt),
        unread: !a.acknowledgedAt,
      }))
    : demoNotifs;
  const unread = live ? alertFeed.unacknowledged : demoNotifs.filter((n) => n.unread).length;

  function markAllRead() {
    if (live) alertFeed.acknowledgeAll().catch(() => {});
    else setDemoNotifs((ns) => ns.map((n) => ({ ...n, unread: false })));
  }

  function clickNotification(id: number) {
    const alert = live ? alertFeed.alerts.find((a) => a.id === id) : undefined;
    if (alert) openAlert(alert);
    else setDemoNotifs((ns) => ns.map((x) => (x.id === id ? { ...x, unread: false } : x)));
  }

  function submitSearch(e: React.FormEvent) {
    e.preventDefault();
    const q = query.trim();
    navigate(q ? `/staff/search?q=${encodeURIComponent(q)}` : '/staff/search');
  }

  return (
    <header className="sticky top-0 z-[90] flex h-[64px] shrink-0 items-center gap-[12px] border-b border-line bg-white px-[24px]">
      {role === 'staff' && (
        <form
          onSubmit={submitSearch}
          role="search"
          className="flex w-full max-w-[520px] items-center gap-[8px] rounded-[6px] border border-line bg-white py-[5px] pr-[6px] pl-[14px] transition-colors focus-within:border-brand"
        >
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search clip IDs, places or incident types…"
            aria-label="Search clips"
            className="min-w-0 flex-1 border-none bg-transparent text-[13px] text-ink outline-none placeholder:text-faint"
          />
          <button
            type="submit"
            aria-label="Search"
            className="flex size-[30px] shrink-0 cursor-pointer items-center justify-center rounded-full border-none bg-brand text-white transition-colors hover:bg-brand-hover"
          >
            <Search size={14} strokeWidth={2.5} />
          </button>
        </form>
      )}

      <div className="flex-1" />

      {/* Notifications */}
      <div ref={bellRef} className="relative">
        <button
          type="button"
          onClick={() => setBellOpen((v) => !v)}
          aria-label={`Notifications${unread ? `, ${unread} unread` : ''}`}
          aria-expanded={bellOpen}
          className={`relative flex size-[36px] cursor-pointer items-center justify-center rounded-full border-none bg-transparent transition-colors hover:bg-head ${bellOpen ? 'text-brand' : 'text-ink'}`}
        >
          <Bell size={18} strokeWidth={1.75} />
          {unread > 0 && (
            <span className="absolute top-[2px] left-[18px] flex size-[16px] ring-2 ring-white items-center justify-center rounded-full bg-danger text-[10px] font-semibold text-white">
              {unread}
            </span>
          )}
        </button>

        {bellOpen && (
          <div className="v2-pop-in absolute top-[48px] right-0 z-[1000] w-[340px] overflow-hidden rounded-[10px] border border-line bg-white shadow-[0_12px_32px_rgba(18,26,43,0.16)]">
            <div className="flex items-center gap-[8px] border-b border-line-soft px-[16px] py-[12px]">
              <p className="m-0 text-[15px] font-medium text-ink">Notifications</p>
              {unread > 0 && <span className="text-[12px] text-muted">{unread} new</span>}
              <div className="flex-1" />
              <button
                type="button"
                disabled={unread === 0}
                onClick={markAllRead}
                className="cursor-pointer border-none bg-transparent p-0 text-[12px] font-medium text-brand hover:underline disabled:cursor-default disabled:text-faint disabled:no-underline"
              >
                Mark all read
              </button>
            </div>
            <ul className="thin-scroll m-0 max-h-[360px] list-none overflow-y-auto p-[6px]">
              {notifs.length === 0 && <li className="px-[10px] py-[12px] text-[12px] text-muted">No alerts yet.</li>}
              {notifs.map((n) => (
                <li key={n.id}>
                  <button
                    type="button"
                    onClick={() => clickNotification(n.id)}
                    className="flex w-full cursor-pointer gap-[10px] rounded-[6px] border-none bg-transparent px-[10px] py-[8px] text-left transition-colors hover:bg-head"
                  >
                    <span className="flex h-[18px] w-[7px] shrink-0 items-center">
                      <span className={`size-[7px] rounded-full ${n.unread ? 'bg-brand' : 'bg-transparent'}`} />
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block text-[13px] text-ink">
                        <span className="font-medium">{n.bold}</span>
                        {n.text}
                      </span>
                      <span className="mt-[1px] block text-[12px] text-muted">{n.time}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
            {live && (
              <div className="flex items-center gap-[10px] border-t border-line-soft px-[16px] py-[10px]">
                <MonitorSmartphone size={15} className="shrink-0 text-muted" />
                <span className="min-w-0 flex-1">
                  <span className="block text-[12px] font-medium text-ink">Desktop popups on this PC</span>
                  <span className="block text-[11px] text-muted">{POPUP_HINT[popups]}</span>
                </span>
                {(popups === 'on' || popups === 'off') && (
                  <Toggle checked={popups === 'on'} onChange={togglePopups} label="Desktop popups on this PC" />
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* New alert toast */}
      {toast && (
        <div role="status" className="v2-pop-in fixed right-[24px] bottom-[24px] z-[1100] flex w-[340px] items-start gap-[10px] rounded-[10px] border border-line bg-white p-[14px] shadow-[0_12px_32px_rgba(18,26,43,0.16)]">
          <BellRing size={18} className={`mt-[1px] shrink-0 ${toast.kind === 'critical_incident' ? 'text-danger' : 'text-brand'}`} />
          <span className="min-w-0 flex-1">
            <span className="block text-[13px] font-medium text-ink">
              {toast.kind === 'critical_incident' ? 'Critical incident' : 'Escalated to admins'} {clipLabel(String(toast.incident.id))}
            </span>
            <span className="block truncate text-[12px] text-muted">{toast.incident.type} · {toast.incident.location}</span>
          </span>
          <button type="button" onClick={() => openAlert(toast)} className="cursor-pointer border-none bg-transparent p-0 text-[12px] font-medium text-brand hover:underline">View</button>
          <button type="button" aria-label="Close" onClick={() => closeToast()} className="cursor-pointer border-none bg-transparent p-0 text-muted hover:text-ink"><X size={14} /></button>
        </div>
      )}

      {/* Account */}
      <div ref={menuRef} className="relative">
        <button
          type="button"
          onClick={() => setMenuOpen((v) => !v)}
          aria-expanded={menuOpen}
          aria-label="Account menu"
          className="flex cursor-pointer items-center gap-[10px] rounded-[6px] border-none bg-transparent py-[2px] pr-[2px] pl-[8px] transition-colors hover:bg-head"
        >
          <span className="text-[13px] font-medium whitespace-nowrap text-ink">{user.name}</span>
          <span className="flex size-[36px] items-center justify-center rounded-full bg-brand-soft text-[12px] font-semibold text-brand">
            {user.initials}
          </span>
          <ChevronDown size={14} className="text-ink-2 transition-transform" style={{ transform: menuOpen ? 'rotate(180deg)' : undefined }} />
        </button>

        {menuOpen && (
          <div className="v2-pop-in absolute top-[48px] right-0 z-[1000] w-[240px] overflow-hidden rounded-[10px] border border-line bg-white shadow-[0_12px_32px_rgba(18,26,43,0.16)]">
            <div className="border-b border-line-soft px-[16px] py-[12px]">
              <p className="m-0 truncate text-[13px] font-medium text-ink">{user.name}</p>
              <p className="m-0 truncate text-[12px] text-muted">{user.role} · {user.email}</p>
            </div>
            <div className="p-[6px]">
              <MenuItem icon={<UserRound size={15} />} onClick={() => setMenuOpen(false)}>Profile</MenuItem>
                            <MenuItem icon={<LogOut size={15} />} danger onClick={() => { setMenuOpen(false); logout().finally(() => navigate('/login')); }}>Sign out</MenuItem>
            </div>
          </div>
        )}
      </div>
    </header>
  );
}

function MenuItem({ icon, children, onClick, danger = false }: { icon: React.ReactNode; children: React.ReactNode; onClick: () => void; danger?: boolean }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex w-full cursor-pointer items-center gap-[10px] rounded-[6px] border-none bg-transparent px-[10px] py-[8px] text-left text-[13px] font-medium transition-colors hover:bg-head ${danger ? 'text-danger' : 'text-ink-2'}`}
    >
      {icon}
      {children}
    </button>
  );
}
