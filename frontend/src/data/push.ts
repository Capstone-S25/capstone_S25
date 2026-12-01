// Desktop popups for this PC (API List #33/#34), using the browser's Push API
// and the service worker in public/sw.js.
import { deletePushSubscription, fetchVapidPublicKey, savePushSubscription } from './api';

export type PopupState =
  /** This browser cannot show popups (or the page is not on https/localhost). */
  | 'unsupported'
  /** The server has no popup keys yet. */
  | 'unavailable'
  /** The user blocked notifications for this site in the browser. */
  | 'blocked'
  | 'off'
  | 'on';

function supported(): boolean {
  return 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window && window.isSecureContext;
}

async function registration(): Promise<ServiceWorkerRegistration> {
  return navigator.serviceWorker.register('/sw.js');
}

// The browser wants the key as bytes; the server gives it base64url.
function keyBytes(base64url: string): Uint8Array<ArrayBuffer> {
  const base64 = base64url.replace(/-/g, '+').replace(/_/g, '/').padEnd(Math.ceil(base64url.length / 4) * 4, '=');
  const raw = atob(base64);
  const bytes = new Uint8Array(new ArrayBuffer(raw.length));
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

/** Whether popups are on for this browser, and if not, why. */
export async function popupState(): Promise<PopupState> {
  if (!supported()) return 'unsupported';
  if (Notification.permission === 'denied') return 'blocked';
  const existing = await (await registration()).pushManager.getSubscription();
  if (existing) return 'on';
  return (await fetchVapidPublicKey()) ? 'off' : 'unavailable';
}

/** Ask permission, subscribe this browser and save it on the server. */
export async function turnPopupsOn(): Promise<PopupState> {
  if (!supported()) return 'unsupported';
  const key = await fetchVapidPublicKey();
  if (!key) return 'unavailable';
  if ((await Notification.requestPermission()) !== 'granted') return 'blocked';
  const reg = await registration();
  const subscription =
    (await reg.pushManager.getSubscription()) ??
    (await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: keyBytes(key) }));
  await savePushSubscription(subscription.toJSON());
  return 'on';
}

/** Unsubscribe this browser and remove it from the server. */
export async function turnPopupsOff(): Promise<PopupState> {
  if (!supported()) return 'unsupported';
  const subscription = await (await registration()).pushManager.getSubscription();
  if (subscription) {
    await deletePushSubscription(subscription.endpoint);
    await subscription.unsubscribe();
  }
  return 'off';
}
