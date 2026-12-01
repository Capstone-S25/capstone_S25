// Service worker for desktop popups (web push, API List #33).
// The API sends { title, body, url, tag }; clicking the popup opens url,
// reusing a dashboard tab when one is already open.

self.addEventListener('push', (event) => {
  let data = {};
  try {
    data = event.data ? event.data.json() : {};
  } catch {
    data = { title: 'InSight', body: event.data ? event.data.text() : '' };
  }
  event.waitUntil(
    self.registration.showNotification(data.title || 'InSight alert', {
      body: data.body || '',
      tag: data.tag,
      icon: '/favicon.svg',
      requireInteraction: true,
      data: { url: data.url || '/' },
    }),
  );
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const url = new URL(event.notification.data?.url || '/', self.location.origin);
  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((tabs) => {
      const sameSite = tabs.find((tab) => new URL(tab.url).origin === url.origin);
      if (sameSite) {
        // Keep the link's path but stay on this dashboard's address.
        return sameSite.navigate(url.pathname + url.search).then((tab) => (tab ?? sameSite).focus());
      }
      return self.clients.openWindow(url.href);
    }),
  );
});
