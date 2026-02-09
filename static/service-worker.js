const CACHE_NAME = 'nova-solver-v1';

self.addEventListener('install', event => {
  console.log('Service Worker installé');
});

self.addEventListener('activate', event => {
  console.log('Service Worker activé');
});

self.addEventListener('fetch', event => {
  event.respondWith(
    fetch(event.request).catch(() => {
      return caches.match(event.request);
    })
  );
});