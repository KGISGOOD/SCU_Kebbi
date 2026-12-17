/* Transport-only compatibility for the unchanged, prebuilt React application. */
(() => {
  const nativeFetch = window.fetch.bind(window);
  const pending = new Map();
  function requestId() {
    if (window.crypto.randomUUID) return window.crypto.randomUUID();
    const bytes = window.crypto.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 15) | 64;
    bytes[8] = (bytes[8] & 63) | 128;
    const hex = [...bytes].map(value => value.toString(16).padStart(2, '0')).join('');
    return `${hex.slice(0,8)}-${hex.slice(8,12)}-${hex.slice(12,16)}-${hex.slice(16,20)}-${hex.slice(20)}`;
  }
  window.fetch = async (input, init) => {
    const request = new Request(input instanceof Request ? input : new URL(input, window.location.href), init);
    const url = new URL(request.url);
    if (url.origin !== window.location.origin || !url.pathname.startsWith('/api/') ||
        ['GET', 'HEAD', 'OPTIONS'].includes(request.method)) return nativeFetch(request);
    const headers = new Headers(request.headers);
    const cookie = document.cookie.split(';').map(value => value.trim()).find(value => value.startsWith('csrftoken='));
    if (cookie) headers.set('X-CSRFToken', decodeURIComponent(cookie.slice('csrftoken='.length)));
    if (url.pathname !== '/api/chat') return nativeFetch(new Request(request, { headers, credentials: 'same-origin' }));
    const body = await request.clone().text();
    // Duplicate concurrent UI submissions share one POST. Later questions get a new ID.
    const key = request.method + ':' + body;
    if (!pending.has(key)) {
      headers.set('X-Request-ID', requestId());
      const job = nativeFetch(new Request(request, { headers, credentials: 'same-origin' }));
      pending.set(key, job);
      job.then(() => pending.delete(key), () => pending.delete(key));
    }
    return (await pending.get(key)).clone();
  };
})();
