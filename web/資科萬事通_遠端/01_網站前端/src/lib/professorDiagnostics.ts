/** Development-only DOM evidence; never sends user content or timings to a server. */
export function createProfessorDiagnostics(host: HTMLDivElement) {
  const samples: Record<string, unknown>[] = [];
  let last = -Infinity, lastWrite = -Infinity;
  return (sample: Record<string, unknown>) => {
    if (!location.search.includes('debug=1')) return;
    const now = performance.now();
    if (now - last < 65) return;
    last = now;
    samples.push({ at: Math.round(now), ...sample });
    if (samples.length > 1600) samples.shift();
    if (now - lastWrite > 250) {
      lastWrite = now;
      host.dataset.syncEvidence = JSON.stringify(samples);
    }
  };
}
