/**
 * Simple terminal event logger — replaces the OpenTelemetry/Grafana module.
 *
 * logEvent(event, level, fields) prints structured, human-readable lines to stdout.
 * All metric functions (recordHistogram, addCounter, setGauge) are no-ops.
 */

const _DIVIDER = '─'.repeat(55);

export function logEvent(event, level = 'INFO', fields = {}) {
  const ts = new Date().toTimeString().slice(0, 8);
  const fieldStr = Object.entries(fields)
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`)
    .join('  ');
  const line = fieldStr
    ? `[${ts}] [${event.toUpperCase()}]  ${fieldStr}`
    : `[${ts}] [${event.toUpperCase()}]`;
  console.log(line);
}

// ── Metric stubs (no-op) ──────────────────────────────────────────────────────
export function recordHistogram() {}
export function addCounter() {}
export function setGauge() {}

// ── Lifecycle stubs ───────────────────────────────────────────────────────────
export async function initTelemetry() {}
export async function shutdownTelemetry() {}
export async function startSystemMetricsSampler() {}
export function stopSystemMetricsSampler() {}

export function isEnabled() { return false; }
export function getHostLabels() { return {}; }
export function validateOtlpEndpoint() { return { ok: false, reason: 'disabled' }; }
