// Pass-through middleware — telemetry removed.
export function httpTelemetryMiddleware(req, res, next) {
  next();
}
