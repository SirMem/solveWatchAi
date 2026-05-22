/**
 * MockWorker — synchronous fake for worker_threads Worker.
 *
 * Captures the callbacks registered via .on('message'|'error'|'exit'),
 * then exposes helpers so tests can trigger them directly.
 *
 * Usage in tests:
 *   let lastWorker;
 *   vi.mock('worker_threads', () => ({
 *     Worker: class extends MockWorker {
 *       constructor(path, opts) {
 *         super(path, opts);
 *         lastWorker = this;
 *       }
 *     },
 *   }));
 *
 *   // In test:
 *   const p = ocrService.extractText('/img.png');
 *   lastWorker.triggerMessage({ text: 'Hello', error: null });
 *   await expect(p).resolves.toBe('Hello');
 */
export class MockWorker {
  constructor(path, options = {}) {
    this.path = path;
    this.workerData = options.workerData || null;
    this._handlers = { message: [], error: [], exit: [] };
  }

  on(event, handler) {
    if (this._handlers[event]) {
      this._handlers[event].push(handler);
    }
    return this;
  }

  triggerMessage(data) {
    this._handlers.message.forEach((h) => h(data));
  }

  triggerError(err) {
    this._handlers.error.forEach((h) => h(err));
  }

  triggerExit(code) {
    this._handlers.exit.forEach((h) => h(code));
  }
}
