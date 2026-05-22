import { describe, it, expect, vi, beforeEach } from 'vitest';
import { MockWorker } from '../../fixtures/MockWorker.js';

let lastWorker = null;

vi.mock('worker_threads', () => ({
  Worker: class extends MockWorker {
    constructor(path, opts) {
      super(path, opts);
      lastWorker = this;
    }
  },
}));

vi.mock('../../../src/utils/telemetry.js', () => ({
  logEvent: vi.fn(),
  recordHistogram: vi.fn(),
  addCounter: vi.fn(),
  setGauge: vi.fn(),
}));

vi.mock('../../../src/utils/logger.js', () => ({
  default: () => ({
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
    debug: vi.fn(),
  }),
}));

const { default: ocrService } = await import('../../../src/services/ocr.service.js');

describe('OCRService.extractText', () => {
  beforeEach(() => {
    lastWorker = null;
  });

  it('resolves with extracted text on successful worker message', async () => {
    const promise = ocrService.extractText('/path/to/img.png', null);
    lastWorker.triggerMessage({ text: 'Hello World', error: null });
    await expect(promise).resolves.toBe('Hello World');
  });

  it('rejects when worker message has error field', async () => {
    const promise = ocrService.extractText('/path/to/img.png', null);
    lastWorker.triggerMessage({ text: '', error: 'Tesseract failed' });
    await expect(promise).rejects.toThrow('Tesseract failed');
  });

  it('rejects when worker emits error event', async () => {
    const promise = ocrService.extractText('/path/to/img.png', null);
    lastWorker.triggerError(new Error('worker crashed'));
    await expect(promise).rejects.toThrow('worker crashed');
  });

  it('rejects when worker exits with non-zero code', async () => {
    const promise = ocrService.extractText('/path/to/img.png', null);
    lastWorker.triggerExit(1);
    await expect(promise).rejects.toThrow('OCR worker exited unexpectedly with code 1');
  });

  it('does not reject on exit code 0 after successful message', async () => {
    const promise = ocrService.extractText('/path/to/img.png', null);
    lastWorker.triggerMessage({ text: 'ok text', error: null });
    lastWorker.triggerExit(0);
    await expect(promise).resolves.toBe('ok text');
  });

  it('passes imagePath and coordinates in workerData', () => {
    ocrService.extractText('/specific/path.png', { x: 10, y: 20, width: 100, height: 50 });
    expect(lastWorker.workerData).toEqual({
      imagePath: '/specific/path.png',
      coordinates: { x: 10, y: 20, width: 100, height: 50 },
    });
  });
});
