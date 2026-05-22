import { describe, it, expect, vi, beforeEach } from 'vitest';

// Mock telemetry to suppress console output from logEvent
vi.mock('../../../src/utils/telemetry.js', () => ({
  logEvent: vi.fn(),
  recordHistogram: vi.fn(),
  addCounter: vi.fn(),
  setGauge: vi.fn(),
  initTelemetry: vi.fn(),
  shutdownTelemetry: vi.fn(),
  startSystemMetricsSampler: vi.fn(),
}));

// Import AFTER mocks (mocks are hoisted by vitest)
const { default: InterviewTranscriptBuffer } = await import('../../../src/sockets/InterviewTranscriptBuffer.js');

describe('InterviewTranscriptBuffer', () => {
  let buf;

  beforeEach(() => {
    buf = new InterviewTranscriptBuffer();
  });

  describe('addUtterance', () => {
    it('returns unique u- prefixed IDs', () => {
      const id1 = buf.addUtterance('hello');
      const id2 = buf.addUtterance('world');
      expect(id1).toMatch(/^u-/);
      expect(id2).toMatch(/^u-/);
      expect(id1).not.toBe(id2);
    });

    it('getTranscriptContext joins utterances with newlines', () => {
      buf.addUtterance('a');
      buf.addUtterance('b');
      buf.addUtterance('c');
      expect(buf.getTranscriptContext()).toBe('a\nb\nc');
    });

    it('caps utterances at maxUtterances, dropping oldest', () => {
      const b = new InterviewTranscriptBuffer({ maxUtterances: 3 });
      b.addUtterance('one');
      b.addUtterance('two');
      b.addUtterance('three');
      b.addUtterance('four');
      b.addUtterance('five');
      const ctx = b.getTranscriptContext().split('\n');
      expect(ctx).toHaveLength(3);
      expect(ctx).not.toContain('one');
      expect(ctx).not.toContain('two');
      expect(ctx).toContain('five');
    });
  });

  describe('addQuestion / getMemoryContext', () => {
    it('returns empty string when no questions or utterances', () => {
      expect(buf.getMemoryContext()).toBe('');
    });

    it('questions within rawCount appear raw', () => {
      const b = new InterviewTranscriptBuffer({ rawCount: 2 });
      b.addQuestion('Tell me about binary trees');
      const ctx = b.getMemoryContext();
      expect(ctx).toContain('- Tell me about binary trees');
      expect(ctx).not.toContain('[prev]');
    });

    it('oldest question outside rawCount renders as [prev]', () => {
      const b = new InterviewTranscriptBuffer({ rawCount: 2 });
      b.addQuestion('First question');
      b.addQuestion('Second question');
      b.addQuestion('Third question');
      const ctx = b.getMemoryContext();
      // First question is outside rawCount window
      expect(ctx).toContain('[prev] First question');
      // Last two are raw
      expect(ctx).toContain('- Second question');
      expect(ctx).toContain('- Third question');
    });

    it('summarize fn fires async for question outside raw window', async () => {
      const summarizeFn = vi.fn().mockResolvedValue('short summary');
      const b = new InterviewTranscriptBuffer({ rawCount: 2 });
      b.setSummarizeFn(summarizeFn);
      b.addQuestion('Q1');
      b.addQuestion('Q2');
      b.addQuestion('Q3'); // Q1 now falls out of rawCount=2 window
      // Wait for microtask queue to flush
      await new Promise((r) => setTimeout(r, 10));
      expect(summarizeFn).toHaveBeenCalledOnce();
      expect(summarizeFn).toHaveBeenCalledWith('Q1');
    });

    it('summarize fn failure is swallowed silently', async () => {
      const summarizeFn = vi.fn().mockRejectedValue(new Error('ollama down'));
      const b = new InterviewTranscriptBuffer({ rawCount: 2 });
      b.setSummarizeFn(summarizeFn);
      b.addQuestion('Q1');
      b.addQuestion('Q2');
      b.addQuestion('Q3');
      await new Promise((r) => setTimeout(r, 10));
      // getMemoryContext should not throw
      expect(() => b.getMemoryContext()).not.toThrow();
    });
  });
});
