import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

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

vi.mock('../../../src/services/ai.service.js', () => ({
  default: {
    answerInterviewQuestion: vi.fn(),
    isQuestionByOllama: vi.fn().mockResolvedValue(true),
    summarizeQuestion: vi.fn().mockResolvedValue('summary'),
  },
}));

vi.mock('../../../src/services/image-processing.service.js', () => ({
  default: {
    processImage: vi.fn().mockResolvedValue({ success: true, extractedText: 'text', gptResponse: 'response', usedContext: false }),
    getUseContextEnabled: vi.fn().mockReturnValue(false),
    dataHandlers: [],
  },
}));

// fs is used by dataHandler for load_speaker_id — mock to avoid disk access
vi.mock('fs', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    default: {
      ...actual.default,
      readFileSync: vi.fn().mockReturnValue(''),
      writeFileSync: vi.fn(),
      existsSync: vi.fn().mockReturnValue(false),
    },
    readFileSync: vi.fn().mockReturnValue(''),
    writeFileSync: vi.fn(),
    existsSync: vi.fn().mockReturnValue(false),
  };
});

const { default: aiService } = await import('../../../src/services/ai.service.js');
const { default: DataHandler } = await import('../../../src/sockets/dataHandler.js');

// Helper: async generator from an array of chunks
async function* chunksGen(chunks) {
  for (const c of chunks) yield c;
}

function makeNamespace() {
  return { emit: vi.fn(), on: vi.fn(), sockets: new Map() };
}

function makeIo(ns) {
  return { of: vi.fn().mockReturnValue(ns) };
}

function makeSocket(id = 's1') {
  return { id, emit: vi.fn(), on: vi.fn() };
}

describe('DataHandler — STT events', () => {
  let ns, io, socket, handler;

  beforeEach(() => {
    vi.useFakeTimers();
    ns = makeNamespace();
    io = makeIo(ns);
    socket = makeSocket();
    handler = new DataHandler(io);
    // Override the namespace reference the handler set up
    handler.namespace = ns;
    vi.mocked(aiService.isQuestionByOllama).mockResolvedValue(true);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  describe('handleSttPartial', () => {
    it('emits stt_partial with committed and tentative to namespace', () => {
      handler.handleSttPartial({ committed: 'Hello', tentative: 'world' });
      expect(ns.emit).toHaveBeenCalledWith('stt_partial', { committed: 'Hello', tentative: 'world' });
    });

    it('is no-op when both committed and tentative are undefined', () => {
      handler.handleSttPartial({});
      expect(ns.emit).not.toHaveBeenCalled();
    });

    it('allows empty strings through (clear-strip signal)', () => {
      handler.handleSttPartial({ committed: '', tentative: '' });
      expect(ns.emit).toHaveBeenCalledWith('stt_partial', { committed: '', tentative: '' });
    });
  });

  describe('handleSttFinal', () => {
    it('returns early on empty text without calling AI', async () => {
      await handler.handleSttFinal(socket, { text: '   ' });
      expect(aiService.answerInterviewQuestion).not.toHaveBeenCalled();
      expect(aiService.isQuestionByOllama).not.toHaveBeenCalled();
    });

    it('emits interviewer_question and question_answer_started for clear question', async () => {
      vi.mocked(aiService.answerInterviewQuestion).mockImplementation(
        async function* () {
          yield { token: 'Q: What is closure?\nA: ', provider: 'openai', model: 'gpt-4o-mini' };
          yield { token: 'A function.', provider: 'openai', model: 'gpt-4o-mini' };
          yield { usage: { input_tokens: 5, output_tokens: 10 }, provider: 'openai', model: 'gpt-4o-mini' };
        }
      );

      await handler.handleSttFinal(socket, { text: 'What is closure?' });

      const emitCalls = ns.emit.mock.calls.map((c) => c[0]);
      expect(emitCalls).toContain('interviewer_question');
      expect(emitCalls).toContain('question_answer_started');
      expect(emitCalls).toContain('question_answer_complete');
    });

    it('runs Ollama gate for ambiguous text and discards if isQuestionByOllama returns false', async () => {
      vi.mocked(aiService.isQuestionByOllama).mockResolvedValue(false);
      await handler.handleSttFinal(socket, { text: 'Just checking something' });
      expect(aiService.answerInterviewQuestion).not.toHaveBeenCalled();
      expect(ns.emit).not.toHaveBeenCalledWith('interviewer_question', expect.anything());
    });

    it('emits question_answer_complete with error message when AI throws', async () => {
      vi.mocked(aiService.answerInterviewQuestion).mockImplementation(
        async function* () { throw new Error('AI down'); }
      );

      await handler.handleSttFinal(socket, { text: 'What is polymorphism?' });

      expect(ns.emit).toHaveBeenCalledWith(
        'question_answer_complete',
        expect.objectContaining({ response: 'Error generating answer.' })
      );
    });
  });

  describe('_streamInterviewAnswer', () => {
    it('extracts Q:/A: prefix and emits question_text_updated', async () => {
      vi.mocked(aiService.answerInterviewQuestion).mockImplementation(
        async function* () {
          yield { token: 'Q: What is a closure?\nA: ', provider: 'openai', model: 'gpt-4o-mini' };
          yield { token: 'A function that captures scope.', provider: 'openai', model: 'gpt-4o-mini' };
        }
      );

      const questionId = 'q-test-123';
      await handler._streamInterviewAnswer('What is a closure?', questionId, '', '');

      expect(ns.emit).toHaveBeenCalledWith(
        'question_text_updated',
        { questionId, questionText: 'What is a closure?' }
      );
    });

    it('emits question_answer_token for content after A: prefix', async () => {
      vi.mocked(aiService.answerInterviewQuestion).mockImplementation(
        async function* () {
          yield { token: 'Q: Question?\nA: Some answer.', provider: 'openai', model: 'gpt-4o-mini' };
        }
      );

      await handler._streamInterviewAnswer('Question?', 'q-1', '', '');

      expect(ns.emit).toHaveBeenCalledWith(
        'question_answer_token',
        expect.objectContaining({ token: 'Some answer.', questionId: 'q-1' })
      );
    });

    it('emits raw buffer as token when Q:/A: prefix never appears', async () => {
      vi.mocked(aiService.answerInterviewQuestion).mockImplementation(
        async function* () {
          yield { token: 'No prefix format here.', provider: 'openai', model: 'gpt-4o-mini' };
        }
      );

      await handler._streamInterviewAnswer('plain question', 'q-2', '', '');

      expect(ns.emit).toHaveBeenCalledWith(
        'question_answer_token',
        expect.objectContaining({ token: 'No prefix format here.' })
      );
    });
  });
});
