import { describe, it, expect, vi, beforeEach } from 'vitest';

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

vi.mock('../../../src/services/ocr.service.js', () => ({
  default: { extractText: vi.fn() },
}));

vi.mock('../../../src/services/ai.service.js', () => ({
  default: {
    askGpt: vi.fn(),
    askGptWithContext: vi.fn(),
  },
  aiCostUSD: vi.fn().mockReturnValue(0),
}));

vi.mock('dotenv', () => ({ default: { config: vi.fn() }, config: vi.fn() }));

const { default: ocrService } = await import('../../../src/services/ocr.service.js');
const { default: aiService } = await import('../../../src/services/ai.service.js');
const { default: imageProcessingService } = await import('../../../src/services/image-processing.service.js');

const GOOD_AI_RESPONSE = {
  message: { content: 'AI answer here' },
  provider: 'openai',
  model: 'gpt-4o-mini',
  usage: { input_tokens: 10, output_tokens: 20 },
};

function makeHandler() {
  return {
    emitScreenshotCaptured: vi.fn(),
    emitOCRStarted: vi.fn(),
    emitOCRComplete: vi.fn(),
    emitAIStarted: vi.fn(),
    emitAIComplete: vi.fn(),
    emitProcessingError: vi.fn(),
    storeMessageData: vi.fn(),
    namespace: { sockets: new Map() },
  };
}

describe('ImageProcessingService.processImage', () => {
  let handler;

  beforeEach(() => {
    handler = makeHandler();
    imageProcessingService.setDataHandlers([handler]);
    imageProcessingService.lastResponse = null;
    imageProcessingService.useContextEnabled = false;
    imageProcessingService.processedData = [];
    vi.mocked(ocrService.extractText).mockResolvedValue('extracted text from image');
    vi.mocked(aiService.askGpt).mockResolvedValue(GOOD_AI_RESPONSE);
    vi.mocked(aiService.askGptWithContext).mockResolvedValue(GOOD_AI_RESPONSE);
  });

  it('calls ocrService then aiService in sequence and returns success', async () => {
    const result = await imageProcessingService.processImage('/img.png', 'img.png', false);
    expect(ocrService.extractText).toHaveBeenCalledWith('/img.png', null);
    expect(aiService.askGpt).toHaveBeenCalled();
    expect(result.success).toBe(true);
    expect(result.extractedText).toBe('extracted text from image');
  });

  it('calls askGptWithContext when useContext=true and lastResponse is set', async () => {
    imageProcessingService.lastResponse = 'previous answer';
    await imageProcessingService.processImage('/img.png', 'img.png', true);
    expect(aiService.askGptWithContext).toHaveBeenCalled();
    expect(aiService.askGpt).not.toHaveBeenCalled();
  });

  it('uses askGpt (not context) when lastResponse is null even if useContext=true', async () => {
    imageProcessingService.lastResponse = null;
    await imageProcessingService.processImage('/img.png', 'img.png', true);
    expect(aiService.askGpt).toHaveBeenCalled();
    expect(aiService.askGptWithContext).not.toHaveBeenCalled();
  });

  it('emits all pipeline events to each handler', async () => {
    const h2 = makeHandler();
    imageProcessingService.setDataHandlers([handler, h2]);
    await imageProcessingService.processImage('/img.png', 'img.png', false);

    for (const h of [handler, h2]) {
      expect(h.emitScreenshotCaptured).toHaveBeenCalled();
      expect(h.emitOCRStarted).toHaveBeenCalled();
      expect(h.emitOCRComplete).toHaveBeenCalled();
      expect(h.emitAIStarted).toHaveBeenCalled();
      expect(h.emitAIComplete).toHaveBeenCalled();
      expect(h.storeMessageData).toHaveBeenCalledWith(
        expect.stringMatching(/^msg-/),
        'extracted text from image',
        'AI answer here',
        'system',
        null,
      );
    }
  });

  it('propagates OCR error and calls emitProcessingError on handlers', async () => {
    vi.mocked(ocrService.extractText).mockRejectedValue(new Error('OCR crashed'));
    await expect(
      imageProcessingService.processImage('/img.png', 'img.png', false)
    ).rejects.toThrow('OCR crashed');
    expect(handler.emitProcessingError).toHaveBeenCalled();
  });

  it('addProcessedData caps at 100 items', () => {
    for (let i = 0; i < 105; i++) {
      imageProcessingService.addProcessedData({ filename: `f${i}.png` });
    }
    expect(imageProcessingService.processedData.length).toBe(100);
  });
});
