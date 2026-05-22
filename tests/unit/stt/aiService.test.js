import { describe, it, expect, vi, beforeEach, afterAll } from 'vitest';

// Suppress all console output from logger / telemetry
vi.mock('../../../src/utils/telemetry.js', () => ({
  logEvent: vi.fn(),
  recordHistogram: vi.fn(),
  addCounter: vi.fn(),
  setGauge: vi.fn(),
  initTelemetry: vi.fn(),
  shutdownTelemetry: vi.fn(),
  startSystemMetricsSampler: vi.fn(),
}));

vi.mock('../../../src/utils/logger.js', () => ({
  default: () => ({
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
    debug: vi.fn(),
  }),
}));

const { default: aiService } = await import('../../../src/services/ai.service.js');

// Helper to build a clean config for tests
function makeConfig(overrides = {}) {
  return {
    keys: { openai: '', grok: '', gemini: '', claude: '', ...overrides.keys },
    order: ['openai', 'grok', 'gemini', 'claude'],
    enabled: [],
    models: {
      openai: 'gpt-4o-mini',
      grok: 'llama-3.3-70b-versatile',
      gemini: 'gemini-2.5-flash',
      claude: 'claude-sonnet-4-5',
    },
    ollama_model: 'llama3.2:1b',
    ollama_enabled: true,
    answer_mode: 'auto',
    interview_role: '',
    ...overrides,
  };
}

describe('AIService', () => {
  beforeEach(() => {
    aiService.failedProviders.clear();
    aiService.config = makeConfig();
  });

  describe('getAvailableProviders', () => {
    it('includes only providers with non-empty API keys', () => {
      aiService.config = makeConfig({ keys: { openai: 'sk-abc', grok: '', gemini: '', claude: '' } });
      const providers = aiService.getAvailableProviders();
      expect(providers).toContain('openai');
      expect(providers).not.toContain('grok');
      expect(providers).not.toContain('gemini');
      expect(providers).not.toContain('claude');
    });

    it('always appends ollama as final fallback when ollama_enabled', () => {
      aiService.config = makeConfig({ keys: { openai: '', grok: '', gemini: '', claude: '' } });
      const providers = aiService.getAvailableProviders();
      expect(providers).toContain('ollama');
    });

    it('excludes ollama when ollama_enabled is false', () => {
      aiService.config = makeConfig({ ollama_enabled: false });
      const providers = aiService.getAvailableProviders();
      expect(providers).not.toContain('ollama');
    });

    it('excludes provider still in exponential backoff', () => {
      aiService.config = makeConfig({ keys: { openai: 'sk-abc', grok: '', gemini: '', claude: '' } });
      aiService.markProviderAsFailed('openai');
      const providers = aiService.getAvailableProviders();
      expect(providers).not.toContain('openai');
    });
  });

  describe('markProviderAsFailed / markProviderAsSuccess', () => {
    it('increments failure count on each call', () => {
      aiService.markProviderAsFailed('grok');
      aiService.markProviderAsFailed('grok');
      expect(aiService.failedProviders.get('grok').failures).toBe(2);
    });

    it('markProviderAsSuccess removes provider from failed list', () => {
      aiService.markProviderAsFailed('grok');
      aiService.markProviderAsSuccess('grok');
      expect(aiService.failedProviders.has('grok')).toBe(false);
    });
  });

  describe('callAIWithFallback', () => {
    it('tries next provider when first provider throws', async () => {
      aiService.config = makeConfig({
        keys: { openai: 'sk-test', grok: 'gsk-test', gemini: '', claude: '' },
      });
      const callOpenAI = vi.spyOn(aiService, 'callOpenAI').mockRejectedValue(new Error('503'));
      const callGrok = vi.spyOn(aiService, 'callGrok').mockResolvedValue({
        text: 'answer from grok', model: 'llama', usage: { input_tokens: 10, output_tokens: 20 },
      });

      const result = await aiService.callAIWithFallback([{ role: 'user', content: 'hi' }]);
      expect(callOpenAI).toHaveBeenCalled();
      expect(callGrok).toHaveBeenCalled();
      expect(result.provider).toBe('grok');
      expect(result.message.content).toBe('answer from grok');
    });

    it('throws when all providers fail', async () => {
      aiService.config = makeConfig({ keys: { openai: 'sk-test', grok: '', gemini: '', claude: '' }, ollama_enabled: false });
      vi.spyOn(aiService, 'callOpenAI').mockRejectedValue(new Error('500 error'));

      await expect(
        aiService.callAIWithFallback([{ role: 'user', content: 'hi' }])
      ).rejects.toThrow('All AI providers failed');
    });
  });

  describe('isQuestionByOllama', () => {
    it('returns true when Ollama responds with is_question: true', async () => {
      vi.spyOn(aiService, '_callOllamaClassifier').mockResolvedValue('{"is_question": true}');
      const result = await aiService.isQuestionByOllama('What is polymorphism?');
      expect(result).toBe(true);
    });

    it('returns false when Ollama responds with is_question: false', async () => {
      vi.spyOn(aiService, '_callOllamaClassifier').mockResolvedValue('{"is_question": false}');
      const result = await aiService.isQuestionByOllama('Just checking');
      expect(result).toBe(false);
    });

    it('returns true (fail-open) when Ollama response is malformed JSON', async () => {
      vi.spyOn(aiService, '_callOllamaClassifier').mockResolvedValue('not json at all');
      const result = await aiService.isQuestionByOllama('some text');
      expect(result).toBe(true);
    });

    it('returns true (fail-open) when _callOllamaClassifier throws', async () => {
      vi.spyOn(aiService, '_callOllamaClassifier').mockRejectedValue(new Error('ECONNREFUSED'));
      const result = await aiService.isQuestionByOllama('some text');
      expect(result).toBe(true);
    });
  });
});
