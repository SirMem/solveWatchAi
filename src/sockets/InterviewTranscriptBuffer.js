import { logEvent as _logEvent } from '../utils/telemetry.js';
const logMemory = (event, fields = {}) => _logEvent(event, 'INFO', { kind: 'memory', ...fields });

/**
 * Rolling buffer of recent utterances and question history for AI context.
 * Stores last rawCount questions verbatim; older ones are async-summarized to 1 line.
 */
class InterviewTranscriptBuffer {
  constructor({ maxUtterances = 30, maxQuestions = 8, rawCount = 2 } = {}) {
    this._utterances = [];
    this.maxUtterances = maxUtterances;

    // Question history: [{ text, summary: null|string, summarizing: false }]
    // Last rawCount entries are always sent raw. Older entries are summarized to 1 line.
    this._questions    = [];
    this._maxQuestions = maxQuestions;
    this._rawCount     = rawCount;
    this._summarizeFn  = null; // (text: string) => Promise<string>
  }

  setSummarizeFn(summarizeFn) {
    this._summarizeFn = summarizeFn;
  }

  addQuestion(text) {
    const entry = { text, summary: null, summarizing: false };
    this._questions.push(entry);

    logMemory('question_added', { question: text, total: this._questions.length });

    // The entry that just fell out of the raw window needs summarizing
    const summarizeIdx = this._questions.length - this._rawCount - 1;
    if (summarizeIdx >= 0) {
      const target = this._questions[summarizeIdx];
      if (!target.summary && !target.summarizing) {
        this._summarizeQuestionAsync(target);
      }
    }

    // Drop oldest when over cap
    if (this._questions.length > this._maxQuestions) {
      this._questions.shift();
    }
  }

  async _summarizeQuestionAsync(entry) {
    if (!this._summarizeFn || entry.summarizing || entry.summary) return;
    entry.summarizing = true;
    const startedAt = Date.now();
    try {
      const summary = await this._summarizeFn(entry.text);
      if (summary && summary.trim()) {
        entry.summary = summary.trim();
        logMemory('question_summarized', {
          duration_ms: Date.now() - startedAt,
          summary: entry.summary,
        });
      }
    } catch (err) {
      logMemory('question_summarize_error', {
        duration_ms: Date.now() - startedAt,
        error: err?.message || String(err),
      });
    } finally {
      entry.summarizing = false;
    }
  }

  /**
   * Build context string injected into every AI prompt.
   * Last rawCount questions sent verbatim; older ones sent as 1-line summary.
   */
  getMemoryContext() {
    const sections = [];

    if (this._questions.length > 0) {
      const lines = this._questions.map((q, i) => {
        const isRaw = i >= this._questions.length - this._rawCount;
        if (isRaw) return `- ${q.text}`;
        return `- [prev] ${q.summary || q.text}`;
      });
      sections.push(`## Previous Questions\n${lines.join('\n')}`);
    }

    if (this._utterances.length > 0) {
      const lines = this._utterances.map((u) => `- ${u.text}`).join('\n');
      sections.push(`## Recent Transcript (last ${this._utterances.length})\n${lines}`);
    }

    const out = sections.join('\n\n');
    logMemory('context_built', {
      questions: this._questions.length,
      utterances: this._utterances.length,
      chars: out.length,
    });
    return out;
  }

  addUtterance(text) {
    const id = `u-${Date.now()}-${Math.random().toString(36).substr(2, 5)}`;
    this._utterances.push({ id, text, timestamp: Date.now() });
    if (this._utterances.length > this.maxUtterances) {
      this._utterances.shift();
    }
    return id;
  }

  getTranscriptContext() {
    return this._utterances.map((u) => u.text).join('\n');
  }
}

export default InterviewTranscriptBuffer;
