import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    globals: true,
    include: ['tests/unit/**/*.test.js'],
    restoreMocks: true,
    coverage: {
      provider: 'v8',
      include: [
        'src/sockets/InterviewTranscriptBuffer.js',
        'src/sockets/dataHandler.js',
        'src/services/ai.service.js',
        'src/services/screenshot-monitor.service.js',
        'src/services/image-processing.service.js',
        'src/services/ocr.service.js',
        'src/controllers/image.controller.js',
      ],
      reporter: ['text', 'lcov'],
    },
  },
});
