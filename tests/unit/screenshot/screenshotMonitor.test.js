import { describe, it, expect, vi, beforeEach } from 'vitest';

// Mock constants so SCREENSHOTS_PATH is a real string, not null
vi.mock('../../../src/config/constants.js', () => ({
  CONFIG: {
    SCREENSHOTS_PATH: '/fake/screenshots',
    BLACKLISTED_FILES: ['.DS_Store'],
    PORT: 4000,
    FUNCTION_INTERVAL: 5000,
    UPLOAD_DIR: '/fake/uploads',
    MAX_FILE_SIZE: 10 * 1024 * 1024,
    ALLOWED_IMAGE_TYPES: /jpeg|jpg|png|gif|bmp|webp/,
    REFRESH_INTERVAL: 2000,
  },
}));

// Mock native addon first — must be before any import that pulls it in
vi.mock('osx-mouse', () => ({
  default: vi.fn(() => ({
    on: vi.fn().mockReturnThis(),
    removeListener: vi.fn(),
    destroy: vi.fn(),
    unref: vi.fn(),
  })),
}));

vi.mock('sharp', () => ({
  default: vi.fn(() => ({
    metadata: vi.fn().mockResolvedValue({ width: 2560, height: 1600 }),
    extract: vi.fn().mockReturnThis(),
    toFile: vi.fn().mockResolvedValue(undefined),
  })),
}));

vi.mock('systeminformation', () => ({
  default: {
    graphics: vi.fn().mockResolvedValue({
      displays: [{ currentResX: 1280, currentResY: 800 }],
    }),
  },
}));

vi.mock('../../../src/services/image-processing.service.js', () => ({
  default: {
    processImage: vi.fn().mockResolvedValue({
      success: true,
      extractedText: 'text',
      gptResponse: 'answer',
      usedContext: false,
    }),
    getUseContextEnabled: vi.fn().mockReturnValue(false),
    dataHandlers: [],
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

// Mock fs — used heavily in clearScreenshotsDirectory and processScreenshot
vi.mock('fs', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    default: {
      ...actual.default,
      existsSync: vi.fn().mockReturnValue(true),
      mkdirSync: vi.fn(),
      readdirSync: vi.fn().mockReturnValue([]),
      statSync: vi.fn().mockReturnValue({ isFile: () => true }),
      unlinkSync: vi.fn(),
      watch: vi.fn().mockReturnValue({ on: vi.fn(), close: vi.fn() }),
      promises: {
        access: vi.fn().mockResolvedValue(undefined),
      },
      constants: actual.constants || { F_OK: 0, R_OK: 4 },
      unlink: vi.fn((p, cb) => cb && cb(null)),
    },
    existsSync: vi.fn().mockReturnValue(true),
    mkdirSync: vi.fn(),
    readdirSync: vi.fn().mockReturnValue([]),
    statSync: vi.fn().mockReturnValue({ isFile: () => true }),
    unlinkSync: vi.fn(),
    watch: vi.fn().mockReturnValue({ on: vi.fn(), close: vi.fn() }),
    unlink: vi.fn((p, cb) => cb && cb(null)),
    constants: actual.constants || { F_OK: 0, R_OK: 4 },
    promises: {
      access: vi.fn().mockResolvedValue(undefined),
    },
  };
});

import fs from 'fs';
const { default: imageProcessingService } = await import('../../../src/services/image-processing.service.js');
const { default: monitor } = await import('../../../src/services/screenshot-monitor.service.js');

describe('ScreenshotMonitorService', () => {
  beforeEach(() => {
    // Reset mutable state on the singleton between tests
    monitor.blacklistedShots = ['.DS_Store'];
    monitor.processingFiles = new Set();
    vi.mocked(imageProcessingService.processImage).mockResolvedValue({
      success: true, extractedText: 'text', gptResponse: 'answer', usedContext: false,
    });
    vi.mocked(fs.existsSync).mockReturnValue(true);
    vi.mocked(fs.readdirSync).mockReturnValue([]);
    vi.mocked(fs.promises.access).mockResolvedValue(undefined);
  });

  describe('clearScreenshotsDirectory', () => {
    it('calls mkdirSync when directory does not exist', () => {
      vi.mocked(fs.existsSync).mockReturnValue(false);
      monitor.clearScreenshotsDirectory();
      expect(fs.mkdirSync).toHaveBeenCalledWith(expect.any(String), { recursive: true });
    });

    it('deletes non-blacklisted files and skips .DS_Store', () => {
      vi.mocked(fs.existsSync).mockReturnValue(true);
      vi.mocked(fs.readdirSync).mockReturnValue(['screen1.png', '.DS_Store']);
      vi.mocked(fs.statSync).mockReturnValue({ isFile: () => true });
      monitor.clearScreenshotsDirectory();
      expect(fs.unlinkSync).toHaveBeenCalledOnce();
      const calledPath = vi.mocked(fs.unlinkSync).mock.calls[0][0];
      expect(calledPath).toContain('screen1.png');
      expect(calledPath).not.toContain('.DS_Store');
    });
  });

  describe('processScreenshot', () => {
    it('skips files in blacklistedShots', async () => {
      monitor.blacklistedShots.push('already-listed.png');
      await monitor.processScreenshot('already-listed.png');
      expect(imageProcessingService.processImage).not.toHaveBeenCalled();
    });

    it('skips filenames containing _cropped_', async () => {
      await monitor.processScreenshot('screen_cropped_x10_y10_w100_h100.png');
      expect(imageProcessingService.processImage).not.toHaveBeenCalled();
    });

    it('skips if file already in processingFiles', async () => {
      monitor.processingFiles.add('duplicate.png');
      await monitor.processScreenshot('duplicate.png');
      expect(imageProcessingService.processImage).not.toHaveBeenCalled();
    });

    it('calls processImage after successful file access when no coordinates', async () => {
      // waitForCoordinates resolves null immediately via the 2s timeout being faked
      // We spy on waitForCoordinates to return null directly
      const waitSpy = vi.spyOn(monitor, 'waitForCoordinates').mockResolvedValue(null);
      vi.mocked(fs.promises.access).mockResolvedValue(undefined);

      await monitor.processScreenshot('new-shot.png');
      expect(imageProcessingService.processImage).toHaveBeenCalled();
      waitSpy.mockRestore();
    });

    it('removes filename from processingFiles after completion', async () => {
      const waitSpy = vi.spyOn(monitor, 'waitForCoordinates').mockResolvedValue(null);
      vi.mocked(fs.promises.access).mockResolvedValue(undefined);

      await monitor.processScreenshot('shot.png');
      expect(monitor.processingFiles.has('shot.png')).toBe(false);
      waitSpy.mockRestore();
    });

    it('skips processing when file is not accessible', async () => {
      vi.mocked(fs.promises.access).mockRejectedValue(new Error('ENOENT'));
      const waitSpy = vi.spyOn(monitor, 'waitForCoordinates').mockResolvedValue(null);

      await monitor.processScreenshot('missing.png');
      expect(imageProcessingService.processImage).not.toHaveBeenCalled();
      waitSpy.mockRestore();
    });
  });
});
