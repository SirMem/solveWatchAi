import { describe, it, expect, vi, beforeEach } from 'vitest';

vi.mock('../../../src/utils/logger.js', () => ({
  default: () => ({
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
    debug: vi.fn(),
  }),
}));

// Mock image-processing service entirely
vi.mock('../../../src/services/image-processing.service.js', () => ({
  default: {
    processImage: vi.fn(),
    getUseContextEnabled: vi.fn().mockReturnValue(false),
    getProcessedData: vi.fn().mockReturnValue([]),
  },
}));

// Mock the upload middleware so the controller can import without native binaries
vi.mock('../../../src/middleware/upload.middleware.js', () => ({
  upload: { single: vi.fn(() => vi.fn()) },
}));

// Mock fs for unlink
vi.mock('fs', async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    default: {
      ...actual.default,
      unlink: vi.fn((path, cb) => cb && cb(null)),
    },
    unlink: vi.fn((path, cb) => cb && cb(null)),
  };
});

import fs from 'fs';
const { default: imageProcessingService } = await import('../../../src/services/image-processing.service.js');
const { default: imageController } = await import('../../../src/controllers/image.controller.js');

function makeRes() {
  const res = {
    status: vi.fn(),
    json: vi.fn(),
  };
  res.status.mockReturnValue(res);
  return res;
}

function makeReq(overrides = {}) {
  return {
    file: {
      path: '/uploads/test.png',
      originalname: 'test.png',
      ...overrides.file,
    },
    ...overrides,
  };
}

describe('ImageController.uploadImage', () => {
  beforeEach(() => {
    vi.mocked(imageProcessingService.processImage).mockReset();
    vi.mocked(imageProcessingService.getUseContextEnabled).mockReturnValue(false);
    vi.mocked(fs.unlink).mockImplementation((path, cb) => cb && cb(null));
  });

  it('returns 400 when req.file is absent', async () => {
    const req = { file: undefined };
    const res = makeRes();
    await imageController.uploadImage(req, res);
    expect(res.status).toHaveBeenCalledWith(400);
    expect(res.json).toHaveBeenCalledWith({ success: false, error: 'No file uploaded' });
  });

  it('calls processImage and returns truncated success JSON', async () => {
    vi.mocked(imageProcessingService.processImage).mockResolvedValue({
      extractedText: 'x'.repeat(300),
      gptResponse: 'y'.repeat(300),
      usedContext: false,
    });
    const res = makeRes();
    await imageController.uploadImage(makeReq(), res);
    expect(res.json).toHaveBeenCalledWith(
      expect.objectContaining({
        success: true,
        filename: 'test.png',
        extractedText: expect.stringMatching(/\.\.\.$/),
        gptResponse: expect.stringMatching(/\.\.\.$/),
      })
    );
  });

  it('calls fs.unlink after successful processing', async () => {
    vi.mocked(imageProcessingService.processImage).mockResolvedValue({
      extractedText: 'text',
      gptResponse: 'response',
      usedContext: false,
    });
    const res = makeRes();
    await imageController.uploadImage(makeReq(), res);
    expect(fs.unlink).toHaveBeenCalledWith('/uploads/test.png', expect.any(Function));
  });

  it('returns 500 and still calls unlink when processImage fails', async () => {
    vi.mocked(imageProcessingService.processImage).mockRejectedValue(new Error('AI timeout'));
    const res = makeRes();
    await imageController.uploadImage(makeReq(), res);
    expect(res.status).toHaveBeenCalledWith(500);
    expect(res.json).toHaveBeenCalledWith({ success: false, error: 'AI timeout' });
    expect(fs.unlink).toHaveBeenCalledWith('/uploads/test.png', expect.any(Function));
  });

  it('passes useContext=true when getUseContextEnabled returns true', async () => {
    vi.mocked(imageProcessingService.getUseContextEnabled).mockReturnValue(true);
    vi.mocked(imageProcessingService.processImage).mockResolvedValue({
      extractedText: 'text',
      gptResponse: 'resp',
      usedContext: true,
    });
    const res = makeRes();
    await imageController.uploadImage(makeReq(), res);
    expect(imageProcessingService.processImage).toHaveBeenCalledWith(
      '/uploads/test.png',
      'test.png',
      true,
    );
  });
});
