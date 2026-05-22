import http from 'http';
import { Server } from 'socket.io';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import app from './app.js';
import screenshotMonitorService from './services/screenshot-monitor.service.js';
import DataHandler from './sockets/dataHandler.js';
import imageProcessingService from './services/image-processing.service.js';
import { CONFIG, getLocalIP } from './config/constants.js';
import logger from './utils/logger.js';
import { logEvent } from './utils/telemetry.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

dotenv.config({ path: path.join(__dirname, '..', '.env') });

const log = logger('Server');

try {
  screenshotMonitorService.start();
  log.debug('Screenshot monitoring service started');
} catch (error) {
  log.error('Failed to start screenshot monitoring service', error);
}

const httpServer = http.createServer(app);

const io = new Server(httpServer, {
  cors: {
    origin: '*',
    methods: ['GET', 'POST'],
    credentials: true,
  },
  transports: ['websocket'],
  allowEIO3: true,
});

const dataHandler = new DataHandler(io);
imageProcessingService.setDataHandlers([dataHandler]);

const _serverStartTime = Date.now();

httpServer.listen(CONFIG.PORT, '0.0.0.0', () => {
  const localIP = getLocalIP();
  const divider = '═'.repeat(55);
  log.info(divider);
  log.info('SolveWatch AI — Server started');
  log.info(`Settings:      http://localhost:${CONFIG.PORT}/settings`);
  log.info(`API:           http://localhost:${CONFIG.PORT}`);
  log.info(`WebSocket:     ws://localhost:${CONFIG.PORT}/data-updates`);
  log.info(divider);
  logEvent('server_start', 'INFO', { port: CONFIG.PORT, pid: process.pid });
});

const gracefulShutdown = () => {
  log.info('Shutting down...');
  screenshotMonitorService.stop && screenshotMonitorService.stop();
  logEvent('server_stop', 'INFO', {
    uptime_seconds: Math.round((Date.now() - _serverStartTime) / 1000),
  });
  if (httpServer) {
    httpServer.close(() => {
      log.info('Server closed');
      process.exit(0);
    });
  }
  setTimeout(() => {
    log.warn('Force exit');
    process.exit(1);
  }, 5000);
};

process.on('SIGINT', gracefulShutdown);
process.on('SIGTERM', gracefulShutdown);
