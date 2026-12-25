import express from 'express';
import type { Express, Request, Response } from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PUBLIC_DIR = path.join(__dirname, 'public');
const THREE_BUILD_DIR = path.join(__dirname, 'node_modules', 'three', 'build');
const THREE_ADDONS_DIR = path.join(__dirname, 'node_modules', 'three', 'examples', 'jsm');

export function createApp(): Express {
  const app = express();

  app.get('/health', (_req: Request, res: Response) => {
    res.json({ ok: true, service: 'bldc-pcb-thermal', version: '1.0.0' });
  });

  // Serve Three.js and addons 100% locally (zero external CDN dependency)
  app.use('/vendor/three/addons', express.static(THREE_ADDONS_DIR));
  app.use('/vendor/three', express.static(THREE_BUILD_DIR));

  // Download self-contained standalone single-file HTML bundle
  app.get('/download/BLDC_PCB_Thermal_v1.0.html', (_req: Request, res: Response) => {
    const filePath = path.join(PUBLIC_DIR, 'BLDC_PCB_Thermal_v1.0.html');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Content-Type', 'text/html; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="BLDC_PCB_Thermal_v1.0.html"');
    res.sendFile(filePath);
  });

  app.use(
    express.static(PUBLIC_DIR, {
      setHeaders: (res, filePath) => {
        if (filePath.endsWith('.html') || filePath.endsWith('.js') || filePath.endsWith('.css')) {
          res.setHeader('Cache-Control', 'no-cache');
        }
      },
    })
  );

  app.get('/', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-cache');
    res.sendFile(path.join(PUBLIC_DIR, 'index.html'));
  });

  return app;
}

const isMain =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(__filename);

if (isMain) {
  const port = Number(process.env.PORT) || 3000;
  const host = '0.0.0.0';
  const app = createApp();
  app.listen(port, host, () => {
    console.log(`PCB Thermal CAE server listening on http://${host}:${port}`);
  });
}
