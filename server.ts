import express from 'express';
import type { Express, Request, Response } from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PUBLIC_DIR = path.join(__dirname, 'public');
const LOCAL_RUNTIME = process.env.PCB_THERMAL_PYODIDE_DIR;
const THREE_BUILD_DIR = path.join(__dirname, 'node_modules', 'three', 'build');
const THREE_ADDONS_DIR = path.join(__dirname, 'node_modules', 'three', 'examples', 'jsm');

export function createApp(): Express {
  const app = express();

  app.get('/health', (_req: Request, res: Response) => {
    res.json({ ok: true, service: 'bldc-pcb-thermal', version: '1.0.0' });
  });

  // Web mode always responds { native: false } so bridge.js falls back cleanly without a 404 console error
  app.get('/api/native-info', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json({ native: false });
  });

  if (LOCAL_RUNTIME) {
    app.use('/runtime/pyodide', express.static(path.resolve(LOCAL_RUNTIME)));
  }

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

  // Download native 64-bit Windows Desktop & PyInstaller EXE build kit
  app.get('/download/BLDC_PCB_Thermal_Windows_EXE_Kit.zip', (_req: Request, res: Response) => {
    const filePath = path.join(PUBLIC_DIR, 'BLDC_PCB_Thermal_Windows_EXE_Kit.zip');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader(
      'Content-Disposition',
      'attachment; filename="BLDC_PCB_Thermal_Windows_EXE_Kit.zip"'
    );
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
