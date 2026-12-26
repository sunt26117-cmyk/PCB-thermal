import { runPython } from './build-python.mjs';

runPython(['scripts/pack-thermal.py', ...process.argv.slice(2)]);
