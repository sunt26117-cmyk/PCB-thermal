import { spawnSync } from 'node:child_process';

export function runPython(args, options = {}) {
  const commands = process.env.PCB_THERMAL_PYTHON
    ? [[process.env.PCB_THERMAL_PYTHON]]
    : process.platform === 'win32' ? [['python'], ['py', '-3']] : [['python3'], ['python']];
  for (const [command, ...flags] of commands) {
    const probe = spawnSync(command, [...flags, '-c', 'import sys; sys.exit(0)'], { stdio: 'ignore' });
    if (probe.status !== 0) continue;
    const run = spawnSync(command, [...flags, ...args], { stdio: 'inherit', ...options });
    if (run.error) throw run.error;
    if (run.status !== 0) throw Error(`Python build failed (${run.status ?? run.signal})`);
    return;
  }
  throw Error('Python 3 was not found. Set PCB_THERMAL_PYTHON to the Python executable.');
}
