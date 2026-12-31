import test from 'node:test';
import assert from 'node:assert/strict';
import { copperPath, copperTextureSize, paintCopper } from './copper-artwork.js';

test('valid rings are cached, malformed layers fall back and texture allocation fits the stack', () => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'Path2D');
  class Path {
    points: number[][] = [];
    moveTo(x: number, y: number) { this.points.push([x,y]); }
    lineTo(x: number, y: number) { this.points.push([x,y]); }
    closePath() { this.points.push([]); }
  }
  Object.defineProperty(globalThis, 'Path2D', { value: Path, configurable: true });
  try {
    const xy = Buffer.alloc(24);
    [1, 2, 3, 4, 0, 0].forEach((v, i) => xy.writeFloatLE(v, 4*i));
    const entry = { rings: [3], xy: xy.toString('base64') };
    const p = copperPath(entry);
    assert.deepEqual(p.points, [[1,2], [3,4], [0,0], []]);
    assert.equal(copperPath(entry), p);
    assert.equal(copperPath({ rings: [4], xy: entry.xy }), null);
    assert.equal(copperPath({ rings: [3], xy: '!!!!!!!!' }), null);
    assert.ok(copperPath({ rings: [], xy: '' }));
    const calls: unknown[] = [];
    const ctx = { save(){}, restore(){}, translate(x:number,y:number){ calls.push([x,y]); },
      scale(x:number,y:number){ calls.push([x,y]); }, fill(path:Path,rule:string){ calls.push([path,rule]); } };
    paintCopper(ctx, p, 5, 7, 4, -4, 'gold');
    assert.deepEqual(calls, [[5,7], [4,-4], [p, 'evenodd']]);
    for (const [w, h, layers, device] of [[1,500,12,4096], [100,100,4,4096], [4,2,1,2048]]) {
      const [nx, ny] = copperTextureSize(w,h,layers,device);
      assert.ok(nx >= 1 && ny >= 1 && nx <= device && ny <= device);
      assert.ok(nx * ny * layers <= 12 * 1024 * 1024);
    }
  } finally {
    if (prior) Object.defineProperty(globalThis, 'Path2D', prior);
    else Reflect.deleteProperty(globalThis, 'Path2D');
  }
});
