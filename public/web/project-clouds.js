// Manual saves only. Keep the exact Float32 bytes (including NaN payloads)
// and the solver's sparse, little-endian electrical representation.
import { decodeElectricalMaps } from './electrical-utils.js';
import { localFieldMetadata } from './physics-utils.js';

const scalarKeys = ['J_A_mm2', 'drop_mV', 'copper_W'];
const invalid = () => { throw Error('工程云图损坏或格式不支持，请检查原文件'); };

function encode(bytes) {
  if (bytes.toBase64) return bytes.toBase64();
  let out = '';
  // Non-final chunks must be a multiple of three for Base64 concatenation.
  for (let off = 0; off < bytes.length; off += 24576)
    out += btoa(String.fromCharCode(...bytes.subarray(off, off + 24576)));
  return out;
}

function decode(text) {
  if (typeof text !== 'string') invalid();
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text, { lastChunkHandling: 'strict' });
  const raw = atob(text);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

async function compress(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
  const packed = new Uint8Array(await new Response(stream).arrayBuffer());
  return { bytes: bytes.byteLength, gzip: encode(packed) };
}

// Reject excessive expansion of untrusted project files, never truncate a save.
function budget() {
  let left = 512 * 1024 ** 2;
  return size => {
    if (!Number.isSafeInteger(size) || size < 0) invalid();
    if ((left -= size) < 0) throw Error('云图展开后超过安全内存预算，操作已取消，原工程未覆盖');
  };
}

async function expand(block, charge, expected) {
  if (!block || (expected != null && block.bytes !== expected)) invalid();
  charge(block.bytes);
  const stream = new Blob([decode(block.gzip)]).stream().pipeThrough(new DecompressionStream('gzip'));
  const reader = stream.getReader();
  const out = new Uint8Array(block.bytes);
  let offset = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    if (offset + value.length > out.length) { await reader.cancel(); invalid(); }
    out.set(value, offset);
    offset += value.length;
  }
  if (offset !== out.length) invalid();
  return out;
}

function maskInfo(shape, mask, keys, charge) {
  if (!Array.isArray(shape) || shape.length !== 3 ||
      !shape.every(n => Number.isSafeInteger(n) && n > 0) || shape[0] > 12) invalid();
  const pixels = shape[0] * shape[1] * shape[2];
  if (mask.length !== Math.ceil(pixels / 8) ||
      (pixels % 8 && mask.at(-1) >> (pixels % 8))) invalid();
  // Account for the decoded display maps as well as stored sparse data.
  charge(pixels * (1 + 4 * keys.length));
  let count = 0;
  for (let v of mask) for (; v; v &= v - 1) count++;
  return count;
}

async function packElectric(data, charge) {
  const keys = scalarKeys.filter(k => data?.fields?.[k] != null);
  if (!keys.length) return;
  const { mask_bits_le, ...network } = data.network;
  const mask = decode(mask_bits_le);
  charge(mask.length);
  const count = maskInfo(network.shape, mask, keys, charge);
  const maps = { network, mask: await compress(mask) };
  for (const key of keys) {
    const bytes = decode(data.fields[key]);
    if (bytes.length !== count * 4) invalid();
    charge(bytes.length);
    maps[key] = await compress(bytes);
  }
  return maps;
}

async function readElectric(maps, charge) {
  const mask = await expand(maps.mask, charge);
  const keys = scalarKeys.filter(k => maps[k] != null);
  if (!keys.length) invalid();
  const count = maskInfo(maps.network?.shape, mask, keys, charge);
  const fields = {};
  for (const key of keys) fields[key] = encode(await expand(maps[key], charge, count * 4));
  return { network: { ...maps.network, mask_bits_le: encode(mask) }, fields };
}

function checkTemperature(data, bytes) {
  if (!Number.isSafeInteger(bytes) || bytes <= 0 || bytes % 4) invalid();
  if (data?.window_fields_meta != null && !Array.isArray(data.window_fields_meta)) invalid();
  const windows = localFieldMetadata(data);
  if (data?.fields_meta == null && !windows.length) return;
  for (const meta of [data?.fields_meta, ...windows]) {
    if (!meta) invalid();
    const dims = [meta.moments, meta.cases, meta.layers, meta.ny, meta.nx];
    if (!dims.every(n => Number.isSafeInteger(n) && n > 0)) invalid();
    const offset = meta.offset_floats ?? 0;
    const end = offset + dims.reduce((a, b) => a * b, 1);
    if (!Number.isSafeInteger(offset) || offset < 0 || end > bytes / 4) invalid();
  }
}

async function packHybrid(hybrid, charge) {
  if (!hybrid) return;
  const bytes = new TextEncoder().encode(JSON.stringify(hybrid));
  charge(bytes.length);
  return compress(bytes);
}

async function readHybrid(block, charge) {
  const bytes = await expand(block, charge);
  return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
}

export async function packClouds(snapshot, result, runtime) {
  const charge = budget();
  // Capture one consistent input revision before the first asynchronous write.
  const hybrid = snapshot.savedSimulation?.data.auto_hybrid;
  if (hybrid) delete snapshot.savedSimulation.data.auto_hybrid;
  const project = structuredClone(snapshot);
  const heat = project.savedSimulation;
  const electric = project.savedElectrical;
  if (heat) {
    const t = result.fieldData;
    if (t?.byteLength) {
      checkTemperature(heat.data, t.byteLength);
      charge(t.byteLength);
      heat.temperatureGzip = await compress(new Uint8Array(t.buffer, t.byteOffset, t.byteLength));
    }
    heat.mapsGzip = await packElectric(result.data.electrical, charge);
    heat.hybridGzip = await packHybrid(hybrid, charge);
  }
  if (electric) {
    electric.mapsGzip = await packElectric(runtime.data, charge);
    electric.hybridGzip = await packHybrid(runtime.meshView?.data?.auto_hybrid, charge);
  }
  return project;
}

export async function unpackClouds(project) {
  const heat = project?.savedSimulation, electric = project?.savedElectrical;
  const charge = budget();
  const out = {};
  if (heat?.temperatureGzip) {
    if (heat.fieldDataB64 || !heat.data) invalid();
    checkTemperature(heat.data, heat.temperatureGzip.bytes);
    const bytes = await expand(heat.temperatureGzip, charge);
    out.temperature = new Float32Array(bytes.buffer);
  }
  if (heat?.hybridGzip) out.hybrid = await readHybrid(heat.hybridGzip, charge);
  if (electric?.hybridGzip) out.standaloneHybrid = await readHybrid(electric.hybridGzip, charge);
  if (heat?.mapsGzip) {
    out.coupled = await readElectric(heat.mapsGzip, charge);
    if (!heat.stale && !electric) out.coupledMaps = decodeElectricalMaps(out.coupled);
  }
  if (electric?.mapsGzip) {
    out.standalone = await readElectric(electric.mapsGzip, charge);
    if (!electric.stale) out.standaloneMaps = decodeElectricalMaps(out.standalone);
  }
  return out;
}
