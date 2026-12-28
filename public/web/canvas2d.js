// Interactive 2D PCB CAD & Lossless Multi-Layer Thermal Map Renderer
// Never clears simulation results on layer switch; samples raw Float32Array on click/hover.

import {
  localFieldMetadata,
  buildColormapLUT,
  computeFieldBounds,
  computeFocusViewForPoint,
  computeZoomAtCursor,
  extractFieldSlice,
  sampleActiveThermalAtMM,
} from './physics-utils.js';
import { nearbyVias } from './via-inspector.js';
import { drawThermalMesh } from './thermal-mesh.js';
import { activeNetwork, refinementRegion, sampleElectricalAtMM } from './electrical-utils.js';

export class PCBEditor2D {
  constructor(
    canvas,
    { onSelect, onSelectComponent, onAddRect, onMoveRect, onPickTemp, onViaPick, onHover, onElectricalAction }
  ) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onSelect = onSelect;
    this.onSelectComponent = onSelectComponent;
    this.onAddRect = onAddRect;
    this.onMoveRect = onMoveRect;
    this.onPickTemp = onPickTemp;
    this.onViaPick = onViaPick;
    this.onHover = onHover;
    this.onElectricalAction = onElectricalAction;

    this.stateRef = null;
    this.dragState = null;
    this.spaceHeld = false;
    this.focusAnimId = 0;
    this.pulseAnimId = 0;
    this.highlightPulseUntil = 0;
    this.focusedOverlay = null;
    this.lutCache = { name: '', lut: null };
    this.heatOffscreen = document.createElement('canvas');
    this.subHeatOffscreen = document.createElement('canvas');
    this.copperOffscreen = document.createElement('canvas');
    this.elFieldOffscreen = document.createElement('canvas');
    this.elMaskOffscreen = document.createElement('canvas');
    this.lastTransform = { scale: 1, ox: 0, oy: 0, w: 100, h: 72, cssW: 640, cssH: 420 };

    this._bindEvents();
    this.resizeObserver = new ResizeObserver(() => this.render());
    this.resizeObserver.observe(canvas.parentElement || canvas);
  }

  _getLUT(name) {
    if (this.lutCache.name !== name || !this.lutCache.lut) {
      this.lutCache = { name, lut: buildColormapLUT(name) };
    }
    return this.lutCache.lut;
  }

  screenToPCB(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const { scale, ox, oy, h } = this.lastTransform;
    const xMm = (sx - ox) / scale;
    const yMm = h - (sy - oy) / scale;
    return [xMm, yMm];
  }

  pcbToScreen(xMm, yMm) {
    const { scale, ox, oy, h } = this.lastTransform;
    return [ox + xMm * scale, oy + (h - yMm) * scale];
  }

  _hitTest(xMm, yMm) {
    const st = this.stateRef;
    if (!st) return null;
    const p = st.project;
    const layer = (st.view.activeLayer ?? 0) + 1;

    // Check probes first (smaller targets), then sources, then pads
    for (let i = p.probes.length - 1; i >= 0; i--) {
      const [, l, x, y, a, c] = p.probes[i];
      if (l !== layer) continue;
      if (Math.abs(xMm - x) <= Math.max(a / 2, 1.8) && Math.abs(yMm - y) <= Math.max(c / 2, 1.8)) {
        return { kind: 'probe', index: i };
      }
    }
    for (let i = p.sources.length - 1; i >= 0; i--) {
      const [, l, x, y, a, c] = p.sources[i];
      if (l !== layer) continue;
      if (Math.abs(xMm - x) <= a / 2 && Math.abs(yMm - y) <= c / 2) {
        return { kind: 'source', index: i };
      }
    }
    for (let i = p.pads.length - 1; i >= 0; i--) {
      const [l, x, y, a, c] = p.pads[i];
      if (l !== layer) continue;
      if (Math.abs(xMm - x) <= a / 2 && Math.abs(yMm - y) <= c / 2) {
        return { kind: 'pad', index: i };
      }
    }
    return null;
  }

  _hitTestComponent(xMm, yMm) {
    const st = this.stateRef;
    if (!st || st.view.showSilkscreen === false) return null;
    const comps = st.board?.components || [];
    if (!comps.length) return null;
    const activeL1 = (st.view.activeLayer ?? 0) + 1;
    let best = null;
    let bestArea = Infinity;
    for (const comp of comps) {
      if (comp.layer !== activeL1) continue;
      const hw = Math.max(comp.w / 2, 1.0);
      const hh = Math.max(comp.h / 2, 1.0);
      if (Math.abs(xMm - comp.x) <= hw && Math.abs(yMm - comp.y) <= hh) {
        const area = comp.w * comp.h;
        if (area < bestArea) {
          bestArea = area;
          best = comp;
        }
      }
    }
    return best;
  }

  _cancelFocusAnim() {
    if (this.focusAnimId) {
      cancelAnimationFrame(this.focusAnimId);
      this.focusAnimId = 0;
    }
  }

  _updateCursor() {
    if (this.dragState && (this.dragState.type === 'pan' || (this.dragState.type === 'pan-or-click' && this.dragState.panned))) {
      this.canvas.style.cursor = 'grabbing';
      return;
    }
    if (this.spaceHeld) {
      this.canvas.style.cursor = 'grab';
      return;
    }
    const tool = this.stateRef?.view?.tool2d || 'select';
    if (
      tool === 'source' ||
      tool === 'probe' ||
      tool === 'pad' ||
      tool === 'inspect' ||
      tool === 'el_pick' ||
      tool === 'el_in' ||
      tool === 'el_out' ||
      tool === 'el_region' ||
      tool === 'el_rect'
    ) {
      this.canvas.style.cursor = 'crosshair';
    } else {
      this.canvas.style.cursor = 'default';
    }
  }

  _findNearestVia(xMm, yMm, maxDistMm = 1.6) {
    const vias = this.stateRef?.board?.vias || this.stateRef?.project?.vias || [];
    let bestIdx = -1;
    let bestDist = maxDistMm;
    for (let i = 0; i < vias.length; i++) {
      const v = vias[i];
      const d = Math.hypot(v[0] - xMm, v[1] - yMm);
      if (d <= bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) return null;
    return { via_index: bestIdx, x_mm: vias[bestIdx][0], y_mm: vias[bestIdx][1], d_mm: vias[bestIdx][2] ?? 0.4 };
  }

  /**
   * Smoothly center & zoom the 2D canvas onto a PCB point or component outline
   * with a brief animated highlight pulse.
   */
  focusOnPoint(xMm, yMm, targetW = 6, targetH = 6, { animate = true, overlay = null, minZoom = 1 } = {}) {
    const st = this.stateRef;
    if (!st) return;
    this._cancelFocusAnim();
    const w = st.board?.w || st.project.w || 100;
    const h = st.board?.h || st.project.h || 72;
    const parent = this.canvas.parentElement;
    const cssW = Math.max(100, parent ? parent.clientWidth : this.lastTransform.cssW || 640);
    const cssH = Math.max(100, parent ? parent.clientHeight : this.lastTransform.cssH || 420);

    const target = computeFocusViewForPoint({
      cssW,
      cssH,
      boardW: w,
      boardH: h,
      pad: 28,
      targetX: xMm,
      targetY: yMm,
      targetW,
      targetH,
      currentZoom: Math.max(minZoom, st.view.zoom2d || 1),
      maxZoom: 20.0,
    });

    this.focusedOverlay = overlay;
    this.highlightPulseUntil = performance.now() + 1800;

    if (!animate) {
      st.view.zoom2d = target.zoom;
      st.view.pan2d = target.pan;
      this.render();
      this._kickPulseLoop();
      return;
    }

    const startZoom = st.view.zoom2d || 1;
    const startPan = [...(st.view.pan2d || [0, 0])];
    const t0 = performance.now();
    const dur = 240;

    const tick = (now) => {
      const u = Math.min(1, (now - t0) / dur);
      const ease = 1 - Math.pow(1 - u, 3);
      st.view.zoom2d = startZoom + (target.zoom - startZoom) * ease;
      st.view.pan2d = [
        startPan[0] + (target.pan[0] - startPan[0]) * ease,
        startPan[1] + (target.pan[1] - startPan[1]) * ease,
      ];
      this.render();
      if (u < 1) {
        this.focusAnimId = requestAnimationFrame(tick);
      } else {
        this.focusAnimId = 0;
        this._kickPulseLoop();
      }
    };
    this.focusAnimId = requestAnimationFrame(tick);
  }

  _kickPulseLoop() {
    if (this.pulseAnimId) return;
    const step = (now) => {
      const hasTarget = Boolean(
        this.stateRef?.view?.selectedComponentRef ||
          this.stateRef?.view?.selectedItem ||
          this.focusedOverlay
      );
      if (now < this.highlightPulseUntil && hasTarget) {
        this.render();
        this.pulseAnimId = requestAnimationFrame(step);
      } else {
        this.pulseAnimId = 0;
        this.focusedOverlay = null;
        this.render();
      }
    };
    this.pulseAnimId = requestAnimationFrame(step);
  }

  _drawPillLabel(ctx, text, x, y, { bg = 'rgba(15, 23, 42, 0.84)', fg = '#f8fafc', border = null, font = '600 10.5px "JetBrains Mono", "Consolas", monospace' } = {}) {
    ctx.save();
    ctx.font = font;
    const padX = 4;
    const h = 15;
    const tw = ctx.measureText(text).width;
    const bx = x;
    const by = y - h + 3;
    ctx.fillStyle = bg;
    ctx.fillRect(bx, by, tw + padX * 2, h);
    if (border) {
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.strokeRect(bx, by, tw + padX * 2, h);
    }
    ctx.fillStyle = fg;
    ctx.fillText(text, bx + padX, y);
    ctx.restore();
  }

  _bindEvents() {
    // Suppress browser context menu so right-click drag panning works cleanly without popups
    this.canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
    });

    // Spacebar temporary pan mode (standard CAD convention)
    window.addEventListener('keydown', (e) => {
      if (e.code !== 'Space') return;
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (this.stateRef?.view?.viewportTab === '2d') {
        this.spaceHeld = true;
        this._updateCursor();
      }
    });
    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space' && this.spaceHeld) {
        this.spaceHeld = false;
        this._updateCursor();
      }
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.stateRef) return;
      this._cancelFocusAnim();
      const [xMm, yMm] = this.screenToPCB(e.clientX, e.clientY);
      const tool = this.stateRef.view.tool2d;

      // Right-click, middle-click, Alt+left, or Space+left always pans from any tool
      if (e.button === 2 || e.button === 1 || (e.button === 0 && (e.altKey || this.spaceHeld || this.stateRef.meshInspecting))) {
        e.preventDefault();
        this.dragState = {
          type: 'pan',
          startClient: [e.clientX, e.clientY],
          startPan: [...(this.stateRef.view.pan2d || [0, 0])],
        };
        this.canvas.setPointerCapture(e.pointerId);
        this._updateCursor();
        return;
      }

      if (e.button !== 0) return;

      if (tool === 'inspect') {
        if (!e.shiftKey && this.onViaPick) {
          const hits = nearbyVias(this.stateRef.electricalRuntime, xMm, yMm, this.lastTransform.scale);
          if (hits.length) {
            this.onViaPick(hits);
            return;
          }
        }
        this._emitPick(xMm, yMm);
        return;
      }

      if (tool === 'el_pick') {
        const w = this.stateRef.board?.w || this.stateRef.project.w;
        const h = this.stateRef.board?.h || this.stateRef.project.h;
        if (xMm >= 0 && xMm <= w && yMm >= 0 && yMm <= h && this.onElectricalAction) {
          const snapRadius = Math.max(0.8, 10 / Math.max(this.lastTransform.scale, 1));
          const snapped = this._findNearestVia(xMm, yMm, snapRadius);
          this.onElectricalAction('el_pick', {
            layer: this.stateRef.view.activeLayer + 1,
            x_mm: Math.round((snapped ? snapped.x_mm : xMm) * 100) / 100,
            y_mm: Math.round((snapped ? snapped.y_mm : yMm) * 100) / 100,
            via_index: snapped ? snapped.via_index : null,
          });
        }
        return;
      }

      if (
        tool === 'source' ||
        tool === 'probe' ||
        tool === 'pad' ||
        tool === 'el_in' ||
        tool === 'el_out' ||
        tool === 'el_region' ||
        tool === 'el_rect'
      ) {
        this.dragState = { type: 'draw', kind: tool, x0: xMm, y0: yMm, x1: xMm, y1: yMm };
        this.canvas.setPointerCapture(e.pointerId);
        return;
      }

      // Select / move mode: hit existing source/probe/pad first
      const hit = this._hitTest(xMm, yMm);
      if (hit) {
        if (this.onSelect) this.onSelect(hit);
        const arr =
          hit.kind === 'source'
            ? this.stateRef.project.sources[hit.index]
            : hit.kind === 'probe'
              ? this.stateRef.project.probes[hit.index]
              : this.stateRef.project.pads[hit.index];
        const cx = hit.kind === 'pad' ? arr[1] : arr[2];
        const cy = hit.kind === 'pad' ? arr[2] : arr[3];
        this.dragState = { type: 'move', hit, offsetX: xMm - cx, offsetY: yMm - cy, moved: false };
        this.canvas.setPointerCapture(e.pointerId);
      } else {
        // Left-drag on empty space smoothly pans; short click selects component or picks temperature
        this.dragState = {
          type: 'pan-or-click',
          startClient: [e.clientX, e.clientY],
          startPan: [...(this.stateRef.view.pan2d || [0, 0])],
          panned: false,
          xMm,
          yMm,
        };
        this.canvas.setPointerCapture(e.pointerId);
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.stateRef) return;
      if (this.stateRef.meshInspecting && this.dragState?.type !== 'pan') return;
      const [xMm, yMm] = this.screenToPCB(e.clientX, e.clientY);

      if (this.dragState) {
        if (this.dragState.type === 'pan') {
          const dx = e.clientX - this.dragState.startClient[0];
          const dy = e.clientY - this.dragState.startClient[1];
          this.stateRef.view.pan2d = [
            this.dragState.startPan[0] + dx,
            this.dragState.startPan[1] + dy,
          ];
          this.render();
          return;
        }
        if (this.dragState.type === 'pan-or-click') {
          const dx = e.clientX - this.dragState.startClient[0];
          const dy = e.clientY - this.dragState.startClient[1];
          if (!this.dragState.panned && Math.hypot(dx, dy) > 4) {
            this.dragState.panned = true;
            this._updateCursor();
          }
          if (this.dragState.panned) {
            this.stateRef.view.pan2d = [
              this.dragState.startPan[0] + dx,
              this.dragState.startPan[1] + dy,
            ];
            this.render();
          }
          return;
        }
        if (this.dragState.type === 'draw') {
          this.dragState.x1 = xMm;
          this.dragState.y1 = yMm;
          this.render();
          return;
        }
        if (this.dragState.type === 'move') {
          const firstMove = !this.dragState.moved;
          this.dragState.moved = true;
          if (this.onMoveRect) {
            this.onMoveRect(
              this.dragState.hit,
              xMm - this.dragState.offsetX,
              yMm - this.dragState.offsetY,
              false,
              firstMove
            );
          }
          this.render();
          return;
        }
      }

      this._updateCursor();

      if (this.onHover) {
        const w = this.stateRef.board?.w || this.stateRef.project.w;
        const h = this.stateRef.board?.h || this.stateRef.project.h;
        if (xMm >= 0 && xMm <= w && yMm >= 0 && yMm <= h) {
          let tempC = null;
          let riseK = null;
          let cellTempC = null;
          let cellMm = null;
          let source = null;
          const res = this.stateRef.result;
          if (res?.fieldData && res?.data?.fields_meta) {
            const s = sampleActiveThermalAtMM(
              res.fieldData,
              res.data,
              this.stateRef.view.momentIdx,
              this.stateRef.view.caseIdx,
              this.stateRef.view.activeLayer,
              xMm,
              yMm,
              w,
              h,
              res.snapshotAmbient
            );
            if (s) {
              tempC = s.bilinearTempC;
              riseK = s.bilinearRiseK;
              cellTempC = s.tempC;
              cellMm = s.cellMm;
              source = s.source;
            }
          }
          const elSample = sampleElectricalAtMM(
            this.stateRef.electricalRuntime?.decodedMaps,
            this.stateRef.view.activeLayer,
            xMm,
            yMm
          );
          this.onHover({
            xMm: Math.round(xMm * 100) / 100,
            yMm: Math.round(yMm * 100) / 100,
            layer: this.stateRef.view.activeLayer + 1,
            tempC,
            riseK,
            cellTempC,
            cellMm,
            source,
            elSample,
          });
        }
      }
    });

    this.canvas.addEventListener('pointercancel', () => {
      if (this.dragState?.kind === 'el_region') {
        this.dragState = null;
        this.render();
      }
    });
    this.canvas.addEventListener('pointerup', (e) => {
      if (!this.dragState) return;
      const ds = this.dragState;
      this.dragState = null;
      this._updateCursor();
      try {
        this.canvas.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      if (ds.type === 'pan-or-click' && !ds.panned) {
        const comp = this._hitTestComponent(ds.xMm, ds.yMm);
        if (comp && this.onSelectComponent) {
          this.onSelectComponent(comp);
        } else {
          if (this.onSelect) this.onSelect(null);
          if (this.stateRef.result?.fieldData) {
            this._emitPick(ds.xMm, ds.yMm);
          }
        }
      } else if (ds.type === 'draw') {
        const w = this.stateRef.board?.w || this.stateRef.project.w;
        const h = this.stateRef.board?.h || this.stateRef.project.h;
        const x0 = Math.max(0, Math.min(w, ds.x0));
        const y0 = Math.max(0, Math.min(h, ds.y0));
        const x1 = Math.max(0, Math.min(w, ds.x1));
        const y1 = Math.max(0, Math.min(h, ds.y1));
        const rw = Math.abs(x1 - x0);
        const rh = Math.abs(y1 - y0);
        if (ds.kind === 'el_region') {
          const [endX, endY] = this.screenToPCB(e.clientX, e.clientY);
          const region = refinementRegion(x0, y0, endX, endY, w, h);
          if (region && this.stateRef.view.tool2d === ds.kind && Math.min(region[2], region[3]) * this.lastTransform.scale >= 3) {
            this.onElectricalAction?.(ds.kind, { region_mm: region });
          }
        } else if (ds.kind === 'el_in' || ds.kind === 'el_out') {
          if (this.onElectricalAction) {
            if (rw >= 0.4 && rh >= 0.4) {
              this.onElectricalAction(ds.kind, {
                mode: 'rect',
                layer: this.stateRef.view.activeLayer + 1,
                x_mm: Math.round(((x0 + x1) / 2) * 100) / 100,
                y_mm: Math.round(((y0 + y1) / 2) * 100) / 100,
                w_mm: Math.round(rw * 100) / 100,
                h_mm: Math.round(rh * 100) / 100,
                shiftKey: Boolean(e.shiftKey),
              });
            } else {
              const snapRadius = Math.max(0.8, 12 / Math.max(this.lastTransform.scale, 1));
              const snapped = this._findNearestVia(x0, y0, snapRadius);
              if (snapped) {
                this.onElectricalAction(ds.kind, {
                  mode: 'via',
                  layer: this.stateRef.view.activeLayer + 1,
                  x_mm: Math.round(snapped.x_mm * 100) / 100,
                  y_mm: Math.round(snapped.y_mm * 100) / 100,
                  via_index: snapped.via_index,
                  shiftKey: Boolean(e.shiftKey),
                });
              } else {
                this.onElectricalAction(ds.kind, {
                  mode: 'point',
                  layer: this.stateRef.view.activeLayer + 1,
                  x_mm: Math.round(x0 * 100) / 100,
                  y_mm: Math.round(y0 * 100) / 100,
                  shiftKey: Boolean(e.shiftKey),
                });
              }
            }
          }
        } else if (ds.kind === 'el_rect') {
          if (rw >= 0.4 && rh >= 0.4 && this.onElectricalAction) {
            this.onElectricalAction('el_rect', {
              layer: this.stateRef.view.activeLayer + 1,
              x_mm: Math.round(((x0 + x1) / 2) * 100) / 100,
              y_mm: Math.round(((y0 + y1) / 2) * 100) / 100,
              w_mm: Math.round(rw * 100) / 100,
              h_mm: Math.round(rh * 100) / 100,
              shiftKey: Boolean(e.shiftKey),
            });
          }
        } else if (rw >= 0.6 && rh >= 0.6 && this.onAddRect) {
          this.onAddRect(ds.kind, {
            layer: this.stateRef.view.activeLayer + 1,
            x: Math.round(((x0 + x1) / 2) * 100) / 100,
            y: Math.round(((y0 + y1) / 2) * 100) / 100,
            a: Math.round(rw * 100) / 100,
            c: Math.round(rh * 100) / 100,
            shiftKey: Boolean(e.shiftKey),
          });
        }
        this.render();
      } else if (ds.type === 'move' && ds.moved && this.onMoveRect) {
        const [xMm, yMm] = this.screenToPCB(e.clientX, e.clientY);
        this.onMoveRect(ds.hit, xMm - ds.offsetX, yMm - ds.offsetY, true);
      }
    });

    // Cursor-anchored smooth wheel zoom (0.35x to 20x)
    this.canvas.addEventListener(
      'wheel',
      (e) => {
        if (!this.stateRef) return;
        e.preventDefault();
        this._cancelFocusAnim();
        const rect = this.canvas.getBoundingClientRect();
        const cursorX = e.clientX - rect.left;
        const cursorY = e.clientY - rect.top;
        const w = this.stateRef.board?.w || this.stateRef.project.w || 100;
        const h = this.stateRef.board?.h || this.stateRef.project.h || 72;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        const next = computeZoomAtCursor({
          cssW: Math.max(100, rect.width || this.lastTransform.cssW),
          cssH: Math.max(100, rect.height || this.lastTransform.cssH),
          boardW: w,
          boardH: h,
          pad: 28,
          zoom: this.stateRef.view.zoom2d || 1,
          pan: this.stateRef.view.pan2d || [0, 0],
          cursorX,
          cursorY,
          zoomFactor: factor,
          minZoom: 0.35,
          maxZoom: 20.0,
        });
        this.stateRef.view.zoom2d = next.zoom;
        this.stateRef.view.pan2d = next.pan;
        this.render();
      },
      { passive: false }
    );
  }

  _emitPick(xMm, yMm) {
    const st = this.stateRef;
    const w = st.board?.w || st.project.w;
    const h = st.board?.h || st.project.h;
    if (xMm < 0 || xMm > w || yMm < 0 || yMm > h) return;
    const res = st.result;
    let sample = null;
    if (res?.fieldData && res?.data?.fields_meta) {
      sample = sampleActiveThermalAtMM(
        res.fieldData,
        res.data,
        st.view.momentIdx,
        st.view.caseIdx,
        st.view.activeLayer,
        xMm,
        yMm,
        w,
        h,
        res.snapshotAmbient
      );
    }
    if (this.onPickTemp) {
      this.onPickTemp({
        layer: st.view.activeLayer + 1,
        xMm: Math.round(xMm * 100) / 100,
        yMm: Math.round(yMm * 100) / 100,
        tempC: sample ? sample.bilinearTempC : null,
        riseK: sample ? sample.bilinearRiseK : null,
        cellTempC: sample ? sample.tempC : null,
        bilinearTempC: sample ? sample.bilinearTempC : null,
        cellMm: sample ? sample.cellMm : null,
        source: sample ? sample.source : null,
        momentLabel: res?.data?.moment_labels?.[st.view.momentIdx] || '预览',
      });
    }
  }

  render(state) {
    if (state) this.stateRef = state;
    if (this.dragState?.kind === 'el_region' && this.stateRef?.view.tool2d !== 'el_region') this.dragState = null;
    // A live mesh belongs to the current board. Never blend in the previous
    // run's temperatures, current maps, diagnostics or pending edit handles.
    const st = this.stateRef?.meshInspecting
      ? { ...this.stateRef, result: {}, electricalRuntime: { stale: true },
          view: { ...this.stateRef.view, tool2d: 'select', selectedItem: null, showThermalOverlay: false } }
      : this.stateRef;
    if (st?.meshInspecting && this.dragState?.type !== 'pan') this.dragState = null;
    if (!st) return;

    const parent = this.canvas.parentElement;
    const cssW = Math.max(100, parent ? parent.clientWidth : 640);
    const cssH = Math.max(100, parent ? parent.clientHeight : 420);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (this.canvas.width !== Math.round(cssW * dpr) || this.canvas.height !== Math.round(cssH * dpr)) {
      this.canvas.width = Math.round(cssW * dpr);
      this.canvas.height = Math.round(cssH * dpr);
    }

    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const rootStyle = getComputedStyle(document.documentElement);
    const stageBg =
      rootStyle.getPropertyValue('--stage-bg').trim() ||
      rootStyle.getPropertyValue('--bg-stage').trim() ||
      '#232427';
    const stageKey = document.documentElement.dataset.stageBg || 'slate';
    const isLightBg = stageKey === 'midgray' || stageKey === 'light';
    ctx.fillStyle = stageBg;
    ctx.fillRect(0, 0, cssW, cssH);

    const w = st.board?.w || st.project.w || 100;
    const h = st.board?.h || st.project.h || 72;
    const pad = 28;
    const baseScale = Math.min((cssW - pad * 2) / w, (cssH - pad * 2) / h);
    const scale = baseScale * (st.view.zoom2d || 1);
    const [panX, panY] = st.view.pan2d || [0, 0];
    const ox = (cssW - w * scale) / 2 + panX;
    const oy = (cssH - h * scale) / 2 + panY;
    this.lastTransform = { scale, ox, oy, w, h, cssW, cssH };

    // Subtle CAD background grid
    ctx.strokeStyle = isLightBg ? 'rgba(15, 23, 42, 0.11)' : 'rgba(148, 163, 184, 0.09)';
    ctx.lineWidth = 1;
    const stepMm = w > 120 ? 20 : 10;
    for (let gx = 0; gx <= w; gx += stepMm) {
      const [sx] = this.pcbToScreen(gx, 0);
      ctx.beginPath();
      ctx.moveTo(sx, oy);
      ctx.lineTo(sx, oy + h * scale);
      ctx.stroke();
    }
    for (let gy = 0; gy <= h; gy += stepMm) {
      const [, sy] = this.pcbToScreen(0, gy);
      ctx.beginPath();
      ctx.moveTo(ox, sy);
      ctx.lineTo(ox + w * scale, sy);
      ctx.stroke();
    }

    const layerIdx = Math.max(0, Math.min((st.board?.layers || st.project.layers) - 1, st.view.activeLayer));

    // 1. Copper fill background
    const fillGrid = st.board?.fill?.[layerIdx];
    const hiEntry = st.board?.hi_fill?.[layerIdx];
    if (hiEntry && hiEntry.w > 0 && hiEntry.h > 0 && hiEntry.data) {
      const rw = hiEntry.w;
      const rh = hiEntry.h;
      this.copperOffscreen.width = rw;
      this.copperOffscreen.height = rh;
      const octx = this.copperOffscreen.getContext('2d');
      const img = octx.createImageData(rw, rh);
      const bin = atob(hiEntry.data);
      const d = img.data;
      const isOuter = layerIdx === 0 || layerIdx === (st.board?.layers || st.project.layers) - 1;
      const bg = isOuter ? [18, 52, 46] : [26, 36, 48];
      const cu = isOuter ? [208, 152, 68] : [188, 126, 62];
      for (let y = 0; y < rh; y++) {
        const srcRow = rh - 1 - y; // Canvas y=0 is top (yMm=h)
        for (let x = 0; x < rw; x++) {
          const f = bin.charCodeAt(srcRow * rw + x) / 255;
          const o = (y * rw + x) * 4;
          d[o] = Math.round(bg[0] + f * (cu[0] - bg[0]));
          d[o + 1] = Math.round(bg[1] + f * (cu[1] - bg[1]));
          d[o + 2] = Math.round(bg[2] + f * (cu[2] - bg[2]));
          d[o + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.copperOffscreen, ox, oy, w * scale, h * scale);
    } else if (Array.isArray(fillGrid) && fillGrid.length > 0) {
      const ny = fillGrid.length;
      const nx = fillGrid[0].length;
      this.copperOffscreen.width = nx;
      this.copperOffscreen.height = ny;
      const octx = this.copperOffscreen.getContext('2d');
      const img = octx.createImageData(nx, ny);
      const d = img.data;
      const isOuter = layerIdx === 0 || layerIdx === (st.board?.layers || st.project.layers) - 1;
      const bg = isOuter ? [18, 52, 46] : [26, 36, 48];
      const cu = isOuter ? [196, 142, 66] : [178, 122, 62];
      for (let y = 0; y < ny; y++) {
        const row = fillGrid[ny - 1 - y];
        for (let x = 0; x < nx; x++) {
          const v = row[x];
          const o = (y * nx + x) * 4;
          if (v < 0) {
            d[o + 3] = 0;
          } else {
            const f = v / 255;
            d[o] = Math.round(bg[0] + f * (cu[0] - bg[0]));
            d[o + 1] = Math.round(bg[1] + f * (cu[1] - bg[1]));
            d[o + 2] = Math.round(bg[2] + f * (cu[2] - bg[2]));
            d[o + 3] = 255;
          }
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.copperOffscreen, ox, oy, w * scale, h * scale);
    } else {
      ctx.fillStyle = '#143831';
      ctx.fillRect(ox, oy, w * scale, h * scale);
    }

    // 2. Active Physical Field Overlay: Temperature OR Current Density (J_A_mm2) OR Voltage Drop (drop_mV)
    const res = st.result;
    const localFields = localFieldMetadata(res?.data);
    const overlayMode = st.view.fieldOverlayMode || 'temperature';
    const elMaps = st.electricalRuntime?.decodedMaps;
    const elNetHighlight = st.electricalRuntime?.networkHighlight;

    if (
      st.view.showThermalOverlay &&
      (overlayMode === 'J_A_mm2' || overlayMode === 'drop_mV') &&
      elMaps &&
      elMaps[overlayMode] &&
      layerIdx < elMaps.layers
    ) {
      const fieldObj = elMaps[overlayMode];
      const { nx: enx, ny: eny, pitch_mm: pitch, origin_mm: orig, mask } = elMaps;
      const layerOffset = layerIdx * eny * enx;
      const bounds =
        st.view.scaleMode === 'layer' && fieldObj.layerBounds?.[layerIdx]
          ? fieldObj.layerBounds[layerIdx]
          : { min: fieldObj.min, max: fieldObj.max };
      const minV = bounds.min;
      const maxV = Math.max(minV + 1e-6, bounds.max);
      const spanV = maxV - minV;
      const lut = this._getLUT(st.view.colormap);

      this.elFieldOffscreen.width = enx;
      this.elFieldOffscreen.height = eny;
      const ectx = this.elFieldOffscreen.getContext('2d');
      const eimg = ectx.createImageData(enx, eny);
      const ed = eimg.data;
      for (let y = 0; y < eny; y++) {
        const sy = eny - 1 - y;
        const rowOff = layerOffset + sy * enx;
        for (let x = 0; x < enx; x++) {
          const flat = rowOff + x;
          const o = (y * enx + x) * 4;
          if (!mask[flat]) {
            ed[o + 3] = 0;
            continue;
          }
          const val = fieldObj.data[flat];
          if (!Number.isFinite(val)) {
            ed[o + 3] = 0;
            continue;
          }
          const idx = Math.max(0, Math.min(255, Math.round(((val - minV) / spanV) * 255))) * 4;
          ed[o] = lut[idx];
          ed[o + 1] = lut[idx + 1];
          ed[o + 2] = lut[idx + 2];
          ed[o + 3] = 228;
        }
      }
      ectx.putImageData(eimg, 0, 0);
      const [ex0, ey0] = this.pcbToScreen(orig[0], orig[1] + eny * pitch);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.elFieldOffscreen, ex0, ey0, enx * pitch * scale, eny * pitch * scale);
    } else if (st.view.showThermalOverlay && res?.fieldData && res?.data?.fields_meta) {
      const meta = res.data.fields_meta;
      const slice = extractFieldSlice(
        res.fieldData,
        meta,
        st.view.momentIdx,
        st.view.caseIdx,
        layerIdx
      );
      if (slice) {
        const amb = res.snapshotAmbient ?? st.project.ambient;
        let minRise, maxRise;
        if (st.view.scaleMode === 'locked') {
          minRise = st.view.lockMinC - amb;
          maxRise = Math.max(minRise + 0.1, st.view.lockMaxC - amb);
        } else {
          const scope = st.view.scaleMode === 'layer' ? layerIdx : 'all';
          const momentArg = st.view.scaleMode === 'timeline' ? 'timeline' : st.view.momentIdx;
          const b = computeFieldBounds(
            res.fieldData,
            meta,
            momentArg,
            st.view.caseIdx,
            scope,
            amb,
            st.board?.fill,
            localFields
          );
          minRise = b.minRise;
          maxRise = b.maxRise;
        }
        const span = Math.max(1e-4, maxRise - minRise);
        const lut = this._getLUT(st.view.colormap);

        this.heatOffscreen.width = meta.nx;
        this.heatOffscreen.height = meta.ny;
        const hctx = this.heatOffscreen.getContext('2d');
        const img = hctx.createImageData(meta.nx, meta.ny);
        const d = img.data;

        for (let y = 0; y < meta.ny; y++) {
          const sy = meta.ny - 1 - y;
          const fRow = fillGrid ? fillGrid[sy] : null;
          for (let x = 0; x < meta.nx; x++) {
            const o = (y * meta.nx + x) * 4;
            if (fRow && fRow[x] < 0) {
              d[o + 3] = 0;
              continue;
            }
            const val = slice[sy * meta.nx + x];
            const idx = Math.max(0, Math.min(255, Math.round(((val - minRise) / span) * 255))) * 4;
            d[o] = lut[idx];
            d[o + 1] = lut[idx + 1];
            d[o + 2] = lut[idx + 2];
            d[o + 3] = 212;
          }
        }
        hctx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(this.heatOffscreen, ox, oy, w * scale, h * scale);

        // 2b. High-resolution Adaptive Submodel thermal patch (seamlessly drawn with same LUT/scale)
        for (const subMeta of localFields) {
          if (subMeta.nx <= 0 || subMeta.ny <= 0) continue;
          const subSlice = extractFieldSlice(
            res.fieldData,
            subMeta,
            st.view.momentIdx,
            st.view.caseIdx,
            layerIdx
          );
          if (subSlice) {
            this.subHeatOffscreen.width = subMeta.nx;
            this.subHeatOffscreen.height = subMeta.ny;
            const sctx = this.subHeatOffscreen.getContext('2d');
            const simg = sctx.createImageData(subMeta.nx, subMeta.ny);
            const sd = simg.data;
            for (let y = 0; y < subMeta.ny; y++) {
              const sy = subMeta.ny - 1 - y;
              for (let x = 0; x < subMeta.nx; x++) {
                const o = (y * subMeta.nx + x) * 4;
                const val = subSlice[sy * subMeta.nx + x];
                if (!Number.isFinite(val)) {
                  sd[o + 3] = 0;
                  continue;
                }
                const idx = Math.max(0, Math.min(255, Math.round(((val - minRise) / span) * 255))) * 4;
                sd[o] = lut[idx];
                sd[o + 1] = lut[idx + 1];
                sd[o + 2] = lut[idx + 2];
                sd[o + 3] = 224;
              }
            }
            sctx.putImageData(simg, 0, 0);
            const [sx0, sy0] = this.pcbToScreen(subMeta.x0_mm, subMeta.y0_mm + subMeta.h_mm);
            ctx.imageSmoothingEnabled = true;
            ctx.drawImage(this.subHeatOffscreen, sx0, sy0, subMeta.w_mm * scale, subMeta.h_mm * scale);
          }
        }
      }
    }

    // 2c. Electrical Connected Network Mask Highlight (cyan conductor tint; non-conductor transparent)
    if (
      elNetHighlight &&
      layerIdx < elNetHighlight.layers &&
      (overlayMode === 'temperature' || !elMaps?.[overlayMode])
    ) {
      const { nx: mnx, ny: mny, pitch_mm: mpitch, origin_mm: morig, mask: mmask } = elNetHighlight;
      const mOff = layerIdx * mny * mnx;
      this.elMaskOffscreen.width = mnx;
      this.elMaskOffscreen.height = mny;
      const mctx = this.elMaskOffscreen.getContext('2d');
      const mimg = mctx.createImageData(mnx, mny);
      const md = mimg.data;
      let anySet = false;
      for (let y = 0; y < mny; y++) {
        const sy = mny - 1 - y;
        const rowOff = mOff + sy * mnx;
        for (let x = 0; x < mnx; x++) {
          const o = (y * mnx + x) * 4;
          if (mmask[rowOff + x]) {
            md[o] = 34;
            md[o + 1] = 211;
            md[o + 2] = 238;
            md[o + 3] = 88;
            anySet = true;
          } else {
            md[o + 3] = 0;
          }
        }
      }
      if (anySet) {
        mctx.putImageData(mimg, 0, 0);
        const [mx0, my0] = this.pcbToScreen(morig[0], morig[1] + mny * mpitch);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(this.elMaskOffscreen, mx0, my0, mnx * mpitch * scale, mny * mpitch * scale);
      }
    }

    // Above the physical fields, below all outlines, ports, probes and vias.
    drawThermalMesh(ctx, st, this.lastTransform);

    // 3. Board outline / boundary border
    ctx.strokeStyle = isLightBg ? '#0284c7' : '#38bdf8';
    ctx.lineWidth = 1.6;
    if (st.board?.outline && st.board.outline.length >= 3) {
      ctx.beginPath();
      st.board.outline.forEach((pt, idx) => {
        const [sx, sy] = this.pcbToScreen(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.stroke();
    } else {
      ctx.strokeRect(ox, oy, w * scale, h * scale);
    }

    // 4. Vias (viewport-culled so zooming into any MOS shows 100% of its vias even on dense boards!)
    const vias = st.board?.vias || st.project.vias || [];
    if (vias.length > 0) {
      const marginMm = 2.0 / Math.max(scale, 0.1);
      const visX0 = (0 - ox) / scale - marginMm;
      const visX1 = (cssW - ox) / scale + marginMm;
      const visY0 = h - (cssH - oy) / scale - marginMm;
      const visY1 = h - (0 - oy) / scale + marginMm;
      const visible = [];
      for (let i = 0; i < vias.length; i++) {
        const v = vias[i];
        if (v[0] >= visX0 && v[0] <= visX1 && v[1] >= visY0 && v[1] <= visY1) {
          visible.push(v);
        }
      }
      if (visible.length > 0) {
        const stride = Math.max(1, Math.ceil(visible.length / 5000));
        const rPx = Math.max(1.2, Math.min(3.8, 0.24 * scale));
        ctx.fillStyle = 'rgba(251, 191, 36, 0.82)';
        ctx.beginPath();
        for (let i = 0; i < visible.length; i += stride) {
          const [sx, sy] = this.pcbToScreen(visible[i][0], visible[i][1]);
          ctx.moveTo(sx + rPx, sy);
          ctx.arc(sx, sy, rPx, 0, Math.PI * 2);
        }
        ctx.fill();
        if (rPx >= 2.2) {
          const holeR = Math.max(0.8, rPx * 0.45);
          ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
          ctx.beginPath();
          for (let i = 0; i < visible.length; i += stride) {
            const [sx, sy] = this.pcbToScreen(visible[i][0], visible[i][1]);
            ctx.moveTo(sx + holeR, sy);
            ctx.arc(sx, sy, holeR, 0, Math.PI * 2);
          }
          ctx.fill();
        }
      }
    }

    const activeL1 = layerIdx + 1;
    const totalLayers = st.board?.layers || st.project.layers || 2;

    // 4b. Gerber Silkscreen Outlines & Parsed Component Footprints
    let highlightedComp = null;
    if (st.view.showSilkscreen !== false) {
      const silkSide = layerIdx === 0 ? 'top' : layerIdx === totalLayers - 1 ? 'bottom' : null;
      const silkSegs = silkSide ? st.board?.silkscreen?.[silkSide] : null;
      if (Array.isArray(silkSegs) && silkSegs.length > 0) {
        ctx.strokeStyle =
          st.view.showThermalOverlay && res?.fieldData
            ? 'rgba(248, 250, 252, 0.52)'
            : isLightBg
              ? 'rgba(15, 23, 42, 0.68)'
              : 'rgba(226, 232, 240, 0.78)';
        ctx.lineWidth = Math.max(0.8, Math.min(1.8, 0.14 * scale));
        ctx.beginPath();
        for (let i = 0; i < silkSegs.length; i++) {
          const seg = silkSegs[i];
          const [sx0, sy0] = this.pcbToScreen(seg[0], seg[1]);
          const [sx1, sy1] = this.pcbToScreen(seg[2], seg[3]);
          ctx.moveTo(sx0, sy0);
          ctx.lineTo(sx1, sy1);
        }
        ctx.stroke();
      }

      const comps = st.board?.components || [];
      if (comps.length > 0) {
        const showLabels = comps.length <= 40 || scale >= 7;
        for (let i = 0; i < comps.length; i++) {
          const comp = comps[i];
          if (comp.layer !== activeL1) continue;
          if (st.view.selectedComponentRef && comp.ref === st.view.selectedComponentRef) {
            highlightedComp = comp;
            continue; // Draw highlighted component prominently on top later
          }
          ctx.strokeStyle = 'rgba(125, 211, 252, 0.72)';
          ctx.fillStyle = 'rgba(56, 189, 248, 0.06)';
          ctx.lineWidth = 1.1;
          ctx.setLineDash([3, 2]);
          if (Array.isArray(comp.poly) && comp.poly.length >= 3) {
            ctx.beginPath();
            comp.poly.forEach((pt, idx) => {
              const [px, py] = this.pcbToScreen(pt[0], pt[1]);
              if (idx === 0) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            });
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          } else {
            const [cx, cy] = this.pcbToScreen(comp.x - comp.w / 2, comp.y + comp.h / 2);
            ctx.fillRect(cx, cy, comp.w * scale, comp.h * scale);
            ctx.strokeRect(cx, cy, comp.w * scale, comp.h * scale);
          }
          ctx.setLineDash([]);
          if (showLabels) {
            const [lx, ly] = this.pcbToScreen(comp.x, comp.y + comp.h / 2);
            ctx.fillStyle = 'rgba(186, 230, 253, 0.9)';
            ctx.font = '500 10px "IBM Plex Mono", monospace';
            ctx.fillText(comp.ref, lx - Math.min(20, (comp.w * scale) / 2), ly - 3);
          }
        }
      }
    }

    // 5. TIM Pads & Heatsink Block Pads
    const drawPadBox = (l, x, y, a, c, label, isSelected, isBlock) => {
      if (l !== activeL1) return;
      const [sx, sy] = this.pcbToScreen(x - a / 2, y + c / 2);
      ctx.fillStyle = isBlock ? 'rgba(148, 163, 184, 0.25)' : 'rgba(236, 72, 153, 0.28)';
      ctx.strokeStyle = isSelected ? '#ffffff' : isBlock ? '#cbd5e1' : '#f472b6';
      ctx.lineWidth = isSelected ? 2 : 1.3;
      ctx.setLineDash([4, 3]);
      ctx.fillRect(sx, sy, a * scale, c * scale);
      ctx.strokeRect(sx, sy, a * scale, c * scale);
      ctx.setLineDash([]);
      ctx.fillStyle = '#fdf2f8';
      ctx.font = '10px "IBM Plex Mono", monospace';
      ctx.fillText(label, sx + 3, sy + 11);
    };

    (st.project.pads || []).forEach((pad, idx) => {
      const sel = st.view.selectedItem?.kind === 'pad' && st.view.selectedItem?.index === idx;
      drawPadBox(pad[0], pad[1], pad[2], pad[3], pad[4], `TIM${idx + 1}`, sel, false);
    });

    (st.project.heatsinkBlocks || []).forEach((blk) => {
      (blk.pads || []).forEach((pad) => {
        drawPadBox(pad[0], pad[1], pad[2], pad[3], pad[4], blk.name || 'HS', false, true);
      });
    });

    // 6. Heat Sources (MOS / Shunt)
    const nowMs = performance.now();
    const isPulsing = nowMs < this.highlightPulseUntil;
    const pulseWave = isPulsing ? 0.5 + 0.5 * Math.sin(((this.highlightPulseUntil - nowMs) / 140) * Math.PI) : 0;

    (st.project.sources || []).forEach((row, idx) => {
      const [name, l, x, y, a, c, pw] = row;
      const isHere = l === activeL1;
      const sel = st.view.selectedItem?.kind === 'source' && st.view.selectedItem?.index === idx;
      const [sx, sy] = this.pcbToScreen(x - a / 2, y + c / 2);
      const sw = a * scale;
      const sh = c * scale;
      ctx.fillStyle = isHere ? 'rgba(244, 63, 94, 0.24)' : 'rgba(244, 63, 94, 0.06)';
      ctx.strokeStyle = sel ? '#fde047' : isHere ? '#fb7185' : 'rgba(251, 113, 133, 0.42)';
      ctx.lineWidth = sel ? 2.4 : isHere ? 1.6 : 1;
      const pads = st.project.sourcePads?.[name];
      if (Array.isArray(pads) && pads.length) {
        for (const pad of pads) {
          const [px,py] = this.pcbToScreen(x+pad.dx-pad.w/2,y+pad.dy+pad.h/2);
          ctx.fillRect(px,py,pad.w*scale,pad.h*scale);
          ctx.strokeRect(px,py,pad.w*scale,pad.h*scale);
        }
        ctx.setLineDash([3,3]);
        ctx.strokeRect(sx,sy,sw,sh);
        ctx.setLineDash([]);
      } else {
        ctx.fillRect(sx, sy, sw, sh);
        ctx.strokeRect(sx, sy, sw, sh);
      }
      if (sel && isHere && isPulsing) {
        const g = 3 + pulseWave * 6;
        ctx.strokeStyle = `rgba(250, 204, 21, ${(0.45 + 0.5 * pulseWave).toFixed(2)})`;
        ctx.lineWidth = 2.6;
        ctx.strokeRect(sx - g, sy - g, sw + g * 2, sh + g * 2);
      }
      if (isHere) {
        this._drawPillLabel(ctx, `${name} (${pw}W)`, sx + 2, sy - 5, {
          bg: sel ? 'rgba(15, 23, 42, 0.92)' : isLightBg ? 'rgba(255, 255, 255, 0.92)' : 'rgba(15, 23, 42, 0.84)',
          fg: sel ? '#fef08a' : isLightBg ? '#0f172a' : '#f8fafc',
          border: sel ? '#fde047' : '#fb7185',
        });
      }
    });

    // 7. Probes
    (st.project.probes || []).forEach((row, idx) => {
      const [name, l, x, y, a, c] = row;
      if (l !== activeL1) return;
      const sel = st.view.selectedItem?.kind === 'probe' && st.view.selectedItem?.index === idx;
      const [sx, sy] = this.pcbToScreen(x, y);
      const halfW = Math.max(4, (a * scale) / 2);
      const halfH = Math.max(4, (c * scale) / 2);
      ctx.strokeStyle = sel ? '#fde047' : isLightBg && !(st.view.showThermalOverlay && res?.fieldData) ? '#0f172a' : '#f8fafc';
      ctx.lineWidth = sel ? 2.2 : 1.5;
      ctx.strokeRect(sx - halfW, sy - halfH, halfW * 2, halfH * 2);
      ctx.beginPath();
      ctx.moveTo(sx - halfW - 3, sy);
      ctx.lineTo(sx + halfW + 3, sy);
      ctx.moveTo(sx, sy - halfH - 3);
      ctx.lineTo(sx, sy + halfH + 3);
      ctx.stroke();
      if (sel && isPulsing) {
        const r = Math.max(halfW, halfH) + 4 + pulseWave * 7;
        ctx.strokeStyle = `rgba(56, 189, 248, ${(0.5 + 0.45 * pulseWave).toFixed(2)})`;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.stroke();
      }
      this._drawPillLabel(ctx, name, sx + halfW + 4, sy + 4, {
        bg: sel ? 'rgba(15, 23, 42, 0.92)' : isLightBg ? 'rgba(255, 255, 255, 0.92)' : 'rgba(15, 23, 42, 0.82)',
        fg: sel ? '#fef08a' : isLightBg ? '#0f172a' : '#e0f2fe',
        border: sel ? '#fde047' : isLightBg ? '#94a3b8' : 'rgba(148, 163, 184, 0.45)',
        font: '600 10px "JetBrains Mono", "Consolas", monospace',
      });
    });

    // 7a. Manual Electrical Copper Rects, Via Arrays & Current Injection Ports
    const elCfg = st.project.electrical;
    if (elCfg) {
      if (!(st.project.files && st.project.files.length > 0)) {
        (elCfg.rects || []).forEach((r, idx) => {
          const isHere = r.layer === activeL1;
          const [sx, sy] = this.pcbToScreen(r.x_mm - r.w_mm / 2, r.y_mm + r.h_mm / 2);
          ctx.fillStyle = isHere ? 'rgba(217, 119, 6, 0.30)' : 'rgba(217, 119, 6, 0.08)';
          ctx.strokeStyle = isHere ? '#f59e0b' : 'rgba(245, 158, 11, 0.35)';
          ctx.lineWidth = isHere ? 1.5 : 1;
          ctx.setLineDash([4, 2]);
          ctx.fillRect(sx, sy, r.w_mm * scale, r.h_mm * scale);
          ctx.strokeRect(sx, sy, r.w_mm * scale, r.h_mm * scale);
          ctx.setLineDash([]);
          if (isHere) {
            ctx.fillStyle = '#fde68a';
            ctx.font = '10px "IBM Plex Mono", monospace';
            ctx.fillText(`Cu${idx + 1}`, sx + 3, sy + 11);
          }
        });
        (elCfg.via_arrays || []).forEach((va) => {
          const [sx, sy] = this.pcbToScreen(va.x_mm - va.w_mm / 2, va.y_mm + va.h_mm / 2);
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.85)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([2, 2]);
          ctx.strokeRect(sx, sy, va.w_mm * scale, va.h_mm * scale);
          ctx.setLineDash([]);
          const nx = Math.max(1, va.nx || 1);
          const ny = Math.max(1, va.ny || 1);
          ctx.fillStyle = '#fbbf24';
          for (let ix = 0; ix < nx; ix++) {
            for (let iy = 0; iy < ny; iy++) {
              const vx = va.x_mm - va.w_mm / 2 + ((ix + 0.5) / nx) * va.w_mm;
              const vy = va.y_mm - va.h_mm / 2 + ((iy + 0.5) / ny) * va.h_mm;
              const [vsx, vsy] = this.pcbToScreen(vx, vy);
              ctx.beginPath();
              ctx.arc(vsx, vsy, Math.max(2, (va.diameter_mm || 0.4) * 0.5 * scale), 0, Math.PI * 2);
              ctx.fill();
            }
          }
        });
      }

      (activeNetwork(elCfg, st.view.networkIndex).ports || []).forEach((port) => {
        const isIn = port.role === 'in';
        const isHere = port.layer === activeL1 || port.via_index != null;
        const fillCol = isIn ? 'rgba(16, 185, 129, 0.30)' : 'rgba(56, 189, 248, 0.30)';
        const strokeCol = isIn ? '#10b981' : '#38bdf8';
        const textCol = isIn ? '#a7f3d0' : '#bae6fd';
        if (port.via_index != null) {
          const viaPt = vias[port.via_index];
          const vx = viaPt ? viaPt[0] : port.x_mm;
          const vy = viaPt ? viaPt[1] : port.y_mm;
          const [sx, sy] = this.pcbToScreen(vx, vy);
          ctx.strokeStyle = strokeCol;
          ctx.fillStyle = fillCol;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.arc(sx, sy, Math.max(6, 0.6 * scale), 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = textCol;
          ctx.font = '700 10.5px "JetBrains Mono", "Consolas", monospace';
          ctx.fillText(`${port.name}(V${port.via_index})`, sx + 8, sy - 4);
        } else if (port.w_mm > 0 && port.h_mm > 0) {
          const [sx, sy] = this.pcbToScreen(port.x_mm - port.w_mm / 2, port.y_mm + port.h_mm / 2);
          ctx.fillStyle = isHere ? fillCol : 'rgba(148, 163, 184, 0.08)';
          ctx.strokeStyle = isHere ? strokeCol : 'rgba(148, 163, 184, 0.4)';
          ctx.lineWidth = isHere ? 2.0 : 1.0;
          ctx.fillRect(sx, sy, port.w_mm * scale, port.h_mm * scale);
          ctx.strokeRect(sx, sy, port.w_mm * scale, port.h_mm * scale);
          if (isHere) {
            this._drawPillLabel(ctx, port.name, sx + 2, sy - 5, {
              bg: 'rgba(15, 23, 42, 0.86)',
              fg: textCol,
              border: strokeCol,
            });
          }
        } else if (isHere) {
          const [sx, sy] = this.pcbToScreen(port.x_mm, port.y_mm);
          ctx.strokeStyle = '#fbbf24';
          ctx.lineWidth = 1.8;
          ctx.setLineDash([3, 2]);
          ctx.beginPath();
          ctx.arc(sx, sy, 7, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = '#fde68a';
          ctx.font = '700 10.5px "IBM Plex Mono", monospace';
          ctx.fillText(`${port.name}(点预览)`, sx + 9, sy + 3);
        }
      });

      // Highlighted Via from Via Top-10 click
      const hlVia = st.electricalRuntime?.highlightViaIndex;
      if (hlVia != null && !st.electricalRuntime.stale) {
        const found = (st.electricalRuntime.data?.vias || []).find((v) => v.via_index === hlVia);
        const vx = found?.x_mm ?? vias[hlVia]?.[0];
        const vy = found?.y_mm ?? vias[hlVia]?.[1];
        if (vx != null && vy != null) {
          const [sx, sy] = this.pcbToScreen(vx, vy);
          ctx.strokeStyle = '#f43f5e';
          ctx.lineWidth = 2.6;
          ctx.beginPath();
          ctx.arc(sx, sy, 10, 0, Math.PI * 2);
          ctx.stroke();
          ctx.strokeStyle = '#fde047';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(sx, sy, 14, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = '#fef08a';
          ctx.font = '700 11px "IBM Plex Mono", monospace';
          ctx.fillText(`Via #${hlVia}`, sx + 16, sy - 4);
        }
      }

      // Automatic Bottleneck Diagnostics Overlay & Active Finding Highlight (Task B)
      const data = st.electricalRuntime?.stale ? null : st.electricalRuntime?.data;
      const diagFindings = (data?.networks?.[st.view.networkIndex] ?? data)?.diagnostics?.findings;
      if (Array.isArray(diagFindings) && diagFindings.length > 0) {
        const hlDiagId = st.electricalRuntime?.highlightDiagnosticId;
        diagFindings.forEach((f) => {
          const isSelected = hlDiagId && f.id === hlDiagId;
          const onThisLayer = f.layer == null || f.layer === activeL1;
          if (!onThisLayer && !isSelected) return;
          if (!isSelected && f.severity === 'info') return;
          const bb = Array.isArray(f.bbox_mm) && f.bbox_mm.length === 4 ? f.bbox_mm : [f.x_mm - 1.5, f.y_mm - 1.5, f.x_mm + 1.5, f.y_mm + 1.5];
          const [bx0, by1] = this.pcbToScreen(bb[0], bb[3]);
          const bw = Math.max(12, (bb[2] - bb[0]) * scale);
          const bh = Math.max(12, (bb[3] - bb[1]) * scale);
          const sevColor = f.severity === 'critical' ? '#f43f5e' : f.severity === 'warning' ? '#f59e0b' : '#38bdf8';
          ctx.save();
          if (isSelected) {
            ctx.fillStyle = f.severity === 'critical' ? 'rgba(244, 63, 94, 0.22)' : 'rgba(245, 158, 11, 0.22)';
            ctx.fillRect(bx0, by1, bw, bh);
            ctx.strokeStyle = '#fef08a';
            ctx.lineWidth = 3.2;
            ctx.strokeRect(bx0 - 2, by1 - 2, bw + 4, bh + 4);
            ctx.strokeStyle = sevColor;
            ctx.lineWidth = 2.0;
            ctx.strokeRect(bx0, by1, bw, bh);
          } else {
            ctx.strokeStyle = sevColor;
            ctx.lineWidth = 1.4;
            ctx.setLineDash([4, 3]);
            ctx.strokeRect(bx0, by1, bw, bh);
            ctx.setLineDash([]);
          }
          const tag = `${f.id} ${f.category_label || f.category}`;
          ctx.font = isSelected ? '700 11px "IBM Plex Mono", sans-serif' : '600 10px "IBM Plex Mono", sans-serif';
          const tw = ctx.measureText(tag).width + 8;
          ctx.fillStyle = isSelected ? sevColor : 'rgba(15, 23, 42, 0.78)';
          ctx.fillRect(bx0, by1 - 16, tw, 15);
          ctx.fillStyle = '#ffffff';
          ctx.fillText(tag, bx0 + 4, by1 - 5);
          ctx.restore();
        });
      }
    }

    // 7b. Adaptive Thermal Submodel Window Frame (cyan dashed = cut edge, solid = real PCB edge)
    const windows = res?.data?.submodel_windows || [res?.data?.submodel];
    for (const [k, subMeta] of localFields.entries()) {
      const subWin = windows[k]?.window;
      if (!subWin) continue;
      const xL = subMeta.x0_mm;
      const xR = subMeta.x0_mm + subMeta.w_mm;
      const yB = subMeta.y0_mm;
      const yT = subMeta.y0_mm + subMeta.h_mm;
      const [sxL, syT] = this.pcbToScreen(xL, yT);
      const [sxR, syB] = this.pcbToScreen(xR, yB);
      const ce = subWin.cut_edges || {};
      const drawEdge = (p0x, p0y, p1x, p1y, isCut) => {
        ctx.strokeStyle = isCut ? '#22d3ee' : '#38bdf8';
        ctx.lineWidth = isCut ? 2.0 : 1.5;
        ctx.setLineDash(isCut ? [6, 4] : []);
        ctx.beginPath();
        ctx.moveTo(p0x, p0y);
        ctx.lineTo(p1x, p1y);
        ctx.stroke();
      };
      drawEdge(sxL, syT, sxL, syB, Boolean(ce.left));
      drawEdge(sxR, syT, sxR, syB, Boolean(ce.right));
      drawEdge(sxL, syB, sxR, syB, Boolean(ce.bottom));
      drawEdge(sxL, syT, sxR, syT, Boolean(ce.top));
      ctx.setLineDash([]);

      const nCut = subWin.n_cut_edges ?? ['left', 'right', 'bottom', 'top'].filter((k) => ce[k]).length;
      const badgeTxt = `子模型加密 ${Number(subMeta.dx_mm || 0.5).toFixed(2)}mm · 截断边 ${nCut}/4`;
      ctx.font = '600 10px "IBM Plex Mono", monospace';
      const bw = ctx.measureText(badgeTxt).width + 10;
      const bx = Math.max(6, Math.min(cssW - bw - 6, sxL));
      const by = Math.max(20, syT - 6);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
      ctx.fillRect(bx, by - 14, bw, 16);
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 1;
      ctx.strokeRect(bx, by - 14, bw, 16);
      ctx.fillStyle = '#67e8f9';
      ctx.fillText(badgeTxt, bx + 5, by - 3);
    }

    // 8. Pick marker
    if (st.view.lastPick && st.view.lastPick.layer === activeL1) {
      const [px, py] = this.pcbToScreen(st.view.lastPick.xMm, st.view.lastPick.yMm);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(px, py, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 8b. Highlighted / Focused Gerber Component Callout (drawn on top so it unmistakably pops!)
    if (highlightedComp) {
      const c = highlightedComp;
      const now = performance.now();
      const pulse =
        now < this.highlightPulseUntil
          ? 0.5 + 0.5 * Math.sin(((this.highlightPulseUntil - now) / 140) * Math.PI)
          : 0.75;
      const [bx, by] = this.pcbToScreen(c.x - c.w / 2, c.y + c.h / 2);
      const bwPx = Math.max(10, c.w * scale);
      const bhPx = Math.max(10, c.h * scale);

      // Matched copper pads inside component
      if (Array.isArray(c.pads) && c.pads.length > 0) {
        ctx.fillStyle = 'rgba(251, 191, 36, 0.34)';
        for (const pad of c.pads) {
          const [px, py] = this.pcbToScreen(pad[0] - pad[2] / 2, pad[1] + pad[3] / 2);
          ctx.fillRect(px, py, pad[2] * scale, pad[3] * scale);
        }
      }

      // Outer pulsing glow ring
      const padGrow = 4 + pulse * 4;
      ctx.strokeStyle = `rgba(250, 204, 21, ${(0.45 + 0.45 * pulse).toFixed(2)})`;
      ctx.lineWidth = 2.6;
      ctx.strokeRect(bx - padGrow, by - padGrow, bwPx + padGrow * 2, bhPx + padGrow * 2);

      // Inner solid outline (polygon or bbox)
      ctx.fillStyle = 'rgba(250, 204, 21, 0.18)';
      ctx.strokeStyle = '#fde047';
      ctx.lineWidth = 2.2;
      if (Array.isArray(c.poly) && c.poly.length >= 3) {
        ctx.beginPath();
        c.poly.forEach((pt, idx) => {
          const [px, py] = this.pcbToScreen(pt[0], pt[1]);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.fillRect(bx, by, bwPx, bhPx);
        ctx.strokeRect(bx, by, bwPx, bhPx);
      }

      // Prominent tag pill above component
      const tagText = c.label ? `${c.ref} · ${c.label}` : c.ref;
      ctx.font = '700 11px "IBM Plex Mono", monospace';
      const tw = ctx.measureText(tagText).width + 10;
      const tx = Math.max(6, Math.min(cssW - tw - 6, bx));
      const ty = Math.max(22, by - 10);
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(tx, ty - 15, tw, 17);
      ctx.strokeStyle = '#fde047';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(tx, ty - 15, tw, 17);
      ctx.fillStyle = '#fef08a';
      ctx.fillText(tagText, tx + 5, ty - 3);
    }

    // 8c. Pulsing focus halo for located electrical port / arbitrary rect
    if (this.focusedOverlay && isPulsing && this.focusedOverlay.layer === activeL1) {
      const fo = this.focusedOverlay;
      const fw = Math.max(3, fo.w || 3);
      const fh = Math.max(3, fo.h || 3);
      const [fx, fy] = this.pcbToScreen(fo.x - fw / 2, fo.y + fh / 2);
      const grow = 4 + pulseWave * 7;
      ctx.save();
      ctx.strokeStyle = `rgba(56, 189, 248, ${(0.5 + 0.48 * pulseWave).toFixed(2)})`;
      ctx.lineWidth = 2.8;
      ctx.strokeRect(fx - grow, fy - grow, fw * scale + grow * 2, fh * scale + grow * 2);
      ctx.restore();
    }

    const regionConfig = st.project.electrical;
    if (regionConfig?.enabled && regionConfig.thermal_mode === 'region' && regionConfig.action !== 'dc' &&
        this.dragState?.kind !== 'el_region') {
      const [cx, cy, rw, rh] = regionConfig.region_mm || [];
      if ([cx, cy, rw, rh].every(Number.isFinite) && rw > 0 && rh > 0 && cx >= rw/2 && cy >= rh/2 &&
          cx + rw/2 <= w + 1e-9 && cy + rh/2 <= h + 1e-9) {
        const [left, top] = this.pcbToScreen(cx - rw/2, cy + rh/2);
        ctx.save();
        ctx.fillStyle = 'rgba(183, 112, 255, .10)';
        ctx.fillRect(left, top, rw * scale, rh * scale);
        ctx.lineWidth = 3;
        ctx.strokeStyle = '#281635';
        ctx.strokeRect(left, top, rw * scale, rh * scale);
        ctx.setLineDash([7, 3]);
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#e4b4ff';
        ctx.strokeRect(left, top, rw * scale, rh * scale);
        const label = `加密区  ${+rw.toFixed(3)} × ${+rh.toFixed(3)} mm`;
        ctx.font = '600 12px "Microsoft YaHei", sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        const tw = ctx.measureText(label).width + 12;
        const tx = Math.min(left, cssW - tw), ty = top < 22 ? top : top - 21;
        ctx.fillStyle = '#392452';
        ctx.fillRect(tx, ty, tw, 21);
        ctx.fillStyle = '#f4eaff';
        ctx.fillText(label, tx + 6, ty + 10);
        ctx.restore();
      }
    }

    // 9. Active draw rubber-band box
    if (this.dragState && this.dragState.type === 'draw') {
      const [x0, y0] = this.pcbToScreen(this.dragState.x0, this.dragState.y0);
      const [x1, y1] = this.pcbToScreen(this.dragState.x1, this.dragState.y1);
      ctx.strokeStyle = '#38bdf8';
      ctx.fillStyle = 'rgba(56, 189, 248, 0.2)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 3]);
      ctx.fillRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
      ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
      ctx.setLineDash([]);
    }

    // Ruler / dimensions caption (shifted left of clickable zoom pill)
    ctx.fillStyle = isLightBg ? '#334155' : '#c4c7ce';
    ctx.font = '600 11px "JetBrains Mono", "Consolas", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(
      `L${activeL1}/${totalLayers} · ${w.toFixed(1)} × ${h.toFixed(1)} mm`,
      cssW - 68,
      cssH - 13
    );
    ctx.textAlign = 'left';
    const zoomBtn = typeof document !== 'undefined' ? document.getElementById('btnZoomBadge2D') : null;
    if (zoomBtn) {
      zoomBtn.textContent = `${(st.view.zoom2d || 1).toFixed(2)}×`;
    }
  }
}
