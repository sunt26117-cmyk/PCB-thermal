// Interactive 2D PCB CAD & Lossless Multi-Layer Thermal Map Renderer
// Never clears simulation results on layer switch; samples raw Float32Array on click/hover.

import {
  localFieldMetadata,
  buildColormapLUT,
  computeFieldColorRange,
  computeFocusViewForPoint,
  computeZoomAtCursor,
  extractFieldSlice,
} from './physics-utils.js';
import { sampleBoardTemperature, thermalGeometry } from './thermal-geometry.js';
import { copperPath, paintCopper } from './copper-artwork.js';
import { nearbyVias } from './via-inspector.js';
import { drawThermalMesh } from './thermal-mesh.js';
import { p3PowerFrame } from './p3-power.js';
import { p3FeedbackFrame } from './p3-feedback.js';
import { activeNetwork, refinementRegion, sampleElectricalAtMM, standaloneElectricalView } from './electrical-utils.js';

import { cursors, gridValue, handles, hitMarker, labelBox, markerRect, moveRect, resizeRect } from './canvas-geometry.js';

function networkOutline({ nx, ny, mask }, layer) {
  const path = new Path2D();
  const offset = layer * nx * ny;
  const selected = (x, y) => x >= 0 && x < nx && y >= 0 && y < ny && Boolean(mask[offset + y * nx + x]);
  // Merge each run of exposed cell edges. The mask's first row is at PCB Y=0.
  for (let y = 0; y <= ny; y++) {
    let start = -1;
    for (let x = 0; x <= nx; x++) {
      if (selected(x, y - 1) !== selected(x, y)) {
        if (start < 0) start = x;
      } else if (start >= 0) {
        path.moveTo(start, ny - y);
        path.lineTo(x, ny - y);
        start = -1;
      }
    }
  }
  for (let x = 0; x <= nx; x++) {
    let start = -1;
    for (let y = 0; y <= ny; y++) {
      if (selected(x - 1, y) !== selected(x, y)) {
        if (start < 0) start = y;
      } else if (start >= 0) {
        path.moveTo(x, ny - start);
        path.lineTo(x, ny - y);
        start = -1;
      }
    }
  }
  return path;
}

export class PCBEditor2D {
  constructor(
    canvas,
    { onSelect, onSelectComponent, onAddRect, onTransformRect, onContextMenu, onPickTemp, onViaPick, onHover, onElectricalAction }
  ) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onSelect = onSelect;
    this.onSelectComponent = onSelectComponent;
    this.onAddRect = onAddRect;
    this.onTransformRect = onTransformRect;
    this.onContextMenu = onContextMenu;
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
    this.elNetOutline = null;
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
    if (!st || st.meshInspecting) return null;
    return hitMarker(st, xMm, yMm, this.lastTransform.scale);
  }

  _selectedRect() {
    const st = this.stateRef;
    if (!st || st.meshInspecting || st.view.tool2d !== 'select') return null;
    const r = markerRect(st, st.view.selectedItem);
    return r && r.layer === st.view.activeLayer+1 ? r : null;
  }

  _handleAt(x, y) {
    const { scale } = this.lastTransform;
    return handles(this._selectedRect(), scale).find(h =>
      Math.max(Math.abs(h.x-x), Math.abs(h.y-y))*scale <= 5.5)?.dir;
  }

  _snap(e) {
    return e.altKey ? 0 : Number(this.stateRef.view.snap2d) || 0;
  }

  _commit(hit, original, rect) {
    if (!rect || original.locked || this.stateRef.meshInspecting) return;
    if (['x', 'y', 'a', 'c'].some(k => Math.abs(rect[k]-original[k]) > 1e-8)) {
      this.onTransformRect?.(hit, rect, true, true);
    }
  }

  nudge(dxMm, dyMm) {
    const original = this._selectedRect();
    if (!original || original.locked || this.dragState || this.spaceHeld) return false;
    const { w, h } = this.lastTransform;
    this._commit(this.stateRef.view.selectedItem, original,
      moveRect(original, original.x+dxMm, original.y+dyMm, w, h));
    this.render();
    return true;
  }

  cancelDrag() {
    const ds = this.dragState;
    if (!ds) return false;
    this.dragState = null;
    if (this.canvas.hasPointerCapture(ds.pointerId)) this.canvas.releasePointerCapture(ds.pointerId);
    this._updateCursor();
    this.render();
    return true;
  }

  _preview(ds, x, y, e) {
    const { w, h } = this.lastTransform;
    const snap = this._snap(e);
    if (ds.type === 'draw') {
      ds.x0 = Math.min(w, Math.max(0, gridValue(ds.originX, snap)));
      ds.y0 = Math.min(h, Math.max(0, gridValue(ds.originY, snap)));
      ds.x1 = Math.min(w, Math.max(0, gridValue(x, snap)));
      ds.y1 = Math.min(h, Math.max(0, gridValue(y, snap)));
      ds.preview = { x: (ds.x0+ds.x1)/2, y: (ds.y0+ds.y1)/2,
        a: Math.abs(ds.x1-ds.x0), c: Math.abs(ds.y1-ds.y0) };
    } else {
      const dx = x-ds.originX, dy = y-ds.originY;
      if (Math.hypot(dx,dy)*this.lastTransform.scale < 3) {
        ds.preview = null;
        return;
      }
      const r = ds.original;
      ds.preview = ds.handle ? resizeRect(r, ds.handle, dx, dy, w, h, snap)
        : moveRect(r, r.x+dx, r.y+dy, w, h, snap);
    }
    ds.pointer = this.pcbToScreen(x, y);
  }

  _validDrag(ds) {
    const { view, projectRevision, meshInspecting } = this.stateRef;
    if (view.viewportTab && view.viewportTab !== '2d') return false;
    if (ds.type === 'pan') return true;
    if (meshInspecting || ds.tool !== view.tool2d || ds.layer !== view.activeLayer ||
        ds.revision !== projectRevision || ds.network !== view.networkIndex) return false;
    return ds.type !== 'transform' || (view.selectedItem?.kind === ds.hit.kind &&
      view.selectedItem?.index === ds.hit.index);
  }

  _finishDraw(ds, e) {
    const { w, h, scale } = this.lastTransform;
    // Quantize edges first so centering an odd width never shifts the box off the board.
    const region = refinementRegion(ds.x0, ds.y0, ds.x1, ds.y1, w, h);
    const [x, y, a, c] = region || [0, 0, 0, 0];
    const size = Math.min(a, c);
    const common = { layer: this.stateRef.view.activeLayer+1, shiftKey: Boolean(e.shiftKey) };
    if (ds.kind === 'el_region') {
      if (size*scale >= 3) this.onElectricalAction?.(ds.kind, { region_mm: region });
    } else if (ds.kind === 'el_in' || ds.kind === 'el_out' || ds.kind === 'el_rect') {
      if (size >= .4) {
        this.onElectricalAction?.(ds.kind, {
          ...common, ...(ds.kind === 'el_rect' ? {} : { mode: 'rect' }),
          x_mm: x, y_mm: y, w_mm: a, h_mm: c,
        });
      } else if (ds.kind !== 'el_rect') {
        const radius = Math.max(.8, 12/Math.max(scale, 1));
        const via = !e.altKey && this._findNearestVia(ds.originX, ds.originY, radius);
        this.onElectricalAction?.(ds.kind, {
          ...common, ...(via ? { mode: 'via', via_index: via.via_index } : { mode: 'point' }),
          x_mm: Math.min(w, gridValue(via ? via.x_mm : ds.x0, .01)),
          y_mm: Math.min(h, gridValue(via ? via.y_mm : ds.y0, .01)),
        });
      }
    } else if (size >= .6) {
      this.onAddRect?.(ds.kind, { ...common, x, y, a, c });
    }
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

  _updateCursor(x, y) {
    if (this.dragState?.type === 'transform') {
      this.canvas.style.cursor = cursors[this.dragState.handle] || 'move';
      return;
    }
    if (this.dragState && (this.dragState.type === 'pan' || (this.dragState.type === 'pan-or-click' && this.dragState.panned))) {
      this.canvas.style.cursor = 'grabbing';
      return;
    }
    if (this.spaceHeld) {
      this.canvas.style.cursor = 'grab';
      return;
    }
    const tool = this.stateRef?.view?.tool2d || 'select';
    if (tool === 'select' && x != null && !this.stateRef.meshInspecting) {
      const handle = this._handleAt(x, y);
      const hit = !handle && this._hitTest(x, y);
      this.canvas.style.cursor = handle ? cursors[handle] :
        hit ? (markerRect(this.stateRef, hit).locked ? 'pointer' : 'move') : 'default';
      return;
    }
    if (
      tool === 'heatsink' ||
      tool === 'hybrid_win' ||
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

  _drawPillLabel(ctx, text, x, y, options = {}) {
    const { cssW, cssH } = this.lastTransform;
    if (this.stateRef.view.showMarkerLabels === false || x < -100 || x > cssW+20 || y < -20 || y > cssH+20) return;
    this.labels.push([ctx, text, x, y, options]);
  }

  _paintPill(ctx, text, x, y, { bg = 'rgba(15, 23, 42, 0.84)', fg = '#f8fafc', border = null, font = '600 10.5px "JetBrains Mono", "Consolas", monospace' } = {}) {
    ctx.save();
    ctx.font = font;
    const padX = 4;
    const h = 15;
    const tw = ctx.measureText(text).width;
    const { cssW, cssH } = this.lastTransform;
    const b = labelBox(this.labelBoxes, x, y-h+3, tw+padX*2, h, cssW, cssH);
    if (b) {
      ctx.beginPath();
      ctx.roundRect(b.x, b.y, b.width, h, 5);
      ctx.fillStyle = bg;
      ctx.fill();
      if (border) {
        ctx.strokeStyle = border;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = fg;
      ctx.fillText(text, b.x+padX, b.y+h/2, b.width-padX*2);
    }
    ctx.restore();
  }

  _drawSelection(ctx, r, scale) {
    if (!r) return;
    const [cx, cy] = this.pcbToScreen(r.x, r.y);
    const width = Math.max(12, r.a*scale), height = Math.max(12, r.c*scale);
    ctx.save();
    ctx.strokeStyle = '#172036';
    ctx.lineWidth = 3.5;
    ctx.strokeRect(cx-width/2, cy-height/2, width, height);
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 1.8;
    ctx.strokeRect(cx-width/2, cy-height/2, width, height);
    ctx.strokeStyle = '#172036';
    ctx.fillStyle = '#fde047';
    ctx.lineWidth = 1.3;
    for (const pos of handles(r, scale)) {
      const [hx, hy] = this.pcbToScreen(pos.x, pos.y);
      ctx.fillRect(hx-3.5, hy-3.5, 7, 7);
      ctx.strokeRect(hx-3.5, hy-3.5, 7, 7);
    }
    ctx.restore();
  }

  _drawDimensions(ctx, ds) {
    const { x, y, a, c } = ds.preview;
    const [px, py] = ds.pointer;
    const { cssW, cssH } = this.lastTransform;
    const text = 'X ' + x.toFixed(2) + '  Y ' + y.toFixed(2) +
      '   |   ' + a.toFixed(2) + ' × ' + c.toFixed(2) + ' mm';
    ctx.save();
    ctx.font = '600 11px "JetBrains Mono", Consolas, monospace';
    const width = Math.min(cssW-12, ctx.measureText(text).width+18);
    const left = Math.max(6, Math.min(cssW-width-6, px+18+width < cssW ? px+14 : px-width-14));
    const top = Math.max(6, Math.min(cssH-32, py > 50 ? py-38 : py+16));
    ctx.beginPath();
    ctx.roundRect(left, top, width, 25, 6);
    ctx.fillStyle = 'rgba(12, 23, 38, .94)';
    ctx.fill();
    ctx.strokeStyle = '#7dd3fc';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, left+9, top+13, width-18);
    ctx.restore();
  }

  _bindEvents() {
    // Suppress browser context menu so right-click drag panning works cleanly without popups
    this.canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
    });

    // Spacebar temporary pan mode (standard CAD convention)
    window.addEventListener('keydown', (e) => {
      if (e.defaultPrevented || e.code !== 'Space' || e.shiftKey || e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = document.activeElement?.tagName;
      if (['INPUT','TEXTAREA','SELECT','BUTTON'].includes(tag) ||
          document.activeElement?.isContentEditable || document.querySelector('dialog[open]')) return;
      if (this.stateRef?.view?.viewportTab === '2d') {
        e.preventDefault();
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

    window.addEventListener('blur', () => {
      this.spaceHeld = false;
      this.cancelDrag();
      this._updateCursor();
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.stateRef || this.dragState) return;
      this._cancelFocusAnim();
      const [xMm, yMm] = this.screenToPCB(e.clientX, e.clientY);
      const tool = this.stateRef.view.tool2d;

      // Right-click stays a potential menu until the pan threshold is crossed.
      if (e.button === 2 || e.button === 1 || (e.button === 0 && (this.spaceHeld || this.stateRef.meshInspecting))) {
        e.preventDefault();
        this.dragState = {
          type: 'pan', pointerId: e.pointerId,
          context: e.button === 2 && !this.stateRef.meshInspecting && !this.spaceHeld,
          startClient: [e.clientX, e.clientY],
          startPan: [...(this.stateRef.view.pan2d || [0, 0])],
          panned: false, xMm, yMm,
        };
        this.canvas.setPointerCapture(e.pointerId);
        this._updateCursor();
        return;
      }

      if (e.button !== 0) return;
      const start = {
        pointerId: e.pointerId, originX: xMm, originY: yMm, tool,
        layer: this.stateRef.view.activeLayer, revision: this.stateRef.projectRevision,
        network: this.stateRef.view.networkIndex,
      };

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
          const snapped = !e.altKey && this._findNearestVia(xMm, yMm, snapRadius);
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
        tool === 'heatsink' ||
        tool === 'hybrid_win' ||
        tool === 'source' ||
        tool === 'probe' ||
        tool === 'pad' ||
        tool === 'el_in' ||
        tool === 'el_out' ||
        tool === 'el_region' ||
        tool === 'el_rect'
      ) {
        this.dragState = { ...start, type: 'draw', kind: tool };
        this._preview(this.dragState, xMm, yMm, e);
        this.canvas.setPointerCapture(e.pointerId);
        return;
      }

      const handle = this._handleAt(xMm, yMm);
      const hit = handle ? this.stateRef.view.selectedItem : this._hitTest(xMm, yMm);
      if (hit) {
        const original = markerRect(this.stateRef, hit);
        this.onSelect?.(hit);
        if (!original || original.locked) return;
        this.dragState = { ...start, type: 'transform', hit, original, handle };
        this.canvas.setPointerCapture(e.pointerId);
        this._updateCursor();
      } else {
        // Left-drag on empty space smoothly pans; short click selects component or picks temperature
        this.dragState = {
          ...start, type: 'pan-or-click',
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

      const ds = this.dragState;
      if (ds) {
        if (e.pointerId !== ds.pointerId) return;
        if (ds.type === 'pan' || ds.type === 'pan-or-click') {
          const dx = e.clientX - ds.startClient[0];
          const dy = e.clientY - ds.startClient[1];
          if (!ds.panned && Math.hypot(dx, dy) > 4) {
            ds.panned = true;
            this._updateCursor();
          }
          if (ds.panned) {
            this.stateRef.view.pan2d = [ds.startPan[0]+dx, ds.startPan[1]+dy];
            this.render();
          }
          return;
        }
        this._preview(ds, xMm, yMm, e);
        this.render();
        return;
      }

      this._updateCursor(xMm, yMm);

      if (this.onHover) {
        const w = this.stateRef.board?.w || this.stateRef.project.w;
        const h = this.stateRef.board?.h || this.stateRef.project.h;
        if (xMm >= 0 && xMm <= w && yMm >= 0 && yMm <= h) {
          let tempC = null;
          let riseK = null;
          let cellTempC = null;
          let cellMm = null;
          let source = null;
          if (!standaloneElectricalView(this.stateRef)) {
            const s = sampleBoardTemperature(this.stateRef, {
              layer: this.stateRef.view.activeLayer + 1, xMm, yMm,
            });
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

    for (const event of ['pointercancel', 'lostpointercapture']) {
      this.canvas.addEventListener(event, e => {
        if (e.pointerId === this.dragState?.pointerId) this.cancelDrag();
      });
    }
    this.canvas.addEventListener('pointerup', (e) => {
      const ds = this.dragState;
      if (!ds || ds.pointerId !== e.pointerId) return;
      if (!this._validDrag(ds)) {
        this.cancelDrag();
        return;
      }
      this.dragState = null;
      const [endX, endY] = this.screenToPCB(e.clientX, e.clientY);
      if (ds.type === 'draw' || ds.type === 'transform') this._preview(ds, endX, endY, e);
      this._updateCursor(endX, endY);
      if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
      if (ds.context && !ds.panned && !this.stateRef.meshInspecting &&
          Math.hypot(e.clientX-ds.startClient[0], e.clientY-ds.startClient[1]) <= 4) {
        const hit = this._hitTest(ds.xMm, ds.yMm);
        if (hit) {
          this.onSelect?.(hit);
          this.onContextMenu?.(hit, { clientX: e.clientX, clientY: e.clientY });
        }
        return;
      }
      if (ds.type === 'pan-or-click' && !ds.panned) {
        const comp = this._hitTestComponent(ds.xMm, ds.yMm);
        if (comp && this.onSelectComponent) {
          this.onSelectComponent(comp);
        } else {
          if (this.onSelect) this.onSelect(null);
          if (thermalGeometry(this.stateRef) && !standaloneElectricalView(this.stateRef)) {
            this._emitPick(ds.xMm, ds.yMm);
          }
        }
      } else if (ds.type === 'draw') {
        this._finishDraw(ds, e);
        this.render();
      } else if (ds.type === 'transform') {
        this._commit(ds.hit, ds.original, ds.preview);
        this.render();
      }
    });

    // Cursor-anchored smooth wheel zoom (0.35x to 20x)
    this.canvas.addEventListener(
      'wheel',
      (e) => {
        if (!this.stateRef) return;
        e.preventDefault();
        if (this.dragState) return;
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
    if (!Number.isFinite(xMm) || !Number.isFinite(yMm) || xMm < 0 || xMm > w || yMm < 0 || yMm > h) return;
    const sample = standaloneElectricalView(st) ? null :
      sampleBoardTemperature(st, { layer: st.view.activeLayer + 1, xMm, yMm });
    if (this.onPickTemp) {
      this.onPickTemp({
        layer: st.view.activeLayer + 1,
        xMm,
        yMm,
        tempC: sample ? sample.bilinearTempC : null,
        riseK: sample ? sample.bilinearRiseK : null,
        cellTempC: sample ? sample.tempC : null,
        bilinearTempC: sample ? sample.bilinearTempC : null,
        cellMm: sample ? sample.cellMm : null,
        source: sample ? sample.source : null,
        momentLabel: (sample && st.result.data.moment_labels?.[st.view.momentIdx]) || '预览',
      });
    }
  }

  render(state) {
    if (state) this.stateRef = state;
    const ds = this.dragState;
    if (ds && !this._validDrag(ds)) {
      this.dragState = null;
      if (this.canvas.hasPointerCapture(ds.pointerId)) this.canvas.releasePointerCapture(ds.pointerId);
      this._updateCursor();
    }
    // A live mesh belongs to the current board. Never blend in the previous
    // run's temperatures, current maps, diagnostics or pending edit handles.
    const st = this.stateRef?.meshInspecting
      ? { ...this.stateRef, result: {}, electricalRuntime: { stale: true },
          view: { ...this.stateRef.view, tool2d: 'select', selectedItem: null, showThermalOverlay: false } }
      : this.stateRef;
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
    const stageKey = document.documentElement.dataset.stageBg || 'slate';
    const isLightBg = stageKey === 'midgray' || stageKey === 'light' ||
      (stageKey === 'slate' && document.documentElement.dataset.theme === 'light');
    const stageBg = rootStyle.getPropertyValue('--stage-bg').trim() ||
      rootStyle.getPropertyValue('--bg-stage').trim() || (isLightBg ? '#dfe4ec' : '#14171c');
    this.labels = [];
    this.labelBoxes = [];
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
    const isOuter = layerIdx === 0 || layerIdx === (st.board?.layers || st.project.layers) - 1;
    const path = copperPath(st.board?.copper_vectors?.[layerIdx]);
    const high = hiEntry?.w > 0 && hiEntry?.h > 0 && hiEntry?.data;
    if (path) {
      const substrate = copperPath(st.board.copper_domain);
      const base = isOuter ? '#12342e' : '#1a2430';
      if (substrate) paintCopper(ctx, substrate, ox, oy + h * scale, scale, -scale, base);
      else {
        ctx.fillStyle = base;
        ctx.fillRect(ox, oy, w * scale, h * scale);
      }
      paintCopper(ctx, path, ox, oy + h * scale, scale, -scale, isOuter ? '#d09844' : '#bc7e3e');
    } else if (high || fillGrid?.length) {
      const key = high ? hiEntry : fillGrid;
      if (this.copperRasterKey !== key || this.copperRasterOuter !== isOuter) {
        const nx = high ? hiEntry.w : fillGrid[0].length;
        const ny = high ? hiEntry.h : fillGrid.length;
        this.copperOffscreen.width = nx;
        this.copperOffscreen.height = ny;
        const octx = this.copperOffscreen.getContext('2d');
        const image = octx.createImageData(nx, ny);
        const bytes = high ? atob(hiEntry.data) : null;
        const bg = isOuter ? [18, 52, 46] : [26, 36, 48];
        const cu = high ? (isOuter ? [208, 152, 68] : [188, 126, 62]) :
          (isOuter ? [196, 142, 66] : [178, 122, 62]);
        for (let y = 0; y < ny; y++) {
          const src = ny - 1 - y;
          for (let x = 0; x < nx; x++) {
            const val = high ? bytes.charCodeAt(src * nx + x) : fillGrid[src][x];
            if (val < 0) continue;
            const o = (y * nx + x) * 4;
            for (let c = 0; c < 3; c++) image.data[o + c] = bg[c] + val / 255 * (cu[c] - bg[c]);
            image.data[o + 3] = 255;
          }
        }
        octx.putImageData(image, 0, 0);
        this.copperRasterKey = key;
        this.copperRasterOuter = isOuter;
      }
      ctx.imageSmoothingEnabled = Boolean(high);
      ctx.drawImage(this.copperOffscreen, ox, oy, w * scale, h * scale);
    } else {
      ctx.fillStyle = '#143831';
      ctx.fillRect(ox, oy, w * scale, h * scale);
    }

    // 2. Active Physical Field Overlay: Temperature OR Current Density (J_A_mm2) OR Voltage Drop (drop_mV)
    const geometry = !standaloneElectricalView(st) && thermalGeometry(st);
    const res = geometry ? st.result : {};
    const localFields = localFieldMetadata(res?.data);
    const overlayMode = st.view.fieldOverlayMode || 'temperature';
    const elMaps = st.electricalRuntime?.decodedMaps;
    const elNetHighlight = st.electricalRuntime?.networkHighlight;
    let drewTemperature = false;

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
          const b = computeFieldColorRange(
            res.fieldData,
            meta,
            momentArg,
            st.view.caseIdx,
            scope,
            amb,
            geometry.fill,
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
          const fRow = geometry.fill?.[layerIdx]?.[sy];
          for (let x = 0; x < meta.nx; x++) {
            const o = (y * meta.nx + x) * 4;
            if (fRow && fRow[x] < 0) {
              d[o + 3] = 0;
              continue;
            }
            const val = slice[sy * meta.nx + x];
            if (!Number.isFinite(val) || minRise === null) continue;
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
        drewTemperature = true;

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
                if (!Number.isFinite(val) || minRise === null) {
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

    // Draw only the network boundary over temperature so the conductor retains its field colors.
    if (this.elNetOutline?.highlight !== elNetHighlight) this.elNetOutline = null;
    if (
      elNetHighlight &&
      layerIdx < elNetHighlight.layers &&
      (overlayMode === 'temperature' || !elMaps?.[overlayMode])
    ) {
      const { nx: mnx, ny: mny, pitch_mm: mpitch, origin_mm: morig, mask: mmask } = elNetHighlight;
      const [mx0, my0] = this.pcbToScreen(morig[0], morig[1] + mny * mpitch);
      if (drewTemperature) {
        if (this.elNetOutline?.layer !== layerIdx) {
          this.elNetOutline = { highlight: elNetHighlight, layer: layerIdx, path: networkOutline(elNetHighlight, layerIdx) };
        }
        const cellSize = mpitch * scale;
        ctx.save();
        ctx.translate(mx0, my0);
        ctx.scale(cellSize, cellSize);
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.85)';
        ctx.lineWidth = 1.25 / cellSize;
        ctx.lineCap = 'square';
        ctx.stroke(this.elNetOutline.path);
        ctx.restore();
      } else {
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
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(this.elMaskOffscreen, mx0, my0, mnx * mpitch * scale, mny * mpitch * scale);
        }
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
    if (!path && vias.length > 0) {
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

    // Render an uncommitted transform in place, without mutating project or history.
    const preview = (kind, index) => {
      const drag = this.dragState;
      return drag?.type === 'transform' && drag.hit.kind === kind && drag.hit.index === index
        ? drag.preview : null;
    };
    const editedMarker = (kind, idx, row, start) => {
      const r = preview(kind, idx);
      return r ? [...row.slice(0, start), r.x, r.y, r.a, r.c, ...row.slice(start+4)] : row;
    };
    const editedElectrical = (kind, idx, row) => {
      const r = preview(kind, idx);
      return r ? { ...row, x_mm: r.x, y_mm: r.y, w_mm: r.a, h_mm: r.c } : row;
    };
    const markerColors = {
      bg: isLightBg ? 'rgba(255,255,255,.95)' : 'rgba(15,23,42,.92)',
      fg: isLightBg ? '#142034' : '#f8fafc',
    };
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
      this._drawPillLabel(ctx, label, sx+2, sy-5, {
        ...markerColors, border: isBlock ? '#94a3b8' : '#ec4899',
      });
    };

    (st.project.pads || []).forEach((item, idx) => {
      const pad = editedMarker('pad', idx, item, 1);
      const sel = st.view.selectedItem?.kind === 'pad' && st.view.selectedItem?.index === idx;
      drawPadBox(pad[0], pad[1], pad[2], pad[3], pad[4], `TIM${idx+1}`, sel, false);
    });

    (st.project.heatsinkBlocks || []).forEach((blk, idx) => {
      const sel = st.view.selectedItem?.kind === 'heatsink' && st.view.selectedItem?.index === idx;
      (blk.pads || []).forEach(item => {
        const pad = editedMarker('heatsink', idx, item, 1);
        drawPadBox(pad[0], pad[1], pad[2], pad[3], pad[4], blk.name || 'HS', sel, true);
      });
    });

    // 6. Heat Sources (MOS / Shunt)
    const {schedule,feedback} = st.result?.data?.independent_thermal ?? {};
    const scheduled = feedback || schedule || (st.project.independent_pitch_mm != null &&
      (st.project.runMode === 'multistage' || st.project.nonlinear?.enabled));
    const applied = st.result && !st.result.stale && !standaloneElectricalView(st)
      ? p3FeedbackFrame(feedback,st.view.momentIdx) ?? p3PowerFrame(schedule,st.view.momentIdx) : null;
    const nowMs = performance.now();
    const isPulsing = nowMs < this.highlightPulseUntil;
    const pulseWave = isPulsing ? 0.5 + 0.5 * Math.sin(((this.highlightPulseUntil - nowMs) / 140) * Math.PI) : 0;

    (st.project.sources || []).forEach((row, idx) => {
      const [name, l, x, y, a, c, pw] = editedMarker('source', idx, row, 2);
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
        const watts = applied?.values?.[(feedback ?? schedule).names.indexOf(name)];
        const label = !scheduled ? `${name} (${pw}W)` : !Number.isFinite(watts) ? name
          : `${name} (${applied.step ? '' : feedback ? '稳态 ' : '平均 '}${Number(watts.toPrecision(5))} W)`;
        this._drawPillLabel(ctx, label, sx + 2, sy - 5, {
          bg: sel ? 'rgba(15, 23, 42, 0.92)' : isLightBg ? 'rgba(255, 255, 255, 0.92)' : 'rgba(15, 23, 42, 0.84)',
          fg: sel ? '#fef08a' : isLightBg ? '#0f172a' : '#f8fafc',
          border: sel ? '#fde047' : '#fb7185',
        });
      }
    });

    // 7. Probes
    (st.project.probes || []).forEach((row, idx) => {
      const [name, l, x, y, a, c] = editedMarker('probe', idx, row, 2);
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
        (elCfg.rects || []).forEach((item, idx) => {
          const r = editedElectrical('el_rect', idx, item);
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
            this._drawPillLabel(ctx, `Cu${idx+1}`, sx+2, sy-5, { ...markerColors, border: '#f59e0b' });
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

      (activeNetwork(elCfg, st.view.networkIndex).ports || []).forEach((item, idx) => {
        const port = editedElectrical('el_port', idx, item);
        const isIn = port.role === 'in';
        const isHere = port.layer === activeL1 || port.via_index != null;
        const fillCol = isIn ? 'rgba(16, 185, 129, 0.30)' : 'rgba(56, 189, 248, 0.30)';
        const strokeCol = isIn ? '#10b981' : '#38bdf8';
        const portColors = { ...markerColors, border: strokeCol };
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
          this._drawPillLabel(ctx, `${port.name}(V${port.via_index})`, sx+8, sy-4, portColors);
        } else if (port.w_mm > 0 && port.h_mm > 0) {
          const [sx, sy] = this.pcbToScreen(port.x_mm - port.w_mm / 2, port.y_mm + port.h_mm / 2);
          ctx.fillStyle = isHere ? fillCol : 'rgba(148, 163, 184, 0.08)';
          ctx.strokeStyle = isHere ? strokeCol : 'rgba(148, 163, 184, 0.4)';
          ctx.lineWidth = isHere ? 2.0 : 1.0;
          ctx.fillRect(sx, sy, port.w_mm * scale, port.h_mm * scale);
          ctx.strokeRect(sx, sy, port.w_mm * scale, port.h_mm * scale);
          if (isHere) {
            this._drawPillLabel(ctx, port.name, sx+2, sy-5, portColors);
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
          this._drawPillLabel(ctx, `${port.name}(点预览)`, sx+9, sy+3, portColors);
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
      const [cx, cy, rw, rh] = editedMarker('el_region', 0, regionConfig.region_mm || [], 0);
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
        this._drawPillLabel(ctx, label, left, top-5, { ...markerColors, border: '#a78bfa' });
        ctx.restore();
      }
    }

    const editing = this.dragState?.type === 'transform' && this.dragState.preview;
    const selected = editing || this._selectedRect();
    for (const pos of handles(selected, scale)) {
      const [x, y] = this.pcbToScreen(pos.x, pos.y);
      this.labelBoxes.push({ x: x-4, y: y-4, width: 8, height: 8 });
    }
    for (const args of this.labels) this._paintPill(...args);
    this._drawSelection(ctx, selected, scale);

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

    if (this.dragState?.preview) this._drawDimensions(ctx, this.dragState);
    const zoomBtn = typeof document !== 'undefined' ? document.getElementById('btnZoomBadge2D') : null;
    if (zoomBtn) {
      zoomBtn.textContent = `${(st.view.zoom2d || 1).toFixed(2)}×`;
    }
  }
}
