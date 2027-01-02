"""Band-limited passive fits in the exact units of spice._part."""
import math
import re

import numpy as np
from scipy.optimize import least_squares

from .spice import _FIELDS


def number(value, low, high, label):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f'{label} 应在 {low} 到 {high} 之间')
    return float(value)


def read_curve(text):
    if not isinstance(text, str) or not 0 < len(text) <= 512000:
        raise ValueError('请输入不超过 512000 字符的阻抗曲线')
    lines = [s.strip() for s in text.lstrip('\ufeff').splitlines()
             if s.strip() and not s.lstrip().startswith('#')]
    if not 7 <= len(lines) <= 5001:
        raise ValueError('需要单位表头和 6 至 5000 个频点，单点无法拟合')
    sep = next((c for c in ',;\t' if c in lines[0]), None)
    if re.search(r'm[Hh][Zz]', lines[0]):
        raise ValueError('请使用 MHz 表示兆赫，不支持 mHz')
    header = [re.sub(r'[\s()\[\]_]', '', s.strip().strip('"').lower())
              .replace('ω', 'ohm').replace('°', 'deg') for s in lines[0].split(sep)]
    match = re.fullmatch(r'(?:frequency|freq|f|频率)?([kmg]?hz)', header[0])
    if not match:
        raise ValueError('首列请标明 Hz、kHz、MHz 或 GHz')
    scale = dict(hz=1, khz=1e3, mhz=1e6, ghz=1e9)[match[1]]
    polar = header[1:] in (['|z|ohm', 'phasedeg'], ['zohm', 'phasedeg'],
                           ['magnitudeohm', 'phasedeg'])
    if not polar and header[1:] != ['rohm', 'xohm']:
        raise ValueError('需要 R(Ω),X(Ω) 或 |Z|(Ω),Phase(°)，仅幅值无法可靠确定参数')
    rows = []
    for i, line in enumerate(lines[1:], 2):
        cells = [s.strip().strip('"') for s in line.split(sep)]
        if len(cells) != 3 or any(not re.fullmatch(
                r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?', s) for s in cells):
            raise ValueError(f'数据第 {i} 行需要三列有限数字')
        f, a, b = map(float, cells)
        f *= scale
        if not 1e-3 <= f <= 1e12 or (rows and f <= rows[-1][0]):
            raise ValueError(f'第 {i} 行频率须严格递增，范围 0.001 Hz 至 1 THz')
        if polar and not -90 <= b <= 90:
            raise ValueError(f'第 {i} 行无源器件相位须在 ±90° 内')
        if not 0 <= a <= 1e15 or not math.isfinite(b):
            raise ValueError(f'第 {i} 行需要非负电阻或幅值及有限数据')
        z = a * np.exp(1j * np.deg2rad(b)) if polar else complex(a, b)
        if not 1e-12 <= abs(z) <= 1e15:
            raise ValueError(f'第 {i} 行阻抗无效，请检查正幅值、非负电阻及单位')
        rows.append((f, z))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def fit(cfg):
    kind = cfg.get('kind')
    if kind not in ('L', 'FB', 'C'):
        raise ValueError('仅支持 L、FB、C')
    f, z = read_curve(cfg.get('text'))
    lo = number(cfg.get('start_Hz', f[0].item()), f[0], f[-1], '起频 Hz')
    hi = number(cfg.get('stop_Hz', f[-1].item()), lo, f[-1], '止频 Hz')
    keep = (f >= lo) & (f <= hi)
    f, z = f[keep], z[keep]
    if len(f) < 6 or f[-1] / f[0] < 1.2:
        raise ValueError('选区至少需要 6 点，最高频须达到最低频的 1.2 倍')
    rms_limit = number(cfg.get('rms_pct', 5), .001, 100, 'RMS %')
    max_limit = number(cfg.get('max_pct', 10), rms_limit, 100, '最大误差 %')
    w = 2 * np.pi * f
    mag = abs(z)
    fields = _FIELDS[kind]
    fixed = {}
    if kind == 'C':
        # X/w = ESL - (1/C)/w². Estimate slopes over separated pairs.
        half = len(f) // 2
        y = z.imag / w
        t = 1 / w**2
        inv = np.median((y[-half:] - y[:half]) / (t[:half] - t[-half:]))
        init = dict(pF=1e12/max(inv, 1), esr_ohm=np.median(z.real),
                    esl_nH=1e9*np.median(y[-half:] + inv*t[-half:]))

        def model(p):
            c, r, l = p
            return r + 1j*(w*l*1e-9 - 1e12/(w*c))
    else:
        dcr = number(cfg.get('dcr_ohm'), *fields['dcr_ohm'], '固定 DCR Ω')
        fixed['dcr_ohm'] = dcr
        init = dict(nH=1e9*np.median(z.imag / w))
        if kind == 'FB':
            # Invert the parallel branch to separate conductance and susceptance.
            adm = 1 / np.where(abs(z-dcr) > 1e-15, z-dcr, 1e-15)
            init.update(nH=1e9/max(np.median(-w*adm.imag), 1e-9),
                        ohm=1/max(np.median(adm.real), 1e-12))

        def model(p):
            x = 1j*w*p[0]*1e-9
            return dcr + (x if kind == 'L' else x*p[1]/(x+p[1]))

    def residual(u):
        delta = (model(np.exp(u)) - z) / mag
        return np.concatenate((delta.real, delta.imag))

    bounds = np.log(np.maximum(1e-12, np.array([fields[k] for k in init]).T))
    start = np.clip(np.log(np.maximum(list(init.values()), 1e-10)), *bounds)
    sol = least_squares(residual, start, bounds=bounds, loss='soft_l1',
                        f_scale=.02, x_scale='jac', max_nfev=200)
    p = np.exp(sol.x)
    params = {k: float(np.clip(v, *fields[k])) for k, v in zip(init, p)}
    pred = model(list(params.values()))
    err = 100*abs(pred-z)/mag
    rms, peak = float(np.sqrt(np.mean(err**2))), float(err.max())
    # Weakest log-parameter direction, normalized per sample. Use raw
    # sensitivities because scipy scales the Jacobian for robust loss.
    jac = np.column_stack([(residual(sol.x+h)-residual(sol.x-h))/2e-5
                           for h in np.eye(len(p))*1e-5])
    sensitivity = np.linalg.svd(jac, compute_uv=False)[-1]/math.sqrt(len(f))
    reason = ''
    if not sol.success or rms > rms_limit or peak > max_limit or (
            kind != 'C' and np.any(z.imag <= 0)):
        reason = '模型频带不适用，请检查固定参数、寄生效应或自谐振'
    elif np.any(sol.active_mask) or sensitivity < max(.005, 3*rms/100):
        reason = '参数触及边界或选区信息不足，无法可靠辨识'
    return dict(action='impedance_fit', params={**fixed, **params}, applicable=not reason,
                reason=reason, rms_pct=rms, max_pct=peak,
                curve=np.column_stack((f, z.real, z.imag, pred.real, pred.imag, err)).tolist())
