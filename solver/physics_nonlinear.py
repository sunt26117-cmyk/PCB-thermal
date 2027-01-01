"""Electro-thermal nonlinear coupling, natural convection, radiation, and copper k(T)."""
from bisect import bisect_right
from operator import itemgetter
import numpy as np
from scipy.sparse import issparse
from pcbthermal.geometry import tim_fraction

SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant W/(m^2*K^4)


def air_properties(T_film_C):
    """Dry air thermophysical properties at 1 atm around T_film_C (-20..200 C)."""
    T_K = max(220.0, min(550.0, float(T_film_C) + 273.15))
    beta = 1.0 / T_K
    # Smooth power-law fits accurate within ~1.5% over 250..500 K
    r = T_K / 300.0
    k = 0.0263 * (r ** 0.85)
    nu = 1.589e-5 * (r ** 1.72)
    alpha = 2.25e-5 * (r ** 1.74)
    pr = nu / alpha
    return dict(k=k, nu=nu, alpha=alpha, pr=pr, beta=beta)


def rayleigh(dT, L_char, props):
    g = 9.80665
    return g * props['beta'] * abs(dT) * (max(L_char, 1e-4) ** 3) / (props['nu'] * props['alpha'])


def h_natural_horizontal(T_s_C, T_amb_C, area_m2, perim_m, face='top'):
    """McAdams / Lloyd-Moran natural convection correlation for horizontal plates."""
    dT = float(T_s_C) - float(T_amb_C)
    if abs(dT) < 0.05:
        return 2.0
    L_char = max(1e-3, area_m2 / max(perim_m, 1e-3))
    props = air_properties(0.5 * (T_s_C + T_amb_C))
    Ra = rayleigh(dT, L_char, props)
    hot_facing_up = (face == 'top' and dT > 0) or (face == 'bottom' and dT < 0)
    if hot_facing_up:
        Nu = 0.54 * (Ra ** 0.25) if Ra < 1e7 else 0.15 * (Ra ** (1.0 / 3.0))
    else:
        Nu = 0.27 * (Ra ** 0.25)
    return float(max(1.0, min(60.0, Nu * props['k'] / L_char)))


def h_natural_vertical(T_s_C, T_amb_C, height_m):
    """Churchill-Chu natural convection correlation for vertical plates."""
    dT = float(T_s_C) - float(T_amb_C)
    if abs(dT) < 0.05:
        return 2.0
    L = max(1e-3, float(height_m))
    props = air_properties(0.5 * (T_s_C + T_amb_C))
    Ra = rayleigh(dT, L, props)
    denom = (1.0 + (0.492 / props['pr']) ** (9.0 / 16.0)) ** (8.0 / 27.0)
    Nu = (0.825 + (0.387 * (Ra ** (1.0 / 6.0))) / denom) ** 2
    return float(max(1.0, min(60.0, Nu * props['k'] / L)))


def h_radiation(T_s_C, T_r_C, emissivity=0.9):
    """Linearized radiative heat transfer coefficient h_rad = eps * sigma * (Ts+Tr)*(Ts^2+Tr^2)."""
    eps = max(0.0, min(1.0, float(emissivity)))
    Ts = max(0., float(T_s_C) + 273.15)
    Tr = max(0., float(T_r_C) + 273.15)
    return float(eps * SIGMA_SB * (Ts + Tr) * (Ts * Ts + Tr * Tr))


def local_radiation_h(surface_C, reference_C, config):
    """Secant of radiative flux for each surface and its facing wall."""
    rad = config.get('radiation') or {}
    if config.get('convectionInputMode') != 'conv_only' or not rad.get('enabled'):
        return np.zeros_like(surface_C, dtype=float)
    eps = max(0., min(1., float(rad.get('emissivity', .9))))
    ts = np.maximum(0., np.asarray(surface_C, dtype=float) + 273.15)
    tr = np.maximum(0., np.asarray(reference_C, dtype=float) + 273.15)
    return eps * SIGMA_SB * (ts + tr) * (ts * ts + tr * tr)


def copper_k_at_temp(T_C, k_ref=398.0, a_k=-0.13, t_ref=25.0):
    """Temperature-dependent copper conductivity k_Cu(T) clamped to physical bounds."""
    return np.clip(k_ref + a_k * (np.asarray(T_C, dtype=float) - t_ref), 200.0, 450.0)


def eval_piecewise_kr(T_C, table):
    """Evaluate normalized Rds(on) multiplier Kr(T) via piecewise linear interpolation."""
    pts = sorted([(float(p[0]), float(p[1])) for p in table], key=lambda x: x[0])
    if not pts:
        return 1.0
    T = float(T_C)
    if T <= pts[0][0]:
        if len(pts) >= 2:
            t0, k0 = pts[0]
            t1, k1 = pts[1]
            slope = (k1 - k0) / max(t1 - t0, 1e-9)
            return max(0.05, k0 + slope * (T - t0))
        return max(0.05, pts[0][1])
    if T >= pts[-1][0]:
        if len(pts) >= 2:
            t0, k0 = pts[-2]
            t1, k1 = pts[-1]
            slope = (k1 - k0) / max(t1 - t0, 1e-9)
            return max(0.05, k1 + slope * (T - t1))
        return max(0.05, pts[-1][1])
    for i in range(len(pts) - 1):
        t0, k0 = pts[i]
        t1, k1 = pts[i + 1]
        if t0 <= T <= t1:
            f = (T - t0) / max(t1 - t0, 1e-9)
            return max(0.05, k0 + f * (k1 - k0))
    return 1.0


def validate_power_table(name, model):
    """Check once, before any steady iteration or transient substep."""
    try:
        points = np.asarray(model.get('powerTable'))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} 的温度功耗表格式错误') from exc
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or points.dtype.kind not in 'iuf' or not np.isfinite(points).all()
            or not (points[1:, 0] > points[:-1, 0]).all()
            or not ((points[:, 0] >= -273.15) & (points[:, 0] <= 2000.)).all()
            or not ((points[:, 1] >= 0.) & (points[:, 1] <= 5000.)).all()):
        raise ValueError(f'{name} 的温度功耗表需要至少两行，温度严格递增且在 −273.15 至 2000 °C 内，功耗在 0 至 5000 W 内')
    if model.get('tempNode', 'Junction') not in ('Junction', 'Pad'):
        raise ValueError(f'{name} 的温度功耗表只能使用结温或焊盘温度')


def lookup_power(table, temperature):
    """Absolute watts at the specified load. Never extrapolate beyond measurements."""
    if temperature <= table[0][0]:
        return float(table[0][1])
    if temperature >= table[-1][0]:
        return float(table[-1][1])
    hi = bisect_right(table, temperature, key=itemgetter(0))
    t0, p0 = table[hi-1]
    t1, p1 = table[hi]
    return p0 + (p1-p0) * ((temperature-t0)/(t1-t0))


def table_feedback(sources, models, temperatures, powers, aux):
    """Report the actual last lookup, excluding the extra distributed Joule load."""
    rows = {}
    for i, source in enumerate(sources):
        name = source[0]
        model = models.get(name) or {}
        if model.get('kind') != 'power_table' or not model.get('enabled', True):
            continue
        points = model['powerTable']
        tj = model.get('tempNode', 'Junction') == 'Junction' and 'Tj_' + name in aux
        temp = float(temperatures[i])
        rows[name] = dict(node='Junction' if tj else 'Pad', temperature_C=temp,
                          power_W=float(powers[i]), clamped=not points[0][0] <= temp <= points[-1][0])
    return rows


def eval_component_powers(sources, power_models, T_vec_C, Q_unit, aux_name_to_idx, ambient_C, *,
                          scheduled_W=None, transient=False):
    """Compute P(T) and feedback temperatures.

    Absolute schedules replace P0 at Tref, including explicit alpha/beta P0.
    Beta retains its W/K slope while on. MOS losses retain the conducting
    fraction of the reference split (all conducting if no split is defined).
    Zero scheduled watts switch every component loss off. Without a schedule
    the model's own reference powers apply, including in pulse and PWM modes.
    """
    n_src = len(sources)
    powers = np.zeros(n_src, dtype=float)
    fb_temps = np.zeros(n_src, dtype=float)
    # On large boards a small pad touches only a few hundred thermal rows.
    # Read its actual temperature at every iterate, even for constant power.
    pad_temps = (np.asarray(Q_unit.T @ T_vec_C[:Q_unit.shape[0]]).ravel()
                 if issparse(Q_unit) else None)
    warnings = []
    for j, row in enumerate(sources):
        name = row[0]
        base_p = float(row[6])
        target = base_p if scheduled_W is None else float(scheduled_W[j])
        model = (power_models or {}).get(name)
        node_mode = (model or {}).get('tempNode', 'Junction')
        tj_key = 'Tj_' + name
        if node_mode == 'Junction' and tj_key in aux_name_to_idx:
            T_fb = float(T_vec_C[aux_name_to_idx[tj_key]])
        elif pad_temps is not None:
            T_fb = float(pad_temps[j])
        else:
            w = Q_unit[:, j]
            T_fb = float(w @ T_vec_C[:len(w)])
        fb_temps[j] = T_fb
        if not model or not model.get('enabled', True) or (scheduled_W is not None and target == 0):
            powers[j] = target
            continue
        if node_mode == 'Junction' and tj_key not in aux_name_to_idx:
            warnings.append(f'{name} 未绑定封装结温节点，功耗反馈采用焊盘加权温度')
        kind = model.get('kind', 'alpha')
        t_ref = float(model.get('tRef', 25.0))
        dT = T_fb - t_ref
        if kind == 'power_table':
            table = model['powerTable']
            lo, hi = table[0][0], table[-1][0]
            p_val = lookup_power(table, T_fb)
            if not lo <= T_fb <= hi:
                where = '瞬态' if transient else '稳态'
                warnings.append(f'{name} {where}反馈温度超出温度功耗表 [{lo:g}, {hi:g}] °C，已使用端点功耗，请补充该温区实测数据')
            if scheduled_W is not None:
                # Absolute stages specify watts at Tref. Only the relative
                # temperature dependence is transferable to another stage.
                ref = lookup_power(table, t_ref)
                if not lo <= t_ref <= hi or ref <= 0.:
                    raise ValueError(f'{name} 多阶段功耗需要表内的参考温度，且对应功耗必须大于零')
                p_val = target * (p_val / ref)
                if not 0. <= p_val <= 5000.:
                    raise ValueError(f'{name} 多阶段查表功耗超出 0 至 5000 W')
        elif kind == 'beta':
            p0 = float(model.get('p0', base_p)) if scheduled_W is None else target
            beta = float(model.get('beta', 0.0))
            p_val = p0 + beta * dT
        elif kind == 'mos_split':
            p_cond = float(model.get('pCond', base_p))
            p_sw = float(model.get('pSw', 0.0))
            p_other = float(model.get('pOther', 0.0))
            kr_pts = model.get('krTable')
            if kr_pts and len(kr_pts) >= 2:
                kr = eval_piecewise_kr(T_fb, kr_pts)
                if abs(eval_piecewise_kr(t_ref, kr_pts) - 1.) > 0.01:
                    warnings.append(f'{name} 在参考温度 {t_ref:g} °C 下的 Rds(on) 倍率偏离 1 超过 1%，请核对导通损耗基准')
                temps = [float(p[0]) for p in kr_pts]
                if not min(temps) <= T_fb <= max(temps):
                    warnings.append(f'{name} 的反馈温度超出 Rds(on) 倍率表范围，已按端点斜率外推')
            else:
                alpha_c = float(model.get('alpha', 0.004))
                kr = max(0.05, 1.0 + alpha_c * dT)
            if scheduled_W is None:
                p_val = p_cond * kr + p_sw + p_other
            else:
                total = p_cond + p_sw + p_other
                fraction = p_cond / total if total > 0 else 1.0
                p_val = target * (1.0 + fraction * (kr - 1.0))
        else:  # 'alpha'
            p0 = float(model.get('p0', base_p)) if scheduled_W is None else target
            alpha = float(model.get('alpha', 0.0))
            p_val = p0 * (1.0 + alpha * dT)
        t_min = model.get('validMinC')
        t_max = model.get('validMaxC')
        if t_min is not None and t_max is not None and (T_fb < t_min - 0.5 or T_fb > t_max + 0.5):
            # A transient may have thousands of steps. Use one warning per
            # source and fitted range, independent of the sampled temperature.
            label = '瞬态反馈温度' if transient else f'温度 {T_fb:.1f}°C'
            warnings.append(f'{name} {label} 超出拟合区间 [{t_min:.0f}, {t_max:.0f}]°C')
        powers[j] = max(0.0, min(5000.0, float(p_val)))
    return powers, fb_temps, warnings


def build_tim_occlusion_masks(net, d):
    """Return (top_mask, bottom_mask) in [0,1] representing TIM-covered fraction per cell."""
    if d.get('ecu'):
        from ecu_mesh import tim_masks
        return tim_masks(net, d)
    ny, nx = net.ny, net.nx
    L = net.problem.board.layers
    top_occ = np.zeros((ny, nx), dtype=float)
    bot_occ = np.zeros((ny, nx), dtype=float)
    all_pads = []
    for row in d.get('pads', []):
        all_pads.append((int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])))
    for blk in d.get('heatsinkBlocks', []):
        for pad in blk.get('pads', []):
            all_pads.append((int(pad[0]), float(pad[1]), float(pad[2]), float(pad[3]), float(pad[4])))
    for l, x, y, a, c in all_pads:
        poly = np.array([
            [x - a / 2, y - c / 2],
            [x + a / 2, y - c / 2],
            [x + a / 2, y + c / 2],
            [x - a / 2, y + c / 2],
        ]) * 0.001
        cov = tim_fraction(poly, net)
        if l == 1:
            top_occ = np.minimum(1.0, top_occ + cov)
        elif l == L:
            bot_occ = np.minimum(1.0, bot_occ + cov)
    return top_occ, bot_occ


def film_coefficients(b, nl_cfg, T_top_mean, T_bot_mean, air, T_rad_ref, master_board=None):
    """Temperature inputs in °C. Air and radiative wall can be distinct nodes."""
    geometry = master_board or b
    # 2. Convection & radiation update
    conv_mode = nl_cfg.get('convectionInputMode', 'combined')  # 'conv_only' | 'combined'
    auto_nat = bool(nl_cfg.get('autoNaturalConv', False))
    rad_cfg = nl_cfg.get('radiation') or {}
    rad_on = bool(rad_cfg.get('enabled', False)) and (conv_mode == 'conv_only')
    emissivity = float(rad_cfg.get('emissivity', 0.9))
    orient = nl_cfg.get('orientation', 'horizontal')
    T_side_mean = 0.5 * (T_top_mean + T_bot_mean)

    area_m2 = geometry.width * geometry.height
    perim_m = 2.0 * (geometry.width + geometry.height)
    if auto_nat:
        if orient == 'vertical':
            h_top_conv = h_natural_vertical(T_top_mean, air, geometry.height)
            h_bot_conv = h_natural_vertical(T_bot_mean, air, geometry.height)
        else:
            h_top_conv = h_natural_horizontal(T_top_mean, air, area_m2, perim_m, face='top')
            h_bot_conv = h_natural_horizontal(T_bot_mean, air, area_m2, perim_m, face='bottom')
        h_side_conv = h_natural_vertical(T_side_mean, air, max(geometry.total_thickness(), 0.005))
    else:
        h_top_conv = float(b.h_top)
        h_bot_conv = float(b.h_bottom)
        h_side_conv = float(b.h_side)

    h_rad_top = h_radiation(T_top_mean, T_rad_ref, emissivity) if rad_on else 0.0
    h_rad_bot = h_radiation(T_bot_mean, T_rad_ref, emissivity) if rad_on else 0.0
    h_rad_side = h_radiation(T_side_mean, T_rad_ref, emissivity) if rad_on else 0.0

    return h_top_conv, h_bot_conv, h_side_conv, h_rad_top, h_rad_bot, h_rad_side


def active_config(d):
    """Keep geometric TIM occlusion independent of saved nonlinear settings."""
    cfg = d.get('nonlinear') or {}
    if cfg.get('enabled'):
        return cfg
    return {'deductTimOcclusion': bool(cfg.get('deductTimOcclusion', False))}


def apply_nonlinear_state(net, base_state, T_layers_C, d, shell_in_C=None, master_board=None,
                          air_C=None, state_C=None):
    """Update net.S, net.g_top, net.g_bottom, net.g_side, net.g_amb and reassemble net.K."""
    b = net.problem.board
    L = b.layers
    ny, nx = net.ny, net.nx
    nl_cfg = active_config(d)
    amb = float(d['ambient'])
    env_mode = (d.get('environment') or {}).get('mode', 'bare')
    # Some callers specify an isothermal initialization on copper planes only.
    # Its unique through-thickness continuation also covers dielectric faces.
    if (T_layers_C.shape != net.C.shape and nl_cfg.get('convectionInputMode') == 'conv_only'
            and (nl_cfg.get('radiation') or {}).get('enabled')):
        if T_layers_C.shape != (L, ny, nx) or not np.all(T_layers_C == T_layers_C[0]):
            raise ValueError('逐格辐射需要完整的铜层和介质层温度场')
        T_layers_C = np.broadcast_to(T_layers_C[:1], net.C.shape)

    # 1. Copper k(T) update
    cu_cfg = nl_cfg.get('copperK') or {}
    if cu_cfg.get('enabled'):
        k_ref = float(cu_cfg.get('kRef', 398.0))
        a_k = float(cu_cfg.get('aK', -0.13))
        t_ref = float(cu_cfg.get('tRef', 25.0))
        level = int(cu_cfg.get('level', 1))
        if level == 2:
            k_grid = copper_k_at_temp(T_layers_C[:L], k_ref, a_k, t_ref)
        else:
            layer_means = np.array([
                float(T_layers_C[k][net.active].mean()) if net.active.any() else amb
                for k in range(L)
            ])
            k_grid = copper_k_at_temp(layer_means, k_ref, a_k, t_ref)[:, None, None] * np.ones((1, ny, nx))
        f = net.fill[:L]
        tc = base_state['tc']
        # Preserve laminate redistribution and the imported face reductions.
        k0 = float(base_state['k_cu_base'])
        change = f * (k_grid - k0) * tc * net.cover[None]
        net.S[:L] = base_state['S_base'] + change
        if base_state['face_context'] is not None:
            original, cu_sheet_old, bare_sheet = base_state['face_context']
            # s_full contains the dielectric left under a full copper pixel.
            # Only the copper thickness changes conductivity. Laminate removed
            # at earlier stages stays removed (the cell reduction is invariant).
            full = cu_sheet_old[:,None,None] + (k_grid - k0) * tc
            net._face_context = (original + change, full, bare_sheet)
        net._lateral = None
    else:
        net.S[:L] = base_state['S_base']
        if net._face_context is not base_state['face_context']:
            # Returning from k(T) changes the sheet used by the cached faces.
            net._face_context = base_state['face_context']
            net._lateral = None

    deduct_tim = bool(d.get('ecu') or nl_cfg.get('deductTimOcclusion', True))
    # Single-copper boards expose the last laminate node on the underside.
    bottom = net.laminate_layers[-1] if L == 1 and net.laminate_layers else L-1
    T_top_mean = float(T_layers_C[0][net.active].mean()) if net.active.any() else amb
    T_bot_mean = float(T_layers_C[bottom][net.active].mean()) if net.active.any() else amb
    target = float(shell_in_C) if env_mode != 'bare' and shell_in_C is not None else amb
    h_top_conv, h_bot_conv, h_side_conv, h_rad_top, h_rad_bot, h_rad_side = film_coefficients(
        b, nl_cfg, T_top_mean, T_bot_mean, amb if air_C is None else air_C, target, master_board)
    rad_on = any((h_rad_top, h_rad_bot, h_rad_side))

    cell_area = net.cover * (net.dx * net.dy) * net.active
    top_open = (1.0 - base_state['top_occ']) if deduct_tim else np.ones((ny, nx))
    bot_open = (1.0 - base_state['bot_occ']) if deduct_tim else np.ones((ny, nx))
    # A submodel may pack old frames after cooling has changed all films.
    # Retain geometry only. Compute h from each reported state, not from the
    # last Picard assembly (nor from another frame's boundary temperatures).
    side_area = base_state['side_area']
    net.flux_geometry = (nl_cfg, master_board, cell_area*top_open,
                         cell_area*bot_open, side_area)
    if rad_on:
        mapping = getattr(getattr(net, 'ecu', None), 'radiation', None)
        if mapping is not None and state_C is not None:
            target = state_C[mapping].reshape(T_layers_C.shape)
        h_rad_side = local_radiation_h(T_layers_C, target, nl_cfg)
        h_rad_top, h_rad_bot = h_rad_side[0], h_rad_side[bottom]

    net.g_top[:] = 0.0
    net.g_bottom[:] = 0.0
    g_rad_shell = np.zeros_like(net.g_top)

    if env_mode == 'bare':
        net.g_top[0] = (h_top_conv + h_rad_top) * cell_area * top_open
        net.g_bottom[bottom] = (h_bot_conv + h_rad_bot) * cell_area * bot_open
    else:
        net.g_top[0] = h_top_conv * cell_area * top_open
        net.g_bottom[bottom] = h_bot_conv * cell_area * bot_open
        if rad_on:
            g_rad_shell[0] = h_rad_top * cell_area * top_open
            g_rad_shell[bottom] += h_rad_bot * cell_area * bot_open

    net.g_side = side_area * h_side_conv
    if env_mode == 'bare':
        net.g_side += side_area * h_rad_side
    else:
        g_rad_shell += side_area * h_rad_side

    net.g_rad_shell = g_rad_shell
    if rad_on:
        # Diagnostics only. The assembled conductances retain their local values.
        def mean_film(h, area):
            total = area.sum()
            return float((h * area).sum() / total) if total > 0 else 0.
        h_rad_top = mean_film(h_rad_top, net.flux_geometry[2])
        h_rad_bot = mean_film(h_rad_bot, net.flux_geometry[3])
        h_rad_side = mean_film(h_rad_side, side_area)
    net.g_amb = net.g_top + net.g_bottom + net.g_heatsink + net.g_side + net.g_block + g_rad_shell + net.g_pin
    net.K = net._assemble()
    return dict(
        h_top_eff=h_top_conv + h_rad_top,
        h_bot_eff=h_bot_conv + h_rad_bot,
        h_side_eff=h_side_conv + h_rad_side,
        h_rad_top=h_rad_top,
        h_rad_bot=h_rad_bot,
    )


def has_nonlinear(d):
    nl = d.get('nonlinear') or {}
    if not nl.get('enabled', False):
        return False
    if (nl.get('copperK') or {}).get('enabled'):
        return True
    if (nl.get('radiation') or {}).get('enabled') and nl.get('convectionInputMode', 'combined') == 'conv_only':
        return True
    if nl.get('autoNaturalConv'):
        return True
    pmodels = nl.get('powerModels') or {}
    if any(m.get('enabled', True) for m in pmodels.values()):
        return True
    return False
