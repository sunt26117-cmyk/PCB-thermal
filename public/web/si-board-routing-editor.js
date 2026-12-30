import { node, button } from './signal-integrity-screen.js';
import { references } from './si-board-routing.js';

function menu(title, key, value, placeholder, options, change) {
  const label = node('label', null, 'si-field');
  const select = node('select');
  select.dataset.routeField = key;
  select.append(new Option(placeholder, ''), ...options.map(item => new Option(item, item)));
  select.value = value ?? '';
  select.onchange = () => change(select.value);
  label.append(node('span', title), select);
  return label;
}

export function linkPanel(board, setup, change, number) {
  const link = setup.reference_link;
  const panel = node('details', null, 'si-tr-link');
  panel.append(node('summary', link ? '参考网单点跨接 · 已启用' : '参考网单点跨接'));
  const toggle = button(link ? '移除跨接' : '指定跨接', () => {
    if (link) delete setup.reference_link;
    else setup.reference_link = { net: '', other_net: '', pad: '', other_pad: '', resistance_mOhm: '' };
    change();
  });
  panel.append(node('p', '当同一回路的入口与出口使用不同参考网时，指定实物连接两网的一处跨接。', 'si-help'), toggle);
  if (!link) return panel;
  for (const [net, pad, side] of [['net', 'pad', '一'], ['other_net', 'other_pad', '二']]) {
    const box = node('div', null, 'si-fields');
    const choices = board?.nets ?? [];
    const pins = choices.find(n => n.name === link[net])?.pins ?? [];
    box.append(menu('第' + side + '侧参考网', net, link[net], '选择网络', choices.map(n => n.name), name => {
      link[net] = name;
      link[pad] = '';
      change();
    }), menu('跨接焊盘', pad, link[pad], '选择焊盘', pins.map(p => p.id), value => { link[pad] = value; change(); }));
    panel.append(box);
  }
  panel.append(number(link, 'resistance_mOhm'));
  return panel;
}

export function routePanel(board, row, fallback, role, { arm, change, edit, onReference }) {
  const panel = node('details', null, 'si-tr-route');
  const refs = references(row, fallback);
  const hasPoints = ['start', 'end'].some(side => row.harness?.[side]?.length);
  panel.append(node('summary', '参考网与板外线束' +
    (row.reference || row.end_reference ? ' · ' + refs.start + ' → ' + refs.end : '') +
    (hasPoints ? ' · 自定义走向' : '')));
  const nets = board?.nets.map(n => n.name) ?? [];
  const group = node('div', null, 'si-fields');
  for (const [key, title, inherit] of [['reference', '入口参考网', fallback], ['end_reference', '出口参考网', refs.start]]) {
    group.append(menu(title, key, row[key], '沿用' + (inherit || (key === 'reference' ? '默认参考网' : '入口参考网')), nets,
      name => onReference(key, name)));
  }
  panel.append(group, node('p', '线束拐点使用板图 X、Y（mm），从该端信号脚依序走向参考脚。无拐点时按所选高度直连。', 'si-help'));
  for (const [side, title] of [['start', '入口'], ['end', '出口']]) {
    const points = row.harness?.[side] || [];
    const controls = node('div', null, 'si-control-group');
    const add = button('添加坐标', () => {
      row.harness ??= {};
      (row.harness[side] ??= []).push(['', '']);
      change();
    });
    const pick = arm(role + '.harness_' + side, title + '线束拐点');
    add.disabled = pick.disabled = points.length >= 16;
    controls.append(node('strong', title + '线束'), add, pick);
    panel.append(controls);
    points.forEach((point, index) => {
      const line = node('div', null, 'si-tr-waypoint');
      point.forEach((v, axis) => {
        const label = node('label', null, 'si-field');
        const el = node('input');
        el.type = 'number';
        el.min = -1000;
        el.max = 1000;
        el.step = 'any';
        el.required = true;
        el.dataset.waypoint = [side, index, axis].join('.');
        el.value = v;
        el.oninput = () => { point[axis] = el.value; edit(); };
        label.append(node('span', ['X', 'Y'][axis] + (index + 1) + ' (mm)'), el);
        line.append(label);
      });
      const remove = button('移除', () => {
        points.splice(index, 1);
        if (!points.length) delete row.harness[side];
        if (!Object.keys(row.harness).length) delete row.harness;
        change();
      });
      remove.setAttribute('aria-label', '移除' + title + '拐点 ' + (index + 1));
      line.append(remove);
      panel.append(line);
    });
  }
  return panel;
}
