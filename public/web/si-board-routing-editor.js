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

export function routePanel(board, row, fallback, onReference) {
  const panel = node('details', null, 'si-tr-route');
  const refs = references(row, fallback);
  panel.append(node('summary', '切换参考网' +
    (refs.start ? ' · ' + (refs.start === refs.end ? refs.start : refs.start + ' → ' + refs.end) : '')));
  const names = new Set((board?.nets ?? []).map(n => n.name));
  const preferred = (board?.suggestions?.reference ?? []).map(item => item.net).filter(name => names.has(name));
  const nets = [...new Set([...preferred, ...names])];
  const group = node('div', null, 'si-fields');
  for (const [key, title, inherit] of [['reference', '入口参考网', fallback], ['end_reference', '出口参考网', refs.start]]) {
    group.append(menu(title, key, row[key], '沿用' + (inherit || (key === 'reference' ? '默认参考网' : '入口参考网')), nets,
      name => onReference(key, name)));
  }
  panel.append(group);
  return panel;
}
