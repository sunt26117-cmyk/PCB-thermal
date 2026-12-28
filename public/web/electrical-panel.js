// Use the canvas tools so keyboard shortcuts and one-shot placement share one state.
for (const button of document.querySelectorAll('.el-port-tools button')) {
  const tool = button.dataset.elTool || 'el_pick';
  const canvasButton = document.querySelector(`.cad-toolbar-2d [data-tool="${tool}"]`);
  if (!canvasButton) continue;
  const sync = () => button.setAttribute('aria-pressed', String(canvasButton.classList.contains('btn-active')));
  new MutationObserver(sync).observe(canvasButton, { attributes: true, attributeFilter: ['class'] });
  sync();
  if (tool === 'el_pick') continue; // btnElPickTool already switches to 2D.
  button.addEventListener('click', () => {
    const enabled = document.getElementById('chkElectrical');
    if (!enabled.checked) enabled.click();
    const tab = document.getElementById('tabView2D');
    if (tab.getAttribute('aria-selected') !== 'true') tab.click();
    canvasButton.click();
  });
}
