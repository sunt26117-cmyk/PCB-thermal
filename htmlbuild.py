from pathlib import Path
import json,zipfile,base64,hashlib,io
p=Path('web')
items=['pyodide.js','pyodide.asm.js','pyodide.asm.wasm','python_stdlib.zip','pyodide-lock.json']
lock=json.loads((p/'pyodide-lock.json').read_text())['packages']
for k in ['numpy','scipy','openblas']:
 obj=lock[k];name=obj['file_name'];items.append(name)
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==obj['sha256']
assets={f:(p/f).read_bytes() for f in items}
tmp=io.BytesIO()
with zipfile.ZipFile(tmp,'w',8) as z:
 for f in Path('Thermal').rglob('*'):
  if f.is_file() and (f.suffix=='.py' or (f.suffix=='.json' and 'pcbthermal' in f.parts) or f.name=='LICENSE'):z.write(f,f.relative_to('Thermal'))
assets['thermal.zip']=tmp.getvalue()
s=Path('Thermal/index.html').read_text().replace('v0.5','v0.6.1').replace("await fetch(","await localRequest(")
s=s.replace('<div class="space"></div><button id="guide"', '<span id="offline">离线引擎加载中…</span><button id="cancelWork">停止并重启</button><div class="space"></div><button id="guide"',1)
s=s.replace('<script>',"""<script type="text/plain" id="workerCode">"""+Path('worker.js').read_text()+'</script><script type="application/json" id="bundle">'+json.dumps({k:base64.b64encode(v).decode() for k,v in assets.items()})+'</script><script>\n'+Path('bridge.js').read_text()+'\n',1)
s=s.replace('请检查参数或本地服务','请检查输入或重启离线引擎').replace('<meta charset="utf-8">','<meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="connect-src &apos;none&apos;; worker-src blob:; object-src &apos;none&apos;">')
for f in ['LICENSE','py-license','blas-license']:
 if (p/f).exists():s=s.replace('</html>','<script type="text/plain" id="'+f+'">'+(p/f).read_text()+'</script></html>')
Path('PCB_Thermal_v0.6.1.html').write_text(s)
