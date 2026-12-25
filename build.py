"""Build in a clean checkout. Checksums correspond to the v0.6.1 dependency set."""
from pathlib import Path
import hashlib,json,sys,subprocess,urllib.request,zipfile
if sys.argv[1:] not in (['html'],['win']):sys.exit('python build.py html | win')
win=sys.argv[1]=='win'
root=Path('win' if win else 'web')
root.mkdir(exist_ok=True)
if win:
 subprocess.run([sys.executable,'-m','pip','download','--only-binary=:all:','--platform','win_amd64','--python-version','3.12','--abi','cp312','--no-deps','-d','win','numpy==2.2.6','scipy==1.15.3'],check=True)
for key,(url,digest) in json.loads(Path('dependencies.json').read_text()).items():
 p=Path(key)
 if p.parent!=root:continue
 if not p.exists() and url:urllib.request.urlretrieve(url,p)
 if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:sys.exit('Checksum mismatch: '+key)
 if win:
  with zipfile.ZipFile(p) as z:z.extractall('portable/runtime')
if win:Path('portable/runtime/python312._pth').write_text('python312.zip\n.\n..\\Thermal\nimport site\n')
subprocess.run([sys.executable,'package.py' if win else 'htmlbuild.py'],check=True)
