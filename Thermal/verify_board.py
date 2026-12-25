"""Optional end-to-end import audit. Usage: python verify_board.py path/to/gerbers.zip"""
import sys
from pathlib import Path
from intake import archive
from verify import d,run

def inspect(path):
    a=archive(Path(path).read_bytes())
    g=dict(d,**a)
    g.update(cu=[35]*len(a['files']),vias=[],sources=[],probes=[])
    p=run(g,True)
    print(*a['report'],*p['notes'],sep='\n')
    print('Board (mm)',p['w'],p['h'],'layers',len(p['fill']),'plated round holes',len(p['vias']))
    print('Matched pins',p['linked'],'unique references',len({f[5] for f in p['flashes'] if f[5]}))
    print('Q pads',*[f for f in p['flashes'] if f[5].startswith('Q')],sep='\n')
    return p

if __name__=='__main__':inspect(sys.argv[1])
