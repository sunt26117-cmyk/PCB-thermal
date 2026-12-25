from verify import d,run,file,np
from intake import archive,parts
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
def example():
    path=Path(__file__).parent/'sample'/'BLDC.zip'
    top=file('top.gtl')['text'].split('M02')[0]+'%ADD11R,5X4*%\nD11*\n'
    pos='Designator,Mid X,Mid Y,Layer\n'
    for ref,_,x,y,*_ in d['sources']:
        top+=f'X{x*10000}Y{y*10000}D03*\n'
        pos+=f'{ref},{x},{y},Top\n'
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for n in ('bottom.gbl','edge.gko','via.drl'):
            z.writestr('board-PTH.drl' if n=='via.drl' else n,file(n)['text'])
        z.writestr('top.gtl',top+'M02*\n')
        z.writestr('positions.csv',pos)
        z.writestr('bom.csv','Ref,Value\n"Q1,Q2,Q3,Q4,Q5,Q6",MOSFET\nRs,Shunt\n')
    return archive(path.read_bytes())
if __name__=='__main__':
    a=example()
    print(a['parts'],a['report'])
    g=dict(d,**a)
    g.update(vias=[])
    b=run(g,True)
    print(b['flashes'],b['vias'])
    assert len(b['flashes'])==len(a['parts'])==7 and len(b['vias'])==1
    assert a['files'][0]['name']=='top.gtl' and a['parts']['Q1']['label']=='MOSFET'
    z=run(g)
    assert np.array(z['z']).shape[1:]==(7,7)
