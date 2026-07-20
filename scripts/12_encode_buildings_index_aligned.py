#!/usr/bin/env python3
import gzip,json,struct,sys,os,tempfile
from pathlib import Path
from array import array
MAGIC=b'SBBI'; VERSION=1

def align8(f):
    pad=(-f.tell()) % 8
    if pad: f.write(b'\0'*pad)

def write_array(f,typecode,values):
    a=array(typecode,values)
    if sys.byteorder!='little': a.byteswap()
    a.tofile(f)

def load(path):
    with gzip.open(path,'rt',encoding='utf-8') if str(path).endswith('.gz') else open(path,'r',encoding='utf-8') as f:
        return json.load(f)

def encode(obj,out):
    buildings=obj['buildings']; cells=obj['cells']; cols,rows=map(int,obj['grid']); bbox=list(map(float,obj['bbox'])); cs=float(obj['cs'])
    n=len(buildings); nr=sum(len(b['p']) for b in buildings); np=sum(len(r) for b in buildings for r in b['p']); nc=len(cells); nrefs=sum(len(c)-2 for c in cells); maxd=max((float(b.get('f',0)) for b in buildings),default=0)
    byrow=[[] for _ in range(rows)]
    for c in cells:
        col,row=int(c[0]),int(c[1]); byrow[row].append((col,[int(x) for x in c[2:]]))
    for rr in byrow: rr.sort()
    with open(out,'wb') as f:
        f.write(struct.pack('<4s9I6d',MAGIC,VERSION,n,cols,rows,nr,np,nc,nrefs,0,cs,maxd,*bbox))
        for b in buildings: f.write(struct.pack('<4d',*map(float,b['b'])))
        write_array(f,'f',(float(b.get('f',0)) for b in buildings))
        align8(f)
        off=0; f.write(struct.pack('<I',0))
        for b in buildings: off+=len(b['p']); f.write(struct.pack('<I',off))
        off=0; f.write(struct.pack('<I',0))
        for b in buildings:
            for r in b['p']: off+=len(r); f.write(struct.pack('<I',off))
        align8(f)
        for b in buildings:
            for r in b['p']:
                for pt in r: f.write(struct.pack('<2d',float(pt[0]),float(pt[1])))
        off=0; f.write(struct.pack('<I',0))
        for rr in byrow: off+=len(rr); f.write(struct.pack('<I',off))
        write_array(f,'I',(col for rr in byrow for col,_ in rr))
        off=0; f.write(struct.pack('<I',0))
        for rr in byrow:
            for _,ids in rr: off+=len(ids); f.write(struct.pack('<I',off))
        write_array(f,'I',(bid for rr in byrow for _,ids in rr for bid in ids))
    return {'n':n,'nrings':nr,'ncoords':np,'ncells':nc,'nrefs':nrefs,'size':os.path.getsize(out)}

if __name__=='__main__':
    obj=load(sys.argv[1]); out=sys.argv[2]; print(json.dumps(encode(obj,out),indent=2))
