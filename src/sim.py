"""simulate takes -> out/cache/takes/<name>.npz  (python3 sim.py [take ...])"""
import sys,os,numpy as np
from concurrent.futures import ProcessPoolExecutor
D=os.path.join(os.path.dirname(__file__),'..','out','cache','takes');os.makedirs(D,exist_ok=True)
# take: (season, who, age, first frame, last frame, wind)
TAKES={f'{s}_{w}':(s,w,a,f0,f1,wd) for s,a,f0,f1,wd in(('spring','young',0,232,(1.3,.2,0)),('summer','prime',196,416,(-3.2,.5,0)),('autumn','older',380,596,(1.7,.2,0)),('winter','old',548,748,(-1.0,.15,0)),('dawn','old',704,900,(.8,.1,0))) for w in'AB'}
TAKES.update({f'kid_{w}':('dawn',w,'child',704,900,(.8,.1,0)) for w in'AB'})
def run(n):
    import motion as M;from figure import Samurai
    s,w,age,f0,f1,wd=TAKES[n];S=Samurai(age,w,seed=3)
    if n.startswith('kid'):pose=lambda f:M.child(w,f);root=M.KROOT[w];op=dict(hgap=.10)
    elif s=='dawn':pose=lambda f:M.seated(w,f);root=M.SEAT[w];op={}
    else:pose=lambda f:M.duel(w,f,age);root=M.ROOT[w];op={}
    out=[]
    wind=lambda f:np.array(wd)*(1+.45*np.sin(f*.043+1)+.25*np.sin(f*.11+2))
    S.step(pose(f0),wind(f0),root=root,settle=70,opt=op)
    for i in range(12):S.step(pose(f0-12+i),wind(f0-12+i),root=root,opt=op)
    for f in range(f0,f1):out.append(S.step(pose(f),wind(f),root=root,opt=op,damp=1.0 if age=='prime' else 1.5))
    np.savez(f'{D}/{n}.npz',f0=f0,**{k:np.array([o[k] for o in out]) for k in('R','T','X','C','Rs','gp')});return n
if __name__=='__main__':
    L=sys.argv[1:] or list(TAKES)
    with ProcessPoolExecutor(4) as ex:
        for n in ex.map(run,L):print(n,flush=True)
