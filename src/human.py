"""MakeHuman (CC0) base body -> posed anatomical meshes.
Frame: +X forward, +Y left, +Z up, metres."""
import numpy as np, json, gzip, os
A=os.path.join(os.path.dirname(__file__),'..','assets','mh')
_c={}
def _load():
    if _c: return _c
    V=[];F=[];g=None;G=[]
    for l in open(f'{A}/base.obj'):
        if l.startswith('v '): V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith('g '): g=l.split()[1]
        elif l.startswith('f '):
            F.append([int(t.split('/')[0])-1 for t in l.split()[1:]]);G.append(g)
    _c['V']=np.array(V);_c['F']=F;_c['G']=np.array(G)
    _c['rig']=json.load(open(f'{A}/rig.game_engine.json'));_c['w']=json.load(open(f'{A}/weights.game_engine.json'))['weights']
    vg=json.load(open(f'{A}/basemesh_vertex_groups.json'));_c['vg']=vg
    return _c
def target(name):
    d=np.zeros((19158,3))
    with gzip.open(f'{A}/{name}.target.gz','rt') as f:
        for l in f:
            if l[0]=='#' or not l.strip(): continue
            p=l.split();d[int(p[0])]=[float(x) for x in p[1:4]]
    return d
def vgroup(name):
    r=_load()['vg'][name];o=[]
    for a,b in r:o+=list(range(a,b+1))
    return np.array(o)
def swiz(v): return np.stack([v[...,2],v[...,0],v[...,1]],-1)*0.1
class Human:
    """age: dict of weights e.g. {'young':1} ; muscle/weight in {min,average,max} mixes"""
    def __init__(s,age={'young':1.},mus={'average':1.},wei={'average':1.},height=1.70,extra=()):
        c=_load();V=c['V'].copy()
        for a,wa in age.items():
            V+=wa*target(f'asian-male-{a}')
            for m,wm in mus.items():
                for w,ww in wei.items(): V+=wa*wm*ww*target(f'universal-male-{a}-{m}muscle-{w}weight')
        for n,w in extra: V+=w*target(n)
        V=swiz(V)
        b=V[vgroup('body')]; z0=b[:,2].min(); sc=height/(b[:,2].max()-z0)
        V[:,2]-=z0;V*=sc;s.scale=sc
        s.V=V
        s.bones=list(c['rig']);s.bi={n:i for i,n in enumerate(s.bones)}
        def ctr(e): return V[vgroup(e['cube_name'])].mean(0) if e['strategy']=='CUBE' else (V[e['vertex_index']] if 'vertex_index' in e else V[e['vertex_indices']].mean(0))
        s.head=np.array([ctr(c['rig'][n]['head']) for n in s.bones]);s.tail=np.array([ctr(c['rig'][n]['tail']) for n in s.bones])
        s.par=[s.bi.get(c['rig'][n]['parent'],-1) for n in s.bones]
        W=np.zeros((len(V),len(s.bones)))
        for n,l in c['w'].items():
            if n in s.bi:
                for i,w in l:W[i,s.bi[n]]=w
        # eyes helpers follow the head
        for g in('helper-l-eye','helper-r-eye'):W[vgroup(g)]=0;W[vgroup(g),s.bi['head']]=1
        ss=W.sum(1,keepdims=True);W=np.where(ss>0,W/np.maximum(ss,1e-9),0);s.W=W
        s.order=[];done={-1}
        while len(s.order)<len(s.bones):
            for i in range(len(s.bones)):
                if i not in done and s.par[i] in done:s.order.append(i);done.add(i)
    def h(s,n):return s.head[s.bi[n]]
    def tris(s,groups=('body',),pred=None):
        c=_load();T=[]
        for f,g in zip(c['F'],c['G']):
            if g in groups:
                T.append(f[:3])
                if len(f)==4:T.append([f[0],f[2],f[3]])
        T=np.array(T)
        if pred is not None:
            m=pred(s.V);T=T[m[T].all(1)]
        return T
def rx(a):c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a):c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a):c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def unit(v):return v/(np.linalg.norm(v)+1e-9)
def axang(ax,a):
    ax=unit(ax);K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def frame(a,b):
    """orthonormal cols: a, b made perp, cross"""
    a=unit(a);b=unit(b-a*(a@b));return np.stack([a,b,np.cross(a,b)],1)
def rotlog(R):
    a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1))
    if a<1e-6:return np.zeros(3)
    if a>np.pi-1e-4:
        w,v=np.linalg.eigh(R);return v[:,2]*a
    return a/(2*np.sin(a))*np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
def rotexp(w):
    a=np.linalg.norm(w);return np.eye(3) if a<1e-9 else axang(w/a,a)
def rslerp(A_,B,t):return A_@rotexp(rotlog(A_.T@B)*t)
