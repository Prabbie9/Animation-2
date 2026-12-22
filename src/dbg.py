import numpy as np,numba as nb
@nb.njit(cache=True)
def raster(P,T,z,idb,bary,off):
    H,W=z.shape
    for t in range(len(T)):
        a,b,c=P[T[t,0]],P[T[t,1]],P[T[t,2]]
        if a[2]<=.05 or b[2]<=.05 or c[2]<=.05: continue
        ar=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(ar)<1e-9: continue
        x0=max(0,int(np.floor(min(a[0],b[0],c[0]))));x1=min(W-1,int(np.ceil(max(a[0],b[0],c[0]))))
        y0=max(0,int(np.floor(min(a[1],b[1],c[1]))));y1=min(H-1,int(np.ceil(max(a[1],b[1],c[1]))))
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                w0=((b[0]-x)*(c[1]-y)-(b[1]-y)*(c[0]-x))/ar;w1=((c[0]-x)*(a[1]-y)-(c[1]-y)*(a[0]-x))/ar;w2=1-w0-w1
                if w0>=-1e-6 and w1>=-1e-6 and w2>=-1e-6:
                    d=w0*a[2]+w1*b[2]+w2*c[2]
                    if d<z[y,x]:z[y,x]=d;idb[y,x]=t+off;bary[y,x,0]=w0;bary[y,x,1]=w1;bary[y,x,2]=w2
def vnorm(V,T):
    n=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]);N=np.zeros_like(V)
    for i in range(3):np.add.at(N,T[:,i],n)
    return N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12)
def cam(eye,at,fov,W,H,roll=0):
    eye=np.array(eye,float);f=np.array(at,float)-eye;f/=np.linalg.norm(f);r=np.cross(f,[0,0,1.]);r/=np.linalg.norm(r);u=np.cross(r,f)
    if roll:c,s=np.cos(roll),np.sin(roll);r,u=r*c+u*s,u*c-r*s
    return dict(eye=eye,R=np.stack([r,-u,f]),k=H/2/np.tan(fov*np.pi/360),W=W,H=H)
def proj(C,V):
    q=(np.asarray(V)-C['eye'])@C['R'].T;z=np.maximum(q[...,2],.05);return np.stack([C.get('cx',C['W']/2)+C['k']*q[...,0]/z,C.get('cy',C['H']/2)+C['k']*q[...,1]/z,q[...,2]],-1)
def shade(meshes,C):
    """meshes: list of (V,T,color)"""
    W,H=C['W'],C['H'];z=np.full((H,W),1e9);ib=np.full((H,W),-1);ba=np.zeros((H,W,3));img=np.full((H,W,3),235.)
    off=0;Ns=[];Ts=[];Cs=[];vo=0
    for V,T,col in meshes:
        raster(proj(C,V),T,z,ib,ba,off);Ns.append(vnorm(V,T));Ts.append(T+vo);Cs.append(np.tile(col,(len(T),1)));off+=len(T);vo+=len(V)
    N=np.concatenate(Ns);T=np.concatenate(Ts);Cc=np.concatenate(Cs)
    m=ib>=0;n=(N[T[ib[m]]]*ba[m][:,:,None]).sum(1);L=np.array([-.3,-.5,.8]);L/=np.linalg.norm(L);vd=C['R'][2]
    n=np.where((n@vd)[:,None]>0,-n,n)
    img[m]=Cc[ib[m]]*(.35+.65*np.clip(n@L*.5+.5,0,1))[:,None];return img.clip(0,255).astype(np.uint8)
