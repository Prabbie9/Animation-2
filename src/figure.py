"""A samurai: body + garments + hair + sword, and the painter that turns a pose into ink."""
import numpy as np, numba as nb, cv2
from human import *; from pose import *; from cloth import *; from ink import *; from dbg import proj,cam,vnorm
SKIN,TOR,SLL,SLR,HKL,HKR,BELT,BLADE,TSUKA,TSUBA,SAYA,HAIR=range(12)
@nb.njit(cache=True,fastmath=True)
def rast(P,T,N,uv,rest,cut,pid,z,idb,uvb,nb_,rb,bk):
    H,W=z.shape
    for t in range(len(T)):
        i,j,k=T[t,0],T[t,1],T[t,2]
        az,bz,cz=P[i,2],P[j,2],P[k,2]
        if az<=.08 or bz<=.08 or cz<=.08:continue
        ax,ay,bx,by,cx,cy=P[i,0],P[i,1],P[j,0],P[j,1],P[k,0],P[k,1]
        ar=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        if abs(ar)<1e-7:continue
        x0=max(0,int(np.ceil(min(ax,bx,cx)-1e-4)));x1=min(W-1,int(np.floor(max(ax,bx,cx)+1e-4)))
        y0=max(0,int(np.ceil(min(ay,by,cy)-1e-4)));y1=min(H-1,int(np.floor(max(ay,by,cy)+1e-4)))
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                w0=((bx-x)*(cy-y)-(by-y)*(cx-x))/ar;w1=((cx-x)*(ay-y)-(cy-y)*(ax-x))/ar;w2=1-w0-w1
                if w0<-1e-5 or w1<-1e-5 or w2<-1e-5:continue
                d=w0*az+w1*bz+w2*cz
                if d>=z[y,x]:continue
                if w0*cut[i]+w1*cut[j]+w2*cut[k]>0:continue
                z[y,x]=d;idb[y,x]=pid;bk[y,x]=ar>0
                u0,u1,u2=uv[i,0],uv[j,0],uv[k,0]
                if u0-u1>.5:u1+=1
                elif u1-u0>.5:u1-=1
                if u0-u2>.5:u2+=1
                elif u2-u0>.5:u2-=1
                uvb[y,x,0]=w0*u0+w1*u1+w2*u2;uvb[y,x,1]=w0*uv[i,1]+w1*uv[j,1]+w2*uv[k,1]
                for q in range(3):
                    nb_[y,x,q]=w0*N[i,q]+w1*N[j,q]+w2*N[k,q];rb[y,x,q]=w0*rest[i,q]+w1*rest[j,q]+w2*rest[k,q]
@nb.njit(cache=True,fastmath=True)
def strands(X,V,L,root0,root1,bend,capA,capB,capr,wind,dt,nsub,damp,t):
    """X (n,m,3) chains: verlet with stretch + soft bending; first two points ride on the head"""
    n,m,_=X.shape;h=dt/nsub;Xp=np.empty_like(X);g=np.empty(3)
    for s in range(nsub):
        a=(s+1.)/nsub
        for i in range(n):
            q=1+.55*np.sin(t*4.1+i*1.7)+.35*np.sin(t*7.3+i*.9)
            for j in range(m):
                for d in range(3):Xp[i,j,d]=X[i,j,d]
                if j<2:
                    for d in range(3):X[i,j,d]=root0[i,j,d]*(1-a)+root1[i,j,d]*a
                    continue
                for d in range(3):
                    f=(wind[d]*q-V[i,j,d])*2.4-(9.81 if d==2 else 0.)
                    V[i,j,d]=(V[i,j,d]+f*h)*np.exp(-damp*h);X[i,j,d]+=V[i,j,d]*h
            for it in range(14):
                for j in range(1,m):
                    l=1e-12
                    for d in range(3):l+=(X[i,j,d]-X[i,j-1,d])**2
                    l=np.sqrt(l);wa=0. if j-1<2 else 1.;wb=0. if j<2 else 1.
                    if wa+wb==0:continue
                    k=(l-L[i])/l/(wa+wb)
                    for d in range(3):
                        e=(X[i,j,d]-X[i,j-1,d])*k;X[i,j,d]-=wb*e;X[i,j-1,d]+=wa*e
                for j in range(2,m):
                    # bending: pull towards the straight continuation, softer near the tip
                    b=bend[i]*(1-.7*j/m);w2=0. if j-1<2 else .5
                    for d in range(3):
                        e=(2*X[i,j-1,d]-X[i,j-2,d]-X[i,j,d])*b;X[i,j,d]+=e*(1-w2*.5);X[i,j-1,d]-=e*w2*.5
                for j in range(2,m):
                    for c in range(len(capr)):
                        tt=0.;bb=1e-12
                        for d in range(3):tt+=(X[i,j,d]-capA[c,d])*(capB[c,d]-capA[c,d]);bb+=(capB[c,d]-capA[c,d])**2
                        tt=min(1.,max(0.,tt/bb));dd=0.
                        for d in range(3):dd+=(X[i,j,d]-capA[c,d]-(capB[c,d]-capA[c,d])*tt)**2
                        if dd<capr[c]**2:
                            dd=np.sqrt(dd)+1e-9
                            for d in range(3):
                                q_=capA[c,d]+(capB[c,d]-capA[c,d])*tt;X[i,j,d]=q_+(X[i,j,d]-q_)*capr[c]/dd
            for j in range(m):
                for d in range(3):V[i,j,d]=(X[i,j,d]-Xp[i,j,d])/h
def tube(P,r,n=10,sq=1.):
    P=np.asarray(P);t=np.gradient(P,axis=0);t/=np.linalg.norm(t,axis=1,keepdims=True);a=np.cross(t,[0.13,.31,.9]);a/=np.linalg.norm(a,axis=1,keepdims=True);b=np.cross(t,a)
    ph=2*np.pi*np.arange(n)/n;r=np.broadcast_to(r,len(P))
    V=P[:,None]+r[:,None,None]*(np.cos(ph)[None,:,None]*a[:,None]+sq*np.sin(ph)[None,:,None]*b[:,None])
    return V.reshape(-1,3),grid_tris(n,len(P))
class Samurai:
    def __init__(s,age='young',who='A',seed=0):
        s.who=who;s.age=age;old={'young':0,'prime':.12,'older':.55,'old':1.,'child':0}[age];s.old=old
        if age=='child':
            s.H=Human({'child':1.},{'average':1},{'average':1},height=1.24 if who=='A' else 1.18)
        else:
            mus={'young':{'average':.55,'max':.45},'prime':{'average':.1,'max':.9},'older':{'average':.5,'max':.5},'old':{'average':.7,'min':.3}}[age]
            wei={'average':1.} if who=='A' or old>.8 else {'average':.6,'max':.4}
            s.H=Human({'young':1-old,'old':old} if old else {'young':1.},mus,wei,height=(1.72 if who=='A' else 1.69)-.05*max(0,old-.5))
        s.rig=Rig(s.H);H=s.H;h=H.h;s.k=H.V[vgroup('body'),2].max()/1.70
        ch=age=='child'
        s.g=Garb(s.rig,wide=.82 if ch else 1.,short=.24 if ch else 0.,seed=seed)
        s.rng=np.random.default_rng(100+seed+(7 if who=='B' else 0))
        # visible skin
        W=H.W;b=H.bi;V=H.V;c=lambda n:W[:,b[n]]
        fore=np.zeros(len(V))
        for S in'lr':
            fing=sum(c(f'{f}_0{j}_{S}') for f in('thumb','index','middle','ring','pinky') for j in(1,2,3))+c('hand_'+S);fore=np.maximum(fore,fing)
            a_,b_=h('lowerarm_'+S),h('hand_'+S);t=((V-a_)@(b_-a_))/((b_-a_)@(b_-a_));fore=np.maximum(fore,(c('lowerarm_'+S)+c('upperarm_'+S)*(((V-h('upperarm_'+S))@(a_-h('upperarm_'+S)))/((a_-h('upperarm_'+S))@(a_-h('upperarm_'+S)))>.35)>.5))
            a_,b_=h('calf_'+S),h('foot_'+S);t=((V-a_)@(b_-a_))/((b_-a_)@(b_-a_));fore=np.maximum(fore,(c('calf_'+S)+c('foot_'+S)+c('ball_'+S)>.5)*(t>(.1 if ch else .55)))
        hd=(c('head')+c('neck_01')>.25)|((V[:,2]>h('spine_03')[2]+.03*s.k)&(V[:,0]>.02)&(np.abs(V[:,1])<.11*s.k))
        ok=hd|(fore>.5);T=H.tris();T=T[ok[T].all(1)]
        vv=np.unique(T);re=np.full(len(V),-1);re[vv]=np.arange(len(vv));s.skT=re[T];s.skI=vv
        N=vnorm(V,H.tris())
        # head landmarks
        eL=V[vgroup('helper-l-eye')].mean(0);eR=V[vgroup('helper-r-eye')].mean(0);s.eye=(eL+eR)/2;s.eyeL=eL;s.eyeR=eR
        hs=s.hs=np.ptp(V[(c('head')>.9)][:,2])/.235   # head scale
        q=(V-s.eye)/hs
        hl=np.array([[-.22,-.10],[-.16,-.088],[-.125,-.066],[-.107,-.032],[-.102,.012],[-.072,.015],[-.067,-.010],[-.055,-.002],[-.047,.036],[-.030,.062],[.0,.079+.012*old],[.03,.09]])
        s.hairf=q[:,2]-np.interp(q[:,0],hl[:,0],hl[:,1])
        s.hairf=np.where(c('head')>.5,s.hairf,-.1)
        
        lift=sstep(.0,.05,s.hairf)*(.013 if not ch else .012)*(1-.45*old)
        s.skV=V[vv]+N[vv]*(lift[vv]*hs)[:,None];s.skW=H.W[vv];s.skH=s.hairf[vv]*hs
        s.skW=s.skW/np.maximum(s.skW.sum(1,keepdims=True),1e-9)
        # depth bias: the arm inside a sleeve always lies beneath the cloth
        s.skB=np.zeros(len(vv))
        for S in'lr':
            a_,b_=h('lowerarm_'+S),h('hand_'+S);t=((V[vv]-a_)@(b_-a_))/((b_-a_)@(b_-a_));w_=(c('lowerarm_'+S)+c('upperarm_'+S))[vv];s.skB=np.maximum(s.skB,.045*s.k*w_*(1-sstep(.35,.75,t)))
        # torso V cut
        X=s.g.torX;nz=h('neck_01')[2];k=s.k;s.vz=nz-.245*k;s.vtop=nz-.035*k
        w=(X[:,2]-s.vz)/(s.vtop-s.vz)*.072*k;s.torC=np.where(X[:,0]>h('neck_01')[0]-.045*k,w-np.abs(X[:,1]),-.1)
        s._face();s._hair();s.snapI=None
    # ---------------------------------------------------------- face drawn on the skull, front view (y,z)
    def _face(s):
        H=s.H;V=H.V;hs=s.hs;T=H.tris();W=H.W[:,H.bi['head']];m=(W[T]>.2).all(1);T=T[m]
        n=160;z=np.full((n,n),1e9);ib=np.full((n,n),-1.);dm=np.zeros((n,n,2));dn=np.zeros((n,n,3));bk=np.zeros((n,n),bool)
        q=(V-s.eye)/hs;P=np.stack([(q[:,1]+.10)/.20*n,(q[:,2]+.14)/.28*n,1-q[:,0]],1)
        rast(P,T,np.zeros_like(V),np.zeros((len(V),2)),np.zeros_like(V),np.full(len(V),-1.),1,z,ib,dm,dn,dn.copy(),bk)
        X=np.where(z<1e8,1-z,np.nan)
        def on(pts,off=.0012):
            o=[]
            for y,zz in pts:
                i=int(np.clip((zz+.14)/.28*n,0,n-1));j=int(np.clip((y+.10)/.20*n,0,n-1));o.append([X[i,j]+off,y,zz])
            o=np.array(o);
            if np.isnan(o).any():
                g=~np.isnan(o[:,0]);o[:,0]=np.interp(np.arange(len(o)),np.arange(len(o))[g],o[g,0]) if g.any() else 0
            return o
        s.on=on;old=s.old;F=[]  # (pts, half width m, density, dry, prof)
        ey=(s.eyeL[1]-s.eye[1])/hs;ch=s.age=='child';A=s.who=='A'
        for sg in(1,-1):
            t=np.linspace(0,1,7)
            br=.0 if ch else (.004 if A else -.001)
            by=ey-.019+.047*t;bz=.0195+.009*np.sin(t*2.6)*1.0-.004*(1-t)-br*(1-t)+(.003 if ch else 0)
            F.append((on(np.stack([sg*by,bz],1)),(.0030 if not ch else .0017)*np.array([.7,1.1,1.25,1.15,.9,.6,.2])*(1+.2*(not A)),2.1-1.0*old,.12+.35*old,'brow'))
            # upper lid + lash, sharp and narrow; dark iris under it
            ly=ey-.0165+.040*t;lz=.0000+.0062*np.sin(np.clip(t*1.12,0,1)*np.pi)**.8+.0022*t
            F.append((on(np.stack([sg*ly,lz],1),.002),.0016*np.array([.5,1,1.25,1.3,1.2,1,.35]),2.3,.0,'lid'))
            F.append((on(np.stack([sg*(ey-.0045+.009*t),np.full(7,.0018 if not ch else .001)],1),.002),(.0026 if not ch else .0036)*np.array([.6,1,1,1,1,1,.6]),2.4,0,'iris'))
            F.append((on(np.stack([sg*(ey-.013+.028*t),-.0052-.0028*np.sin(t*np.pi)],1)),.0006*np.sin(np.pi*t*.9+.15),.9,.3,'low'))
            F.append((on(np.stack([sg*(.0085+.0075*np.sin(t*2.4)),-.040-.008*t+.004*np.sin(t*3)],1),.002),.0010*np.sin(np.pi*t*.85+.35),1.3,.15,'nose'))
            if old>.3:
                F.append((on(np.stack([sg*(.017+.016*t),-.038-.030*t],1)),.0011*np.sin(np.pi*t),1.1*old,.35,'fold'))
                F.append((on(np.stack([sg*(ey-.010+.024*t),-.0125-.005*np.sin(t*np.pi)],1)),.0010*np.sin(np.pi*t),.9*old,.3,'bag'))
                for q_ in range(3):F.append((on(np.stack([sg*(ey+.022+.010*t),.004-.006*q_+(q_-1)*-.004*t],1)),.0007*np.sin(np.pi*t),.8*old,.3,'crow'))
        t=np.linspace(-1,1,9)
        F.append((on(np.stack([.0225*t,-.0655+.0014*np.cos(t*4)-.002*np.abs(t)**2],1),.002),.0013*(1.15-np.abs(t)**2)*(1 if not ch else .8),1.9,.1,'mouth'))
        if not ch:F.append((on(np.stack([.011*t,-.0765-.001*np.cos(t*2)],1)),.0010*(1-np.abs(t)**2),.9,.25,'lip'))
        if old>.3:
            for q_ in range(3):F.append((on(np.stack([.034*t,.040+.0095*q_+.002*np.cos(t*3+q_)],1)),.0008*(1-t**2),.75*old,.4,'fore'))
        s.F=[((p*hs+s.eye),w*hs,k,d,n_) for p,w,k,d,n_ in F]
    # ---------------------------------------------------------- hair chains
    def _hair(s):
        r=s.rng;hs=s.hs;old=s.old;A=s.who=='A';ch=s.age=='child';C=[]
        def add(p0,d,L,w,k,dry,bend,n=12):C.append((np.array(p0,float),unit(np.array(d,float)),L,w,k,dry,bend))
        kn=np.array([-.150,0,.078]) if A else np.array([-.100,0,.098])
        if ch:kn=np.array([-.10,0,.112])
        s.knot=kn*hs+s.eye;dk=2.3
        if ch:
            for i in range(9):add(kn+r.normal(0,.004,3),[-.6+r.normal(0,.35),r.normal(0,.35),1.0],r.uniform(.05,.085),.0052,dk,.1,.5)
            for i in range(5):
                y=r.uniform(-.045,.045);add([-.002+.0,y,.078],[.8,y*4,.15],r.uniform(.03,.05),.003,dk,.2,.4)
        elif A: # wild tied-back mane
            for i in range(20):
                add(kn+r.normal(0,.007,3),[-1.,r.normal(0,.30),.42+r.normal(0,.28)],r.uniform(.16,.35),r.uniform(.0045,.0090),dk,r.uniform(.05,.3),.0018)
            for y,L in((.050,.17),(-.050,.19),(.056,.13),(-.057,.12),(.030,.11)):add([-.004-abs(y)*.40,y,.086-abs(y)*.45],[.9,y*9,.05],L,.0016,2.0,.12,.006)
        else:   # folded topknot
            for i in range(9):add(kn+np.array([0,r.normal(0,.005),r.normal(0,.004)]),[-.5,r.normal(0,.10),1.],r.uniform(.036,.044),.0095,dk,.02,.6)
            for i in range(9):add(kn+np.array([-.020,r.normal(0,.006),.030]),[1,r.normal(0,.10),-.06],r.uniform(.070,.090),.0100,dk,.10,.6)
        if old>.3:
            q=np.linspace(-1,1,15)
            L0=(.15 if A else .085)*(.45+.75*old)
            for y in q: # beard along the jaw
                p=s.on([(.030*y,-.094+.012*y*y)])[0];add(p+[-.004,0,0],[.45,y*.35,-1],L0*(1-.45*y*y)*r.uniform(.8,1.1),.0032,0,0,.03)
            if A or old>.7:
                for sg in(1,-1):
                    for j in range(3):p=s.on([(sg*(.007+.006*j),-.058)])[0];add(p,[.5,sg*(1.0+.3*j),-.45-.3*j],L0*.55,.0024,0,0,.03)
        n=len(C);m=11;s.Cw=np.array([c[3] for c in C])*hs;s.Ck=np.array([c[4] for c in C]);s.Cd=np.array([c[5] for c in C]);s.Cb=np.array([c[6] for c in C])
        L=np.array([c[2] for c in C])*hs/(m-1);s.CL=L;P=np.array([c[0]*hs+s.eye for c in C]);Dv=np.array([c[1] for c in C])
        s.C0=P[:,None]+Dv[:,None]*(L[:,None]*np.arange(m))[:,:,None];s.isbeard=s.Ck==0;s.CX=None
    # ---------------------------------------------------------- simulation
    def step(s,v,wind=(0,0,0),dt=1/30,opt={},root=(0,0,0),settle=0,damp=1.2):
        """pose vector in fighter space; root=(x,y,yaw) into the world. returns a snapshot dict"""
        R,T=s.rig.solve(v,opt);Rs,gp=s.rig.sw;Q=rz(root[2]);o=np.array([root[0],root[1],0.])
        if settle:
            g=s.g;g.X=None;g.settle(R,T,settle,np.asarray(wind,float)@Q);g.X=g.X@Q.T+o;g.Vv=g.Vv@Q.T;g.p0=g.p0@Q.T+o;g.c0=g.c0@Q.T+o;s.CX=None
        R=Q@R;T=T@Q.T+o;Rs=Q@Rs;gp=Q@gp+o
        if settle:pass
        else:s.g.step(R,T,wind,dt,damp=damp)
        hb=s.H.bi['head'];pl=lambda x:T[hb]+(x-s.H.head[hb])@R[hb].T
        r1=pl(s.C0[:,:2]);cA=np.stack([pl(s.eye+np.array(p)*s.hs) for p in((-.085,.018,.035),(-.085,-.018,.035),(-.04,0,-.05))]+[T[s.H.bi['neck_01']]]);cB=np.stack([pl(s.eye+np.array(p)*s.hs) for p in((-.10,.018,.03),(-.10,-.018,.03),(-.06,0,-.05))]+[T[s.H.bi['spine_02']]]);cr=np.array([.084,.084,.050,.075])*s.hs
        n=1
        if s.CX is None:s.CX=pl(s.C0);s.CV=np.zeros_like(s.CX);s.r0=r1;n=40
        for i in range(n):strands(s.CX,s.CV,s.CL,s.r0,r1,s.Cb,cA,cB,cr,np.asarray(wind,float),dt,10,2.5,s.g.t+i*dt);s.r0=r1
        return dict(R=R.astype(np.float32),T=T.astype(np.float32),X=s.g.X.astype(np.float32),C=s.CX.astype(np.float32),Rs=Rs.astype(np.float32),gp=gp.astype(np.float32),sword=1)
    # ---------------------------------------------------------- geometry for the painter
    def blade(s,sn,m=14,L=.735):
        k=s.k if s.age!='child' else .82
        t=np.linspace(0,1,m);Rs,gp=sn['Rs'].astype(float),sn['gp'].astype(float);x=.062+t*L*k;c=.024*(1-(2*t-1)**2)-.0*t  # sori: back bows away from edge
        w=.0150*(1-.25*t);w[-1]=.001;w[-2]*=.8
        mid=gp+Rs[:,0]*x[:,None]+Rs[:,1]*(c)[:,None]*.9
        return mid,w,Rs
    def meshes(s,sn):
        R,T=sn['R'].astype(float),sn['T'].astype(float);sk=s.g._sk;M=[]
        V=sk(s.skV,s.skW,R,T);M.append((V,s.skT,SKIN,np.stack([s.skV[:,1]*3,s.skV[:,2]*3],1),s.skV,None))
        for nme,(o,nu,nv,pid) in s.g.parts.items():
            M.append((sn['X'][o:o+nu*nv].astype(float),grid_tris(nu,nv),pid,s.g.uv[o:o+nu*nv],s.g.X0[o:o+nu*nv],None))
        M.append((s.g.torso(R,T),s.g.torT,TOR,s.g.torUV,s.g.torX,s.torC))
        M.append((s.g.belt(R,T),s.g.belT,BELT,s.g.belUV,s.g.belX,None))
        if sn.get('sword',1):
            mid,w,Rs=s.blade(sn);gp=sn['gp'].astype(float);z0=lambda V:np.zeros((len(V),2))
            if sn['sword']==1:
                V=np.stack([mid-Rs[:,1]*w[:,None],mid+Rs[:,2]*.004,mid+Rs[:,1]*w[:,None],mid-Rs[:,2]*.004],1).reshape(-1,3);M.append((V,grid_tris(4,len(mid)),BLADE,z0(V),V,None))
                V,Tt=tube(gp+Rs[:,0]*np.linspace(-.225,.052,8)[:,None]*min(1,s.k*1.0),.0145*s.k**.5,8,.8);u=np.stack([np.tile(np.arange(8)/8,8),np.repeat(np.arange(8)/7,8)],1);M.append((V,Tt,TSUKA,u,V,None))
                V,Tt=tube(gp+Rs[:,0]*np.array([.050,.052,.060,.062])[:,None],np.array([.004,.037,.037,.004]),14);M.append((V,Tt,TSUBA,z0(V),V,None))
            else: # a stick
                L=.66;t=np.linspace(-.2,L,14);V,Tt=tube(gp+Rs[:,0]*t[:,None]+Rs[:,1]*(.010*np.sin(t*9))[:,None]+Rs[:,2]*(.008*np.sin(t*13+1))[:,None],.0115-.005*np.linspace(0,1,14),8);M.append((V,Tt,TSUKA,z0(V),V,None))
        if s.age!='child' and sn.get('saya',1):
            cx,ra,rb,zw=s.g.waist;t=np.linspace(0,1,10)[:,None];a=np.array([cx+ra*1.0,rb*1.05,zw+.05]);b=np.array([cx-.60,rb+.15,zw-.13]);P_=a*(1-t)+b*t+np.array([0,0,-.035])*np.sin(np.pi*t)
            V,Tt=tube(P_,.0185,10);b_=s.H.bi['pelvis'];V=T[b_]+(V-s.H.head[b_])@R[b_].T;M.append((V,Tt,SAYA,np.zeros((len(V),2)),V,None))
        return M
