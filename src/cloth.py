"""Garments (kimono, sleeves, hakama, hair) + XPBD cloth solver."""
import numpy as np, numba as nb
from human import *
@nb.njit(cache=True,fastmath=True)
def simulate(X,Vv,im,pin0,pin1,ispin,ci,cj,cr,cs,cap0,cap1,capr,capmask,vmask,T,wind,dt,nsub,damp,drag,ground,fric,rs_,rn,ra,rb_,rt,rm):
    """one frame. rings (rs_ start, rn count, on capsule ra..rb_ at rt, max wander rm) keep each limb inside its tube. cap: (n,2,3) ; capmask bit test with vmask"""
    h=dt/nsub;n=len(X);Xp=np.empty_like(X)
    F=np.zeros_like(X)
    for s in range(nsub):
        a=(s+1.0)/nsub
        # aerodynamic
        F[:]=0
        if s%2==0 or True:
            for t in range(len(T)):
                i,j,k=T[t,0],T[t,1],T[t,2]
                e1x=X[j,0]-X[i,0];e1y=X[j,1]-X[i,1];e1z=X[j,2]-X[i,2];e2x=X[k,0]-X[i,0];e2y=X[k,1]-X[i,1];e2z=X[k,2]-X[i,2]
                nx=e1y*e2z-e1z*e2y;ny=e1z*e2x-e1x*e2z;nz=e1x*e2y-e1y*e2x
                l=np.sqrt(nx*nx+ny*ny+nz*nz)+1e-12
                rx_=wind[i,0]-(Vv[i,0]+Vv[j,0]+Vv[k,0])/3;ry_=wind[i,1]-(Vv[i,1]+Vv[j,1]+Vv[k,1])/3;rz_=wind[i,2]-(Vv[i,2]+Vv[j,2]+Vv[k,2])/3
                f=(rx_*nx+ry_*ny+rz_*nz)/l*drag*0.5 # area ~ l/2 but keep per-area
                for q in (i,j,k):
                    F[q,0]+=f*nx/l;F[q,1]+=f*ny/l;F[q,2]+=f*nz/l
        dm=np.exp(-damp*h)
        for i in range(n):
            for d in range(3):
                Xp[i,d]=X[i,d]
            if ispin[i]>=0:
                q=ispin[i]
                for d in range(3):X[i,d]=pin0[q,d]*(1-a)+pin1[q,d]*a
            else:
                Vv[i,2]-=9.81*h
                sp=0.
                for d in range(3):
                    Vv[i,d]=(Vv[i,d]+F[i,d]*h)*dm;sp+=Vv[i,d]**2
                sp=np.sqrt(sp)
                if sp>14.:
                    for d in range(3):Vv[i,d]*=14./sp
                for d in range(3):X[i,d]+=Vv[i,d]*h
        for it in range(2):
            for c in range(len(ci)):
                i=ci[c];j=cj[c];w=im[i]+im[j]
                if w==0:continue
                dx=X[i,0]-X[j,0];dy=X[i,1]-X[j,1];dz=X[i,2]-X[j,2];l=np.sqrt(dx*dx+dy*dy+dz*dz)+1e-9
                al=cs[c]/(h*h)
                if cs[c]<0:   # tension only
                    if l<cr[c]:continue
                    al=0.
                g=(l-cr[c])/(w+al)/l
                X[i,0]-=im[i]*g*dx;X[i,1]-=im[i]*g*dy;X[i,2]-=im[i]*g*dz
                X[j,0]+=im[j]*g*dx;X[j,1]+=im[j]*g*dy;X[j,2]+=im[j]*g*dz
            for i in range(n):
                if ispin[i]>=0:continue
                for c in range(len(cap0)):
                    if not (capmask[c]&vmask[i]):continue
                    ax=cap0[c,0,0]*(1-a)+cap1[c,0,0]*a;ay=cap0[c,0,1]*(1-a)+cap1[c,0,1]*a;az=cap0[c,0,2]*(1-a)+cap1[c,0,2]*a
                    bx=cap0[c,1,0]*(1-a)+cap1[c,1,0]*a-ax;by=cap0[c,1,1]*(1-a)+cap1[c,1,1]*a-ay;bz=cap0[c,1,2]*(1-a)+cap1[c,1,2]*a-az
                    px=X[i,0]-ax;py=X[i,1]-ay;pz=X[i,2]-az;t=(px*bx+py*by+pz*bz)/(bx*bx+by*by+bz*bz+1e-12)
                    t=min(1.,max(0.,t));r=capr[c,0]*(1-t)+capr[c,1]*t
                    qx=px-bx*t;qy=py-by*t;qz=pz-bz*t;d2=qx*qx+qy*qy+qz*qz
                    if d2<r*r:
                        dd=np.sqrt(d2)+1e-9;g=(r-dd)/dd
                        X[i,0]+=qx*g;X[i,1]+=qy*g;X[i,2]+=qz*g
                        # friction: drag toward previous relative position
                        vx=(cap1[c,0,0]-cap0[c,0,0])*(1-t)+(cap1[c,1,0]-cap0[c,1,0])*t;vy=(cap1[c,0,1]-cap0[c,0,1])*(1-t)+(cap1[c,1,1]-cap0[c,1,1])*t;vz=(cap1[c,0,2]-cap0[c,0,2])*(1-t)+(cap1[c,1,2]-cap0[c,1,2])*t
                        X[i,0]-=(X[i,0]-Xp[i,0]-vx/nsub)*fric;X[i,1]-=(X[i,1]-Xp[i,1]-vy/nsub)*fric;X[i,2]-=(X[i,2]-Xp[i,2]-vz/nsub)*fric
                if X[i,2]<ground:
                    X[i,2]=ground;X[i,0]-=(X[i,0]-Xp[i,0])*.5;X[i,1]-=(X[i,1]-Xp[i,1])*.5
        for r_ in range(len(rs_)):
            st=rs_[r_];nn=rn[r_];ca=ra[r_];e=rb_[r_];t=rt[r_];cx=0.;cy=0.;cz=0.
            for i in range(st,st+nn):cx+=X[i,0];cy+=X[i,1];cz+=X[i,2]
            cx/=nn;cy/=nn;cz/=nn
            px=(cap0[ca,0,0]*(1-a)+cap1[ca,0,0]*a)*(1-t)+(cap0[ca,1,0]*(1-a)+cap1[ca,1,0]*a)*t
            py=(cap0[ca,0,1]*(1-a)+cap1[ca,0,1]*a)*(1-t)+(cap0[ca,1,1]*(1-a)+cap1[ca,1,1]*a)*t
            pz=(cap0[ca,0,2]*(1-a)+cap1[ca,0,2]*a)*(1-t)+(cap0[ca,1,2]*(1-a)+cap1[ca,1,2]*a)*t
            dx=cx-px;dy=cy-py;dz=cz-pz;l=np.sqrt(dx*dx+dy*dy+dz*dz)+1e-9
            if l>rm[r_]:
                g=(l-rm[r_])/l*.5
                for i in range(st,st+nn):X[i,0]-=dx*g;X[i,1]-=dy*g;X[i,2]-=dz*g
        for i in range(n):
            for d in range(3):Vv[i,d]=(X[i,d]-Xp[i,d])/h
def grid_tris(nu,nv,o=0,wrap=True):
    T=[]
    for j in range(nv-1):
        for i in range(nu if wrap else nu-1):
            a=o+j*nu+i;b=o+j*nu+(i+1)%nu;c=a+nu;d=b+nu;T+=[[a,b,d],[a,d,c]]
    return np.array(T)
class Garb:
    """cloth pieces for one figure.  ids: 0 skin 1 torso 2/3 sleeve L/R 4/5 hakama L/R 6 belt"""
    def __init__(s,rig,wide=1.,short=0.,sleeve=1.,pleats=7,seed=0):
        s.rig=rig;H=rig.H;h=H.h;k=H.V[vgroup('body'),2].max()/1.70;s.k=k;bi=H.bi;s.rng=np.random.default_rng(seed)
        X=[];att=[];pins=[];vm=[];uv=[];s.parts={};C=[]
        o=0
        def cons(i,j,comp):C.append((i,j,comp))
        # ---- hakama
        NU,NV=44,26;hem=.075*k+short;zp=h('pelvis')[2];zw=zp+.115*k
        body=H.V[vgroup('body')];ab=np.abs(body[:,1])<.22*k
        bw=body[ab&(np.abs(body[:,2]-zw)<.02*k)];cx=(bw[:,0].max()+bw[:,0].min())/2;ra=(bw[:,0].max()-bw[:,0].min())/2+.018*k;rb=np.abs(bw[:,1]).max()+.018*k
        s.waist=(cx,ra,rb,zw)
        for si,S in enumerate('lr'):
            sg=1 if S=='l' else -1;G=np.zeros((NV,NU,3))
            u=np.arange(NU)/NU;of=.66
            for i in range(NU):
                if u[i]<of:
                    ph=np.pi*u[i]/of;top=np.array([cx+ra*np.cos(ph),sg*rb*np.sin(ph),zw+ (.02*k if ph>2 else 0)])
                else:
                    t=(u[i]-of)/(1-of);top=np.array([cx-ra+2*ra*t,sg*.006,zw-.30*k*np.sin(np.pi*t)**.7])
                ph=2*np.pi*(u[i]*1.0);f=h('foot_'+S)
                R_=(.21*wide*k);bot=np.array([.03*k+R_*1.12*np.cos(ph),f[1]+sg*.015*k+sg*R_*.92*np.sin(ph),hem])
                pl=np.abs(((u[i]*pleats*2)%2)-1)*2-1
                for j in range(NV):
                    v=j/(NV-1);c=top*(1-v)+bot*v
                    ctr=np.array([(cx)*(1-v)+.03*k*v,(sg*rb*.5)*(1-v)+f[1]*v]);r=c[:2]-ctr
                    c[:2]=ctr+r*(1+pl*.17*min(1,v*2.2)*(1-.25*v));G[j,i]=c
            idx=o+np.arange(NU*NV).reshape(NV,NU)
            for j in range(NV):
                for i in range(NU):
                    a=idx[j,i];b=idx[j,(i+1)%NU]
                    cons(a,b,2e-8)
                    if j<NV-1:
                        cons(a,idx[j+1,i],0);cons(a,idx[j+1,(i+1)%NU],3e-6);cons(b,idx[j+1,i],3e-6)
                    if j<NV-2:cons(a,idx[j+2,i],6e-6)
                    cons(a,idx[j,(i+2)%NU],1.2e-5)
                    pin=(j==0) or (j==1)
                    if pin:pins.append((a,'pelvis'))
            X.append(G.reshape(-1,3));uu,vv=np.meshgrid(u,np.arange(NV)/(NV-1));uv.append(np.stack([uu,vv],-1).reshape(-1,2));vm+=[1 if S=='l' else 2]*(NU*NV)
            s.parts['hak_'+S]=(o,NU,NV,4+si);o+=NU*NV
        # ---- sleeves
        NU,NV=30,20
        for si,S in enumerate('lr'):
            sg=1 if S=='l' else -1;a0=h('upperarm_'+S);a1=h('lowerarm_'+S);a2=h('hand_'+S)
            L1=np.linalg.norm(a1-a0);L2=np.linalg.norm(a2-a1)*.80*sleeve;G=np.zeros((NV,NU,3));dn=np.array([0,0,-1.])
            st=-.015*k
            for j in range(NV):
                v=j/(NV-1);q=st+v*(L1+L2-st)
                ax=unit(a1-a0) if q<L1 else unit(a2-a1);c=a0+unit(a1-a0)*min(q,L1)+unit(a2-a1)*max(0,q-L1)
                axs=unit(unit(a1-a0)*(1-v)+unit(a2-a1)*v)
                e1=unit(dn-axs*(dn@axs));e2=np.cross(axs,e1)
                rt=(.078+.018*v)*k;rd=(.082+.150*v**1.1*wide)*k;up_=(.062+.0*v)*k
                for i in range(NU):
                    ph=2*np.pi*i/NU;cc,ss=np.cos(ph),np.sin(ph)
                    G[j,i]=c+e1*(cc*rd if cc>0 else cc*up_)+e2*ss*rt
            idx=o+np.arange(NU*NV).reshape(NV,NU)
            for j in range(NV):
                for i in range(NU):
                    a=idx[j,i];b=idx[j,(i+1)%NU];cons(a,b,1e-8)
                    if j<NV-1:cons(a,idx[j+1,i],0);cons(a,idx[j+1,(i+1)%NU],3e-6);cons(b,idx[j+1,i],3e-6)
                    if j<NV-2:cons(a,idx[j+2,i],1.5e-5)
                    cons(a,idx[j,(i+2)%NU],2e-5)
                    if j<=1:pins.append((a,('sh',S,j)))
            X.append(G.reshape(-1,3));uu,vv=np.meshgrid(np.arange(NU)/NU,np.arange(NV)/(NV-1));uv.append(np.stack([uu,vv],-1).reshape(-1,2));vm+=[4 if S=='l' else 8]*(NU*NV)
            s.parts['slv_'+S]=(o,NU,NV,2+si);o+=NU*NV
        s.X0=np.concatenate(X);s.uv=np.concatenate(uv);s.vmask=np.array(vm,np.int64);n=len(s.X0)
        s.ispin=np.full(n,-1);s.pinv=np.array([p[0] for p in pins]);s.pinb=[p[1] for p in pins];s.ispin[s.pinv]=np.arange(len(pins))
        s.im=np.ones(n);s.im[s.pinv]=0
        s.ci=np.array([c[0] for c in C]);s.cj=np.array([c[1] for c in C]);s.cs=np.array([c[2] for c in C],float);s.cr=np.linalg.norm(s.X0[s.ci]-s.X0[s.cj],axis=1)
        s.T=np.concatenate([grid_tris(NU_,NV_,o_) for o_,NU_,NV_,_ in s.parts.values()])
        s.caps=[]
        def cp(b0,b1,r0,r1,mask,off0=(0,0,0),off1=(0,0,0)):s.caps.append((b0,b1,r0*k,r1*k,mask,np.array(off0)*k,np.array(off1)*k))
        for S,m in(('l',1),('r',2)):
            cp('thigh_'+S,'calf_'+S,.088,.062,3);cp('calf_'+S,'foot_'+S,.062,.045,3);cp('foot_'+S,'ball_'+S,.045,.04,3)
        cp('pelvis','pelvis',.135,.135,3,(-.02,.05,-.02),(-.02,-.05,-.02))
        cp('pelvis','pelvis',.10,.10,3,(0,.075,-.03),(0,-.075,-.03))
        for S,m in(('l',4),('r',8)):
            cp('upperarm_'+S,'lowerarm_'+S,.054,.047,m);cp('lowerarm_'+S,'hand_'+S,.047,.034,m);cp('hand_'+S,'middle_02_'+S,.04,.035,m)
        cp('spine_03','spine_03',.125,.125,12,(.0,.05,.13),(.0,-.05,.13));cp('spine_01','spine_03',.14,.135,12);cp('thigh_l','calf_l',.10,.075,12);cp('thigh_r','calf_r',.10,.075,12)
        s.rings=[]
        nm=[(c[0],c[1]) for c in s.caps]
        for S in'lr':
            o_,nu_,nv_,_=s.parts['hak_'+S];t1=nm.index(('thigh_'+S,'calf_'+S));t2=nm.index(('calf_'+S,'foot_'+S))
            for j in range(4,nv_):
                q=np.clip((j/(nv_-1)-.14)/.84,0,1)*(2.02 if not short else 1.5);s.rings.append((o_+j*nu_,nu_,t1 if q<1 else t2,0,min(1.,q if q<1 else q-1),(.055+.075*j/nv_)*k))
            o_,nu_,nv_,_=s.parts['slv_'+S];t1=nm.index(('upperarm_'+S,'lowerarm_'+S));t2=nm.index(('lowerarm_'+S,'hand_'+S))
            for j in range(3,nv_):
                q=j/(nv_-1)*1.8*sleeve;s.rings.append((o_+j*nu_,nu_,t1 if q<1 else t2,0,min(1.,q if q<1 else q-1),(.045+.125*j/nv_)*k))
        s.rg=[np.array([r[i] for r in s.rings],np.int64 if i<4 else float) for i in range(6)]
        s.capr=np.array([[c[2],c[3]] for c in s.caps]);s.capmask=np.array([c[4] for c in s.caps],np.int64)
        s.X=None;s.t=0
        # ---- torso shell from the body
        W=H.W;bn=bi;tw=W[:,[bn[x] for x in['pelvis','spine_01','spine_02','spine_03','neck_01','clavicle_l','clavicle_r']]].sum(1)
        T=H.tris(('body',));V=H.V
        ua=W[:,bn['upperarm_l']]+W[:,bn['upperarm_r']];ok=(tw+ua>.92)&(V[:,2]>zw-.02*k)&(W[:,bn['head']]<.02)
        nz=h('neck_01')[2]
        # keep verts below the collar line of the neck, and only the first part of the arm
        arm=np.zeros(len(V))
        for S in'lr':
            a=h('upperarm_'+S);b=h('lowerarm_'+S);d=b-a;arm=np.maximum(arm,np.where(ua>.05,((V-a)@d)/(d@d),0))
        neckaxis=unit(h('neck_01')-h('spine_03'))
        ok&=(arm<.20)&(V[:,2]<nz+.035*k)
        T=T[ok[T].all(1)];used=np.unique(T);re=np.full(len(V),-1);re[used]=np.arange(len(used));T=re[T];X=V[used].copy();Wt=W[used].copy()
        nb_=[set() for _ in used]
        for t in T:
            for a,b in((0,1),(1,2),(2,0)):nb_[t[a]].add(t[b]);nb_[t[b]].add(t[a])
        cnt=np.zeros(len(used));ed={}
        for t in T:
            for a,b in((0,1),(1,2),(2,0)):e=(min(t[a],t[b]),max(t[a],t[b]));ed[e]=ed.get(e,0)+1
        bd=np.zeros(len(used),bool)
        for (a,b),c in ed.items():
            if c==1:bd[a]=bd[b]=True
        nbl=[np.array(list(q)) for q in nb_]
        from dbg import vnorm
        N=vnorm(X,T);X=X+N*(.022*k)
        nbmax=max(map(len,nbl));NB=np.array([np.pad(q,(0,nbmax-len(q)),mode='edge') if len(q) else np.full(nbmax,i) for i,q in enumerate(nbl)])
        for it in range(14):
            M=X[NB].mean(1);X=np.where(bd[:,None],X,X*.4+M*.6);Wt=Wt*.5+Wt[NB].mean(1)*.5
        N=vnorm(X,T);X+=N*.008*k
        # close the armholes, so a sleeve swinging clear never opens a window in the chest
        nx={}
        for (a_,b_),c in ed.items():
            if c==1:nx.setdefault(a_,[]).append(b_);nx.setdefault(b_,[]).append(a_)
        seen=set();exX=[];exW=[];exT=[]
        for st_ in list(nx):
            if st_ in seen:continue
            lp=[st_];seen.add(st_)
            while True:
                q=[w for w in nx[lp[-1]] if w not in seen]
                if not q:break
                lp.append(q[0]);seen.add(q[0])
            lp=np.array(lp);c=X[lp].mean(0)
            if len(lp)<8 or abs(c[1])<.09*k:continue
            sgn=np.sign(c[1]);n0=len(X)+sum(map(len,exX));m_=len(lp)
            r1=c+(X[lp]-c)*.62+np.array([0,sgn*.012*k,0]);wb=Wt[lp].mean(0)
            exX+=[r1,(c+np.array([0,sgn*.016*k,0]))[None]];exW+=[Wt[lp]*.6+wb*.4,wb[None]]
            for i in range(m_):
                j=(i+1)%m_;p=[(lp[i],lp[j],n0+j),(lp[i],n0+j,n0+i),(n0+i,n0+j,n0+m_)]
                nn=np.cross(X[lp[j]]-X[lp[i]],c-X[lp[i]])[1]*sgn
                exT+=[t if nn>0 else (t[0],t[2],t[1]) for t in p]
        if exX:X=np.concatenate([X]+exX);Wt=np.concatenate([Wt]+exW);T=np.concatenate([T,np.array(exT)])
        s.torT=T;s.torX=X;s.torW=Wt/Wt.sum(1,keepdims=True)
        th=np.arctan2(X[:,1],X[:,0]-cx);s.torUV=np.stack([th/(2*np.pi)+.5,(nz-X[:,2])/(nz-zw)],1)
        # ---- belt
        NB_=48;ph=2*np.pi*np.arange(NB_)/NB_;R=[]
        for zz,ex in((zw-.045*k,.030),(zw-.02*k,.034),(zw+.02*k,.030),(zw+.045*k,.014)):R.append(np.stack([cx+(ra+ex*k)*np.cos(ph),(rb+ex*k)*np.sin(ph),np.full(NB_,zz)],1))
        s.belX=np.concatenate(R);s.belT=grid_tris(NB_,4);s.belW=np.zeros((len(s.belX),len(H.bones)));s.belW[:,bi['pelvis']]=.75;s.belW[:,bi['spine_01']]=.25
        s.belUV=np.stack([np.tile(np.arange(NB_)/NB_,4),np.repeat(np.arange(4)/3,NB_)],1)
    def _pins(s,R,T):
        out=np.zeros((len(s.pinv),3));H=s.rig.H
        for q,(v,b) in enumerate(zip(s.pinv,s.pinb)):
            if b=='pelvis':out[q]=T[H.bi[b]]+R[H.bi[b]]@(s.X0[v]-H.h('pelvis'))
            else:
                _,S,j=b;c=H.bi['clavicle_'+S];u=H.bi['upperarm_'+S];x=s.X0[v];Rm=rslerp(R[c],R[u],.62+.1*j);p=T[u]
                out[q]=p+Rm@(x-H.head[u])
        return out
    def _caps(s,R,T):
        H=s.rig.H
        return np.array([[T[H.bi[c[0]]]+R[H.bi[c[0]]]@c[5],T[H.bi[c[1]]]+R[H.bi[c[1]]]@c[6]] for c in s.caps])
    def step(s,R,T,wind=(0,0,0),dt=1/30,nsub=14,damp=1.2,drag=2.2):
        """advance to the pose (R,T)"""
        p1=s._pins(R,T);c1=s._caps(R,T)
        if s.X is None:
            s.X=s.X0.copy()+0;s.Vv=np.zeros_like(s.X);s.p0=s._pins(*s._rest());s.c0=s._caps(*s._rest())
        w=np.asarray(wind,float)
        # gusts travel through the cloth
        g=np.sin(s.X@np.array([3.1,2.2,1.7])+s.t*5.3)*.5+np.sin(s.X@np.array([-6.,4.,3.])+s.t*8.1)*.35
        W=w[None]*(1+.8*g[:,None])
        simulate(s.X,s.Vv,s.im,s.p0,p1,s.ispin,s.ci,s.cj,s.cr,s.cs,s.c0,c1,s.capr,s.capmask,s.vmask,s.T,W,dt,nsub,damp,drag,.006,.35,*s.rg)
        s.p0,s.c0=p1,c1;s.t+=dt
    def _rest(s):
        H=s.rig.H;return np.tile(np.eye(3),(len(H.bones),1,1)),H.head.copy()
    def settle(s,R1,T1,frames=45,wind=(0,0,0)):
        """walk from the rest pose into (R1,T1)"""
        R0,T0=s._rest()
        for f in range(frames):
            a=min(1,(f+1)/(frames*.45));a=a*a*(3-2*a)
            R=np.array([rslerp(x,y,a) for x,y in zip(R0,R1)]);T=T0*(1-a)+T1*a
            s.step(R,T,wind,damp=4.)
    def torso(s,R,T):return s._sk(s.torX,s.torW,R,T)
    def belt(s,R,T):return s._sk(s.belX,s.belW,R,T)
    def _sk(s,V,W,R,T):
        A_=np.einsum('vb,bij->vij',W,R);t=W@(T-np.einsum('bij,bj->bi',R,s.rig.H.head));return np.einsum('vij,vj->vi',A_,V)+t
