"""Painted world: mountains, old tree, ground, per season. Each layer is a big painted card standing at some depth."""
import numpy as np, cv2, os
from ink import *
from ink import _cached
class Card:
    def __init__(s,x0,x1,z0,z1,y,ppm):
        s.b=(x0,x1,z0,z1,y);s.p=ppm;s.W=int((x1-x0)*ppm);s.H=int((z1-z0)*ppm);s.D=np.zeros((s.H,s.W),np.float32);s.T=np.zeros((s.H,s.W,3),np.float32);s.C=np.zeros((s.H,s.W),np.float32)
    def px(s,p):
        p=np.asarray(p,float);return np.stack([(p[...,0]-s.b[0])*s.p,(s.b[3]-p[...,1])*s.p],-1)
    def st(s,pts,w,k=1.8,dry=0.,seed=0,buf=None,**kw):stroke(s.D if buf is None else buf,s.px(pts),np.asarray(w)*s.p,k,dry,seed,**kw)
    def save(s,f):np.savez(f,b=s.b,p=s.p,D=s.D.astype(np.float16),T=s.T.astype(np.float16),C=s.C.astype(np.float16))
def loadcard(f):
    z=np.load(f);b=z['b'];c=Card.__new__(Card);c.b=tuple(b);c.p=float(z['p']);c.D=z['D'].astype(np.float32);c.T=z['T'].astype(np.float32);c.C=z['C'].astype(np.float32);c.H,c.W=c.D.shape
    if c.b[4]>100:   # far washes thin out to bare paper at the sides
        X=np.abs(np.linspace(c.b[0],c.b[1],c.W));e=(1-sstep(.66,.97,X/c.b[1])).astype(np.float32);c.D*=e;c.T*=e[:,None];c.C*=e
    c.I=np.dstack([c.D,c.C,c.T]);c.any=float(c.D.max()+c.T.max());return c
def dabs(card,P,r,k,pig,rng,buf=None,sq=.7,jit=.3):
    """little loaded-brush touches: pigment pools at one side"""
    T=np.zeros((card.H,card.W),np.float32) if buf is None else buf
    q=card.px(P);r=np.broadcast_to(r,len(q))*card.p;k=np.broadcast_to(k,len(q));a=rng.uniform(0,np.pi,len(q));_dabs(T,q,r,k,a,np.full(len(q),sq)*rng.uniform(1-jit,1+jit,len(q)),FIN,rng.uniform(0,900,len(q)));
    if buf is None and pig is not None:card.T+=T[...,None]*pig
    return T
@nb.njit(cache=True,fastmath=True)
def _dabs(T,q,r,k,a,sq,FIN,sd):
    H,W=T.shape
    for i in range(len(q)):
        R=r[i]*1.5+1.5;x0=max(0,int(q[i,0]-R));x1=min(W-1,int(q[i,0]+R)+1);y0=max(0,int(q[i,1]-R));y1=min(H-1,int(q[i,1]+R)+1);c=np.cos(a[i]);s=np.sin(a[i])
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                dx=x-q[i,0];dy=y-q[i,1];u=(dx*c+dy*s)/max(r[i],.5);v=(-dx*s+dy*c)/max(r[i]*sq[i],.4);d=np.sqrt(u*u+v*v)
                th=np.arctan2(v,u);d*=1+.35*(s1(FIN,sd[i]+th*2.2,sd[i]*.7)-.5)
                e=min(1.,max(0.,(1-d)*r[i]*.8+.5))
                if e<=0:continue
                v_=k[i]*e*(.55+.55*d*d+.35*u*.5);T[y,x]=T[y,x]+v_*(1-.45*min(1.,T[y,x]))
def ridge(x,seed,amp,rough=1.):
    r=np.random.default_rng(seed);y=np.zeros_like(x);f=1.
    for o in range(7):y+=np.interp(x*f*.9+o*7.3,np.arange(-200,200),r.uniform(-1,1,400))*.52**o*(rough if o>2 else 1);f*=2.05
    return y*amp
def mountains(season):
    c=Card(-190,190,-14,72,160,9.);x=np.linspace(-190,190,1400);r=np.random.default_rng(4);H,W=c.H,c.W
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    dens={'spring':.55,'summer':1.0,'autumn':.6,'winter':.42,'dawn':.40}[season]
    f=noise(FBM,(H,W),1.4,33,8);fi=noise(FIN,(H,W),1.6);
    for j,(base,amp,off,k,fall,sd) in enumerate(((17,15,-38,.26,17,3),(9.,12,34,.42,13,8),(2.5,8,-70,.62,9,12))):
        env=np.exp(-((x-off)/62)**2)*1.0+.20;z=base*env+ridge(x/38,sd,amp*env*.55)+4*env
        yr=(c.b[3]-np.interp(np.arange(W)/c.p+c.b[0],x,z))*c.p;d=(yy-yr[None])/c.p    # depth below the ridge, m
        m=sstep(-.12,.22,d+(fi-.5)*.5);body=np.exp(-np.clip(d,0,None)/fall*(1.0+1.1*(f-.4)))*m
        # axe-cut texture strokes running down from the ridge
        sl=-np.gradient(cv2.GaussianBlur(yr[None],(0,0),14)[0])[None];dr=.9*np.clip(sl*2.,-1,1);br=.5*samp(BRI,((xx+yy*dr)*.42+(f-.5)*60).astype(np.float32),yy*.09+j*99)+.5*samp(BRC,((xx+yy*dr)*.25+(f-.5)*40).astype(np.float32),yy*.10+j*37)
        tex=.55*sstep(.60,.86,br+.55*(f-.5))*np.exp(-np.clip(d,0,None)/(fall*.55))*m
        D=k*dens*(body*(.55+.9*f)*(.8+.5*np.exp(-np.clip(d,0,None)/1.1))+.75*tex)
        if season=='winter' or season=='dawn':D=k*dens*(body*.45*(.6+.8*f)+1.05*tex*(1-.4*body))
        c.D=np.maximum(c.D*(1-.8*m*np.exp(-np.clip(d,0,None)/(fall*1.6))),D)
    if season=='autumn':c.T+=(np.exp(-((xx/c.p+c.b[0]-34)/40)**2)*np.clip(c.D-.12,0,1)*.30)[...,None]*PIG['autumn']
    if season=='summer':c.T+=(np.clip(c.D-.05,0,1)*.35)[...,None]*PIG['summer']
    if season=='winter':c.T+=(np.clip(c.D-.02,0,1)*.45)[...,None]*PIG['winter']
    return c
def sky(season):
    c=Card(-260,260,-60,150,300,4.);H,W=c.H,c.W;y,x=np.mgrid[0:H,0:W].astype(np.float32);X=x/c.p+c.b[0];Z=c.b[3]-y/c.p
    f=blur(noise(FBM,(H,W),4.2,5,9),3);f2=noise(FBM,(H,W),3.1,500,90);f2=samp(f2,x*.55,y);f2=blur(f2,2.5);br=samp(BRI,y*.9+f2*30,x*.05+3)
    if season=='spring':c.T+=(.05*sstep(.45,.8,f)*sstep(10,70,Z))[...,None]*PIG['spring']
    if season=='summer':
        cl=sstep(.30,.80,f*.8+.25*f2+.0032*(Z-20));glow=np.exp(-((X-5)/70)**2-((Z-10)/26)**2)
        d=(.22+1.25*cl*(.55+.6*f2))*(1-.80*glow)*sstep(-20,30,Z+10*(f2-.5))+.03*sstep(.6,.8,br)*cl
        e=np.clip(d-blur(d,7),0,1);c.D=np.clip(d+e*.8,0,1.5);c.T+=(d*.30)[...,None]*PIG['summer']
    if season=='autumn':
        sun=np.hypot(X+44,Z-46);m=sstep(12.6,12.0,sun+(f2-.5)*1.6);c.T+=(m*(.72+.35*f2)+.25*np.clip(m-blur(m,2.5),0,1)+.05*sstep(.5,.8,f))[...,None]*PIG['autumn']*.72
    if season=='winter':
        d=(.20+.34*sstep(.25,.85,f*.7+.4*f2)*(.6+.6*f2))*sstep(-32,22,Z+8*(f-.5));c.D=d*.62;c.T+=(d*.85)[...,None]*PIG['winter']*.62
        mn=sstep(9.3,8.8,np.hypot(X-52,Z-52)+(f2-.5));c.D*=1-mn;c.T*=(1-mn)[...,None]
    if season=='dawn':
        d=.16*sstep(.35,.9,f*.7+.4*f2)*sstep(-5,45,Z);c.D=d*.5;c.T+=(d*.4)[...,None]*PIG['winter']
        sun=np.hypot(X+30,Z-30);g=np.exp(-(sun/34)**2);m=sstep(11.4,10.8,sun+(f2-.5)*1.5);c.T+=(.10*g+.34*m)[...,None]*PIG['gold']+(.05*g+.22*m)[...,None]*PIG['spring'];c.D*=1-.9*g
    return c
# ------------------------------------------------------------------ the tree: one skeleton for all seasons
def tree_skeleton():
    r=np.random.default_rng(12);B=[]    # (pts, w0, w1, level)
    tr=np.array([[3.05,-.05],[2.98,.5],[3.10,1.05],[2.92,1.6],[2.98,2.15],[2.72,2.7],[2.62,3.25]])
    B.append((tr,.235,.135,0))
    def limb(p,w0,w1):B.append((np.array(p,float),w0,w1,1))
    limb([[2.95,1.95],[2.45,2.45],[1.85,2.66],[1.2,3.02],[.55,3.05],[-.15,3.32],[-.85,3.24]],.105,.022)
    limb([[2.65,3.1],[2.30,3.6],[1.75,3.85],[1.2,4.3],[.5,4.45],[-.1,4.85]],.10,.022)
    limb([[2.64,3.15],[2.95,3.7],[2.85,4.25],[3.2,4.8],[3.1,5.4]],.10,.02)
    limb([[2.98,2.3],[3.5,2.72],[4.05,2.8],[4.6,3.2],[5.3,3.25]],.095,.022)
    limb([[2.95,3.75],[3.6,4.1],[4.1,4.05],[4.7,4.5]],.055,.018)
    for lv in range(2,5):
        for p,w0,w1,l in [b for b in B if b[3]==lv-1]:
            L=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];n={2:6,3:4,4:3}[lv]
            for i in range(n):
                t=r.uniform(.28,1.) if i else 1.;q=t*L[-1];a=np.array([np.interp(q,L,p[:,j]) for j in(0,1)]);d=np.array([np.interp(min(L[-1],q+.05),L,p[:,j])-np.interp(max(0,q-.12),L,p[:,j]) for j in(0,1)]);d/=np.hypot(*d)+1e-9
                an=r.choice([-1,1])*r.uniform(.35,1.0);c_,s_=np.cos(an),np.sin(an);d=np.array([d[0]*c_-d[1]*s_,d[0]*s_+d[1]*c_]);d[1]+=.18;ln={2:.95,3:.52,4:.26}[lv]*r.uniform(.6,1.25);pts=[a]
                for k in range(4):
                    d=d+r.normal(0,.30,2)+[0,-.05*lv];d/=np.hypot(*d);pts.append(pts[-1]+d*ln/4)
                w=np.interp(q,L,np.linspace(w0,w1,len(L)))*.62;B.append((np.array(pts),max(w,.004),max(.0028,w*.3),lv))
    return B
def tree(season):
    """returns (wood card, foliage card)"""
    P=260.;c=Card(-2.2,6.2,-.35,6.1,2.6,P);f=Card(-2.2,6.2,-.35,6.1,2.55,P);B=tree_skeleton();r=np.random.default_rng(3);H,W=c.H,c.W
    fb=noise(FBM,(H,W),1.1,3,5);wet={'summer':1.25}.get(season,1.)
    M=np.zeros((H,W),np.float32)
    for i,(p,w0,w1,l) in enumerate(sorted(B,key=lambda b:-b[3])):
        n=len(p);w=np.linspace(w0,w1,n)*(1+.0*l)
        if l<=1:
            w=w*(1+.18*np.sin(np.arange(n)*2.1+i))
            if l==0:w[0]*=1.55;w[1]*=1.08
        c.st(p,w,1.,0.,i,buf=M,soft=1.3)
        k=wet*(1.0 if l<2 else 1.75)
        c.st(p,w,k*(.36 if l==0 else .8 if l==1 else 1.),.12+.1*l if l<3 else .15,i*1.3)
        if l<=1:
            nr=np.gradient(p,axis=0);nr=np.stack([-nr[:,1],nr[:,0]],1);nr/=np.hypot(*nr.T)[:,None]
            nr*=np.where(nr@np.array([.8,-.55])>0,1,-1)[:,None]
            for q,(o,ww,kk,dr) in enumerate(((.55,.42,2.3,.15),(.15,.42,1.9,.50),(-.35,.40,1.6,.66),(-.78,.10,1.9,.35),(.93,.10,2.4,.1))):
                c.st(p+nr*(w*o)[:,None],w*ww*(taper(n,.02,.35)*.6+.4),kk*wet,np.clip(dr+.15*np.sin(np.arange(n)*1.7+q),0,.85),i*3+q*7.7)
            if l==0:
                for q in range(16):
                    t=r.uniform(.03,.95);a=np.array([np.interp(t*(n-1),np.arange(n),p[:,j]) for j in(0,1)]);wd=np.interp(t*(n-1),np.arange(n),w);x_=np.linspace(-.9,.9,6);c.st(np.stack([a[0]+x_*wd,a[1]+.05*np.cos(x_*1.6+q)+r.normal(0,.02)+x_*.03],1),.012*taper(6,.2,.6)*r.uniform(.5,1.5),1.9,.45,q*5.1)
                for q in range(7):  # roots
                    s=np.sign(q-3+.01);x_=np.linspace(0,1,6);L=r.uniform(.25,.8);c.st(np.stack([3.05+s*(.10+.045*q)+s*L*x_,.20*(1-x_)**2.2-.05*x_-.03+.02*np.sin(x_*6+q)],1),.05*(1-x_)**1.5+.005,1.8,.25+.45*x_,q*9.1)
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32);Zc=c.b[3]-yy/P;Xc=xx/P+c.b[0];hem=sstep(-.09,.03,Zc+.10*(noise(FIN,(H,W),2.,3,3)-.5)-.10*(np.abs(Xc-3.05)/.4)*0)
    M*=hem;c.D*=hem
    c.C=np.clip(M*1.2,0,1);c.D=bleed(c.D,.35,5,sstep(.55,.9,fb),1.)
    tw=[b for b in B if b[3]>=2];pt=np.concatenate([b[0][1:] for b in tw]);tip=np.concatenate([b[0][-2:] for b in tw if b[3]>=3])
    def cloud(P_,n,s):return P_[r.integers(0,len(P_),n)]+r.normal(0,s,(n,2))
    if season=='spring':
        a=dabs(f,cloud(pt,1300,.16),r.uniform(.05,.12,1300),.075,None,r,sq=.8);f.T+=blur(a,2.)[...,None]*PIG['spring']
        f.C=np.clip(blur(a,3)*2.2,0,.62)
        n=5200;q=cloud(tip,n,.115);dabs(f,q,r.uniform(.013,.026,n),r.uniform(.22,.62,n),PIG['spring'],r,sq=.85)
        n=1500;q=cloud(tip,n,.10);dabs(f,q,r.uniform(.010,.020,n),r.uniform(.8,1.3,n),PIG['spring'],r,sq=.8)
        n=900;dabs(f,cloud(tip,n,.10),r.uniform(.003,.006,n),1.3,INK,r)
    if season=='summer':
        n=2600;q=cloud(pt,n,.20);a=dabs(f,q,r.uniform(.05,.14,n),.16,None,r,sq=.6);f.D+=a*.42;f.T+=a[...,None]*PIG['summer']*.95;f.C=np.clip(a*1.4,0,.9)
        n=9000;q=cloud(pt,n,.19);v=r.uniform(.4,1.5,n);b=dabs(f,q,r.uniform(.018,.042,n),v,None,r,sq=.38);f.D+=b*.55;f.T+=b[...,None]*PIG['summer']*.45
    if season=='autumn':
        n=700;a=dabs(f,cloud(pt,n,.15),r.uniform(.05,.12,n),.07,None,r,sq=.8);f.T+=blur(a,2.)[...,None]*PIG['autumn']
        n=3000;q=cloud(tip,n,.13);dabs(f,q,r.uniform(.014,.030,n),r.uniform(.35,1.3,n),PIG['autumn'],r,sq=.62);n=500;dabs(f,cloud(tip,n,.13),r.uniform(.012,.024,n),r.uniform(.5,1.2,n),INK*.7+PIG['autumn']*.5,r,sq=.6)
    if season in('winter',):
        # snow rides on top of every limb: paper left bare, with a thin cool line under it
        S=np.zeros((H,W),np.float32);sh=np.zeros((H,W),np.float32)
        for i,(p,w0,w1,l) in enumerate(B):
            if l>3:continue
            n=len(p)*4;t=np.linspace(0,len(p)-1,n);pp=np.stack([np.interp(t,np.arange(len(p)),p[:,j]) for j in(0,1)],1);w=np.interp(t,np.arange(len(p)),np.linspace(w0,w1,len(p)));d=np.gradient(pp,axis=0);flat=np.abs(d[:,0])/(np.hypot(*d.T)+1e-9)
            h_=(.030+.35*w)*sstep(.45,.85,flat)*np.interp(t,np.arange(len(p)),r.uniform(.35,1.15,len(p)))*(1 if l<3 else .5)
            f.st(pp+np.stack([np.zeros(n),w*.75+h_*.35],1),h_+1e-4,1.,0,i,buf=S)
        S=np.clip(S*1.2,0,1);f.C=S;f.D=np.clip(blur(S,2.2)-S,0,1)*.35
    if season=='dawn':
        n=150;q=cloud(tip,n,.05);dabs(f,q,r.uniform(.012,.022,n),r.uniform(.5,1.3,n),PIG['spring'],r,sq=.85);dabs(f,cloud(tip,90,.03),.007,1.6,PIG['spring'],r)
    return c,f
def ground(season,which):
    """far bank / near turf / foreground grass"""
    r=np.random.default_rng({'far':1,'mid':2,'near':3,'fore':4}[which]);y={'far':14,'mid':4.5,'near':.9,'fore':-1.6}[which];P={'far':42.,'mid':120.,'near':230.,'fore':300.}[which];w={'far':32,'mid':16,'near':7.5,'fore':5.5}[which]
    c=Card(-w,w,-1.6 if which!='fore' else -.9,{'far':1.6,'mid':1.2,'near':1.0,'fore':1.25}[which],y,P);H,W=c.H,c.W
    f=noise(FBM,(H,W),.9,r.integers(900),7);yy,xx=np.mgrid[0:H,0:W].astype(np.float32);Z=c.b[3]-yy/c.p;X=xx/c.p+c.b[0]
    sn=season=='winter';kd={'spring':.8,'summer':1.35,'autumn':.95,'winter':.55,'dawn':.6}[season]
    if which in('far','mid'):
        lin=.10*np.sin(X*.31+which.count('i'))+.06*np.sin(X*.83+1)+(.2 if which=='far' else 0)
        d=lin-Z;m=sstep(-.02,.03,d+(f-.5)*.12)
        c.C=m*.97*np.exp(-np.clip(d,0,9)/3.);c.D=kd*(.20 if not sn else .10)*m*np.exp(-np.clip(d,0,9)/.34)*(.4+1.2*f)
        if sn:c.T+=(m*np.exp(-np.clip(d,0,9)/.5)*.12*f)[...,None]*PIG['winter']
        n=48 if which=='far' else 26
        for i in range(n):
            x=r.uniform(-w,w);L=r.uniform(.8,3.2)*(1.5 if which=='far' else 1);t=np.linspace(0,1,8);z=np.interp(x,X[0],lin[0])-r.uniform(.0,.9)**1.6
            c.st(np.stack([x+t*L,z+.03*np.sin(t*5+i)+0*t],1),r.uniform(.006,.030)*taper(8,.2,.7),kd*r.uniform(.4,1.2),np.linspace(.35,.85,8),i*3.3)
    if which=='near':
        for i in range(34):
            x=r.uniform(-w,w);L=r.uniform(.5,2.6);t=np.linspace(0,1,9);z=-.02-r.uniform(0,1)**1.5*1.0;c.st(np.stack([x+t*L,z+.02*np.sin(t*6+i)],1),r.uniform(.006,.030)*taper(9,.15,.7),kd*r.uniform(.4,1.3)*(1 if not sn else .6),np.linspace(.35,.9,9),i*3.3)
        c.D=np.maximum(c.D,kd*.13*blur(sstep(.5,.75,f),9)*np.exp(-((Z+.35)/.30)**2)*(.3 if sn else 1))
    def tuft(x,z,n,h,lean,spread,k,w_=.004,pig=None):
        for i in range(n):
            t=np.linspace(0,1,8);a=r.normal(lean,spread);hh=h*r.uniform(.5,1.15);b=x+r.normal(0,.05*h*4)
            pts=np.stack([b+hh*a*t**1.8,z+hh*(t-.25*abs(a)*t*t)],1);ww=w_*r.uniform(.6,1.4)*taper(8,.02,1.)
            if pig is None:c.st(pts,ww,k*r.uniform(.6,1.2),np.linspace(.0,.5,8),r.uniform(0,99))
            else:
                T=np.zeros((H,W),np.float32);c.st(pts,ww,k,.1,r.uniform(0,99),buf=T);c.T+=T[...,None]*pig
    nt={'mid':26,'near':17,'fore':5}.get(which,0);S={'mid':1.,'near':.8,'fore':1.35}.get(which,1.)
    for i in range(nt):
        x=r.uniform(-w,w)
        if which=='near' and abs(x)<2.6 and r.random()<.75:continue
        if which=='fore':x=r.choice([-1,1])*r.uniform(1.7,w)
        z=-.02-r.uniform(0,.45)*(which!='fore')+(-.62 if which=='fore' else 0)
        if season=='spring':tuft(x,z,r.integers(4,9),.20*S,.25,.35,1.3)
        if season=='dawn':tuft(x,z,r.integers(3,6),.15*S,.2,.35,1.1)
        if season=='summer':tuft(x,z,r.integers(9,18),.46*S,1.15,.28,1.5,.0055)
        if season=='winter':tuft(x,z,r.integers(2,5),.22*S,.4,.4,1.2,.003)
        if season=='autumn':
            tuft(x,z,r.integers(6,12),.42*S,.45,.35,1.0)
            for q in range(r.integers(1,4)):   # pampas plumes
                t=np.linspace(0,1,9);h_=r.uniform(.6,.95)*S;a=r.uniform(.2,.6);b=x+r.normal(0,.06);p=np.stack([b+h_*a*t**2,z+h_*t],1);c.st(p,.0035,1.1,.15,q);
                for u in range(16):
                    j=5+u%4;s_=np.linspace(0,1,4);c.st(p[j]+np.stack([s_*r.uniform(.03,.10)*S,-s_*s_*.05*S+s_*r.uniform(-.02,.05)],1),.0035*(1-s_*.8),.75,.35,u*3.1)
    if season=='autumn' and which in('mid','near'):
        n={'mid':260,'near':200}[which];q=np.stack([r.uniform(-w,w,n),-.02-r.uniform(0,1,n)**1.4*.9],1);dabs(c,q,r.uniform(.010,.026,n),r.uniform(.4,1.2,n),PIG['autumn'],r,sq=.35)
    if season=='spring' and which in('mid','near'):
        n=230;q=np.stack([r.uniform(-w,w,n),-.02-r.uniform(0,1,n)**1.4*.9],1);dabs(c,q,r.uniform(.008,.016,n),r.uniform(.3,.8,n),PIG['spring'],r,sq=.45)
    return c
LAY=['sky','mtn','far','mid','wood','leaf','near','fore']
def get(season):
    d=os.path.join(CACHE,'world');os.makedirs(d,exist_ok=True);o={}
    fn=lambda l:f'{d}/{season}_{l}.npz'
    if not all(os.path.exists(fn(l)) for l in LAY):
        sky(season).save(fn('sky'));mountains(season).save(fn('mtn'));a,b=tree(season);a.save(fn('wood'));b.save(fn('leaf'))
        for g in('far','mid','near','fore'):ground(season,g).save(fn(g))
    for l in LAY:o[l]=loadcard(fn(l))
    return o
def place(card,C,H,W,sway=None,A=None):
    """composite a card into absorbance image A through camera C"""
    from dbg import proj
    x0,x1,z0,z1,y=card.b;P=np.array([[x0,y,z1],[x1,y,z1],[x1,y,z0],[x0,y,z0]]);q=proj(C,P)
    if (q[:,2]<.2).any() or card.any<=0 and card.C.max()<=0:return A
    M=cv2.getPerspectiveTransform(np.array([[0,0],[card.W,0],[card.W,card.H],[0,card.H]],np.float32),q[:,:2].astype(np.float32))
    I=card.I;sc=abs(np.linalg.det(M[:2,:2]))**.5
    if sway is not None:
        ys,xs=np.mgrid[0:card.H,0:card.W].astype(np.float32);
    if sc<.55:
        I=cv2.GaussianBlur(I[...,:4],(0,0),.35/sc) if False else I
    # two passes because warps take at most 4 channels
    fl=cv2.INTER_LINEAR if sc>.6 else cv2.INTER_AREA
    if sway is None:
        a=cv2.warpPerspective(I[...,:2],M,(W,H),flags=cv2.INTER_LINEAR);b=cv2.warpPerspective(I[...,2:],M,(W,H),flags=cv2.INTER_LINEAR)
    else:
        t,amp=sway;Mi=np.linalg.inv(M);yy,xx=np.mgrid[0:H,0:W].astype(np.float32);w=Mi[2,0]*xx+Mi[2,1]*yy+Mi[2,2];u=(Mi[0,0]*xx+Mi[0,1]*yy+Mi[0,2])/w;v=(Mi[1,0]*xx+Mi[1,1]*yy+Mi[1,2])/w
        X=u/card.p+x0;Z=z1-v/card.p;b0=3.05 if y>2 else None
        g=np.sin(t*2.1+X*1.1+Z*.7)+.5*np.sin(t*4.7+X*2.3-Z*1.9)
        if y>2:s_=amp*np.clip((np.abs(X-3.0)+np.clip(Z-2,0,9)*.6)/3.5,0,1.4)*g
        else:s_=amp*np.clip(Z+.6*(y<0),0,1.2)*g*1.2
        u=(u-s_*card.p*(1. if y<2 else .8)).astype(np.float32);v=(v-s_*.45*card.p*(1 if y>2 else 0)).astype(np.float32)
        a=cv2.remap(I[...,:2],u,v,cv2.INTER_LINEAR);b=cv2.remap(I[...,2:],u,v,cv2.INTER_LINEAR)
    return A*(1-.96*a[...,1:2])+a[...,:1]*INK+b
