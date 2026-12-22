"""Shots, weather, ink trails, season bleeds. frame(f) -> 1080p image.
python3 film.py still out.png f [f ...]   |   python3 film.py seg f0 f1 (writes out/frames/%04d.png, resumable)"""
import sys,os,numpy as np,numba as nb,cv2
from painter import *; import world as WD, motion as M
from sim import TAKES,D as TD
H,W=1080,1920;OUT=os.path.join(os.path.dirname(__file__),'..','out')
KEY=dict(spring=PIG['spring'],summer=PIG['summer'],autumn=PIG['autumn'],winter=PIG['winter'],dawn=PIG['spring'])
def ez(a,b,f):
    t=np.clip((f-a)/(b-a),0,1);return t*t*t*(t*(6*t-15)+10)
def lin(a,b,f):return np.clip((f-a)/(b-a),0,1)
# ------------------------------------------------------------------------------ cameras: (first, last, [(frame, eye, at, fov)...])
def track(ks,f,smooth=True):
    f_=np.array([k[0] for k in ks],float);V=np.array([list(k[1])+list(k[2])+[k[3]] for k in ks],float)
    if len(ks)==1:return V[0]
    if smooth and len(ks)>2:
        from scipy.interpolate import PchipInterpolator;return PchipInterpolator(f_,V,axis=0)(np.clip(f,f_[0],f_[-1]))
    i=int(np.clip(np.searchsorted(f_,f)-1,0,len(ks)-2));t=np.clip((f-f_[i])/(f_[i+1]-f_[i]),0,1);return V[i]*(1-t)+V[i+1]*t
SH=dict(
 open=[(0,(.22,-9.5,1.45),(.22,0,1.62),29),(104,(.12,-8.7,1.38),(.12,0,1.52),29)],
 face=[(105,(.62,-1.95,1.50),(1.80,0,1.56),25),(150,(.72,-1.80,1.52),(1.80,0,1.57),25)],
 edge=[(150,(-.98,-1.55,1.30),(-1.02,0,1.27),19),(186,(-.94,-1.45,1.29),(-.99,0,1.27),19)],
 clash=[(184,(0,-7.6,1.05),(0,0,1.28),29),(198,(0,-7.3,1.02),(0,0,1.25),29),(206,(.0,-5.9,1.0),(0,0,1.22),29),(235,(-.7,-5.9,1.05),(0,0,1.15),29),(272,(-1.5,-5.3,1.15),(0,0,1.12),29)],
 lock=[(272,(.35,-2.7,1.38),(.0,0,1.40),27),(306,(.10,-2.35,1.40),(.0,0,1.42),27)],
 storm=[(306,(1.0,-6.6,.95),(0,0,1.18),29),(340,(.8,-7.3,.95),(0,0,1.30),29),(378,(.45,-6.9,.95),(0,0,1.30),29),(388,(.35,-6.0,1.0),(0,0,1.25),29),(440,(-.4,-6.9,1.2),(0,0,1.28),29),(512,(-1.6,-7.2,1.25),(-.1,0,1.36),29),(526,(-1.6,-6.3,1.2),(0,0,1.27),29),(545,(-1.55,-6.0,1.2),(0,0,1.25),29)],
 cross=[(534,(.35,-2.35,1.50),(.0,0,1.47),22),(592,(.12,-2.0,1.53),(.0,0,1.47),22)],
 winter=[(590,(-.55,-8.0,1.45),(-.05,0,1.40),29),(745,(-.05,-6.3,1.25),(0,0,1.30),29)],
 dawn=[(700,(2.30,-2.6,1.25),(2.22,2.05,.95),29),(756,(2.20,-2.9,1.22),(2.12,2.05,.97),29),(808,(M.KX+.17,-6.85,1.03),(M.KX+.16,0,1.16),29),(900,(M.KX+.16,-6.72,1.03),(M.KX+.16,0,1.15),29)])
# timeline: (first, last, season, shot).  Overlaps are season bleeds.
TL=[(0,105,'spring','open'),(105,150,'spring','face'),(150,184,'spring','edge'),(184,230,'spring','clash'),
 (204,272,'summer','clash'),(272,306,'summer','lock'),(306,412,'summer','storm'),(387,535,'autumn','storm'),(535,590,'autumn','cross'),
 (558,590,'winter','cross'),(590,742,'winter','winter'),(714,900,'dawn','dawn')]
# bleeds: old->new, start, end, origin (frame's world point), violence
_cl={c[0]:c for c in M.CL}
TR={('spring','summer'):(204,230,_cl[204][1],1.),('summer','autumn'):(387,412,_cl[387][1],1.),('autumn','winter'):(558,590,_cl[524][1],.35),('winter','dawn'):(714,742,np.array([0,0,.55]),.25)}
def camera(shot,f,shake=True):
    v=track(SH[shot],f);roll=0
    v[:3]+=np.array([.010*np.sin(f*.045),0,.008*np.sin(f*.061+1)])*(1 if shot not in('edge','cross') else .25)
    if shake:
        for c,p,s in M.CL:
            a=f-c
            if 0<=a<14:
                k=s*np.exp(-a/3.2)*.030;v[3:6]+=k*np.array([np.sin(a*2.7+c),0,np.cos(a*2.2+c)]);roll+=k*.35*np.sin(a*1.9)
    return cam(v[:3],v[3:6],v[6],W,H,roll)
# ------------------------------------------------------------------------------ figures
_t={};_s={};_w={}
def snap(n,f):
    if n not in _t:_t[n]=dict(np.load(f'{TD}/{n}.npz'));t=TAKES[n];_s[n]=Samurai(t[2],t[1],seed=3)
    z=_t[n];i=int(np.clip(f-int(z['f0']),0,len(z['R'])-1));d={k:z[k][i] for k in('R','T','X','C','Rs','gp')}
    d['sword']=2 if n[:3]=='kid' else 1;d['saya']=0 if n[:4]=='dawn' else 1;return _s[n],d
def on2(f):
    """still passages are drawn on twos, fights on ones"""
    if 190<=f<=345 or 372<=f<=400 or 510<=f<=536:return f
    return f//2*2
# ------------------------------------------------------------------------------ ink trails
@nb.njit(cache=True,fastmath=True)
def ribbon(D,P,Q,S,K,DR,seed,BRI,BRC,nb_,sa,sb):
    """P inner edge, Q outer edge (n,2); S arclength px; K density; DR dryness"""
    Hh,Ww=D.shape
    for i in range(len(P)-1):
        if K[i]<=.02 and K[i+1]<=.02:continue
        for tri in range(2):
            if tri==0:ax,ay,bx,by,cx,cy=P[i,0],P[i,1],Q[i,0],Q[i,1],Q[i+1,0],Q[i+1,1]
            else:ax,ay,bx,by,cx,cy=P[i,0],P[i,1],Q[i+1,0],Q[i+1,1],P[i+1,0],P[i+1,1]
            ar=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
            if abs(ar)<1e-3:continue
            x0=max(0,int(np.ceil(min(ax,bx,cx))));x1=min(Ww-1,int(np.floor(max(ax,bx,cx))));y0=max(0,int(np.ceil(min(ay,by,cy))));y1=min(Hh-1,int(np.floor(max(ay,by,cy))))
            for y in range(y0,y1+1):
                for x in range(x0,x1+1):
                    w0=((bx-x)*(cy-y)-(by-y)*(cx-x))/ar;w1=((cx-x)*(ay-y)-(cy-y)*(ax-x))/ar;w2=1-w0-w1
                    if w0<-1e-4 or w1<-1e-4 or w2<-1e-4:continue
                    if tri==0:c=w1+w2;t=w2
                    else:c=w1;t=w1+w2
                    s=S[i]*(1-t)+S[i+1]*t;k=K[i]*(1-t)+K[i+1]*t;dr=DR[i]*(1-t)+DR[i+1]*t
                    b=.62*s1(BRI,c*nb_+seed*37.7,s*.11+seed*91.)+.38*s1(BRC,c*nb_*.55+seed*17.,s*.22+seed*11.)
                    th=dr+.50*(1-c)**1.4-.10                     # inner edge breaks up first
                    a=min(1.,max(0.,(b-th)/.14+.5))*min(1.,(1-c)*22+.15)
                    # every bristle lands and lifts at its own moment: the stroke is a crescent, never a flag
                    ln=sb-sa;u=1-c;nz=s1(BRI,c*nb_*.8+seed*5.3,3.7)
                    la=sb-(u**1.3*.62*min(ln,430.)+(.15+u)*nz*70.);l0=sa+(u**1.2*.55*ln+nz*90.*min(1.,ln/300.))
                    a*=min(1.,max(0.,(la-s)/16.+.5))*min(1.,max(0.,(s-l0)/28.))
                    v=k*a*(.75+.4*b)
                    if v>D[y,x]:D[y,x]=v
_tr={}
def sword_path(who,age,f0,f1,n=8):
    k=(who,age,f0)
    if k not in _tr:
        o=[]
        for i in range(n):
            v=M.duel(who,f0+i/n,age);q=np.array([1,1,1.]) if who=='A' else np.array([-1,-1,1.]);Rs=sword_frame(v[SL['sd']],0);g=v[SL['grip']]*q;d=Rs[:,0]*q;o.append(np.r_[g+d*.44,g+d*.80])
        _tr[k]=np.array(o)
    return _tr[k]
LIFE=17
def trails(f,season,age,C,L,f_min):
    for wi,who in enumerate('AB'):
        fs=list(range(max(f_min,int(f)-LIFE),int(f)))
        if not fs:continue
        P=np.concatenate([sword_path(who,age,q,q+1) for q in fs]+[sword_path(who,age,int(f),0)[:1]]);tm=np.r_[np.repeat(fs,8)+np.tile(np.arange(8)/8,len(fs)),f]
        sp=np.r_[0,np.linalg.norm(np.diff(P[:,3:],axis=0),axis=1)]*8*30;sp=np.convolve(np.pad(sp,4,mode='edge'),np.ones(9)/9,'valid')
        # only the cut leaves ink, never the wind-up: the tip must be travelling towards the opponent
        vx=np.r_[0,np.diff(P[:,3])]*240*(1 if who=='A' else -1);vx=np.convolve(np.pad(vx,4,mode='edge'),np.ones(9)/9,'valid');cut=sstep(-1.5,2.5,vx)
        p=proj(C,P[:,:3]);q=proj(C,P[:,3:]);a=(f-tm)/LIFE
        k=cut*sstep(5.5,13.,sp)*2.5*np.clip(1.08-a,0,1)**1.1*(.85 if age in('older','old') else 1.);dr=np.clip(.20+.85*a**.8+.25*(1-sstep(6,16,sp)),0,1)
        S=np.r_[0,np.cumsum(np.hypot(*np.diff(q[:,:2],axis=0).T))]
        if k.max()<.05:continue
        # drift: old ink sinks and spreads a little
        T=np.zeros((H,W),np.float32);e=q[:,:2]+(q[:,:2]-p[:,:2])*.05;i0=q[:,:2]-(q[:,:2]-p[:,:2])*.10
        on=(sp>6.)&(cut>.05);i=0;n_=len(on)
        while i<n_:
            if not on[i]:i+=1;continue
            j=i
            while j+1<n_ and on[j+1]:j+=1
            i1=max(0,i-1);j1=j+1;sl=slice(i1,j1)
            if j1-i1>2 and S[j1-1]-S[i1]>12:
                ribbon(L.D,p[sl,:2],q[sl,:2],S[sl],k[sl],dr[sl],wi*3+1.7,BRI,BRC,95.,S[i1],S[j1-1])
                ribbon(T,i0[sl],e[sl],S[sl],k[sl]*.42,np.clip(dr[sl]+.05,0,1),wi*5+9.1,BRI,BRC,30.,S[i1],S[j1-1])
            i=j+1
        L.T+=T[...,None]*KEY[season]
# ------------------------------------------------------------------------------ flecks
@nb.njit(cache=True,fastmath=True)
def flecks(T,x,y,r,k,ang,sq,kind,soft):
    Hh,Ww=T.shape
    for i in range(len(x)):
        R=r[i]*1.5+soft[i]+1;x0=max(0,int(x[i]-R));x1=min(Ww-1,int(x[i]+R)+1);y0=max(0,int(y[i]-R));y1=min(Hh-1,int(y[i]+R)+1);c=np.cos(ang[i]);s=np.sin(ang[i])
        for yy in range(y0,y1+1):
            for xx in range(x0,x1+1):
                dx=xx-x[i];dy=yy-y[i];u=(dx*c+dy*s)/r[i];v=(-dx*s+dy*c)/(r[i]*sq[i]);d=np.sqrt(u*u+v*v)
                if kind==1:  # petal: notch at the tip
                    d*=1+.35*max(0.,u)*(1.-min(1.,abs(v)*2.6))
                    d*=1-.12*u
                elif kind==2: # maple leaf
                    th=np.arctan2(v,u);d/=(.50+.50*abs(np.cos(2.5*th))**.8)*(1-.25*(u<-.2)) 
                elif kind==3: # leaf: pointed oval, a little curled, with its stalk
                    vv=(v-.22*(1-u*u))*sq[i];d=max(abs(u),abs(vv)/(.44*max(.02,1-u*u)**.85*(.35+.65*sq[i])+.02))
                    if u<-.9:d=min(d,max(-u/1.45,abs(vv)*9.))
                e=min(1.,max(0.,(1-d)*r[i]/(soft[i]+.6)+.5))
                if e>0:
                    q=k[i]*e*(.72+.45*min(1.,d)**2*(kind!=0)+.2*u*(kind!=0));T[yy,xx]=T[yy,xx]+q*(1-.4*min(1.,T[yy,xx]))
def field(n,seed,f,vel,box,flut=.12,f0=0):
    r=np.random.default_rng(seed);b0=np.array([box[0],box[2],box[4]],float);sz=np.array([box[1]-box[0],box[3]-box[2],box[5]-box[4]]);p=r.uniform(0,1,(n,3))*sz;t=(f-f0)/30.
    v=np.array(vel)*r.uniform(.7,1.3,(n,1));ph=r.uniform(0,6.28,(n,2));fr=r.uniform(.5,1.1,(n,2))
    p=(p+v*t+0)%sz+b0;p[:,0]+=flut*np.sin(t*fr[:,0]*4+ph[:,0]);p[:,2]+=flut*.6*np.sin(t*fr[:,1]*5+ph[:,1]);return p,ph,fr,r,t
def weather(f,season,C,A,L,shot,near):
    """near: False = behind the fighters, True = in front"""
    close=shot in('face','edge','lock','cross')
    def pick(p):return (p[:,1]<-.12) if near else (p[:,1]>=-.12)
    if season in('spring','dawn'):
        n=300 if season=='spring' else 46
        p,ph,fr,r,t=field(n,5,f,(.62,.05,-.40),(-7,7,-3.2 if not close else -1.5,5,-.05,4.6));sz=r.uniform(.013,.021,n);m=pick(p);q=proj(C,p);g=q[:,2]>.45;m&=g;q,sz,ph,fr=q[m],sz[m],ph[m],fr[m]
        rad=np.minimum(sz*C['k']/q[:,2],46.);foc=np.clip(np.abs(q[:,2]-7)*.1*0+np.where(q[:,2]<3.,(3-q[:,2])*2.2,0),0,8);T=np.zeros((H,W),np.float32)
        flecks(T,q[:,0],q[:,1],np.maximum(rad,1.6),np.random.default_rng(1).uniform(.45,1.05,n)[m]*(1 if season=='spring' else .9),ph[:,0]+t*fr[:,0]*2.2,.30+.6*np.abs(np.sin(ph[:,1]+t*fr[:,1]*3)),1,foc);L.T+=T[...,None]*PIG['spring']
        L.C=np.clip(T*1.8,0,.9) if near else L.C
    if season=='autumn':
        n=120;p,ph,fr,r,t=field(n,6,f,(.75,.05,-.62),(-7,7,-3. if not close else -1.2,5,-.05,4.8),.2);sz=r.uniform(.020,.036,n);m=pick(p);q=proj(C,p);m&=q[:,2]>.5;q,sz,ph,fr=q[m],sz[m],ph[m],fr[m]
        rad=np.minimum(sz*C['k']/q[:,2],60.);foc=np.where(q[:,2]<3.,(3-q[:,2])*2.4,0);T=np.zeros((H,W),np.float32)
        flecks(T,q[:,0],q[:,1],np.maximum(rad,2),np.random.default_rng(1).uniform(.7,1.25,n)[m],ph[:,0]+t*fr[:,0]*2.6,.28+.7*np.abs(np.sin(ph[:,1]+t*fr[:,1]*3)),3,foc);L.T+=T[...,None]*PIG['autumn'];L.D+=np.clip(T-.8,0,1)*.35;L.C=np.clip(T*1.6,0,.9) if near else L.C
    if season=='summer':
        n=1150;p,ph,fr,r,t=field(n,7,f,(-3.4,0,-13.),(-6.5,6.5,-3.,7,-.1,5.),0.);m=pick(p);q=proj(C,p);e=proj(C,p+np.array([-3.4,0,-13.])*np.random.default_rng(3).uniform(.018,.050,(n,1)));m&=(q[:,2]>.9)
        K=np.random.default_rng(4);k=K.uniform(.25,.95,n);wh=K.random(n)<.45;wd=np.clip(1.15*(6./np.maximum(q[:,2],1.))**.6,.5,2.2)
        for i in np.where(m)[0]:
            stroke(L.C if wh[i] else L.D,np.stack([q[i,:2],(q[i,:2]+e[i,:2])/2,e[i,:2]]),np.array([.25,.8,.5])*wd[i],k[i]*(.8 if wh[i] else .8),.05,i*.37,soft=1.)
        # splashes on the ground
        if near and not close:
            R=np.random.default_rng(int(f)//2+50);n=90;g=np.stack([R.uniform(-5,5,n),R.uniform(-1.8,3.5,n),np.zeros(n)],1);qq=proj(C,g)
            for i in range(n):
                s=C['k']/max(1,qq[i,2])*R.uniform(.02,.045);u=np.linspace(-1,1,5);stroke(L.D,np.stack([qq[i,0]+u*s,qq[i,1]-s*.5*(u*u)],1),.55,.55,.2,i)
        if not near:
            n=34;p,ph,fr,r,t=field(n,17,f,(-4.6,0,-1.1),(-7,7,-1,4,.2,4.4),.3);q=proj(C,p);T=np.zeros((H,W),np.float32);flecks(T,q[:,0],q[:,1],np.maximum(.030*C['k']/np.maximum(q[:,2],1.),2),np.full(n,1.2),ph[:,0]+t*7,.25+.4*np.abs(np.sin(ph[:,1]+t*9)),0,np.zeros(n));L.T+=T[...,None]*PIG['summer'];L.D+=T*.25
    if season=='winter':
        n=1000;p,ph,fr,r,t=field(n,8,f,(-.34,.02,-.58),(-6.5,6.5,-3. if not close else -1.3,6.5,-.05,4.8),.10);sz=r.uniform(.008,.022,n);m=pick(p);q=proj(C,p);m&=q[:,2]>.5;q,sz=q[m],sz[m]
        rad=np.minimum(np.maximum(sz*C['k']/q[:,2],1.6),30.);foc=np.where(q[:,2]<3.2,(3.2-q[:,2])*2.6,.2);T=np.zeros((H,W),np.float32);flecks(T,q[:,0],q[:,1],rad,np.random.default_rng(1).uniform(.6,1.,n)[m],ph[m][:,0],np.full(m.sum(),.85),0,foc)
        L.C=np.maximum(L.C,np.clip(T,0,1));L.T+=(np.clip(blur(T,1.6)-T,0,1)*.55)[...,None]*PIG['winter']
def blob(T,q,r,k,an,sq):WD._dabs(T,q[:,:2].copy(),np.maximum(r,.9)*1.15,k,an.copy(),sq.copy(),FIN,np.arange(len(q))*13.7)
def burst(f,season,C,L,close=False):
    """ink thrown by a clash"""
    for c,p,s in M.CL:
        a=f-c
        if not 0<=a<30 or (close and a>0 and c<500):continue
        old=c>=500;r=np.random.default_rng(c);n=int((95 if s>=1 else 46)*(.5 if old else 1));d=r.normal(0,1,(n,3));d/=np.linalg.norm(d,axis=1,keepdims=True);d[:,1]*=.35;sp=r.gamma(2.,1.9,n)*(1.25 if s>=1 else .9);t=a/30.+.012
        P=p+d*sp[:,None]*(1-np.exp(-7*t))/7*2.1;P[:,2]-=1.6*min(t,.35)**2;q=proj(C,P);ppm=C['k']/q[:,2];rr=np.minimum(np.clip(r.gamma(1.1,.0050,n),.0015,.024)*ppm*(1+.25*min(1,a/6)),11)
        fd=np.clip(1-(a-5)/17.,0,1);k=r.uniform(.8,2.2,n)*fd;an=np.arctan2(-d[:,2],d[:,0]);sq=np.clip(.35+a*.09,.35,.92)*np.ones(n);ac=r.random(n)<.22
        T=np.zeros((H,W),np.float32);blob(T,q[~ac],rr[~ac],k[~ac],an[~ac],sq[~ac]);L.D=np.maximum(L.D,T)
        T=np.zeros((H,W),np.float32);blob(T,q[ac],rr[ac]*1.15,k[ac]*.7,an[ac],sq[ac]);L.T+=T[...,None]*KEY[season]
        if a<9:      # radial brush spikes
            c0=proj(C,p[None])[0,:2];pm=C['k']/np.linalg.norm(p-C['eye']);m=int((15 if s>=1 else 9)*(.6 if old else 1))
            for i in range(m):
                th=r.uniform(0,6.283);ln=r.uniform(.18,.75)*pm*(1. if s>=1 else .65)*(.45+.55*min(1,(a+1)/3));i0=ln*(.12+.55*min(1,a/8.));u=np.linspace(i0,ln,6);pt=c0+np.stack([np.cos(th)*u,np.sin(th)*u],1);stroke(L.D,pt,.013*pm*taper(6,.25,.8)*r.uniform(.4,1.3),2.3*(1-a/9.),np.linspace(.05,.75,6)+a*.03,i+c)
        if a<3:      # the ring of steel: a bare-paper flash
            yy,xx=np.mgrid[0:H,0:W].astype(np.float32);c0=proj(C,p[None])[0];pm=C['k']/c0[2];d_=np.hypot(xx-c0[0],yy-c0[1])/(pm*(.10+.06*a)*s);L.C=np.maximum(L.C,np.exp(-d_**2)*(1-a/3.)*.95)
def shadow(sam,sn,C,A,season):
    """the brush touches the ground beneath the feet"""
    b=sam.H.bi;T=sn['T'];ft=np.array([T[b[x]] for x in('foot_l','ball_l','foot_r','ball_r')],float);T0=T[b['pelvis']]
    D=np.zeros((H,W),np.float32);k=dict(spring=.55,summer=.95,autumn=.6,winter=.42,dawn=.5)[season]
    for i,(a,c) in enumerate(((0,1),(2,3))):
        z=max(ft[a,2]-.07,ft[c,2]-.012,0);m=(ft[a]+ft[c])/2;u=np.linspace(-.24,.30,7);P=np.stack([m[0]+u,np.full(7,m[1]-.02),np.zeros(7)],1);q=proj(C,P)
        if (q[:,2]<.3).any():continue
        stroke(D,q[:,:2],.030*C['k']/q[0,2]*taper(7,.2,.6)*np.exp(-z*6),k*1.15*np.exp(-z*7),np.linspace(.15,.75,7),i+3.3)
    x0,x1=ft[:,0].min()-.22,ft[:,0].max()+.32;P=np.stack([np.linspace(x0,x1,9),np.full(9,ft[:,1].mean()),np.zeros(9)],1);q=proj(C,P)
    if (q[:,2]>.3).all():
        g=np.zeros((H,W),np.float32);stroke(g,q[:,:2],.055*C['k']/q[0,2]*taper(9,.25,.4),.5,0.,5.5,soft=9.);D=np.maximum(D,blur(g,5)*k*.75)
    A+=D[...,None]*INK
def flash(f):
    v=0
    for a in(208,352):
        d=f-a
        if 0<=d<7:v=max(v,[1.,.35,.9,.6,.35,.18,.08][int(d)])
    return v
_g=None
def paint_scene(f,season,shot,shake=True):
    global _g
    C=camera(shot,f,shake);
    if season not in _w:
        if len(_w)>2:_w.clear()
        _w[season]=WD.get(season);dx=.95 if season!='dawn' else .46
        for l in('wood','leaf'):b=_w[season][l].b;_w[season][l].b=(b[0]+dx,b[1]+dx)+tuple(b[2:])
    w=_w[season];A=np.zeros((H,W,3),np.float32);t=f/30.;amp=dict(spring=.010,summer=.085,autumn=.014,winter=.003,dawn=.007)[season];close=shot in('face','edge','lock','cross')
    dim=dict(face=.40,edge=.42,lock=.62,cross=.45).get(shot,1.);fl=flash(f) if season=='summer' else 0
    for l in('sky','mtn','far','mid'):A=WD.place(w[l],C,H,W,A=A)
    A*=1-.80*fl
    if not (season=='winter' and close):A=WD.place(w['wood'],C,H,W,A=A,sway=(t,amp*.35) if season=='summer' else None)
    A=WD.place(w['leaf'],C,H,W,A=A,sway=(t,amp));
    if close:A=np.dstack([blur(A[...,i],3.5) for i in range(3)])*dim
    L=Layers(H,W);weather(f,season,C,A,L,shot,False);A=A*(1-L.C[...,None])+L.D[...,None]*INK+L.T
    s2=on2(f);names=[f'{season}_{x}' for x in'AB'];kids=['kid_A','kid_B'] if season=='dawn' else []
    def figs(ns,A):
        ls=[]
        for n in ns:
            sam,sn=snap(n,s2);st={'kid_A':'cA','kid_B':'cB'}.get(n)
            if shot in('edge','cross','face'):pass
            else:shadow(sam,sn,C,A,season)
            l=paint(sam,sn,C,style=st,seed=1,wet=.6)
            if l is not None:ls.append(l)
        ls.sort(key=lambda l:-l.z);return compose(ls,H,W,A)
    if season=='dawn':A=figs(names,A)
    A=WD.place(w['near'],C,H,W,A=A,sway=(t,amp*1.5)) if not close else A
    if season!='dawn':
        L=Layers(H,W);a0=[q[0] for q in TL if q[2]==season and q[3]==shot][0];trails(f,season,dict(spring='young',summer='prime',autumn='older',winter='old')[season],C,L,a0-16 if shot in('clash','storm') else a0)
        if L.D.any():L.D=bleed(L.D,.30,5,noise(FBM,(H,W),.8,9,4),1.);A=A+L.D[...,None]*INK+L.T
    A=figs(kids if season=='dawn' else names,A)
    L=Layers(H,W)
    if season!='dawn':
        burst(f,season,C,L,close)
    specials(f,season,shot,C,L)
    A=A*(1-L.C[...,None])+L.D[...,None]*INK+L.T
    L=Layers(H,W);weather(f,season,C,A,L,shot,True);A=A*(1-L.C[...,None])+L.D[...,None]*INK+L.T
    if not close:A=WD.place(w['fore'],C,H,W,A=A,sway=(t,amp*2.2))
    return A,C
def crossing(f):
    """where the two blades touch right now (upper side)"""
    s='autumn' if f<590 else 'winter';g=[]
    for w in'AB':_,sn=snap(f'{s}_{w}',on2(f));g+=[sn['gp'].astype(float),sn['Rs'][:,0].astype(float)]
    p,d,q,e=g;r=p-q;b=d@e;den=1-b*b+1e-9;s_=(b*(e@r)-(d@r))/den;t_=((e@r)-b*(d@r))/den;return (p+d*s_+q+e*t_)/2
def specials(f,season,shot,C,L):
    if shot=='edge':   # he is so still that a petal comes to rest on the blade
        n='spring_A';sam,sn=snap(n,on2(f));mid,bw,Rs=sam.blade(sn);c=mid[7]+Rs[:,1]*0-Rs[:,1]*bw[7];t=(f-172)/30.
        def pet(p,r,ang,sq,k=1.05):
            q=proj(C,p[None])[0];T=np.zeros((H,W),np.float32);flecks(T,np.array([q[0]]),np.array([q[1]]),np.array([r*C['k']/q[2]]),np.array([k]),np.array([ang]),np.array([sq]),1,np.array([.4]));L.T[...]+=T[...,None]*PIG['spring']
        a0,a1=proj(C,mid[[6,8]])[:,:2];ln=np.arctan2(a1[1]-a0[1],a1[0]-a0[0])     # it lies along the steel
        if f<172:
            a=-t;w=np.clip(a/.35,0,1);w=w*w*(3-2*w)
            pet(c+np.array([-.16*a-.04*np.sin(a*5.),-.02,.004+.30*a+.02*np.sin(a*7)]),.0135,ln*(1-w)+w*(.5+1.6*np.sin(a*3.2)),.40*(1-w)+w*(.55+.35*np.abs(np.sin(a*4.4))))
        else:pet(c+np.array([0,-.02,.004]),.0135,ln+.10*np.exp(-t*7)*np.sin(t*26),.40)
    if shot=='cross':  # one red leaf settles where the blades meet
        p0=crossing(f)+np.array([0,-.03,.030]);t=(554-f)/30.
        p=p0 if t<=0 else p0+np.array([-.10*t+.055*np.sin(t*6.2),0,.33*t+.012*np.sin(t*9)]);an=.12+(1.1*np.sin(t*5.2) if t>0 else 0);sq=.72 if t<=0 else .35+.6*np.abs(np.sin(t*6.+1.));q=proj(C,p[None])[0];T=np.zeros((H,W),np.float32)
        flecks(T,np.array([q[0]]),np.array([q[1]]),np.array([.036*C['k']/q[2]]),np.array([1.35]),np.array([an]),np.array([sq]),3,np.array([.4]));L.C=np.maximum(L.C,np.clip(T*2,0,1)*.9);L.T+=T[...,None]*PIG['autumn'];L.D+=np.clip(T-1.,0,1)*.4
def frame(f,shake=True):
    global _g
    if _g is None:_g=paper(H,W)
    pap,gr=_g;act=[t for t in TL if t[0]<=f<t[1]]
    A,C=paint_scene(f,act[0][2],act[0][3],shake)
    if len(act)>1:
        a,b=act[0][2],act[1][2];t0,t1,o,vi=TR[(a,b)];o=crossing(f) if b=='winter' else o;B,CB=paint_scene(f,b,act[1][3],shake);q=(f-t0+1)/(t1-t0+1.)
        c=proj(C,o[None])[0];yy,xx=np.mgrid[0:H,0:W].astype(np.float32);d=np.hypot((xx-c[0])*.86,yy-c[1])/1150.
        n=blur(noise(FBM,(H,W),2.6,60+t0,9),9)-.5;n2=blur(noise(FBM,(H,W),1.1,7,t0),2.2)-.5;n3=noise(FIN,(H,W),2.2,3,3)-.5;fd=d+.34*n+.09*n2+.018*n3
        th=(q**(.75 if vi>.5 else 1.15))*1.42-.17;e=fd-th;m=1-sstep(-.012,.010,e)
        rim=(np.exp(-np.clip(-e,0,9)/.020)*m*1.5+np.exp(-np.clip(e,0,9)/.055)*(1-m)*(.55+.9*n2)*.75)*(1-q)**.5*(.45+.75*vi)*np.clip(q*9,0,1)
        A=A*(1-m)[...,None]+B*m[...,None]+rim[...,None]*(INK*(.35+.65*vi)+KEY[b]*(.55 if vi>.5 else .5))
    k=1.
    if f<16:   # the first breath: ink rises into the paper
        n=noise(FBM,(H,W),1.6,3,8);k=sstep(-.05,.45,(f+1)/16*1.45-n)[...,None]
    if f>=882:n=noise(FBM,(H,W),1.6,3,8);k=(1-sstep(-.05,.45,(f-881)/18*1.45-n))[...,None]
    return finish(A*k,pap,gr)
def save(f,p):cv2.imwrite(p,frame(f)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    if sys.argv[1]=='still':
        fs=[int(x) for x in sys.argv[3:]];o=sys.argv[2]
        with ProcessPoolExecutor(min(4,len(fs))) as ex:list(ex.map(save,fs,[o.replace('%',f'{f:04d}') for f in fs]))
    else:
        a,b=int(sys.argv[2]),int(sys.argv[3]);st=int(sys.argv[4]) if len(sys.argv)>4 else 1;fd=f'{OUT}/frames';os.makedirs(fd,exist_ok=True);fs=[f for f in range(a,b,st) if not os.path.exists(f'{fd}/{f:04d}.png')]
        with ProcessPoolExecutor(4) as ex:list(ex.map(save,fs,[f'{fd}/{f:04d}.png' for f in fs],chunksize=6))
