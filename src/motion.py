"""Choreography: one continuous duel track (frames 0-720), re-performed by each age; then rest + children."""
import numpy as np
from pose import *
FPS=30;PI=np.pi
def sh(v,dx,dy=0,dz=0):
    v=v.copy()
    for k in('pel','grip'):v[SL[k]]+=[dx,dy,dz]
    for k in('fl','fr'):v[SL[k]][0:2]+=[dx,dy]
    for k in('lh','rh'):v[SL[k]][0:3]+=[dx,dy,dz]
    return v
E3=dict(s=lambda t:t*t*t*(t*(6*t-15)+10),          # smooth
 c=lambda t:t**2.1,                                 # cut: accelerates into the target
 o=lambda t:1-(1-t)**3.2,                           # settle: long decay
 i=lambda t:t*t*(3-2*t),
 b=lambda t:np.where(t<.35,-.10*np.sin(t/.35*np.pi),((t-.35)/.65)**1.7), # draws back a touch, then goes
 l=lambda t:t)
LAG=dict(pel=0,pr=.1,cr=.35,hr=.25,grip=.7,sd=1.,edge=1.,el=.6,lh=.6,rh=.6,cu=.5,fl=0,fr=0)
def ev(track,f):
    """track: list of (frame, pose, ease, span) sorted"""
    if f<=track[0][0]:return track[0][1].copy()
    if f>=track[-1][0]:return track[-1][1].copy()
    for i in range(len(track)-1):
        if track[i][0]<=f<track[i+1][0]:break
    f0,a=track[i][:2];f1,b,e=track[i+1][:3];sp=track[i+1][3] if len(track[i+1])>3 else (.12 if e in'cb' else .22 if e in 's' else .10)
    t=(f-f0)/(f1-f0);o=a.copy();E=E3[e]
    for k in KEYS:
        if k in('fl','fr'):continue
        tt=np.clip(t*(1+sp)-LAG[k]*sp,0,1);o[SL[k]]=a[SL[k]]+(b[SL[k]]-a[SL[k]])*E(tt)
    # feet: the leading foot travels first, each with its own small arc
    dl=b[SL['fl']][:2]-a[SL['fl']][:2];dr=b[SL['fr']][:2]-a[SL['fr']][:2];nl,nr=np.hypot(*dl),np.hypot(*dr);both=nl>.05 and nr>.05
    dirx=(dl+dr)[0];leadL=(a[SL['fl']][0]>a[SL['fr']][0])==(dirx>=0);fast=(f1-f0)<=9
    for k,n,ld in(('fl',nl,leadL),('fr',nr,not leadL)):
        w0,w1=(0.,1.) if not both else ((0.,.62) if ld else (.38,1.))
        if fast and both:w0,w1=(0.,.85) if ld else (.2,1.)
        tt=np.clip((t-w0)/(w1-w0),0,1);q=(E(tt) if fast else tt*tt*(3-2*tt));o[SL[k]]=a[SL[k]]+(b[SL[k]]-a[SL[k]])*q
        if n>.03:
            o[SL[k]][3]+=np.sin(np.pi*np.clip(q,0,1))*min(.11,.16*n+.012);o[SL[k]][4]+=np.sin(np.pi*np.clip(q,0,1))*min(22,55*n)
    return o
def nz(f,s,p):return np.sin(f/p*2*np.pi+s*1.7)*.6+np.sin(f/p*2*np.pi*1.71+s*4.1)*.4
def alive(v,f,s,old,energy=1.,storm=0.):
    """breath, micro-balance and - with the years - tremor and stoop"""
    v=v.copy();br=np.sin(f/ (78-26*energy*0)*2*np.pi+s*2.)*(1+.5*old+.8*storm)
    v[SL['pel']]+=[.004*nz(f,s,95),.004*nz(f,s+3,120),-.003*br];v[SL['cr']]+=[.5*nz(f,s+1,110),-.9*br+19*old,.4*nz(f,s+2,90)]
    v[SL['grip']]+=[-.022*old,0,.006*br-.035*old*np.clip((v[SL['grip']][2]-1.)*1.2,0,1)]
    v[SL['hr']]+=[0,7.*old+.4*br,0];v[SL['pr']]+=[0,4*old,0];v[SL['pel']]+=[-.055*old,0,-.022*old]
    v[SL['sd']]+=np.array([.5*nz(f,s+5,64),.7*nz(f,s+6,58)])
    if old>.3:
        t=old**2;v[SL['grip']]+=t*np.array([.0022*np.sin(f*2.31+s),.0018*np.sin(f*2.9),.0026*np.sin(f*2.05+s)]);v[SL['sd']]+=t*np.array([.35*np.sin(f*1.93+s),.6*np.sin(f*2.21+s*2)])
        v[SL['fl']][0]*=1-.0*old
    return v
# ------------------------------------------------------------------ stances (own frame, +X towards the opponent)
chudan=P(pel=(0,0,.835),fl=(-.24,.12,30,0,0),fr=(.20,-.10,0,0,0),grip=(.36,0,1.0),sd=(0,27),cr=(-8,6,0),hr=(0,2,0),pr=(-12,2,0))
jodan=P(pel=(0,0,.835),fl=(.22,.11,4,0,0),fr=(-.24,-.12,-42,0,0),grip=(.23,-.02,1.60),sd=(-9,128),cr=(-10,1,0),hr=(0,5,0),pr=(-16,2,0),el=(18,22))
hasso=P(chudan,fl=(.24,.12,5,0,0),fr=(-.24,-.12,-50,0,0),grip=(.13,-.19,1.33),sd=(-20,80),cr=(-24,5,0),hr=(4,3,0),pr=(-24,2,0))
waki=P(chudan,pel=(-.03,0,.74),fl=(.34,.14,0,0,0),fr=(-.36,-.16,-60,0,0),grip=(-.04,-.24,.88),sd=(-165,-14),cr=(-48,14,0),hr=(6,4,0),pr=(-42,5,0),edge=(60,))
crouch=P(chudan,pel=(-.10,0,.72),fl=(-.36,.13,30,0,14),fr=(.24,-.10,0,0,0),cr=(-12,17,0),grip=(.27,-.04,.92),sd=(-8,30),hr=(0,-2,0))
def lunge(z=.68,r=1,**k):  # right foot forward unless r=0
    b=dict(pel=(.08,0,z),pr=(-10 if r else 10,8,0),cr=(-6 if r else 8,16,0),hr=(0,2,0))
    if r:b.update(fr=(.52,-.09,0,0,0),fl=(-.50,.12,24,0,30))
    else:b.update(fl=(.52,.09,0,0,0),fr=(-.50,-.12,-26,0,30))
    b.update(k);return P(chudan,**b)
men=lunge(.70,1,grip=(.50,0,1.18),sd=(0,18))          # finished overhead cut
kesa=lunge(.68,1,grip=(.42,.12,.90),sd=(24,-24),cr=(16,20,0),edge=(-25,))
yokoS=lunge(.72,0,grip=(.06,-.28,1.16),sd=(-112,8),cr=(-44,8,0),edge=(88,))
yokoE=lunge(.68,1,grip=(.44,.16,1.12),sd=(48,2),cr=(22,14,0),edge=(88,))
rise=lunge(.72,1,grip=(.46,.04,1.30),sd=(8,46),cr=(6,4,0),edge=(180,))
blockH=lunge(.66,0,grip=(.36,-.16,1.42),sd=(62,20),cr=(-6,2,0),hr=(0,-10,0),el=(10,30))
blockV=lunge(.72,0,grip=(.34,-.10,1.05),sd=(-12,82),cr=(-14,8,0))
guard=lunge(.72,0,grip=(.36,-.06,1.14),sd=(14,58),cr=(-10,8,0))
lock=lunge(.76,1,grip=(.33,0,1.17),sd=(0,70),cr=(-4,14,0),pel=(.06,0,.77),fl=(-.42,.12,24,0,24),fr=(.30,-.10,0,0,0))
gedan=P(chudan,grip=(.34,-.02,.86),sd=(-4,-24),cr=(-10,10,0),pel=(0,0,.80))
rest=P(chudan,grip=(.26,-.05,.86),sd=(-8,-42),cr=(-6,12,0),hr=(0,14,0),fl=(-.13,.11,18,0,0),fr=(.12,-.10,-4,0,0),pr=(-6,3,0),pel=(0,0,.85))
# ------------------------------------------------------------------ contact solving
def swd(v,x,s):
    """grip, dir in the world for fighter at x facing s"""
    Rs=sword_frame(v[SL['sd']],0);g=v[SL['grip']];q=np.array([s,s,1.]);return np.array([x,0,0])+g*q,Rs[:,0]*q
def meet(a,b,xa,xb,frac=.42,wa=.5):
    """nudge both grips so that the blades really touch (about `frac` m above the guards)"""
    a,b=a.copy(),b.copy()
    for it in range(20):
        p,d=swd(a,xa,1);q,e=swd(b,xb,-1);r=p-q;A_=d@d;B_=d@e;C_=e@e;D_=d@r;E_=e@r;dn=A_*C_-B_*B_+1e-9
        s=np.clip((B_*E_-C_*D_)/dn,.12,.68);t=np.clip((A_*E_-B_*D_)/dn,.12,.68);g=(q+e*t)-(p+d*s)
        g=g+np.array([(.0),0,0]);a[SL['grip']]+=g*np.array([1,1,1])*wa;b[SL['grip']]-=g*np.array([-1,-1,1])*(1-wa)
    return a,b,(p+d*s+q+e*t)/2
CL=[]   # clashes: (frame, point, strength)
def build():
    A=[];B=[];CL.clear()
    def a(f,v,x,e='s',*r):A.append((f,sh(v,x),e)+r)
    def b(f,v,x,e='s',*r):B.append((f,sh(v,x),e)+r)       # B: own frame; x measured so world = 0 - x ... see below
    def clash(f,va,xa,vb,xb,ea,eb,st,push=0.,frac=.42):
        """xa, xb: distance of each root from the centre line (negative = own side)"""
        u,w,p=meet(sh(va,xa),sh(vb,xb),0,0,frac);A.append((f,u,ea));B.append((f,w,eb));CL.append((f,p,st));return u,w
    # ---- SPRING: stillness
    D=-1.85
    a(0,chudan,D);b(0,jodan,D);a(186,chudan,D);b(188,jodan,D)
    a(194,crouch,D-.03,'i');b(195,P(jodan,pel=(-.06,0,.76),fr=(-.34,-.12,-42,0,8),grip=(.16,-.02,1.62),sd=(-9,140)),D,'i')
    a(199,sh(waki,.0),-1.25,'c')
    u,w=clash(204,P(rise,sd=(6,50),grip=(.44,.02,1.26)),-.78,P(men,grip=(.46,0,1.36),sd=(-4,36),pel=(.08,0,.74)),-.80,'c','c',1.)
    # ---- SUMMER: the storm
    A.append((210,sh(u,.015),'o'));B.append((210,sh(w,.02,0,-.02),'o'))
    a(217,P(hasso,pel=(-.06,0,.74),fr=(-.40,-.12,-50,0,10)),-1.05,'o');b(217,guard,-1.02,'o')
    a(222,P(jodan,fl=(.30,.11,4,0,0),fr=(-.34,-.12,-42,0,20),pel=(.02,0,.78),sd=(-4,142)),-.98,'i');b(222,P(guard,pel=(-.02,0,.70)),-1.04,'i')
    u,w=clash(226,P(men,grip=(.52,0,1.30),sd=(0,30)),-.78,blockH,-.80,'c','c',.8,frac=.4)
    A.append((229,sh(u,.0,0,-.03),'o'));B.append((229,sh(w,-.03,0,-.05),'o'))
    b(235,yokoS,-.90,'i');a(235,P(guard,pel=(-.08,0,.72)),-1.02,'i')
    u,w=clash(239,blockV,-1.00,P(yokoE,grip=(.52,.10,1.14),sd=(30,8)),-.66,'c','c',.8,frac=.4)
    A.append((242,sh(u,-.05),'o'));B.append((242,sh(w,.02),'o'))
    a(247,P(waki,pel=(.0,0,.66)),-1.02,'i');b(247,P(guard,sd=(8,70)),-.86,'i')
    u,w=clash(251,P(rise,sd=(4,38),grip=(.50,.02,1.16)),-.72,P(guard,grip=(.36,-.02,1.26),sd=(4,14),cr=(4,14,0)),-.96,'c','c',.85)
    A.append((254,sh(u,.0,0,.10),'o'));B.append((254,sh(w,-.06,0,.10),'o'))
    b(258,P(hasso,pel=(.0,0,.76),grip=(.06,-.22,1.42),sd=(-40,100)),-.98,'i');a(258,P(guard,grip=(.30,-.10,1.10)),-.92,'i')
    u,w=clash(262,P(guard,sd=(30,60),grip=(.38,-.04,1.10)),-.92,P(kesa,grip=(.48,.04,1.22),sd=(10,20)),-.68,'c','c',.8)
    a(266,P(crouch,grip=(.22,-.06,1.02),sd=(0,60)),-.98,'i');b(266,P(crouch,grip=(.22,-.06,1.06),sd=(0,66)),-.96,'i')
    u,w=clash(271,lock,-.46,P(lock,cr=(6,15,0)),-.46,'c','c',1.,frac=.16)
    # blade lock: they lean, tremble, search
    A.append((286,sh(u,.05,0,.02),'s'));B.append((286,sh(w,-.05,0,.02),'s'));A.append((302,sh(u,-.03,0,-.01),'s'));B.append((302,sh(w,.03,0,-.01),'s'));A.append((306,sh(u,.07,0,.0),'i'));B.append((306,sh(w,.05,0,.0),'i'))
    a(313,P(guard,pel=(-.10,0,.70)),-1.15,'o');b(313,P(guard,pel=(-.12,0,.70)),-1.20,'o')
    a(317,yokoS,-1.0,'i');b(317,P(guard,sd=(-4,64)),-1.08,'i')
    u,w=clash(321,P(yokoE,sd=(28,10),grip=(.50,.06,1.10)),-.70,P(blockV,sd=(-6,76)),-1.00,'c','c',.8)
    a(326,P(guard,cr=(20,12,0),grip=(.30,.10,1.2),sd=(20,80)),-.92,'o');b(326,P(jodan,pel=(0,0,.76),sd=(-4,140)),-.98,'i')
    u,w=clash(330,P(blockH,grip=(.34,-.14,1.40)),-.92,P(men,grip=(.52,0,1.30),sd=(0,28)),-.76,'c','c',.9,frac=.4)
    A.append((333,sh(u,-.02,0,-.05),'o'));B.append((333,sh(w,.0),'o'))
    a(343,P(waki,pel=(-.05,0,.70)),-1.62,'o');b(345,P(hasso,pel=(-.04,0,.76)),-1.70,'o')
    a(372,P(waki,pel=(-.07,0,.68)),-1.64,'s');b(372,P(hasso,pel=(-.06,0,.745)),-1.72,'s')
    a(378,P(waki,pel=(-.12,0,.63),cr=(-54,20,0)),-1.66,'i');b(378,P(hasso,pel=(-.10,0,.70),grip=(.06,-.22,1.38),sd=(-30,98)),-1.74,'i')
    u,w=clash(387,P(rise,grip=(.48,.02,1.22),sd=(2,46)),-.76,P(kesa,grip=(.48,.02,1.32),sd=(0,42),pel=(.08,0,.72)),-.76,'c','c',1.2)
    # ---- AUTUMN: weight and patience
    A.append((397,sh(u,.02,0,-.02),'o'));B.append((397,sh(w,.02,0,-.02),'o'));A.append((412,sh(u,-.01,0,-.05),'s'));B.append((412,sh(w,-.01,0,-.05),'s'))
    a(436,P(chudan,pel=(0,0,.80),grip=(.33,0,.98),sd=(0,34)),-1.18,'s');b(438,P(chudan,pel=(0,0,.80),fl=(.22,.12,5,0,0),fr=(-.22,-.12,-40,0,0),grip=(.33,-.02,1.02),sd=(0,40)),-1.20,'s')
    a(462,P(chudan,pel=(0,0,.81),grip=(.33,0,1.0),sd=(4,30)),-1.42,'s');b(464,P(hasso,pel=(0,0,.80),grip=(.15,-.16,1.25)),-1.44,'s')
    a(494,P(jodan,pel=(-.03,0,.79),grip=(.20,-.02,1.56),sd=(-6,122)),-1.42,'s');b(492,P(waki,pel=(-.04,0,.75),cr=(-40,12,0)),-1.46,'s')
    a(510,P(jodan,pel=(-.05,0,.77),grip=(.18,-.02,1.56),sd=(-6,128)),-1.42,'s');b(510,P(waki,pel=(-.06,0,.73),cr=(-42,13,0)),-1.46,'s')
    a(515,P(jodan,pel=(-.10,0,.73),grip=(.13,-.02,1.57),sd=(-6,136)),-1.42,'i');b(515,P(waki,pel=(-.11,0,.69),cr=(-48,17,0)),-1.47,'i')
    u,w=clash(524,P(men,grip=(.44,0,1.22),sd=(-2,38),pel=(.06,0,.75)),-.80,P(rise,grip=(.42,.02,1.12),sd=(2,40),pel=(.06,0,.75)),-.82,'c','c',.9)
    A.append((540,sh(u,.03,0,-.04),'o'));B.append((540,sh(w,.03,0,-.04),'o'));A.append((592,sh(u,.0,0,-.09),'s'));B.append((592,sh(w,.0,0,-.09),'s'))
    # ---- WINTER: one last salute
    a(626,P(chudan,pel=(0,0,.83),fl=(-.17,.12,28,0,0),fr=(.15,-.10,0,0,0),grip=(.31,0,.93),sd=(0,8)),-1.20,'s');b(628,P(chudan,pel=(0,0,.83),fl=(.15,.11,4,0,0),fr=(-.17,-.12,-38,0,0),grip=(.31,0,.95),sd=(0,12)),-1.20,'s')
    a(654,P(chudan,fl=(-.17,.12,28,0,0),fr=(.15,-.10,0,0,0),grip=(.35,0,1.03),sd=(0,30)),-1.20,'s');b(656,P(jodan,fl=(.15,.11,4,0,0),fr=(-.17,-.12,-38,0,0),grip=(.23,-.02,1.56),sd=(-9,122)),-1.20,'s')
    a(680,P(chudan,fl=(-.17,.12,28,0,0),fr=(.15,-.10,0,0,0),grip=(.35,0,1.02),sd=(0,28)),-1.20,'s');b(680,P(jodan,fl=(.15,.11,4,0,0),fr=(-.17,-.12,-38,0,0),grip=(.23,-.02,1.555),sd=(-9,120)),-1.20,'s')
    a(716,rest,-1.20,'s');b(716,P(rest,fl=(.12,.11,4,0,0),fr=(-.13,-.10,-30,0,0)),-1.20,'s')
    a(760,P(rest,hr=(0,22,0)),-1.20,'s');b(760,P(rest,fl=(.12,.11,4,0,0),fr=(-.13,-.10,-30,0,0),hr=(0,22,0)),-1.20,'s')
    return A,B
A_,B_=build()
OLD=dict(young=0.,prime=.10,older=.42,old=.85)
def duel(who,f,age):
    v=ev(A_ if who=='A' else B_,f);st=1. if age=='prime' else 0
    if 272<=f<=306:
        v[SL['grip']]+=np.array([.004,.003,.004])*np.sin(f*np.array([2.3,3.1,2.7]));v[SL['sd']]+=[1.1*np.sin(f*2.1),.9*np.sin(f*2.6)]
    return alive(v,f,0. if who=='A' else 2.,OLD[age],storm=st)
ROOT=dict(A=(0,0,0.),B=(0,0,PI))
# ------------------------------------------------------------------ epilogue
KX=-1.08                                    # where the children play
seat=P(chudan,pel=(0,0,.17),pr=(0,-4,0),cr=(0,12,0),hr=(0,10,0),fl=(.30,.02,70,.02,35),fr=(.26,-.06,-70,.02,35),grip=(.58,0,.035),sd=(90,0),lh=(.30,.27,.275,1),rh=(.30,-.27,.275,1),el=(25,25),cu=(.35,.35))
def seated(who,f):
    s=0. if who=='A' else 2.;v=seat.copy()
    if who=='B':v[SL['cr']]=[-6,16,2];v[SL['hr']]=[-12,14,4]
    else:v[SL['cr']]=[5,12,-2];v[SL['hr']]=[4,8,-3]
    # late in the scene both slowly lift their heads towards the children
    t=E3['s'](np.clip((f-796)/46,0,1));v[SL['hr']]=v[SL['hr']]*(1-t)+t*np.array([-52. if who=='A' else -46.,2,0])
    v=alive(v,f,s,.35);v[SL['pel']][2]=.17;return v
SEAT=dict(A=(1.74,2.15,-PI/2+.10),B=(2.52,2.10,-PI/2-.22))
def kid(who):
    K=[];k=.70
    def fit(v):   # stance vector scaled onto a child's body
        v=v.copy()
        for n in('pel','grip'):v[SL[n]]*=k
        v[SL['pel']][2]*=1.0
        for n in('fl','fr'):v[SL[n]][:2]*=k
        for n in('lh','rh'):v[SL[n]][:3]*=k
        return v
    st=chudan if who=='A' else jodan
    gx,gz=.40,.03;gr=dict(grip=(gx/k,-.05/k,gz/k),sd=(38 if who=='A' else -30,2))
    stand=P(st,pel=(-.02,0,.90),fl=(-.03,.12,14,0,0),fr=(.05,-.12,-8,0,0),cr=(0,6,0),hr=(0,16,0),pr=(0,0,0),lh=(.08,.33,.72,1),rh=(.10,-.33,.72,1),cu=(.4,.4),**gr)
    down=P(st,pel=(-.10,0,.40),fl=(-.12,.15,24,0,35),fr=(.16,-.13,-14,0,0),cr=(-10,46,0),hr=(0,26,0),pr=(0,22,0),lh=(.44,.10,.16,0),rh=(.44,-.08,.16,0),**gr)
    o=0 if who=='A' else 7
    K+= [(700,fit(stand),'s'),(764+o,fit(P(stand,hr=(0,24,0))),'s'),(786+o,fit(down),'s'),(793+o,fit(down),'s')]
    up=P(st,pel=(-.02,0,.80),cr=(-6,16,0),hr=(0,8,0),grip=(.34,-.03,.98),sd=(6,50));K+=[(811+o,fit(up),'s'),(827+o//2,fit(P(st)),'s'),(960,fit(P(st)),'s')]
    return K
KID={w:kid(w) for w in'AB'}
def child(who,f):
    v=ev(KID[who],f);return alive(v,f,1. if who=='A' else 3.,0)
KROOT=dict(A=(KX-1.33,0,0.),B=(KX+1.33,0,PI))
