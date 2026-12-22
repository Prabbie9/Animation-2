"""Pose solver: stance parameters -> bone transforms (IK for arms on sword, legs on ground)."""
import numpy as np
from human import *
D=np.pi/180
FIELDS=dict(  # name:(default)
 pel=(0,0,.86), pr=(0,0,0), cr=(0,5,0), hr=(0,0,0),
 fl=(.18,.13,10,0,0), fr=(-.18,-.13,-35,0,0),   # ball x,y,yaw,lift,heel pitch
 grip=(.36,-.02,1.0), sd=(0,35), edge=(0,),     # grip centre, sword az/elev deg, edge roll
 el=(0,0),                                       # elbow flare L,R (deg)
 lh=(0,0,0,0), rh=(0,0,0,0),                     # free hand target (x,y,z) & weight: 0 = on the sword
 cu=(1,1),                                       # finger curl L,R
)
KEYS=list(FIELDS);SL={};_o=0
for k in KEYS:SL[k]=slice(_o,_o+len(FIELDS[k]));_o+=len(FIELDS[k])
NP=_o
def P(base=None,**kw):
    v=np.concatenate([np.array(FIELDS[k],float) for k in KEYS]) if base is None else base.copy()
    for k,x in kw.items():v[SL[k]]=x
    return v
def eul(y,p,r):return rz(y*D)@ry(p*D)@rx(r*D)
def sword_frame(sd,edge):
    """cols: d (blade dir), e (edge dir; down when level), side"""
    az,el=sd[0]*D,sd[1]*D
    d=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    e=np.array([np.sin(el)*np.cos(az),np.sin(el)*np.sin(az),-np.cos(el)])
    R=np.stack([d,e,np.cross(d,e)],1);return R@rx(edge*D)
def solve2(a,c,l1,l2,pole):
    """two bone IK; returns mid joint, end"""
    v=c-a;L=np.linalg.norm(v);L2=min(L,(l1+l2)*.997);u=unit(v);c=a+u*L2
    ca=(l1*l1+L2*L2-l2*l2)/(2*l1*L2);ca=np.clip(ca,-1,1)
    p=unit(pole-u*(pole@u));return a+u*(l1*ca)+p*(l1*np.sqrt(1-ca*ca)),c
class Rig:
    def __init__(s,H):
        s.H=H;h=H.h;s.n=len(H.bones)
        s.hand={}
        for S in'lr':
            w=h('hand_'+S);f=unit((h('middle_01_'+S)+h('ring_01_'+S))/2-w);a=unit(h('index_01_'+S)-h('pinky_01_'+S))
            tip=H.tail[H.bi['middle_03_'+S]]-h('middle_01_'+S);p=tip-f*(tip@f);p=unit(p-a*(p@a));a=unit(a-f*(a@f));p=unit(p-f*(p@f)-a*(p@a))
            s.hand[S]=(np.stack([f,a,p],1),w)
    def solve(s,v,opt={}):
        H=s.H;h=H.h;bi=H.bi;g=lambda k:v[SL[k]];sc=H.scale/ .95
        R=[np.eye(3)]*s.n;T=np.zeros((s.n,3))
        sx=opt.get('scale',1.)
        def setb(n,Rb,pos):R[bi[n]]=Rb;T[bi[n]]=pos
        Rp=eul(*g('pr'));Rc=eul(*g('cr'));Rh=eul(*g('hr'))
        pel=g('pel').copy();
        # legs reach -> settle the hips
        feet={}
        for S,k in(('l','fl'),('r','fr')):
            f=g(k);Rf=rz(f[2]*D)@ry(f[4]*D)
            bp=np.array([f[0],f[1],h('ball_'+S)[2]+.004+f[3]]);feet[S]=(Rf,bp,bp+Rf@(h('foot_'+S)-h('ball_'+S)),f)
        z0=pel[2]
        for it in range(6):
            ex=0
            for S in'lr':
                hip=pel+Rp@(h('thigh_'+S)-h('pelvis'));L=np.linalg.norm(h('calf_'+S)-h('thigh_'+S))+np.linalg.norm(h('foot_'+S)-h('calf_'+S))
                dl=np.linalg.norm(feet[S][2]-hip)-L*.985
                if dl>0:ex=max(ex,dl/max(.25,(hip[2]-feet[S][2][2])/np.linalg.norm(feet[S][2]-hip)))
            if ex<=1e-4:break
            pel[2]=max(pel[2]-ex*.8,z0-.07)
        for S in'lr': # a foot that cannot reach is dragged along instead
            hip=pel+Rp@(h('thigh_'+S)-h('pelvis'));L=(np.linalg.norm(h('calf_'+S)-h('thigh_'+S))+np.linalg.norm(h('foot_'+S)-h('calf_'+S)))*.988;Rf,bp,an,f=feet[S];d=an-hip
            if np.linalg.norm(d)>L:
                hz=np.hypot(d[0],d[1]);mx=np.sqrt(max(1e-4,L*L-d[2]**2)) if abs(d[2])<L else .02;mv=np.array([d[0],d[1],0])/(hz+1e-9)*(min(mx,hz)-hz);feet[S]=(Rf,bp+mv,an+mv,f)
        setb('pelvis',Rp,pel);setb('Root',Rp,pel)
        # spine
        p=pel;prev='pelvis'
        for i,n in enumerate(['spine_01','spine_02','spine_03']):
            p=p+R[bi[prev]]@(h(n)-h(prev));setb(n,rslerp(Rp,Rc,(i+1)/3),p);prev=n
        chest=p;Rn=rslerp(Rc,Rh,.5)
        nk=chest+Rc@(h('neck_01')-h('spine_03'));setb('neck_01',Rn,nk)
        setb('head',Rh,nk+Rn@(h('head')-h('neck_01')))
        for S in'lr':
            sg=1 if S=='l' else -1
            Rf,bp,ank,f=feet[S]
            hip=pel+Rp@(h('thigh_'+S)-h('pelvis'));l1=np.linalg.norm(h('calf_'+S)-h('thigh_'+S));l2=np.linalg.norm(h('foot_'+S)-h('calf_'+S))
            fw=rz(f[2]*D)[:,0];pole=fw*1.0+Rp[:,0]*.35+Rp[:,1]*sg*.12+np.array([0,0,.15])
            kn,an=solve2(hip,ank,l1,l2,pole)
            for n,a,b,ra,rb in(('thigh_'+S,hip,kn,h('thigh_'+S),h('calf_'+S)),('calf_'+S,kn,an,h('calf_'+S),h('foot_'+S))):
                setb(n,frame(b-a,pole)@frame(rb-ra,np.array([1,0,0.])).T,a)
            setb('foot_'+S,Rf,an);setb('ball_'+S,rz(f[2]*D)@ry(min(0,f[4])*D),an+Rf@(h('ball_'+S)-h('foot_'+S)))
        # sword + arms
        Rs=sword_frame(g('sd'),g('edge')[0]);grip=g('grip').copy()
        s.sw=(Rs,grip)
        for S in'rl':
            sg=1 if S=='l' else -1
            hr,wr=s.hand[S];free=g('lh' if S=='l' else 'rh')
            gp=grip-Rs[:,0]*(0 if S=='r' else opt.get('hgap',.155))
            cl=chest+Rc@(h('clavicle_'+S)-h('spine_03'))
            shr=Rc@(h('upperarm_'+S)-h('clavicle_'+S))
            fr=free[3];tgt=gp*(1-fr)+free[:3]*fr
            dv=Rc.T@(tgt-(cl+shr));up=np.clip(dv[2]*.55+.10,-.08,.5);fwd=np.clip(dv[0]*.5+sg*-dv[1]*.35,-.1,.45)
            Rcl=Rc@rz(-sg*fwd)@rx(sg*up) # raise / protract
            sh=cl+Rcl@(h('upperarm_'+S)-h('clavicle_'+S))
            l1=np.linalg.norm(h('lowerarm_'+S)-h('upperarm_'+S));l2=np.linalg.norm(h('hand_'+S)-h('lowerarm_'+S))
            fl=g('el')[0 if S=='l' else 1]*D
            pole=Rc@np.array([-.35,sg*(.55+np.sin(fl)*1.5),-1.0*np.cos(fl)])
            ap=unit(tgt-sh)
            tilt=np.array([np.sin(.38),np.cos(.38),0]) # handle dir in hand frame (f,a,p)
            d=Rs[:,0]
            ref=tgt-sh
            for it in range(5):
                # hand frame with handle along d, fingers continuing the forearm
                f2=unit(ref);a2=d
                # basis in hand coords: tilt->d , f -> closest to forearm dir
                hc=frame(tilt,np.array([1.,0,0]));w2=frame(a2,f2)
                Rhand=w2@hc.T   # maps (f,a,p) coords -> world, palm sign fixed by handedness below
                if S=='l': pass
                Hr=hr
                if np.linalg.det(hr)<0:
                    hc=hc.copy();hc[:,2]*=-1;Rhand=w2@hc.T
                RH=Rhand@Hr.T
                if fr>0:
                    fd=unit(Rc@np.array([.75,-sg*.25,-.25]));ad=np.array([0,0,1.])
                    aa=frame(fd,ad);
                    if np.linalg.det(hr)<0:aa[:,2]*=-1
                    RHf=aa@Hr.T
                    RH=RHf if fr>=1 else rslerp(RH,RHf,fr)
                palm=hr@np.array([.082,0.0,.030]) # grip centre from wrist
                wrist=tgt-RH@palm
                el,wrist2=solve2(sh,wrist,l1,l2,pole);ref=wrist2-el
                if it<2:ref=ref*.5+(tgt-sh)*.3
            f1=frame(el-sh,np.cross(np.cross(el-sh,wrist2-el),el-sh)) if np.linalg.norm(np.cross(unit(el-sh),unit(wrist2-el)))>.05 else frame(el-sh,-pole)
            rs,re,rw=h('upperarm_'+S),h('lowerarm_'+S),h('hand_'+S)
            f0=frame(re-rs,np.cross(np.cross(re-rs,rw-re),re-rs))
            Ru=f1@f0.T
            g1=frame(wrist2-el,-(sh-el)*-1);g0=frame(rw-re,-(rs-re)*-1)
            Rl=g1@g0.T
            # share the hand twist with the forearm
            ax=unit(wrist2-el);rel=RH@Rl.T;w=rotlog(rel);tw=w@ax;tw=np.clip(tw,-2.2,2.2)
            Rl2=axang(ax,tw*.6)@Rl;Ru=axang(unit(el-sh),tw*.15)@Ru
            setb('clavicle_'+S,Rcl,cl);setb('upperarm_'+S,Ru,sh);setb('lowerarm_'+S,Rl2,el);setb('hand_'+S,RH,wrist2)
            # fingers
            cu=g('cu')[0 if S=='l' else 1];aw=hr[:,1];pw=hr[:,2]
            sgn=np.sign(np.cross(aw,hr[:,0])@pw)
            for fi,fn in enumerate(['index','middle','ring','pinky']):
                Rk=RH;pp='hand_'+S;ang=[62,78,45]
                for j in range(3):
                    n=f'{fn}_0{j+1}_{S}';pos=T[bi[pp]]+R[bi[pp]]@(h(n)-h(pp))
                    Rk=Rk@axang(aw,sgn*D*cu*(ang[j]+(3-fi)*-3));setb(n,Rk,pos);pp=n
            Rk=RH;pp='hand_'+S
            for j,an_ in enumerate([28,22,30]):
                n=f'thumb_0{j+1}_{S}';pos=T[bi[pp]]+R[bi[pp]]@(h(n)-h(pp))
                ax_=unit(hr[:,1]*.55+hr[:,0]*-.1+pw*.0) if j else unit(hr[:,0])
                sg2=sgn if j else -np.sign(np.cross(hr[:,0],hr[:,1])@pw)*-1
                Rk=Rk@axang(ax_,sg2*D*cu*an_);setb(n,Rk,pos);pp=n
        return np.array(R),T
    def skin(s,R,T,idx=None):
        H=s.H;V=H.V if idx is None else H.V[idx];W=H.W if idx is None else H.W[idx]
        A_=np.einsum('vb,bij->vij',W,R);t=W@(T-np.einsum('bij,bj->bi',R,H.head))
        return np.einsum('vij,vj->vi',A_,V)+t
    def place(s,b,R,T,x):
        b=s.H.bi[b];return T[b]+(x-s.H.head[b])@R[b].T
