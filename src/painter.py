"""Turns a posed samurai into an ink painting."""
from figure import *
STY={ # tone families per garment
 'A':dict(torso='dark',sleeve='dark',hakama='grey',belt='ink',saya='ink'),
 'B':dict(torso='pale',sleeve='pale',hakama='dark',belt='pale',saya='ink'),
 'cA':dict(torso='dark',sleeve='dark',hakama='pale',belt='ink',saya='ink'),
 'cB':dict(torso='pale',sleeve='pale',hakama='grey',belt='ink',saya='ink')}
def _runs(mask):
    r=[];i=0;n=len(mask)
    while i<n:
        if mask[i]:
            j=i
            while j+1<n and mask[j+1]:j+=1
            if j-i>=1:r.append((i,j+1))
            i=j+1
        else:i+=1
    return r
class Layers:
    def __init__(s,H,W):s.D=np.zeros((H,W),np.float32);s.T=np.zeros((H,W,3),np.float32);s.C=np.zeros((H,W),np.float32)
def paint(sam,sn,C,style=None,light=(-.55,.25,.8),wet=.6,seed=0,accent=None,ink=1.,only=None):
    H,W=C['H'],C['W'];sty=STY[style or sam.who];old=sam.old
    Ms=[(proj(C,m[0]),)+m for m in sam.meshes(sn)]
    if only:Ms=[m for m in Ms if m[3] in only]
    P=np.concatenate([m[0] for m in Ms]+[proj(C,sn['C'].reshape(-1,3).astype(float))]);P=P[P[:,2]>.1]
    if len(P)==0:return None
    pd=40;x0=int(max(0,P[:,0].min()-pd));x1=int(min(W,P[:,0].max()+pd));y0=int(max(0,P[:,1].min()-pd));y1=int(min(H,P[:,1].max()+pd))
    if x1-x0<8 or y1-y0<8:return None
    h,w=y1-y0,x1-x0;zc=np.median(P[:,2]);ppm=C['k']/zc;S=ppm/265.;S1=S**.62      # stroke scale
    off=np.array([x0,y0,0.])
    z=np.full((h,w),1e9);idb=np.full((h,w),-1,np.int32);uvb=np.zeros((h,w,2));nb_=np.zeros((h,w,3));rb=np.zeros((h,w,3));bk=np.zeros((h,w),bool)
    hf=None
    for Pm,V,T,pid,uv,rest,cut in Ms:
        N=vnorm(V,T);rast((Pm-off+np.stack([0*sam.skB,0*sam.skB,sam.skB],1)) if pid==SKIN else Pm-off,T,N,uv,rest,np.full(len(V),-1.) if cut is None else cut,pid,z,idb,uvb,nb_,rb,bk)
    bk=np.where(idb==HKL,~bk,bk)
    m=(idb>=0);mf=m.astype(np.float32)
    nl=np.linalg.norm(nb_,axis=-1)+1e-6;n=nb_/nl[...,None];vz=n@C['R'][2];n=np.where((vz>0)[...,None],-n,n)
    L=np.array(light,float);L=C['R'].T@np.array([L[0],-L[2],-L[1]*1.0]);L/=np.linalg.norm(L)     # light in camera space
    lam=(.5-.5*(n@L)).astype(np.float32);lam=np.where(m,lam,0)
    # folds: how much deeper than the surroundings
    zz=np.where(m,z-zc,0).astype(np.float32)
    def cav(s):
        ms=blur(mf,s)+1e-3;return np.where(m,(zz-blur(zz*mf,s)/ms),0)
    c1=np.clip(cav(5*S+1)/.016,-1,1);c2=np.clip(cav(16*S+1)/.06,-1,1)
    lamb=blur(lam*mf,1.6*S)/(blur(mf,1.6*S)+1e-3)
    tone=np.where(m,.30+.62*(lamb-.38)*1.35+.20*c1+.16*c2,0).astype(np.float32)
    zl=[z[idb==q].mean() if (idb==q).any() else 0 for q in(HKL,HKR)]
    if zl[0] and zl[1]:
        far=HKL if zl[0]>zl[1] else HKR;tone=np.where(idb==far,tone+.15*min(1,abs(zl[0]-zl[1])/.12),tone)
    top=((idb==SLL)|(idb==SLR))&(uvb[...,1]<.34)
    if top.any():     # shoulder and sleeve are one piece of cloth: melt the seam
        tm=((idb==TOR)|top).astype(np.float32);bt=blur(tone*tm,9*S)/(blur(tm,9*S)+1e-3);wt_=np.where(top,1-sstep(.10,.34,uvb[...,1]),0)+np.where(idb==TOR,np.clip(blur(top.astype(np.float32),7*S)*1.6,0,1),0);tone=(tone*(1-wt_)+bt*wt_).astype(np.float32)
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    # anchor noise to the body (follows him rather than the screen)
    ax,ay=proj(C,sn['T'][0][None].astype(float))[0,:2]-off[:2];gx,gy=(xx-ax)/S,(yy-ay)/S
    f1=samp(FBM,gx*1.9+300+seed*77,gy*1.9+200);f2=samp(FIN,gx*1.6+seed*31,gy*1.6);u,v=uvb[...,0].astype(np.float32),uvb[...,1].astype(np.float32)
    D=np.zeros((h,w),np.float32);Tn=np.zeros((h,w,3),np.float32);cover=mf.copy()
    def bristle(sc_u,sc_v,o):
        return .62*samp(BRI,u*sc_u+o*131.,v*sc_v+o*57.)+.38*samp(BRC,u*sc_u*.55+o*71.,v*sc_v*1.3+o*17.)
    def cloth(mask,fam,br,flow,fade=0.):
        """fam: dark/grey/pale ; br bristle field 0..1; flow extra dryness"""
        nonlocal D
        if not mask.any():return
        t=tone+.10*(f1-.5)
        if fam=='dark':
            dry=np.clip(.86-1.95*t+flow,0,1.1)              # light side = brush running dry
            a=sstep(-.10,.13,br-dry+.06)
            wet_=.40*sstep(.10,.17,t+.20*(f1-.5))              # diluted underwash
            d=np.maximum(wet_*(.7+.6*f1),a*(1.45+1.35*sstep(.15,.6,t))*(.72+.5*f1))
        elif fam=='grey':
            w1=sstep(.20,.25,t+.16*(f1-.5)+.05*(f2-.5));w2=sstep(.40,.47,t+.12*(f1-.5)+.10*(br-.5));w3=sstep(.56,.72,t+.30*(br-.5))
            d=.13*w1*(.5+1.*f1)+.22*w2*(.6+.8*f1)+.70*w3
            d+=.55*a_dry(br,.80-.45*t+flow)*sstep(.12,.35,t)
        else:
            t=t+near_*(.075+.10*(f1-.5)+.06*c1)
            w1=sstep(.37,.42,t+.14*(f1-.5)+.05*(f2-.5));w2=sstep(.52,.62,t+.12*(f1-.5)+.12*(br-.5))
            d=.13*w1*(.6+.8*f1)+.24*w2+.45*a_dry(br,.92-.45*t+flow)*sstep(.35,.6,t)
        d=d*(1-fade)
        # pigment gathers at the rim of every wash
        dm=np.where(mask,d,0);rim=np.clip(dm-blur(dm,3.2*S+.8),0,1);dm=dm+rim*(.55+.8*f1)*(.55 if fam!='dark' else .35)
        D=np.where(mask,dm,D)
    near_=float(sstep(1.5,2.6,S))
    a_dry=lambda b,th:sstep(-.02,.10,b-th)
    for S_,pid in(('l',HKL),('r',HKR)):
        mk=idb==pid
        if mk.any():
            b=bristle(230,20,pid);hem=sstep(.80,1.02,v)
            cloth(mk&~bk,sty['hakama'],b,hem*.55*(b*0+1)-.04)
            cloth(mk&bk,'dark' if sty['hakama']!='pale' else 'grey',b,-.25)
    for pid in(SLL,SLR):
        mk=idb==pid
        if mk.any():
            b=bristle(170,17,pid);cuff=sstep(.86,1.02,v)
            cloth(mk&~bk,sty['sleeve'],b,cuff*.5-.03);cloth(mk&bk,'dark' if sty['sleeve']=='dark' else 'pale',b,-.4 if sty['sleeve']=='dark' else -.12)
    mk=idb==TOR
    if mk.any():
        b=bristle(220,24,3);cloth(mk,sty['torso'],b,0)
        # collar band: from the rest-pose neckline
        k=sam.k;ry,rz_,rx_=rb[...,1],rb[...,2],rb[...,0];nx=sam.H.h('neck_01')[0]
        wv=(rz_-sam.vz)/(sam.vtop-sam.vz)*.072*k;e=np.where(rz_>sam.vz,np.abs(ry)-wv,np.abs(ry-(rz_-sam.vz)*.34)*1.-.0*k)
        front=rx_>nx-.045*k
        band=mk&front&(e<np.where(rz_>sam.vz,.040*k,.020*k))
        back=mk&~front&(rz_>sam.H.h('neck_01')[2]-.028*k)
        cb=band|back
        if sty['torso']=='dark':D=np.where(cb,.03+.22*sstep(.42,.6,tone+.1*(f1-.5)),D)
        else:D=np.where(cb,.55+1.1*sstep(.25,.6,tone+.3*(b-.5)),D)
    mk=idb==BELT
    if mk.any():cloth(mk,'dark' if sty['belt']=='ink' else 'pale',samp(BRI,v*90+7.,u*160),-.25)
    mk=idb==SAYA
    if mk.any():D=np.where(mk,2.1*(.55+.45*sstep(.2,.4,tone+.1*f1)),D)
    mk=(idb==TSUKA)
    if mk.any():
        if sn.get('sword',1)==1:
            q=np.abs(((u*2+v*9)%1)-.5)+np.abs(((u*2-v*9)%1)-.5);D=np.where(mk,np.where(q<.30,.25,1.9),D)
        else:D=np.where(mk,1.1+1.2*sstep(.3,.6,tone+.4*(f2-.5)),D)
    D=np.where(idb==TSUBA,2.2,D)
    # skin: mostly bare paper with a breath of warm wash in the shadow
    sk=idb==SKIN
    if sk.any():
        t=tone+.10*(f1-.5);w1=sstep(.36,.44,t);w2=sstep(.52,.62,t+.06*(f2-.5))
        sd=np.where(sk,.085*w1+.20*w2,0);sd=sd+np.clip(sd-blur(sd,2.5*S+.6),0,1)*.8
        # hair
        hw=np.zeros((h,w),np.float32)
        ey=sam.eye;hs=sam.hs;q0=(rb[...,0]-ey[0])/hs;q1=(rb[...,1]-ey[1])/hs;q2=(rb[...,2]-ey[2])/hs
        hd=sk&(rb[...,2]>sam.H.h('head')[2]-.05*hs)
        kn=(sam.knot-ey)/hs
        if hd.any():
            hl=np.array([[-.22,-.10],[-.16,-.088],[-.125,-.066],[-.107,-.032],[-.102,.012],[-.072,.015],[-.067,-.010],[-.055,-.002],[-.047,.036],[-.030,.062],[.0,.079+.012*old],[.03,.09]])
            hf=q2-np.interp(q0,hl[:,0],hl[:,1]);hf=np.where(~hd,-1,hf)
            # comb direction converges on the knot
            r_=np.sqrt((q0-kn[0])**2+(q1-kn[1])**2+(q2-kn[2])**2);th=np.arctan2(q1-kn[1],-(q2-kn[2])+.35*(q0-kn[0]));hb=.6*samp(BRI,(th*190).astype(np.float32),(r_*260).astype(np.float32))+.4*samp(BRC,(th*110).astype(np.float32),(r_*400).astype(np.float32))
            hm=sstep(-.004,.006,hf+.020*(hb-.5));gl=np.exp(-((lam-.18)/.12)**2)
            dk=(1.35+1.2*sstep(.15,.5,tone))*sstep(-.10,.14,hb-(.12+.55*gl))
            lt=.10+.55*sstep(.52,.70,hb+.35*(tone-.35))
            hv=dk*(1-sstep(.15,.9,old))+lt*sstep(.15,.9,old)*1.05
            hw=np.where(hd,hm*hv,0);sd=sd*(1-hm)
        nc=(n@C['R'].T).astype(np.float32);nc=np.where(sk[...,None],nc,0);bs=blur(nc,.7*S1+.3)
        gx_=cv2.Sobel(bs,cv2.CV_32F,1,0,ksize=3);gy_=cv2.Sobel(bs,cv2.CV_32F,0,1,ksize=3);eg=np.sqrt((gx_**2+gy_**2).sum(-1))/8*S1
        inn=cv2.erode(sk.astype(np.uint8),np.ones((3,3),np.uint8))>0;cv=np.clip(cav(2.6*S1+.6)/.004/S1**0,-1,1)
        cr=sstep(.13,.34,eg)*sstep(-.25,.35,cv)*inn*(hw<.3);sd=np.maximum(sd,cr*1.25*(.6+.8*f1))
        D=np.where(sk,sd*.8+hw,D);Tn+=(np.where(sk,.30*(.35+.40*near_+.9*w1+.6*w2)*(1-np.clip(hw*3,0,1)),0)[...,None]*PIG['skin']).astype(np.float32)
    # ---- reserve lines + contours ------------------------------------------------
    st=np.zeros((h,w),np.float32);res=np.zeros((h,w),np.float32)
    zv=np.where(m,z,zc+3.).astype(np.float32)
    def zat(p):
        x=np.clip(np.round(p[...,0]).astype(int),0,w-1);y=np.clip(np.round(p[...,1]).astype(int),0,h-1);return zv[y,x]
    fam={SKIN:'skin',TOR:sty['torso'],SLL:sty['sleeve'],SLR:sty['sleeve'],HKL:sty['hakama'],HKR:sty['hakama'],BELT:'belt'}
    lx,ly=(C['R']@np.zeros(3))[:2];ld=np.array([light[0],-light[2]]);ld=ld/np.linalg.norm(ld)
    for pid in(HKL,HKR,TOR,SLL,SLR,SKIN,BELT):
        mk=(idb==pid)
        if mk.sum()<30:continue
        ys,xs=np.where(mk);a0,a1,b0,b1=max(0,ys.min()-6),min(h,ys.max()+7),max(0,xs.min()-6),min(w,xs.max()+7)
        g=blur(mk[a0:a1,b0:b1].astype(np.float32),(2.2 if pid!=SKIN else .8)*S1+.3)
        cs,_=cv2.findContours((g>.5).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
        for c in cs:
            c=c[:,0].astype(np.float32)+[b0,a0]
            if len(c)<14*S1+8:continue
            sg=(2.4 if pid!=SKIN else 1.1)*S1+.4;kr=int(sg*3)+1;kk=np.exp(-.5*(np.arange(-kr,kr+1)/sg)**2);kk/=kk.sum()
            cp_=np.pad(c,((kr,kr),(0,0)),mode='wrap') if len(c)>kr else None
            if cp_ is None:continue
            cs_=np.stack([np.convolve(cp_[:,i],kk,'valid') for i in(0,1)],1)
            tg=np.roll(cs_,-3,0)-np.roll(cs_,3,0);tl=np.linalg.norm(tg,axis=1,keepdims=True)+1e-6;nr=np.stack([tg[:,1],-tg[:,0]],1)/tl
            # make the normal point outward
            o=np.array([mk[int(np.clip(y,0,h-1)),int(np.clip(x,0,w-1))] for x,y in(cs_+nr*3)[::4]]).mean()
            if o>.5:nr=-nr
            zi=zat(cs_-nr*2.5);zo=zat(cs_+nr*2.5);jump=zo-zi
            front=jump>(.018 if pid!=SKIN else .010)
            shade_=nr@(-ld)                               # + = shadow side
            q=(cs_-[ax,ay])/S
            nz1=samp(FBM,(q[:,0]*3.1+seed*11+pid*53).astype(np.float32),(q[:,1]*3.1).astype(np.float32));nz2=samp(FBM,(q[:,0]*7.+pid*91).astype(np.float32),(q[:,1]*7.+99).astype(np.float32))
            f_=fam[pid];base={'dark':1.25,'grey':1.35,'pale':1.45,'skin':.85,'belt':1.}[f_]*S1
            wd=base*np.clip(.72+.70*shade_+1.2*(nz1-.5),.10 if f_!='skin' else .5,2.3)
            brk=nz2<(.15 if f_!='skin' else .0)
            keep=front&~brk&(wd>.22)
            if pid in(SLL,SLR):
                pi=np.clip(np.round(cs_-nr*2.5).astype(int),0,[w-1,h-1]);sm=(v[pi[:,1],pi[:,0]]<.24)&(jump<.14);keep&=~sm
            elif pid==TOR:
                pi=np.clip(np.round(cs_+nr*3).astype(int),0,[w-1,h-1]);ii=idb[pi[:,1],pi[:,0]];sm=((ii==SLL)|(ii==SLR))&(v[pi[:,1],pi[:,0]]<.24);keep&=~sm
            else:sm=np.zeros(len(cs_),bool)
            # corners split the contour into separate strokes
            hd_=np.unwrap(np.arctan2(tg[:,1],tg[:,0]));cu=np.abs(np.roll(hd_,-4)-np.roll(hd_,4));keep&=~((cu>1.25)&(cu<5))
            step=max(2,int(2*S1))
            for i,j in _runs(keep):
                if j-i<9*S1:continue
                p=cs_[i:j:step];n_=len(p)
                if n_<3:continue
                e=np.minimum(np.arange(n_),n_-1-np.arange(n_))*step/(12*S1);tp=np.clip(e+.12,0,1)
                stroke(st,p,wd[i:j:step][:n_]*tp,{'dark':2.1,'grey':1.9,'pale':1.85,'skin':1.7,'belt':2}[f_],np.clip(.18+.55*(nz2[i:j:step][:n_]-.4)-.25*shade_[i:j:step][:n_],0,.7),seed+pid*1.3+i*.01)
            # reserve: a thin unpainted seam where one dark shape crosses another
            fr=front&(nz1>.30)&~sm
            if f_ in('dark','grey','belt'):
                for i,j in _runs(fr):
                    if j-i<8:continue
                    p=(cs_+nr*(1.6*S1))[i:j:step]
                    if len(p)>2:stroke(res,p,(.9*S1+.3)*np.clip(.6+1.2*(nz1[i:j:step][:len(p)]-.3),.3,1.4),1.,.15,seed+pid)
    D=D*(1-.85*np.clip(res,0,1)*mf)
    # ---- strokes tied to the cloth ------------------------------------------------
    def tied(P3,w3,kd,dry,sd,tol=.03,buf=None,mn=.45):
        p=proj(C,P3)-off;vis=p[:,2]<zat(p)+tol;vis&=(p[:,0]>-30)&(p[:,0]<w+30)&(p[:,1]>-30)&(p[:,1]<h+30)
        dry=np.broadcast_to(np.asarray(dry,float),len(p));wp=np.maximum(np.broadcast_to(w3,len(p))*ppm*S**-.25,0)
        for i,j in _runs(vis):
            if j-i<2:continue
            q=wp[i:j].copy()
            if i>0:q[0]*=.3
            if j<len(p):q[-1]*=.3
            stroke(st if buf is None else buf,p[i:j,:2],np.maximum(q,mn*(q>0)*np.minimum(1,q*3)),kd,dry[i:j],sd,soft=.9)
    rg=np.random.default_rng(77)
    g=sam.g
    for S_ in'lr':
        o,nu,nv,pid=g.parts['hak_'+S_];G=sn['X'][o:o+nu*nv].reshape(nv,nu,3).astype(float);f_=sty['hakama'];np_=7
        for q in range(np_):
            for sub in(0,1):
                uu=((q+.5*sub+.08)/np_)*nu;iu=int(uu)%nu;fr=uu-int(uu);a=rg.uniform(.02,.12) if sub==0 else rg.uniform(.25,.5);b=rg.uniform(.78,1.0) if sub==0 else rg.uniform(.7,.95);sd=rg.uniform(0,50);ln=np.linspace(a*(nv-1),b*(nv-1),14)
                j0=np.clip(ln.astype(int),0,nv-2);t=(ln-j0)[:,None];i1=(iu+1)%nu;col=lambda j:G[j,iu]*(1-fr)+G[j,i1]*fr;P3=col(j0)*(1-t)+col(j0+1)*t
                wt=(.0050 if sub==0 else .0032)*taper(14,.12,.75)
                if f_=='dark':  # on black cloth pleats are drawn as reserved light, dry
                    continue
                tied(P3,wt,1.75 if f_=='grey' else 1.35,np.linspace(.08,.62,14),sd)
        if f_=='dark':
            buf=np.zeros((h,w),np.float32)
            for q in range(np_):
                uu=((q+.08)/np_)*nu;iu=int(uu)%nu;P3=G[1:-3,iu];tied(P3,.0030*taper(len(P3),.1,.6),1.,np.linspace(.25,.75,len(P3)),q*3.1+pid,buf=buf)
            D=D*(1-.62*np.clip(buf,0,1))
        o,nu,nv,pid=g.parts['slv_'+S_];G=sn['X'][o:o+nu*nv].reshape(nv,nu,3).astype(float);f_=sty['sleeve']
        for (i0,j0_,i1_,j1_) in((3,2,1,14),(26,3,28,12),(8,1,5,9),(22,2,25,9),(12,4,8,17),(18,3,22,15),(6,9,2,18)):
            t=np.linspace(0,1,9);iu=i0+(i1_-i0)*t;jv=j0_+(j1_-j0_)*t;P3=np.array([G[int(b),int(a)%nu] for a,b in zip(np.round(iu),np.round(jv))])
            for _ in range(2):P3[1:-1]=(P3[:-2]+2*P3[1:-1]+P3[2:])/4
            sd=rg.uniform(0,50)
            if f_!='dark':tied(P3,.0036*taper(9,.1,.8),1.45,np.linspace(.05,.6,9),sd)
        # cuff opening
    # belt lines / knot
    R_,T_=sn['R'].astype(float),sn['T'].astype(float);B=g.belt(R_,T_).reshape(4,-1,3)
    F=[i%B.shape[1] for i in range(-13,14)]
    tied(B[1][F],.0028,1.7,.1,3,tol=.02);tied(B[2][F],.0022,1.6,.25,4,tol=.02)
    # collar edges
    k=sam.k;bi=sam.H.bi
    # ---- face ---------------------------------------------------------------------
    hb=bi['head'];pl=lambda x:T_[hb]+(x-sam.H.head[hb])@R_[hb].T
    fc=R_[hb][:,0]@C['R'][2]                                       # facing the camera?
    for p,wf,kd,dr,nm in sam.F:
        p3=pl(p);ey_=nm in('lid','iris','brow');tied(p3,wf*(1.5 if S<1.2 else 1.)*(1.25 if ey_ and abs(fc)<.35 else 1),kd,dr,len(nm)*3.1,tol=.012 if ey_ else .004+.004*(S<1),mn=.55 if ey_ else .35)
    # ---- hair strands & beard -------------------------------------------------------
    CX=sn['C'].astype(float)
    if sam.who=='B' and sam.age!='child':CX[:9]=CX[:9,:1]+(CX[:9]-CX[:9,:1])*.45;CX[:18]-=R_[hb][:,2]*(np.where(np.arange(18)<9,.007,.016)*sam.hs)[:,None,None]
    old_=sstep(.15,.9,old);zr=[]
    order=np.argsort(-np.linalg.norm(CX[:,5]-C['eye'],axis=1));hD=np.zeros((h,w),np.float32);hC=np.zeros((h,w),np.float32)
    for i in order:
        if i<9 and old_>.45 and sam.who=='B':continue
        p=proj(C,CX[i])-off;vis=p[:,2]<zat(p)+.06
        if vis.sum()<3:continue
        rs=_runs(vis);i0,i1=max(rs,key=lambda q:q[1]-q[0]);p=p[i0:i1]
        if len(p)<3:continue
        bd=sam.isbeard[i];w_=np.maximum(sam.Cw[i]*ppm*S**-.2*taper(len(p),.02 if not bd else .1,.75,.8),.25)
        if bd or old_>.45:
            stroke(hC,p[:,:2],w_*1.25,1.,.0,i*1.7)                         # white hair: reserved paper...
            stroke(hD,p[:,:2],np.maximum(w_*(.36 if i%3 else .5),.4*S1),(.55 if i%3 else 1.15)*(1 if bd else .85),.32,i*2.3)   # ...with a few grey hairs drawn in
        else:stroke(hD,p[:,:2],w_,sam.Ck[i]*(1-.45*old_),sam.Cd[i]+.35*old_,i*2.3)
    hc=np.clip(hC*1.3,0,1);D=D*(1-hc);Tn*=(1-hc)[...,None];st*=1-hc;cover=np.maximum(cover,hc);D=np.maximum(D,hD)
    if old_>.45 and hc.any():
        e=np.clip(hc-blur(hc,1.4*S1+.5),0,1);D=np.maximum(D,0)+blur(np.clip(blur(hc,2.2*S1)-hc,0,1),.6)*.16
    # tie at the knot
    # ---- blade ------------------------------------------------------------------------
    if sn.get('sword',1)==1:
        mid,bw,Rs=sam.blade(sn);bm=(idb==BLADE);D=np.where(bm,.03,D);st=np.where(blur(bm.astype(np.float32),.7)>.6,0,st)
        p=proj(C,mid)-off;vis=p[:,2]<zat(p)+np.where(np.arange(len(p))<3,.075,.03)
        ed=proj(C,mid+Rs[:,1]*bw[:,None])-off;sp=proj(C,mid-Rs[:,1]*bw[:,None])-off
        d=np.gradient(p[:,:2],axis=0);nn=np.stack([-d[:,1],d[:,0]],1);nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-6;hw_=np.maximum(np.abs(((ed-sp)[:,:2]*nn).sum(1))/2,1.0*S1);ss=np.sign(((sp-ed)[:,:2]*nn).sum(1).sum()) or 1
        tpb=np.linspace(1,.25,len(p));cut_=np.zeros((h,w),np.float32)
        for i,j in _runs(vis):
            if j-i<2:continue
            stroke(cut_,p[i:j,:2],hw_[i:j]*np.minimum(1,tpb[i:j]*1.4),1.,0,1)
        c_=np.clip(cut_*1.2,0,1);D*=1-c_;st*=1-c_;Tn*=(1-c_)[...,None];cover=np.maximum(cover,c_)
        for i,j in _runs(vis):
            if j-i<2:continue
            a=p[i:j,:2];nq=nn[i:j]*ss*(hw_[i:j]*np.minimum(1,tpb[i:j]*1.4))[:,None]
            stroke(st,a+nq,.95*S1*np.linspace(1.1,.75,j-i),2.1,.02,7.7);stroke(st,a-nq,.50*S1,1.5,.18,2.2)
            stroke(st,a+nq*.25,.32*S1,.55,.45,4.2)
    # ---- the hand of the painter -------------------------------------------------------
    n1=samp(FBM,gx*3.+11,gy*3.+70)-.5;n2=samp(FBM,gx*3.+500,gy*3.+370)-.5;n3=samp(FIN,gx*1.1,gy*1.1)-.5;am=3.4*S1**.5
    mp=(xx+(n1+.05*n3)*am,yy+(n2+.05*n3)*am)
    rm=lambda a:cv2.remap(a.astype(np.float32),mp[0].astype(np.float32),mp[1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    D=blur(rm(D).astype(np.float32),.72);D=D+.35*(D-blur(D,1.1));D=np.maximum(D,0);Tn=rm(Tn);cover=blur(rm(cover.astype(np.float32)).astype(np.float32),.7)
    D=np.maximum(D,st)+.25*np.minimum(D,st)
    if wet>0 and S<2.5:
        low=sstep(.45,1.,(yy-(ay-30*S))/(230*S)) if True else 0
        wt=np.clip(sstep(.62,.9,f1)*.9+low*.35*sstep(.4,.7,f1),0,1)*wet;D=bleed(D,.42,6.5*S1,wt,S1)
    out=Layers(H,W);out.D[y0:y1,x0:x1]=D*ink;out.T[y0:y1,x0:x1]=Tn;out.C[y0:y1,x0:x1]=cover;out.box=(x0,y0,x1,y1);out.S=S1;out.z=zc
    return out
def compose(layers,H,W,base=None):
    A=np.zeros((H,W,3),np.float32) if base is None else base
    for l in layers:
        if l is None:continue
        A=A*(1-.94*l.C[...,None])+l.D[...,None]*INK+l.T
    return A
