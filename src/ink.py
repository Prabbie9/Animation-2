"""Ink-wash (sumi-e) image engine: paper, noise, bristle strokes, washes that pool and bleed."""
import numpy as np, numba as nb, cv2, os
cv2.setNumThreads(1)
CACHE=os.path.join(os.path.dirname(__file__),'..','out','cache');os.makedirs(CACHE,exist_ok=True)
def sstep(a,b,x):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def _spec(shape,beta,seed,ax=1.,ay=1.,lo=0):
    r=np.random.default_rng(seed);H,W=shape;fy=np.fft.fftfreq(H)[:,None]*ay*H;fx=np.fft.rfftfreq(W)[None]*ax*W
    f=np.sqrt(fx*fx+fy*fy);f[0,0]=1;amp=f**(-beta/2)
    if lo:amp=np.where(f<lo,0,amp)
    n=np.fft.irfft2(np.fft.rfft2(r.standard_normal(shape))*amp,s=shape)
    # equalise to 0..1
    o=np.argsort(np.argsort(n.ravel()));return (o/(o.size-1)).reshape(shape).astype(np.float32)
def _cached(name,f):
    p=f'{CACHE}/{name}.npy'
    if not os.path.exists(p):
        a=f();t=p+f'.{os.getpid()}.npy';np.save(t,a);os.replace(t,p)
    return np.load(p,mmap_mode='r')
FBM=np.array(_cached('fbm',lambda:_spec((1024,1024),2.6,1)))          # soft clouds
FIN=np.array(_cached('fin',lambda:_spec((1024,1024),1.3,2)))          # gritty
# bristles: columns = across the brush, rows = along it
BRI=np.array(_cached('bri',lambda:_spec((1024,1024),1.15,3,ax=1.,ay=22.)))
BRC=np.array(_cached('brc',lambda:_spec((1024,1024),1.7,4,ax=1.,ay=9.)))
@nb.njit(cache=True,fastmath=True)
def samp(tex,x,y):
    """bilinear, wrapping, x,y in texels (any shape arrays, flattened)"""
    H,W=tex.shape;o=np.empty(x.shape,np.float32);xf=x.ravel();yf=y.ravel();of=o.ravel()
    for i in range(xf.size):
        a=np.floor(xf[i]);b=np.floor(yf[i]);u=xf[i]-a;v=yf[i]-b;x0=int(a)%W;y0=int(b)%H;x1=(x0+1)%W;y1=(y0+1)%H
        of[i]=(tex[y0,x0]*(1-u)+tex[y0,x1]*u)*(1-v)+(tex[y1,x0]*(1-u)+tex[y1,x1]*u)*v
    return of.reshape(x.shape)
@nb.njit(cache=True,fastmath=True)
def s1(tex,x,y):
    H,W=tex.shape;a=np.floor(x);b=np.floor(y);u=x-a;v=y-b;x0=int(a)%W;y0=int(b)%H;x1=(x0+1)%W;y1=(y0+1)%H
    return (tex[y0,x0]*(1-u)+tex[y0,x1]*u)*(1-v)+(tex[y1,x0]*(1-u)+tex[y1,x1]*u)*v
def noise(tex,shape,scale,ox=0,oy=0):
    H,W=shape;y,x=np.mgrid[0:H,0:W].astype(np.float32);return samp(tex,x/scale+ox,y/scale+oy)
def blur(a,s):
    if s<=.3:return a
    if s>12:
        f=int(s//6);h,w=a.shape[:2];b=cv2.resize(a,(max(2,w//f),max(2,h//f)),interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(b,(0,0),s/f),(w,h),interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(a,(0,0),float(s))
@nb.njit(cache=True,fastmath=True)
def _stroke(D,px,py,pw,pd,pk,seed,BRI,BRC,FIN,nbr,soft):
    """polyline stroke; pw half width, pd dryness 0..1, pk ink density. D max-blended"""
    H,W=D.shape;n=len(px);S=np.zeros(n)
    for i in range(1,n):S[i]=S[i-1]+np.hypot(px[i]-px[i-1],py[i]-py[i-1])
    L=S[-1]
    if L<.5:return
    mw=pw.max()+2.5
    x0=max(0,int(px.min()-mw));x1=min(W-1,int(px.max()+mw));y0=max(0,int(py.min()-mw));y1=min(H-1,int(py.max()+mw))
    if x1<x0 or y1<y0:return
    B=np.full((y1-y0+1,x1-x0+1),1e9,np.float32);Q=np.zeros((y1-y0+1,x1-x0+1),np.float32)
    for i in range(n-1):
        ax,ay,bx,by=px[i],py[i],px[i+1],py[i+1];dx=bx-ax;dy=by-ay;l2=dx*dx+dy*dy+1e-9;l=np.sqrt(l2)
        m=max(pw[i],pw[i+1])+2.5
        for y in range(max(y0,int(min(ay,by)-m)),min(y1,int(max(ay,by)+m)+1)+1):
            for x in range(max(x0,int(min(ax,bx)-m)),min(x1,int(max(ax,bx)+m)+1)+1):
                t=((x-ax)*dx+(y-ay)*dy)/l2;t=min(1.,max(0.,t));ex=x-ax-dx*t;ey=y-ay-dy*t;d=ex*ex+ey*ey
                if d<B[y-y0,x-x0]:
                    sg=1. if (dx*(y-ay)-dy*(x-ax))>0 else -1.
                    B[y-y0,x-x0]=d;Q[y-y0,x-x0]=(i+t)*4+ (0 if sg>0 else 100000)
    for y in range(B.shape[0]):
        for x in range(B.shape[1]):
            if B[y,x]>1e8:continue
            d=np.sqrt(B[y,x]);q=Q[y,x];sg=1.
            if q>=100000:q-=100000;sg=-1.
            q/=4;i=min(n-2,int(q));t=q-i;w=pw[i]*(1-t)+pw[i+1]*t
            if d>w+1.5 or w<.12:continue
            s=S[i]*(1-t)+S[i+1]*t;dr=pd[i]*(1-t)+pd[i+1]*t;k=pk[i]*(1-t)+pk[i+1]*t
            c=sg*d/max(w,.5)   # -1..1 across
            b=.6*s1(BRI,c*nbr+seed*37.7,s*.16+seed*91.3)+.4*s1(BRC,c*nbr*.6+seed*17.7,s*.35+seed*11.3)
            e=.45*s1(FIN,s*.5+seed*5.1+sg*200,seed*7.7+sg*31.)+.75*s1(BRC,seed*7.7+sg*31.,s*.6+seed*5.1+sg*200)-.6    # ragged edge
            ed=min(1.,max(0.,(w*(1+e*.35)-d)/soft+.5))
            a=1.
            if dr>0.01:
                th=dr*1.12-.06+.10*abs(c);a=min(1.,max(0.,(b-th)/.13+.5))
            v=k*ed*a*(.82+.36*b)
            if w<1.:v*=w
            if v>D[y+y0,x+x0]:D[y+y0,x+x0]=v
def stroke(D,pts,w,k=1.8,dry=0.,seed=0.,nbr=None,soft=1.0,step=2.5):
    """pts (n,2); w half width array or scalar"""
    pts=np.asarray(pts,float);n=len(pts)
    if n<2:return
    f=lambda a:np.broadcast_to(np.asarray(a,float),(n,)).copy()
    w=f(w);k=f(k);d=f(dry)
    if n>2:
        s=np.r_[0,np.cumsum(np.hypot(*np.diff(pts,axis=0).T))];L=s[-1]
        m=int(max(4,min(400,L/step)));q=np.linspace(0,L,m)
        if L<.5:return
        # catmull via cubic hermite
        i=np.clip(np.searchsorted(s,q,'right')-1,0,n-2);h=np.maximum(s[i+1]-s[i],1e-6);t=(q-s[i])/h
        g=np.gradient(pts,axis=0)/np.maximum(np.gradient(s),1e-6)[:,None]
        P=((2*t**3-3*t**2+1)[:,None]*pts[i]+(t**3-2*t**2+t)[:,None]*h[:,None]*g[i]+(-2*t**3+3*t**2)[:,None]*pts[i+1]+(t**3-t**2)[:,None]*h[:,None]*g[i+1])
        w,k,d=np.interp(q,s,w),np.interp(q,s,k),np.interp(q,s,d);pts=P
    if nbr is None:nbr=max(4.,min(90.,w.max()*1.6))
    _stroke(D,pts[:,0].copy(),pts[:,1].copy(),w,d,k,float(seed),BRI,BRC,FIN,float(nbr),float(soft))
def taper(n,a=.15,b=.5,p=1.):
    t=np.linspace(0,1,n);return (np.clip(t/max(a,1e-3),0,1)**.7*np.clip((1-t)/max(b,1e-3),0,1)**p)
def wash(m,soft_n,edge=.55,wid=2.2,S=1.):
    """turn a soft region (0..1) into a wash that pools pigment at its rim"""
    e=np.clip(m-blur(m,wid*2.2*S),0,1)*2.2
    return m*(1+edge*(e*(.3+1.4*soft_n)-.25*blur(m,14*S)))
def bleed(D,amt,rad,wet,S=1.):
    """ink creeping into damp paper: a pale halo with its own crisp, feathered tide line"""
    H,W=D.shape;f=.65*noise(FIN,D.shape,2.2*S,11,2)+.35*noise(FBM,D.shape,.5*S,31,77);q=np.minimum(D,1.6)
    b=blur(q,rad*S);v=b/(b.max()+1e-6)*0+b
    t=v*(.55+.9*f)*(.35+1.3*wet)
    h=sstep(.10,.17,t);core=sstep(.05,.9,t)
    halo=h*(.10+.75*core)+.12*np.clip(h-blur(h,2.*S),0,1)*2
    return np.maximum(D,halo*amt*np.minimum(1,.25+wet))
def paper(H,W,seed=0):
    def mk():
        r=np.random.default_rng(5+seed);h,w=int(H),int(W)
        base=np.ones((h,w),np.float32)
        cl=_spec((h,w),3.0,21);gr=_spec((h,w),.55,22);md=_spec((h,w),1.9,23)
        fib=np.zeros((h,w),np.float32)
        for i in range(2600):
            x,y=r.uniform(0,w),r.uniform(0,h);a=r.uniform(0,np.pi*2);L=r.uniform(20,110)*(1 if r.random()<.85 else 2);n=8
            c=r.normal(0,.25);t=np.linspace(0,1,n);pts=np.stack([x+np.cumsum(np.cos(a+c*t*4))*L/n,y+np.cumsum(np.sin(a+c*t*4))*L/n],1)
            cv2.polylines(fib,[np.round(pts*8).astype(np.int32)],False,float(r.uniform(.25,1)),1,cv2.LINE_AA,3)
        fib=blur(fib,.6)
        lum=1-.035*(cl-.5)-.045*(gr-.5)-.028*(md-.5)-.028*fib
        y,x=np.mgrid[0:h,0:w];vg=((x/w-.5)**2*1.1+(y/h-.5)**2*1.3);lum*=1-.13*vg
        warm=np.array([.962,.938,.888]);col=lum[...,None]**np.array([1.,1.08,1.28])*warm
        return np.concatenate([col,gr[...,None]],-1).astype(np.float32)
    p=np.array(_cached(f'paper_{H}_{W}',mk));return p[...,:3],p[...,3]
# absorbance of pigments (RGB)
INK=np.array([1.0,.985,.93],np.float32)
PIG=dict(ink=INK,cool=np.array([1.08,1.0,.88],np.float32),
 spring=np.array([.10,.62,.42],np.float32),summer=np.array([1.15,.46,.62],np.float32),
 autumn=np.array([.16,1.25,1.35],np.float32),winter=np.array([1.0,.55,.16],np.float32),
 skin=np.array([.10,.24,.38],np.float32),gold=np.array([.08,.32,.95],np.float32))
def finish(A,pap,grain):
    """A: HxWx3 absorbance -> 8bit image"""
    g=grain[...,None];t=np.clip(A,0,None);t=t*(1+(g-.5)*(.55*np.exp(-t*1.1)+.06))
    o=pap*np.exp(-t);o=o+np.array([.020,.019,.022],np.float32)*(1-np.exp(-t)) # ink is never pure black
    return (np.clip(o,0,1)*255+.5).astype(np.uint8)
