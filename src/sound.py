"""Synthesised soundtrack: wind, rain, thunder, steel, cloth, feet, one shakuhachi note. -> out/sound.wav"""
import numpy as np, wave, os, motion as M
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve
from sim import D as TD
SR=48000;N=SR*30;FR=900;r=np.random.default_rng(8);OUT=os.path.join(os.path.dirname(__file__),'..','out')
t=np.arange(N)/SR;f=t*30
def env(pts):x=np.array(pts,float);return np.interp(f,x[:,0],x[:,1])
def bp(x,a,b,o=2):return sosfilt(butter(o,[a,b],'band',fs=SR,output='sos'),x)
def lp(x,a,o=2):return sosfilt(butter(o,a,'low',fs=SR,output='sos'),x)
def hp(x,a,o=2):return sosfilt(butter(o,a,'high',fs=SR,output='sos'),x)
def pink(n):
    X=np.fft.rfft(r.standard_normal(n));k=np.arange(len(X));k[0]=1;y=np.fft.irfft(X/np.sqrt(k),n);return y/y.std()
def slow(p,lo=0,hi=1):
    n=int(30/p)+3;return np.interp(t,np.arange(n)*p,r.uniform(lo,hi,n))
dry=np.zeros((N,2));wet=np.zeros((N,2))
def add(x,at,pan=0.,g=1.,rv=.3):
    i=int(at*SR);
    if i<0:x=x[-i:];i=0
    x=x[:N-i]*g;L,R=np.cos((pan+1)*np.pi/4),np.sin((pan+1)*np.pi/4)
    for c,k in((0,L),(1,R)):dry[i:i+len(x),c]+=x*k;wet[i:i+len(x),c]+=x*k*rv
# the hush before each strike
hush=env([(0,1),(160,1),(180,.06),(200,.02),(203,1),(344,1),(362,.34),(383,.22),(386,1),(488,1),(504,.12),(520,.06),(523,1),(900,1)])
# ---- wind
g=env([(0,0),(20,.55),(150,.6),(204,.6),(212,1.15),(330,1.2),(392,.95),(412,.62),(540,.55),(575,.34),(640,.30),(712,.26),(745,.42),(850,.42),(886,.2),(899,0)])*hush
for c in(0,1):
    x=pink(N);s=slow(1.7);s=np.convolve(s,np.ones(4800)/4800,'same');lo=bp(x,90,340);mid=bp(x,320,900);hi=bp(x,1100,3200)
    w=lo*.9+mid*(.15+.85*s)+hi*.35*s**2;dry[:,c]+=w*g*(.35+.75*s)*.060;wet[:,c]+=mid*s*g*.012
# ---- rain
g=env([(0,0),(204,0),(210,.9),(262,1.),(272,.8),(306,1.05),(345,1.),(385,.9),(394,.75),(412,0),(900,0)])*(.35+.65*hush)
for c in(0,1):
    x=r.standard_normal(N);dry[:,c]+=(hp(x,2400)*.020+bp(x,500,1700)*.013)*g*(.8+.3*slow(.6))
n=2600;at=np.sort(r.uniform(6.8,13.7,n))
for a in at:
    m=int(SR*r.uniform(.003,.012));q=np.exp(-np.arange(m)/(m*.22))*np.sin(2*np.pi*r.uniform(1800,6500)*np.arange(m)/SR);i=int(a*SR);k=r.uniform(.004,.028)*g[i];p=r.uniform(0,1);dry[i:i+m,0]+=q*k*p;dry[i:i+m,1]+=q*k*(1-p)
# ---- thunder
for fr,k,d in((210,.62,3.2),(357,.40,3.8)):
    m=int(d*SR);u=np.arange(m)/SR;x=lp(r.standard_normal(m),95,3)*9+lp(r.standard_normal(m),260,2)*np.exp(-u*3)*2.2;e=np.minimum(1,u/.05)*np.exp(-u*1.25)*(.6+.55*np.interp(u,np.arange(0,d+.3,.17),r.uniform(0,1,len(np.arange(0,d+.3,.17)))));add(x*e,fr/30,.0,k*.33,.35)
# ---- steel
def steel(k,pitch,dec,seed):
    q=np.random.default_rng(seed);m=int(SR*min(5,dec*3.6));u=np.arange(m)/SR;y=np.zeros(m)
    for i,(h,a) in enumerate(((1,.75),(1.483,.62),(2.236,1.),(2.93,.55),(3.71,.65),(4.86,.38),(6.17,.25),(7.4,.13))):
        fr=pitch*h*q.uniform(.985,1.015)
        for det in(0,q.uniform(1.2,4.5)):y+=.5*a*np.sin(2*np.pi*(fr+det)*u+q.uniform(0,6))*np.exp(-u/(dec*q.uniform(.7,1.2)/(1+.42*i)))
    cl=hp(q.standard_normal(m),2600)*np.exp(-u/.006)*2.+bp(q.standard_normal(m),700,2600)*np.exp(-u/.016)*1.5+np.sin(2*np.pi*165*u)*np.exp(-u/.035)*1.4
    return (y*np.minimum(1,u/.0008)+cl)*k*.16
P={204:(1.,1180,1.35),226:(.75,1420,.45),239:(.7,1290,.42),251:(.8,1540,.5),262:(.75,1360,.45),271:(.8,1105,.7),321:(.75,1480,.45),330:(.85,1250,.55),387:(1.1,1130,1.5),524:(.85,990,2.1)}
for c,p,s in M.CL:
    k,pi_,de=P[c];add(steel(k,pi_,de,c),c/30-.004,float(np.clip(p[0]*.3,-.4,.4)),1.,.55 if s>=1 or c==524 else .32)
# blade lock: steel grinding on steel
m=int((306-272)/30*SR);u=np.arange(m)/SR;x=bp(r.standard_normal(m),2300,3100,2)+.8*bp(r.standard_normal(m),4100,5000,2);am=np.abs(np.interp(u,np.arange(0,2,.045),r.uniform(0,1,len(np.arange(0,2,.045)))))**2*np.minimum(1,u/.15)*np.minimum(1,(u[-1]-u)/.05);add(x*am*(.6+.7*u),272/30,0,.13,.4)
u=np.arange(int(.35*SR))/SR;add(bp(r.standard_normal(len(u)),2600,5200)*np.sin(np.pi*u/.35)**2,304/30,0,.20,.4)
# the petal on the edge: the faintest thread of sound
u=np.arange(int(1.4*SR))/SR;add((np.sin(2*np.pi*3520*u)+.5*np.sin(2*np.pi*5287*u))*np.exp(-u/.33)*np.minimum(1,u/.004),172/30,.1,.020,.9)
# old blades parting / leaf settling
u=np.arange(int(1.3*SR))/SR;add(bp(r.standard_normal(len(u)),2700,4300)*np.sin(np.pi*u/1.3)**2*(.5+.5*np.sin(u*37)**2),596/30,0,.030,.6)
u=np.arange(int(.5*SR))/SR;add(np.sin(2*np.pi*1980*u)*np.exp(-u/.16)*np.minimum(1,u/.004),554/30,-.05,.018,.9)
# ---- swings: air cut by the blade, straight from the choreography
for who,pan in(('A',-.25),('B',.25)):
    q=np.arange(0,714,.25);tip=[]
    for a in q:
        v=M.duel(who,a,'prime' if 204<=a<387 else 'young');Rs=M.sword_frame(v[M.SL['sd']],0);tip.append(v[M.SL['grip']]+Rs[:,0]*.75)
    sp=np.r_[0,np.linalg.norm(np.diff(tip,axis=0),axis=1)]*120;sp=np.convolve(sp,np.ones(5)/5,'same');s=np.interp(f,q,sp)
    s=np.convolve(s,np.ones(700)/700,'same');x=r.standard_normal(N);a=np.clip((s-4.5)/20,0,1.2)**1.7
    b1=bp(x,260,700)*np.exp(-((s-7)/6)**2);b2=bp(x,600,1500)*np.exp(-((s-15)/8)**2);b3=bp(x,1300,3400)*np.clip((s-14)/14,0,1);w=(b1*1.2+b2*1.1+b3*.8)*a*.55
    dry[:,0]+=w*(.62 if pan<0 else .4);dry[:,1]+=w*(.4 if pan<0 else .62);wet+=w[:,None]*.10
    # cloth
    c=bp(pink(N),350,2300)*np.clip((s-2)/16,0,1)*.035*(.5+slow(.09));dry[:,0]+=c;dry[:,1]+=c
# ---- feet landing on earth / wet ground / snow
import json
from human import _load
B=list(_load()['rig'])
for n,a0,a1 in(('spring',186,204),('summer',204,387),('autumn',387,558),('winter',590,714)):
    for w,pan in(('A',-.3),('B',.3)):
        z=np.load(f'{TD}/{n}_{w}.npz');f0=int(z['f0'])
        for S in'lr':
            p=z['T'][:,B.index('ball_'+S)];v=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1)]*30;mv=False;pk=0
            for i in range(len(v)):
                if v[i]>.9:mv=True;pk=max(pk,v[i])
                elif mv and v[i]<.35:
                    mv=False;fr=f0+i-1;k=min(1.,pk/7);pk=0
                    if not a0<=fr<a1:continue
                    m=int(.22*SR);u=np.arange(m)/SR
                    if n=='winter':y=bp(r.standard_normal(m),900,3800)*(r.random(m)<.25)*np.exp(-u/.05)*np.minimum(1,u/.02)*1.6+lp(r.standard_normal(m),300)*np.exp(-u/.04)*1.2;g_=.10
                    else:
                        y=np.sin(2*np.pi*(62*u+14*np.exp(-u/.02)*-.02))*np.exp(-u/.045)*1.3+lp(r.standard_normal(m),700)*np.exp(-u/.022)*2.2;g_=.16+.20*k
                        if n=='summer':y+=bp(r.standard_normal(m),1500,6000)*np.exp(-u/.05)*np.minimum(1,u/.012)*.55*k
                        if n=='autumn':y+=bp(r.standard_normal(m),2500,7000)*(r.random(m)<.12)*np.exp(-u/.06)*1.3
                    add(y,fr/30,pan,g_*.55,.16)
# ---- sticks picked up, small feet
for fr,pan in((795,-.3),(802,.25)):
    m=int(.10*SR);u=np.arange(m)/SR
    for d in(0,.07,.12):add((np.sin(2*np.pi*780*u)*.7+np.sin(2*np.pi*1330*u)*.5+np.sin(2*np.pi*2160*u)*.2)*np.exp(-u/.012),fr/30+d+r.uniform(0,.01),pan,.05*r.uniform(.4,1),.25)
for fr,pan in((818,-.3),(823,-.28),(826,.25),(831,.27)):
    m=int(.15*SR);u=np.arange(m)/SR;add(lp(r.standard_normal(m),600)*np.exp(-u/.02)*2.,fr/30,pan,.045,.15)
# ---- one shakuhachi note: it opens the story, and the same note returns at the end
def flute(d,vib0=.9,g=1.):
    m=int(d*SR);u=np.arange(m)/SR;F=293.66
    cents=-95*np.exp(-u/.09)-14*np.exp(-((u-.42)/.12)**2)+np.where(u>vib0,1,0)*np.minimum(1,(u-vib0)/1.1)*17*np.sin(2*np.pi*(4.5*u+.12*np.sin(u*2)))-60*np.clip((u-(d-.55))/.55,0,1)**2
    ph=2*np.pi*np.cumsum(F*2**(cents/1200))/SR;br=.5+.5*np.interp(u,np.arange(0,d+.2,.12),r.uniform(.3,1,len(np.arange(0,d+.2,.12))))
    e=np.minimum(1,u/.16)**1.3*np.interp(u,[0,.35,.7,d*.55,d-.9,d],[.7,1,.72,.95,.62,0])*(1+.13*np.sin(2*np.pi*4.5*u)*np.minimum(1,np.maximum(0,u-vib0)))
    y=np.sin(ph)*.9+np.sin(2*ph+.4)*(.34*e+.05)+np.sin(3*ph+1.)*(.16*e**2)+np.sin(4*ph)*.05*e**2+np.sin(5*ph+.3)*.03*e**2
    nz=r.standard_normal(m);air=bp(nz,F*.96*1,F*1.05,1)*1.6+bp(nz,F*1.9,F*2.15,1)*.7+bp(nz,1500,5200)*.10;ch=bp(r.standard_normal(m),500,3500)*np.exp(-u/.05)*np.minimum(1,u/.01)*.40
    return ((y*.8+air*.16*br)*e+ch+bp(nz,1800,6000)*.02*e)*g
add(flute(4.0),17/30,-.12,.125,.8);add(flute(4.6),731/30,.10,.115,1.1)
# ---- room: open air with distant hills
m=int(3.2*SR);u=np.arange(m)/SR
for c in(0,1):
    ir=r.standard_normal(m)*np.exp(-u/.42)*np.minimum(1,u/.018);ir=lp(ir,4200);ir/=np.sqrt((ir**2).sum());dry[:,c]+=fftconvolve(wet[:,c],ir)[:N]*.62
x=hp(dry.T,28).T;x*=np.minimum(1,np.minimum(t/.3,(30-t)/.5))[:,None]
pk=np.abs(x).max();x=np.tanh(x/pk*1.55)/np.tanh(1.55)*.92
with wave.open(f'{OUT}/sound.wav','wb') as w:w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((x*32767).astype('<i2').tobytes())
rm=lambda a,b:20*np.log10(np.sqrt((x[int(a/30*SR):int(b/30*SR)]**2).mean())+1e-9)
print('peak in',pk);
for n,a,b in(('flute',40,140),('hush1',190,200),('clash1',204,212),('fight',214,270),('lock',274,304),('hold',360,376),('clash2',387,396),('autumn',420,480),('hush3',508,520),('clash3',524,534),('winter',600,700),('end',760,860)):print(f'{n:8s}{rm(a,b):7.1f} dB')
