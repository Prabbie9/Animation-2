"""fast flat preview contact sheets: python3 prev.py out.png f0 f1 step [cols] [eye x y z  at x y z fov]"""
import sys;from figure import *;from dbg import shade,cam;from sim import TAKES,D;from PIL import Image,ImageDraw;import motion as M
out,f0,f1,st=sys.argv[1],*map(int,sys.argv[2:5]);cols=int(sys.argv[5]) if len(sys.argv)>5 else 6
cv=[float(x) for x in sys.argv[6:]] or [0,-6.4,1.2,0,0,1.05,29]
def takes(f):
    if f>=720:return['dawn_A','dawn_B','kid_A','kid_B']
    s='spring' if f<204 else 'summer' if f<387 else 'autumn' if f<570 else 'winter';return[s+'_A',s+'_B']
Z={};S={}
def snap(n,f):
    if n not in Z:Z[n]={k:v for k,v in np.load(f'{D}/{n}.npz').items()};t=TAKES[n];S[n]=Samurai(t[2],t[1],seed=3)
    i=f-int(Z[n]['f0']);d={k:Z[n][k][i] for k in('R','T','X','C','Rs','gp')};d['sword']=2 if n[:3]=='kid' else 1;return S[n],d
COL={SKIN:(225,190,165),TOR:(120,120,130),SLL:(135,135,145),SLR:(135,135,145),HKL:(170,170,180),HKR:(165,165,175),BELT:(60,60,60),BLADE:(200,60,40),TSUKA:(30,30,30),TSUBA:(30,30,30),SAYA:(50,40,40)}
ims=[];w=1920//cols;h=w*9//16
for f in range(f0,f1,st):
    ms=[]
    for n in takes(f):
        s,d=snap(n,f)
        for V,T,pid,*_ in s.meshes(d):
            c=np.array(COL[pid],float)
            if n.endswith('B') and pid in(TOR,SLL,SLR):c=np.array([235,235,225.])
            if n.endswith('B') and pid in(HKL,HKR):c=np.array([70,75,90.])
            ms.append((V,T,c))
    im=Image.fromarray(shade(ms,cam(cv[:3],cv[3:6],cv[6],w,h)));ImageDraw.Draw(im).text((4,2),str(f),fill='red');ims.append(im)
r=-(-len(ims)//cols);I=Image.new('RGB',(w*cols,h*r))
for i,im in enumerate(ims):I.paste(im,((i%cols)*w,i//cols*h))
I.save(out)
