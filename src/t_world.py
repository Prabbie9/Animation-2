import sys,time;from world import *;from dbg import cam;from PIL import Image
pap,gr=paper(1080,1920);C=cam((0,-9.4,1.5),(0,0,1.62),29,1920,1080);s=sys.argv[2]
W_=get(s);t=time.time();A=np.zeros((1080,1920,3),np.float32)
for l in LAY:
    A=place(W_[l],C,1080,1920,A=A,sway=(1.,.0) if l=='leaf' else None)
print(time.time()-t);Image.fromarray(finish(A,pap,gr)).save(sys.argv[1])
