import sys,time;from pose import *;from dbg import *;from cloth import *;from PIL import Image
from t_poses import poses
H=Human(mus={'average':.5,'max':.5});r=Rig(H);BT=H.tris()
ims=[];pal={'hak_l':(90,95,120),'hak_r':(80,85,110),'slv_l':(150,150,160),'slv_r':(150,150,160)}
sel=sys.argv[2].split(',') if len(sys.argv)>2 else list(poses)
for n in sel:
    v=poses[n];g=Garb(r);R,t=r.solve(v);t0=time.time();g.settle(R,t,60);print(n,time.time()-t0)
    V=r.skin(R,t);Rs,gp=r.sw
    row=[]
    for eye in((.1,-4.2,1.2),(3.4,-2.4,1.3)):
        b=np.array([gp-Rs[:,0]*.22,gp+Rs[:,0]*.05,gp+Rs[:,0]*.8]);w=Rs[:,1]*.015
        SV=np.concatenate([b-w,b+w]);ST=np.array([[0,1,3],[1,4,3],[1,2,4],[2,5,4]])
        M=[(V,BT,(220,190,170)),(SV,ST,(40,40,60)),(g.torso(R,t),g.torT,(170,170,180)),(g.belt(R,t),g.belT,(200,80,60))]
        for k_,(o,nu,nv,_) in g.parts.items():M.append((g.X[o:o+nu*nv],grid_tris(nu,nv),pal[k_]))
        row.append(shade(M,cam(eye,(.1,0,.95),28,480,540)))
    ims.append(np.concatenate(row,0))
Image.fromarray(np.concatenate(ims,1)).save(sys.argv[1])
