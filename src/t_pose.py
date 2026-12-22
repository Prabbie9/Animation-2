import sys,time;from pose import *;from dbg import *;from PIL import Image
H=Human(mus={'average':.5,'max':.5});r=Rig(H);T=H.tris()
poses={'chudan':P(),'jodan':P(fl=(.22,.12,5,0,0),fr=(-.25,-.1,-40,0,0),grip=(.12,0,1.62),sd=(0,125),pel=(0,0,.84)),
'lunge':P(pel=(.25,0,.68),cr=(0,18,0),hr=(0,5,0),fl=(-.5,.12,20,0,35),fr=(.6,-.1,0,0,0),grip=(.75,0,.95),sd=(0,-5)),
'hasso':P(grip=(.12,-.17,1.36),sd=(0,82),fl=(.25,.12,0,0,0),fr=(-.2,-.12,-50,0,0),cr=(-15,3,0)),
'wide':P(pel=(0,0,.62),cr=(40,20,0),hr=(0,5,0),pr=(20,5,0),fl=(-.55,.1,60,0,0),fr=(.55,-.1,0,0,0),grip=(.35,-.45,.9),sd=(-60,-15))}
ims=[]
for n,v in poses.items():
    R,t=r.solve(v);V=r.skin(R,t);Rs,g=r.sw
    row=[]
    for eye in((.1,-4.2,1.2),(3.4,-2.4,1.3)):
        b=np.array([g-Rs[:,0]*.22,g+Rs[:,0]*.05,g+Rs[:,0]*.8]);w=Rs[:,1]*.015
        SV=np.concatenate([b-w,b+w]);ST=np.array([[0,1,3],[1,4,3],[1,2,4],[2,5,4]])
        row.append(shade([(V,T,(220,190,170)),(SV,ST,(40,40,60))],cam(eye,(.1,0,.95),28,480,540)))
    ims.append(np.concatenate(row,0))
Image.fromarray(np.concatenate(ims,1)).save(sys.argv[1])
