import sys,time;from painter import *;from PIL import Image;from t_poses import poses
out=sys.argv[1];jobs=[j.split(':') for j in sys.argv[2].split(',')];fov=float(sys.argv[3]) if len(sys.argv)>3 else 26
W,H=1920,1080;pap,gr=paper(H,W);n=len(jobs);Ls=[]
for i,(who,age,ps,ang) in enumerate(jobs):
    s=Samurai(age,who);v=poses[ps]
    yaw=np.pi if who=='B' else 0
    t=time.time();sn=s.step(v,wind=(1.6,.5,0),settle=60,root=(0,0,yaw))
    for q in range(6):sn=s.step(v,wind=(1.6,.5,0),root=(0,0,yaw))
    if age=='child':sn['sword']=2
    a=float(ang)*np.pi/180;d=5.2;sx=(i-(n-1)/2)*(3.4/n*1.0)*fov/26
    # place the camera so that figure i sits in column i
    C=cam((d*np.sin(a),-d*np.cos(a),1.25),(0,0,.98),fov,W,H) if len(sys.argv)<=4 else cam((d*np.sin(a)+sn['T'][s.H.bi['head']][0],-d*np.cos(a),sn['T'][s.H.bi['head']][2]+.05),sn['T'][s.H.bi['head']]+[0,0,.02],fov,W,H);C['cx']=W/2+C['k']/d*sx
    t1=time.time();l=paint(s,sn,C)
    print(who,age,ps,round(t1-t,2),round(time.time()-t1,2));Ls.append(l)
Image.fromarray(finish(compose(Ls,H,W),pap,gr)).save(out)
