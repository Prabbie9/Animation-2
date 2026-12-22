"""frame-to-frame change: lists sudden pops that are not cuts or clashes"""
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
D='/home/user/Animation-2/out/frames/%04d.png'
def g(f):return cv2.resize(cv2.imread(D%f,cv2.IMREAD_REDUCED_GRAYSCALE_4),(240,135),interpolation=cv2.INTER_AREA).astype(np.float32)
def w(r):
    a=[g(f) for f in range(max(0,r[0]-1),r[1])];return [(max(1,r[0])+i,np.abs(y-x).mean(),np.sort(np.abs(y-x).ravel())[-150:].mean()) for i,(x,y) in enumerate(zip(a,a[1:]))]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:o=sum(ex.map(w,[(i,min(900,i+75)) for i in range(0,900,75)]),[])
    f=np.array([q[0] for q in o]);m=np.array([q[1] for q in o]);p=np.array([q[2] for q in o])
    med=np.array([np.median(p[max(0,i-9):i+10]) for i in range(len(p))]);mm=np.array([np.median(m[max(0,i-9):i+10]) for i in range(len(m))])
    print(len(f),'pairs');[print(int(a),f'mean {b:.2f} (x{b/(c+.05):.1f}) peak {d:.0f} (x{d/(e+1):.1f})') for a,b,c,d,e in zip(f,m,mm,p,med) if b/(c+.05)>2.2 or d/(e+1)>2]
