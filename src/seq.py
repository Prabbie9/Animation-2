"""contact sheet of rendered frames: seq.py out cols x0 y0 x1 y1 f..."""
import sys,os,time;from PIL import Image,ImageDraw
o,c,*b=sys.argv[1:7];c=int(c);b=list(map(int,b));fs=[int(x) for x in sys.argv[7:]];w=1920//c;h=int(w*(b[3]-b[1])/(b[2]-b[0]));r=-(-len(fs)//c);I=Image.new('RGB',(w*c,h*r))
for f in fs:
    while not(os.path.exists(q:=f'/home/user/Animation-2/out/frames/{f:04d}.png') and time.time()-os.path.getmtime(q)>1):time.sleep(1)
for i,f in enumerate(fs):
    im=Image.open(f'/home/user/Animation-2/out/frames/{f:04d}.png').crop(b).resize((w,h),3);ImageDraw.Draw(im).text((3,3),str(f),fill='red');I.paste(im,((i%c)*w,i//c*h))
I.save(o)
