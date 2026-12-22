import sys;from PIL import Image
o,c,*f=sys.argv[1:];c=int(c);r=-(-len(f)//c);w=1920//c;h=w*9//16;I=Image.new('RGB',(w*c,h*r))
for i,n in enumerate(f):I.paste(Image.open(n).convert('RGB').resize((w,h),3),((i%c)*w,i//c*h))
I.save(o)
