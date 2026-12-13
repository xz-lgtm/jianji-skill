import cv2, numpy as np, sys
sys.argv=['x']; exec(open('shadowfit.py').read().split("if __name__")[0])
from PIL import Image, ImageDraw, ImageFont
FD='/home/claude/fonts/'
AA,FZ,SM=FD+'AaYanSong.ttf',FD+'FZFengYaSong-B.ttf',FD+'SmileySans-Oblique.ttf'
def sw(m):
    m=m.astype(np.uint8)
    cs,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    per=sum(cv2.arcLength(c,True) for c in cs); return 2*m.sum()/max(per,1)
def render(text,font,h):
    f=ImageFont.truetype(font,200); im=Image.new('L',(260*len(text)+200,500),0); d=ImageDraw.Draw(im); d.text((50,100),text,font=f,fill=255)
    a=np.array(im)>128; ys,xs=np.where(a); a=a[ys.min():ys.max()+1,xs.min():xs.max()+1]
    s=h/a.shape[0]; return cv2.resize(a.astype(np.uint8)*255,(int(a.shape[1]*s),h),interpolation=cv2.INTER_AREA)>127
items=[('title','留学的本质并非镀金',AA,(120,250,100,990)),('sub','现在网上就在骂留学生',AA,None),
('cover_big','留',AA,(280,660,30,290)),('cover_lines','而是阶层重铸',AA,(1305,1480,120,960)),
('big_red','留学生',FZ,None),('gold','是离留学',FZ,None),('emph','来刷他们的虚拟存在感',AA,(1390,1520,120,960)),
('chapter2','留学家庭',FZ,None),('popword','最稳',FZ,(1040,1220,140,400)),('number','都不到',AA,(1100,1290,560,880)),
('typew','本质上其实就是家庭阶层的分水岭',SM,(1310,1420,90,990))]
for name,text,font,reg in items:
    t,(y0,y1,x0,x1),cols,tol=SPECS[name]
    if reg: y0,y1,x0,x1=reg
    c=grab(t)[y0:y1,x0:x1]; G=clean(near(c,cols,tol))
    ys,xs=np.where(G); G=G[ys.min():ys.max()+1,xs.min():xs.max()+1]
    r=render(text,font,G.shape[0])
    print(f'{name:12s} h={G.shape[0]:4d} ref_w={G.shape[1]:4d} my_w={r.shape[1]:4d}  stroke ref={sw(G):5.2f} mine={sw(r):5.2f} ratio={sw(G)/sw(r):.2f}')
