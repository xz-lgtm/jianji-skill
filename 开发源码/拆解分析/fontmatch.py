import cv2, numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
def render(text, fontpath, idx, size=200):
    f=ImageFont.truetype(fontpath,size,index=idx)
    bb=f.getbbox(text)
    im=Image.new('L',(bb[2]-bb[0]+20,bb[3]-bb[1]+20),0)
    ImageDraw.Draw(im).text((10-bb[0],10-bb[1]),text,font=f,fill=255)
    a=np.array(im)>127
    ys,xs=np.where(a); return a[ys.min():ys.max()+1,xs.min():xs.max()+1]
def iou(mask, glyph):
    h,w=mask.shape
    g=cv2.resize(glyph.astype(np.uint8)*255,(w,h),interpolation=cv2.INTER_AREA)>127
    best=0
    for dy in (-2,-1,0,1,2):
        for dx in (-2,-1,0,1,2):
            gg=np.roll(np.roll(g,dy,0),dx,1)
            i=(gg&mask).sum(); u=(gg|mask).sum(); best=max(best,i/u)
    return best
