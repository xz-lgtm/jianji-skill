import cv2, numpy as np, json
cap=cv2.VideoCapture('/home/claude/ref/ref.mp4')
red=lambda h:((h[...,0]<10)|(h[...,0]>165))
E=[
 ('留学生 in/out',[(1.27,1.53),(2.50,2.70)],(1150,1520,200,900),lambda f,h:(h[...,1]>110)&(h[...,2]>90)&red(h)),
 ('不值钱了 tag',[(1.70,2.00)],(1240,1430,380,720),lambda f,h:(h[...,1]<35)&(h[...,2]>215)),
 ('是离留学 gold',[(5.80,6.40),(6.43,6.63)],(1050,1600,100,1000),lambda f,h:(h[...,1]>120)&(h[...,2]>120)&(h[...,0]>12)&(h[...,0]<35)),
 ('最远的人 tag',[(6.43,6.66)],(1250,1430,330,760),lambda f,h:(h[...,1]<35)&(h[...,2]>215)),
 ('20%都不到',[(18.40,18.70)],(1090,1300,250,900),lambda f,h:(h[...,2]>190)&(h[...,1]>50)&(h[...,0]<20)),
 ('最稳',[(43.20,43.47)],(1030,1210,140,400),lambda f,h:(h[...,2]>200)&(h[...,1]>50)&(h[...,0]>18)&(h[...,0]<40)),
 ('最公平',[(43.97,44.27)],(990,1210,580,900),lambda f,h:(h[...,2]>200)&(h[...,1]>50)&(h[...,0]>18)&(h[...,0]<40)),
 ('普通家庭 in',[(39.17,39.53)],(0,760,40,1040),lambda f,h:(h[...,2]>=235)&(h[...,1]<40)),
 ('普通家庭 out',[(43.97,44.50)],(100,400,80,1000),lambda f,h:(h[...,2]>=150)&(h[...,1]<60)),
 ('留学家庭 in',[(47.50,47.93)],(0,760,40,1040),lambda f,h:(h[...,2]>=235)&(h[...,1]<40)),
]
def frames(a,b):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(round(a*30)))
    for i in range(int(round(a*30)),int(round(b*30))):
        ok,f=cap.read(); yield i,f
res={}
for name,ranges,(y0,y1,x0,x1),cond in E:
    print('==',name)
    for a,b in ranges:
        for i,f in frames(a,b):
            c=f[y0:y1,x0:x1]; h=cv2.cvtColor(c,cv2.COLOR_BGR2HSV); m=cond(c,h)
            m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
            n=int(m.sum())
            if n<30: print(f"  {i/30:6.2f} n={n}"); continue
            ys,xs=np.where(m)
            v=float(h[...,2][m].mean())
            print(f"  {i/30:6.2f} n={n:6d} x {xs.min()+x0:4d}-{xs.max()+x0:4d} y {ys.min()+y0:4d}-{ys.max()+y0:4d} cy {int(ys.mean())+y0:4d} meanV={v:5.1f}")
