import cv2, numpy as np, sys, json
# usage: strip.py video specs.json ; spec: [name,a,b,[y0,y1,x0,x1],scale,step,cols]
vid=sys.argv[1]; specs=json.load(open(sys.argv[2])); outdir=sys.argv[3]
need={}
for s in specs:
    name,a,b,crop,scale,step,cols=s
    for i in range(int(round(a*30)),int(round(b*30)),step): need.setdefault(i,[]).append(name)
cap=cv2.VideoCapture(vid); F={}; i=0
mx=max(need)
while i<=mx:
    ok,f=cap.read()
    if not ok: break
    if i in need: F[i]=f
    i+=1
for s in specs:
    name,a,b,(y0,y1,x0,x1),scale,step,cols=s
    ims=[]
    for i in range(int(round(a*30)),int(round(b*30)),step):
        im=cv2.resize(F[i][y0:y1,x0:x1],None,fx=scale,fy=scale).copy()
        cv2.putText(im,f"{i/30:.2f}",(3,15),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,255),1); ims.append(im)
    rows=[np.hstack(ims[k:k+cols]+[np.zeros_like(ims[0])]*(cols-len(ims[k:k+cols]))) for k in range(0,len(ims),cols)]
    cv2.imwrite(f'{outdir}/{name}.jpg',np.vstack(rows))
