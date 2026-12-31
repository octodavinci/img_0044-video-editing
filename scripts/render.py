import sys,cv2,numpy as np
sys.path.insert(0,'scripts')
from tl import *
from PIL import Image,ImageDraw,ImageFont
cv2.setNumThreads(1)
W,H=1080,1920;S=1.5
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
KEY={2.55:(389,674),2.87:(395,674),3.03:(408,651),3.12:(424,632),3.2:(428,593),3.37:(444,564),3.62:(457,545),3.87:(454,528),4.2:(418,567),4.28:(398,632),4.37:(437,642),4.45:(467,567),4.53:(535,441),4.62:(567,386),4.7:(577,363),4.78:(590,360),4.87:(603,369),4.95:(606,402),5.03:(615,421),5.12:(622,437),5.37:(560,632)}
K=np.array([[k,*v] for k,v in KEY.items()])
def flame(s): return np.interp(s,K[:,0],K[:,1])*S,np.interp(s,K[:,0],K[:,2])*S
def smooth(x,a=0,b=1):
    u=np.clip((x-a)/(b-a),0,1);return u*u*(3-2*u)
def blur(x,s):  # cheap wide blur
    k=max(1,int(s/3));y=cv2.resize(x,(W//k,H//k),interpolation=cv2.INTER_AREA);return cv2.resize(cv2.GaussianBlur(y,(0,0),s/k),(W,H),interpolation=cv2.INTER_LINEAR)
def layer(txt,size,cy,track=0,scale=1):
    im=Image.new('L',(W,H));d=ImageDraw.Draw(im);f=ImageFont.truetype('Anton.ttf',int(size*scale))
    ws=[d.textlength(c,font=f)+track for c in txt];x=(W-sum(ws)+track)/2
    for c,w in zip(txt,ws): d.text((x,cy),c,font=f,fill=255,anchor='lm');x+=w
    return np.asarray(im,np.float32)/255
VIG=1-.42*smooth(np.hypot((xx-W/2)/W,(yy-H/2)/H),.38,.85)
def load(d,i): return cv2.imread(f'{d}/{i:04d}.png').astype(np.float32)/255
def signmask(im):
    b,g,r=im[...,0],im[...,1],im[...,2]
    m=smooth(r-b*.9,.16,.34)*smooth(r,.32,.5)
    m[:300*3//2]=0;m[700*3//2:]=0
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((13,13)))
    return cv2.GaussianBlur(m,(0,0),1.2)
IGN=(298,307,317)              # 2 . 0 . 2 ignite on the beat (12.4 12.8 13.2)
XB=[(0,213),(213,370),(370,522),(522,720)]
CX=[137,290,445,595]
AMB=np.array([1.25,.9,.72],np.float32)
def bursts():
    r=np.random.default_rng(27);B=[]
    # (frame, x, y, size, BGR)
    for f,x,y,R,c in((349,215,250,330,(.25,.72,1.0)),(353,880,215,350,(.55,.45,1.0)),(361,540,150,300,(1.0,.85,.55)),
                     (373,900,330,260,(.3,.8,1.0)),(382,170,190,340,(.95,.5,.85)),(394,640,190,360,(.35,.8,1.0)),(406,300,300,280,(1.0,.8,.5)),(412,900,170,300,(.4,.55,1.0))):
        n=130;an=r.uniform(0,2*np.pi,n);sp=R*np.sqrt(r.uniform(.12,1,n))
        B.append((f,x,y,np.cos(an)*sp,np.sin(an)*sp,r.uniform(.7,1.25,n),np.array(c,np.float32),r.uniform(0,6,n)))
    return B
BUR=bursts()
def fireworks(i):
    L=np.zeros((H,W,3),np.float32)
    pos=lambda v,q:v*(1-np.exp(-3.2*q))
    for f,x,y,vx,vy,life,c,ph in BUR:
        q=(i-f)/24
        if q<0 or q>1.75: continue
        if q<.13: cv2.circle(L,(x,y),int(30+200*q),tuple(float(v) for v in c*1.3),-1,cv2.LINE_AA)
        for k in range(len(vx)):
            br=max(0,1-q/(1.35*life[k]))
            if br<=0: continue
            if q>.7: br*=.55+.45*np.sin(i*2.3+ph[k])
            q0=max(0,q-.10)
            p1=(int(8*(x+pos(vx[k],q))),int(8*(y+pos(vy[k],q)+95*q*q)));p0=(int(8*(x+pos(vx[k],q0))),int(8*(y+pos(vy[k],q0)+95*q0*q0)))
            cc=c*(1-br*.35)+br*.35
            cv2.line(L,p0,p1,tuple(float(v) for v in cc*br*1.15),3,cv2.LINE_AA,3)
    return L+blur(L,16)*1.6
rE=np.random.default_rng(5);EM=np.stack([rE.uniform(0,W,150),rE.uniform(0,H+300,150),rE.uniform(170,620,150),rE.uniform(1.2,5.5,150),rE.uniform(0,6.28,150),rE.uniform(.4,1,150)],1)
def embers(i,amt):
    L=np.zeros((H,W,3),np.float32);q=(i-DARK)/24
    for x,y,v,r,ph,b in EM[:int(150*amt)]:
        X=lambda q:x+38*np.sin(q*1.7+ph)+22*q;Y=lambda q:(y-v*q)%(H+300)-100
        y1=Y(q);y0=y1+v*.030
        k=b*(.7+.3*np.sin(q*15+ph))
        cv2.line(L,(int(X(q-.03)%W),int(y0)),(int(X(q)%W),int(y1)),(.16*k,.55*k,1.0*k),max(1,int(r)),cv2.LINE_AA) if abs(X(q)%W-X(q-.03)%W)<60 else None
    return L+blur(L,9)*.8
def finale(o,mt,i):
    q=(i-DARK)/24
    lum=o@np.array([.1,.5,.4],np.float32)
    # lights out: cold, almost nothing, she is only a shape
    dark=(lum**1.25)[...,None]*AMB*.030
    gx=xx/S;gy=yy/S;fire=smooth(lum,.28,.62)*np.maximum(smooth(o[...,2]-o[...,0],.12,.35),smooth(lum,.70,.80)*smooth(gy,325,345))*(1-mt)*smooth(gy,255,300)*(1-smooth(gy,615,650))
    lit=dark.copy()
    for d,a in enumerate(IGN):
        if i<a: continue
        u=(i-a)/24;h=640-430*(1-np.exp(-u*15))           # burns upward from the ground
        x0,x1=XB[d];win=smooth(gx,x0-5,x0+5)*(1-smooth(gx,x1-5,x1+5))
        w=win*smooth(gy,h-10,h+45)
        for e,on in((x0,d==0 or i>=IGN[d-1]),(x1,d<2 and i>=IGN[min(d+1,2)])):   # flames thin out toward an unlit neighbour
            if not on: w=w*(1-(1-smooth(np.abs(gx-e),4,40))*(1-smooth(lum,.62,.80)))
        fl=(.90+.10*np.sin(i*2.7+d*2)+.06*np.sin(i*4.3+d))*(1+1.1*np.exp(-u*9))
        lit+=o*(fire*w*fl)[...,None]
        sp=np.exp(-(((gx-CX[d])/170)**2+((gy-470)/230)**2))*fl
        pool=np.exp(-(((gx-CX[d])/150)**2+((gy-760)/210)**2))*fl*.55
        lit+=o*((sp*.13+pool*.22)*(1-.55*mt))[...,None]*np.array([.7,.9,1.15])
    n=sum(smooth(i,a,a+5) for a in IGN)          # firelight finds her face, one digit at a time
    head=np.exp(-(((gx-337)/120)**2+((gy-545)/150)**2))
    lit+=o*(mt*(.035+.125*head)*n)[...,None]
    # the 7 is only a cold outline that sputters, refusing to light
    if IGN[2]+5<=i<SEVEN:
        s7=[0,0,1,.3,0,0,0,.8,1,.2,0,0,0,0,.5,1,.6,0,0,0,0,0,0,0][min(23,i-IGN[2]-5)]
        win=smooth(gx,517,527);lit+=o*(fire*win*(.035+.30*s7))[...,None]*np.array([.6,.9,1.1])
    k=i-DARK                                     # the old fire gutters out instead of cutting to black
    if i<SEVEN:
        die=.95*np.exp(-k/6.5)*(.86+.14*np.sin(k*2.4))
        ty=1-smooth(gy,640,1050)*.97
        lit+=o*(die*ty*(.55+.45*np.maximum(fire,mt)))[...,None]
        lit+=o*(fire*.11*(1-smooth(i,296,312))*(1+.35*np.sin(k*1.3+gx*.02)))[...,None]*np.array([.4,.7,1.1])
    if i<SEVEN: return lit+embers(i,.10+.30*smooth(q,.8,2.6))*.8*(1-mt)[...,None]
    # --- the 7 detonates
    u=(i-SEVEN)/24;fx,fy=595*S,460*S;rad=60+2500*(1-np.exp(-u*3.0));dd=np.hypot(xx-fx,yy-fy)
    c=(1-smooth(dd,rad-190,rad+20)) if u<1.3 else np.ones_like(dd)
    # the title is held back, then burns in from the centre
    ty=smooth(gy,1035,1050)*(1-smooth(gy,1135,1150));
    out=lit*(1-c[...,None])+o*c[...,None]*(1+.55*np.exp(-u*5)*(1-.85*mt))[...,None]
    e=np.exp(-u*2.6);rim=np.exp(-((dd-rad)/10)**2)*1.2+np.exp(-((dd-rad)/40)**2)*.5
    out+=(rim*e*(1-mt))[...,None]*np.array([.28,.66,1.0])
    out+=(np.exp(-(dd/(300+1100*u))**2)*np.exp(-u*8)*.85*(1-.9*mt))[...,None]*np.array([.55,.86,1.0])
    end=1-smooth(i,436,457)
    if end>0:
        sky=(1-mt)*(1-.75*fire)*(1-smooth(gy,480,640))
        out+=fireworks(i)*sky[...,None]*end*.95+embers(i,1)*end*.75*(1-mt)[...,None]
        # fireworks light the wet ground
        g=sum(max(0,1-(i-b[0])/14) for b in BUR if i>=b[0]);out+=o*(smooth(gy,700,1000)*min(g,1.2)*.22*end)[...,None]
    return out
def comp(i):
    t=i/FPS;up=lambda a:cv2.resize(a,(W,H),interpolation=cv2.INTER_LANCZOS4)
    if t<1.6:  # rewind: average along the shutter
        a,b=src(i),src(min(i+.4,38));fr=np.unique(np.round(np.linspace(a,b,9)).astype(int).clip(1,240))
        im=up(np.mean([load('src',f) for f in fr],0));mt=up(np.mean([load('matte',f) for f in fr],0).astype(np.float32))[...,0].clip(0,1)
    else:
        im=up(load('seq',i));mt=up(load('mseq',i))[...,0].clip(0,1)
    im=im.clip(0,1);im=(im+.35*(im-cv2.GaussianBlur(im,(0,0),1.6))).clip(0,1)
    s=(src(i)-1)/24
    # --- monochrome world
    l=im@np.array([.10,.52,.38],np.float32);l=np.clip(l,0,1)
    g=(l**1.08);g=g+.22*g*(1-g)*(2*g-.55);bw=np.stack([g*1.05,g*1.0,g*.97],-1)
    if t<1.6: col=np.full((H,W),1-smooth(t,.25,1.35),np.float32)
    elif t<IMPACT:
        col=np.zeros((H,W),np.float32)
        if s>2.52:
            fx,fy=flame(s);a=smooth(s,2.52,2.75)*(1+.07*np.sin(i*2.1)+.05*np.sin(i*3.7))
            R=np.interp(s,[2.52,3.1,3.6,4.5,4.75,5.37],[90,330,300,250,170,150])
            col=np.exp(-((xx-fx)**2+(yy-fy)**2)/(2*(R*.55)**2))*a
    else:
        dt=t-IMPACT;fx,fy=560*S,632*S;rad=2300*(1-np.exp(-dt*2.6));d=np.hypot(xx-fx,yy-fy)
        # refracting shock front
        amp=26*np.exp(-dt*3.2);band=np.exp(-((d-rad)/70)**2)
        if amp>.7:
            k=amp*band/np.maximum(d,1)*(1-cv2.dilate(mt,np.ones((25,25))));mx=(xx-(xx-fx)*k).astype(np.float32);my=(yy-(yy-fy)*k).astype(np.float32);im=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
            bw=cv2.remap(bw.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        col=1-smooth(d,rad-150,rad+20)
        if dt>1.6: col[:]=1
    c=col.clip(0,1)[...,None]
    warm=im*np.array([.93,1.0,1.05],np.float32);warm=warm+.12*warm*(1-warm)*(2*warm-.7)
    if mt is not None:   # natural skin: undo part of the orange cast on her
        yl=im@np.array([.114,.587,.299],np.float32)
        sk=(yl[...,None]*.16+im*.84)*np.array([1.10,1.02,.95],np.float32)*1.05
        k=.85*mt[...,None]*(smooth(t,8.4,8.9) if 1.6<=t<9 else 1);warm=warm*(1-k)+sk*k
    o=bw*(1-c)+warm*c
    if 1.6<=t<IMPACT and s>2.52: o+=(col[...,None]*np.array([.02,.07,.16]))*(.35+l[...,None])
    # --- type standing behind the sign and behind her
    tx=None
    if 1.8<=t<3.7: tx=('365 DAYS',262,1.8,3.7,(1,1,1),330)
    elif 4.0<=t<5.75: tx=('1 MATCH',290,4.0,5.75,(.62,.85,1.0),330)
    else:
        for q,a in(('3',6.0),('2',6.8),('1',7.6)):
            if a<=t<a+.8: tx=(q,760,a,a+(.8 if q!='1' else .72),(.80,.93,1.0),420)
    if tx:
        q,z,a,b,cc,cy=tx;u=t-a;big=len(q)==1
        e=1-np.exp(-u*(13 if big else 7))
        m=layer(q,z,cy+(1-e)*(110 if big else 260),track=0 if big else 6,scale=(1.0+.05*u) if big else 1)
        al=smooth(u,-.02,.10)*(1-smooth(t,b-.13,b))*(.95 if not big else .9)
        occ=(1-mt)*(1-signmask(im));mm=(m*occ*al)
        shade=(.80+.20*smooth(-yy,-(cy+z*.45),-(cy-z*.4)))
        glow=blur(m*al,34)*occ*.22
        tc=np.array(cc,np.float32)
        # flame/smoke stay readable over the letters
        o=np.maximum(o*(1-mm[...,None])+tc*(mm*shade)[...,None],o*mm[...,None]*1.0+o*(1-mm[...,None]))+glow[...,None]*tc
    if t>=IMPACT:
        dt=t-IMPACT
        rim=np.exp(-((d-rad)/9)**2)*1.1+np.exp(-((d-rad)/34)**2)*.45+np.exp(-np.maximum(rad-d,0)/150)*(d<rad)*.22;o+=(rim*np.exp(-dt*2.8)*(1-mt))[...,None]*np.array([.28,.66,1.0])
        core=np.exp(-(d/(330+900*dt))**2)*np.exp(-dt*9)*.55*(1-.85*mt);o+=core[...,None]*np.array([.6,.88,1.0])
    if i>=DARK: o=finale(o,mt,i)
    # --- halation / bloom
    hi=np.clip(o-.68,0,1.2)*np.array([.55,.8,1.15]);o+=blur(hi.astype(np.float32),30)*.38*(1 if mt is None or t<4 else (1-.75*mt)[...,None])
    o=np.clip(o,0,None);o=np.where(o>.82,.82+.18*np.tanh((o-.82)/.18),o)
    # --- camera: slow push, beat punches, impact shake
    z=1.0;dx=dy=rot=0
    if 1.6<=t<IMPACT:
        z=1+.012*(t-1.6)/2+ .045*smooth(t,5.6,8.4)
        for a in(1.6,4.0,6.0,6.8,7.6):
            if t>=a: z+=.030*np.exp(-(t-a)*9)
    elif t>=IMPACT:
        dt=t-IMPACT;z=1+.103*np.exp(-dt*2.2)
        A=17*np.exp(-dt*4.2);dx=A*np.sin(dt*61+1);dy=A*np.sin(dt*47);rot=.55*np.exp(-dt*4.2)*np.sin(dt*39)
        z+=A/W*2.2
    if DARK<=i<SEVEN:
        z=1.0+.075*((i-DARK)/(SEVEN-DARK))**1.5
        for a in IGN: 
            if i>=a: z+=.018*np.exp(-(i-a)/3.5)
    elif i>=SEVEN:
        q=(i-SEVEN)/24;A=20*np.exp(-q*4);z=1+.17*np.exp(-q*2.4)*(1-smooth(q,3.6,4.7))+A/W*2.2
        dx=A*np.sin(q*61+1);dy=A*np.sin(q*47);rot=.6*np.exp(-q*4)*np.sin(q*39)
    if 255<=i<278: z+=.05*((i-255)/23)**2
    if t<1.6: z=1+.05*np.sin(np.pi*t/1.6)
    M=cv2.getRotationMatrix2D((W/2,H*.42),rot,z);M[:,2]+=(dx,dy)
    pm=None if mt is None else cv2.warpAffine(mt,M,(W,H))
    o=cv2.warpAffine(o.astype(np.float32),M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
    # chromatic split on rewind and impact
    ca=6*np.sin(np.pi*t/1.6) if t<1.6 else (9*np.exp(-(t-IMPACT)*6) if t>=IMPACT else 0)
    keep=o.copy() if ca>.5 and pm is not None else None
    if ca>.5:
        for ch,sg in((0,-1),(2,1)): o[...,ch]=cv2.warpAffine(o[...,ch],np.float32([[1,0,sg*ca],[0,1,0]]),(W,H),borderMode=cv2.BORDER_REFLECT)
    if keep is not None: o=o*(1-pm[...,None])+keep*pm[...,None]
    o*=VIG[...,None]
    rg=np.random.default_rng(i);n=cv2.GaussianBlur(rg.standard_normal((H,W)).astype(np.float32),(0,0),.8)
    o+=n[...,None]*(.020 if t<IMPACT else .013)
    return (o.clip(0,1)*255+.5).astype(np.uint8)
if __name__=='__main__':
    fr=[int(x) for x in sys.argv[2:]] if sys.argv[1]=='t' else range(int(sys.argv[2]),N,int(sys.argv[3]))
    for i in fr: cv2.imwrite(f'out/{i:04d}.png',comp(i),[cv2.IMWRITE_PNG_COMPRESSION,1])
