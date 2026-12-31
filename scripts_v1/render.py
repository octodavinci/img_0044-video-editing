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
def comp(i):
    t=i/FPS;up=lambda a:cv2.resize(a,(W,H),interpolation=cv2.INTER_LANCZOS4)
    if t<1.6:  # rewind: average along the shutter
        a,b=src(i),src(min(i+.8,38));fr=np.unique(np.round(np.linspace(a,b,9)).astype(int).clip(1,240))
        im=up(np.mean([load('src',f) for f in fr],0));mt=None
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
            k=amp*band/np.maximum(d,1);mx=(xx-(xx-fx)*k).astype(np.float32);my=(yy-(yy-fy)*k).astype(np.float32);im=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
            bw=cv2.remap(bw.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        col=1-smooth(d,rad-150,rad+20)
        if dt>1.6: col[:]=1
    c=col.clip(0,1)[...,None]
    warm=im*np.array([.93,1.0,1.05],np.float32);warm=warm+.12*warm*(1-warm)*(2*warm-.7)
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
        rim=np.exp(-((d-rad)/9)**2)*1.1+np.exp(-((d-rad)/34)**2)*.45+np.exp(-np.maximum(rad-d,0)/150)*(d<rad)*.22;o+=(rim*np.exp(-dt*2.8))[...,None]*np.array([.28,.66,1.0])
        core=np.exp(-(d/(330+900*dt))**2)*np.exp(-dt*9)*.55;o+=core[...,None]*np.array([.6,.88,1.0])
    if 276<=i<300:
        k=.35 if i<278 else .95*np.exp(-(i-278)/3.2)
        o+=k*(np.exp(-(np.hypot(xx-W/2,yy-640)/1000)**2)*(.35+o.mean(-1)))[...,None]*np.array([.38,.74,1.0])
    # --- halation / bloom
    hi=np.clip(o-.68,0,1.2)*np.array([.55,.8,1.15]);o+=blur(hi.astype(np.float32),30)*.38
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
    if i>=278: z+=.07*np.exp(-(i-278)/7)
    if 255<=i<278: z+=.05*((i-255)/23)**2
    if t<1.6: z=1+.05*np.sin(np.pi*t/1.6)
    M=cv2.getRotationMatrix2D((W/2,H*.42),rot,z);M[:,2]+=(dx,dy)
    o=cv2.warpAffine(o.astype(np.float32),M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
    # chromatic split on rewind and impact
    ca=6*np.sin(np.pi*t/1.6) if t<1.6 else (9*np.exp(-(t-IMPACT)*6) if t>=IMPACT else 0)
    if ca>.5:
        for ch,sg in((0,-1),(2,1)): o[...,ch]=cv2.warpAffine(o[...,ch],np.float32([[1,0,sg*ca],[0,1,0]]),(W,H),borderMode=cv2.BORDER_REFLECT)
    o*=VIG[...,None]
    rg=np.random.default_rng(i);n=cv2.GaussianBlur(rg.standard_normal((H,W)).astype(np.float32),(0,0),.8)
    o+=n[...,None]*(.020 if t<IMPACT else .013)
    return (o.clip(0,1)*255+.5).astype(np.uint8)
if __name__=='__main__':
    fr=[int(x) for x in sys.argv[2:]] if sys.argv[1]=='t' else range(int(sys.argv[2]),N,int(sys.argv[3]))
    for i in fr: cv2.imwrite(f'out/{i:04d}.png',comp(i),[cv2.IMWRITE_PNG_COMPRESSION,1])
