import numpy as np, soundfile as sf
from scipy.signal import butter,sosfilt,fftconvolve
SR=44100;D=461/24;n=int(D*SR);rng=np.random.default_rng(7)
mix=np.zeros((n,2));wet=np.zeros((n,2))
def filt(x,lo,hi):
    if lo: x=sosfilt(butter(2,lo,'hp',fs=SR,output='sos'),x,axis=0)
    if hi: x=sosfilt(butter(2,hi,'lp',fs=SR,output='sos'),x,axis=0)
    return x
def add(x,t,g=1,pan=0,w=.3):
    if x.ndim==1:x=np.stack([x*(1-max(pan,0)),x*(1+min(pan,0))],1)
    a=int(t*SR);m=min(len(x),n-a)
    if m>0: mix[a:a+m]+=x[:m]*g;wet[a:a+m]+=x[:m]*g*w
T=lambda d:np.arange(int(d*SR))/SR
nz=lambda d:rng.standard_normal((int(d*SR),2))
def boom(d,f0,f1,k):
    t=T(d);f=f1+(f0-f1)*np.exp(-t*k);return np.tanh(2.2*np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*3.2/d))*np.minimum(1,t*400)*np.minimum(1,(d-t)*20)
def swell(d,p):return ((T(d)/d)**p)[:,None]
# rewind: rising reversed air + tape chirp
t=T(1.6);x=filt(nz(1.6),500,7000)*np.sin(np.pi*(t/1.6))[:,None]**2
add(x,0,.16);u=t/1.6;f=200+1500*np.sin(np.pi*u)**2
add(np.sin(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*u)**2*(.6+.4*np.sin(2*np.pi*22*t)),0,.045)
add(boom(1.2,110,42,14),1.6,.5)
# clock ticks + heartbeat on 0.4s grid
for k in range(4,21):
    s=.4*k
    if s<7.55:
        t=T(.06);c=(np.sin(2*np.pi*(2400 if k%2 else 1900)*t)+.6*rng.standard_normal(len(t)))*np.exp(-t*110)
        add(c,s,.10,pan=.35*(-1)**k,w=.8)
    if k%2==0 and s<6: add(boom(.35,75,45,20),s,.32);add(boom(.3,65,42,20),s+.17,.2)
# drone D + A
def pad(d,notes,cut):
    t=T(d);o=np.zeros((len(t),2))
    for q in notes:
        for ch in(0,1):
            for dt in(-.12,.1,.23):
                ph=rng.random()*6.28
                for h in range(1,9): o[:,ch]+=np.sin(2*np.pi*(q*(1+dt*(.01+.004*ch)))*h*t+ph*h)/h**1.35
    return filt(o/len(notes)/5,None,cut)
p=pad(6.6,[73.42,110],420);e=np.minimum(1,T(6.6)/1.5)*np.minimum(1,(6.6-T(6.6))*12);add(p*e[:,None],1.6,.20)
# strike
t=T(.5);x=filt(nz(.5),1800,11000)*(np.minimum(1,t*40)*np.exp(-t*7))[:,None];add(x,3.9,.28,w=.5)
t=T(1.6);x=filt(nz(1.6),120,900)*(np.minimum(1,t*9)*np.exp(-t*2.3))[:,None];add(x,4.05,.40)
# countdown hits, rising
for s,f in((6.0,73.42),(6.8,87.31),(7.6,98.0)):
    add(boom(.75,170,f/2+8,22),s,.65);t=T(.7)
    add(sum(np.sin(2*np.pi*f*h*t)*np.exp(-t*(4+h))/h for h in range(1,10)),s,.18,w=.9)
r=filt(nz(2.2),900,None)*swell(2.2,3.2);add(r,6.0,.13)
t=T(2.2);f=146.8*2**(1.0*t/2.2);add(sum(np.sin(2*np.pi*np.cumsum(f*d)/SR) for d in(1,1.007,1.5))*swell(2.2,2.2)[:,0],6.0,.06)
# (0.2 s vacuum) IMPACT
add(boom(2.6,150,32,9),8.4,1.0);add(filt(nz(1.8),60,5000)*np.exp(-T(1.8)*3.2)[:,None],8.4,.42,w=.7)
add(boom(1.2,95,40,14),9.2,.35)

def fin(L,a,r): return np.minimum(1,T(L)*a)*np.minimum(1,(L-T(L))/r)
L=3.2;add(pad(L,[73.42,110,146.8,220],2000)*fin(L,8,.05)[:,None],8.4,.27,w=.6)
for k in range(1,4): add(boom(.45,110,48,24),8.4+.8*k,.42)
for k in range(2,8): add(filt(nz(.12),6000,None)*np.exp(-T(.12)*45)[:,None],8.4+.4*k,.07)
a,_=sf.read('a.wav')
def seg(s,d,f):
    x=a[int(s*SR):int((s+d)*SR)].copy();m=np.arange(len(x))/SR;return x*(np.minimum(1,m/f)*np.minimum(1,(len(x)/SR-m)/f))[:,None]
add(filt(seg(2.55,.9,.05),500,None),3.95,.5);add(seg(5.32,2.96,.04),8.62,.6,w=0)
# 11.58 LIGHTS OUT
add(boom(1.6,70,30,10),11.583,.8,w=1.2)
add(pad(2.7,[36.71,55.0,73.42],260)*fin(2.7,2,.06)[:,None],11.65,.26)
for s_,g in((12.0,.3),(13.6,.4),(14.0,.5)): add(boom(.35,75,45,20),s_,g);add(boom(.3,65,42,20),s_+.17,g*.65)
# 2 . 0 . 2 ignite
for s_,f in((298/24,146.8),(307/24,164.8),(317/24,196.0)):
    t=T(.8);add(filt(nz(.8),180,3800)*(np.minimum(1,t*60)*np.exp(-t*5))[:,None],s_,.42,w=.7)
    add(boom(.8,190,48,20),s_,.6);add(sum(np.sin(2*np.pi*f*h*t)*np.exp(-t*(4+h))/h for h in range(1,9)),s_,.15,w=1)
# sputters of the 7
for fr in(324,329,336):
    t=T(.13);add(filt(nz(.13),2500,None)*np.exp(-t*28)[:,None],fr/24,.22,pan=.4,w=.6)
r=filt(nz(1.1),700,None)*swell(1.1,2.6);add(r,13.2,.17)
t=T(1.1);f=146.8*2**(t/1.1);add(sum(np.sin(2*np.pi*np.cumsum(f*d)/SR) for d in(1,1.006,1.5))*swell(1.1,2)[:,0],13.2,.08)
# 14.42 THE 7
Z=346/24
add(boom(3.0,165,30,8),Z,1.15);add(filt(nz(2.2),50,6000)*np.exp(-T(2.2)*2.8)[:,None],Z,.5,w=.8)
L=D-Z;add(pad(L,[73.42,110,146.8,220,293.7,440,587.3],3600)*fin(L,10,1.0)[:,None],Z,.36,w=.7)
add(seg(5.45,3.6,.05),Z,.38,w=0)
for k in range(1,5): add(boom(.45,115,48,24),Z+.8*k,.5)
for k in range(1,10): add(filt(nz(.12),6000,None)*np.exp(-T(.12)*45)[:,None],Z+.4*k,.08)
for k,q in enumerate([587.3,880,1174.7,1760,1174.7,880,1760,2349.3,1174.7,587.3]):
    t=T(1.2);add((np.sin(2*np.pi*q*t)+.3*np.sin(4*np.pi*q*t))*np.exp(-t*5),Z+.4+.4*k,.055,pan=.5*(-1)**k,w=1.5)
for fr,x in((349,215),(353,880),(361,540),(373,900),(382,170),(394,640),(406,300),(412,900)):
    p_=(x-540)/600;add(boom(.4,130,60,25),fr/24,.2,pan=p_,w=.9)
    t=T(.9);cr=rng.standard_normal(len(t))*(rng.random(len(t))<.004)*np.exp(-((t-.45)/.25)**2)
    add(filt(cr,2500,None),fr/24+.15,.8,pan=p_,w=.8)
ir=rng.standard_normal((int(2.4*SR),2))*np.exp(-T(2.4)*2.6)[:,None];ir=filt(ir,180,6500);ir/=np.sqrt((ir**2).sum(0))
w=np.stack([fftconvolve(wet[:,c],ir[:,c])[:n] for c in(0,1)],1)
# keep the pre-impact vacuum dry
g=np.ones(n);i0,i1=int(8.2*SR),int(8.4*SR);g[i0:i1]=np.linspace(1,0,i1-i0)**3;i0,i1=int(14.25*SR),int(346/24*SR);g[i0:i1]=np.linspace(1,0,i1-i0)**3
o=(mix+w*.8)*g[:,None];o=np.tanh(o*1.1);o/=abs(o).max()/.89
f=int(.12*SR);o[-f:]*=np.linspace(1,0,f)[:,None]
sf.write('score.wav',o,SR)
