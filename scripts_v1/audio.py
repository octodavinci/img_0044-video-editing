import numpy as np, soundfile as sf
from scipy.signal import butter,sosfilt,fftconvolve
SR=44100;D=319/24;n=int(D*SR);rng=np.random.default_rng(7)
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
L=D-8.4
p=pad(L,[73.42,110,146.8,220,293.7],2600);e=np.minimum(1,T(L)*8)*np.minimum(1,(L-T(L))/1.1);add(p*e[:,None],8.4,.30,w=.6)
for k in range(1,6): add(boom(.45,110,48,24),8.4+.8*k,.42)
for k in range(2,11):
    x=filt(nz(.12),6000,None)*np.exp(-T(.12)*45)[:,None];add(x,8.4+.4*k,.07)
# sparkle pluck line D/A pentatonic-neutral
for k,q in enumerate([587.3,880,1174.7,880,1760,1174.7,880,1174.7]):
    t=T(1.2);add((np.sin(2*np.pi*q*t)+.3*np.sin(4*np.pi*q*t))*np.exp(-t*5),9.2+.4*k,.05,pan=.5*(-1)**k,w=1.5)
add(filt(nz(.6),1200,9000)*swell(.6,3),278/24-.6,.16)
add(filt(nz(1.2),200,6000)*np.exp(-T(1.2)*4)[:,None],278/24,.2,w=.8);add(boom(1.4,120,36,12),278/24,.4)
# original clip sound: strike and the fire section, in sync
a,_=sf.read('a.wav')
def seg(s,d,f):
    x=a[int(s*SR):int((s+d)*SR)].copy();e=np.minimum(1,T(len(x)/SR)[:len(x)]/f)*np.minimum(1,(len(x)/SR-np.arange(len(x))/SR)/f);return x*e[:,None]
add(filt(seg(2.55,.9,.05),500,None),3.95,.5);add(seg(5.32,4.66,.06),8.62,.62,w=0)
ir=rng.standard_normal((int(2.4*SR),2))*np.exp(-T(2.4)*2.6)[:,None];ir=filt(ir,180,6500);ir/=np.sqrt((ir**2).sum(0))
w=np.stack([fftconvolve(wet[:,c],ir[:,c])[:n] for c in(0,1)],1)
# keep the pre-impact vacuum dry
g=np.ones(n);i0,i1=int(8.2*SR),int(8.4*SR);g[i0:i1]=np.linspace(1,0,i1-i0)**3
o=(mix+w*.8)*g[:,None];o=np.tanh(o*1.1);o/=abs(o).max()/.89
f=int(.12*SR);o[-f:]*=np.linspace(1,0,f)[:,None]
sf.write('score.wav',o,SR)
