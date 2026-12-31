import numpy as np, soundfile as sf
from scipy.signal import butter,sosfilt
SR=48000;n=461*2000;D=n/SR;B=D/48;rng=np.random.default_rng(11)   # 48 beats == whole video, so it loops
dry=np.zeros((n,2));wet=np.zeros((n,2));mus=np.zeros((n,2));musw=np.zeros((n,2))
F=lambda f:f/24
T=lambda d:np.arange(int(d*SR))/SR
def filt(x,lo,hi):
    if lo:x=sosfilt(butter(2,lo,'hp',fs=SR,output='sos'),x,axis=0)
    if hi:x=sosfilt(butter(2,hi,'lp',fs=SR,output='sos'),x,axis=0)
    return x
def add(x,t,g=1,pan=0,w=.3,bus=None):
    if x.ndim==1:x=np.stack([x*(1-max(pan,0)),x*(1+min(pan,0))],1)
    ix=(int(round(t*SR))+np.arange(len(x)))%n              # wraps: tails ring into the loop
    a,b=(mus,musw) if bus else (dry,wet)
    a[ix]+=x*g;b[ix]+=x*g*w
nz=lambda d:rng.standard_normal((int(d*SR),2))
def boom(d,f0,f1,k):
    t=T(d);f=f1+(f0-f1)*np.exp(-t*k);return np.tanh(2.2*np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*3.2/d))*np.minimum(1,t*500)*np.minimum(1,(d-t)*20)
hz=lambda m:440*2**((m-69)/12)
# one progression, start to end (beat, bass, chord)
C=[(0,38,(62,65,69)),(4,38,(62,65,69)),(10,34,(62,65,70)),(15,31,(62,67,70)),(17,34,(62,65,70)),(19,36,(64,67,72)),(21,38,(62,65,69)),(25,34,(62,65,70)),
   (29,38,(62,65,69)),(31,34,(62,65,70)),(33,33,(61,64,69)),(36,38,(62,65,69)),(39,34,(62,65,70)),(42,41,(60,65,69)),(45,36,(60,64,67))]
end=[c[0] for c in C[1:]]+[48]
# energy by beat: never reaches zero
en=np.interp(np.arange(48),[0,3,4,10,15,20,21,28,29,31,33,35,36,44,47],[.72,.55,.38,.48,.60,.80,1,.92,.42,.55,.70,.80,1.1,1.0,.80])
for (b,bass,ch),e in zip(C,end):
    d=(e-b)*B+.35;t=T(d);env=np.minimum(1,t/.12)*np.minimum(1,(d-t)/.35);g=en[b:e].mean()
    x=np.zeros((len(t),2))
    for m in [bass,bass+12]+[c-12 for c in ch]+list(ch):
        for c in(0,1):
            for dt in(-.0035,.001,.004):
                f=hz(m)*(1+dt*(1 if c else -1));p=rng.random()*6.28
                for h in range(1,9): x[:,c]+=np.sin(2*np.pi*f*h*t+p*h)/h**1.3*(.8 if m>50 else 1.1)
    add(filt(x,35,500+2600*g**2)*env[:,None],b*B,.020*(.45+.75*g),w=.5,bus=1)
    # ostinato: one unbroken pulse under every scene
    seq=[ch[0],ch[1],ch[2],ch[1]]
    for k in range((e-b)*2):
        gg=en[min(47,b+k//2)];f=hz(seq[k%4]+(12 if gg>.9 and k%4==2 else 0));t=T(.45)
        s=sum(np.sin(2*np.pi*f*h*t)*np.exp(-t*(6+3.2*h/gg))/h for h in range(1,8))*np.minimum(1,t*300)
        add(s,(b+k/2)*B,.085*(.35+.75*gg)*(1.15 if k%2==0 else .85),pan=.35*(-1)**k,w=.6,bus=1)
        t=T(.24);f=hz(bass);s=np.tanh(1.8*(np.sin(2*np.pi*f*t)+.5*np.sin(4*np.pi*f*t)))*np.exp(-t*9)*np.minimum(1,t*300)*np.minimum(1,(.24-t)*40)
        add(s,(b+k/2)*B,.15*(.3+.8*gg),w=.05,bus=1)
# drums: same kit, grows with the picture
for b in range(48):
    g=en[b]
    if b in(0,2)or(4<=b<21 and b%2==0)or(21<=b<29 and(b-21)%2==0)or(29<=b<31)or(b>=36 and b%2==0): add(boom(.42,112,48,24),b*B,.20+.28*g)
    if g>.85:
        add(filt(nz(.12),6500,None)*np.exp(-T(.12)*45)[:,None],(b+.5)*B,.055)
        if b%2==1 and b not in(21,): add(filt(nz(.28),900,7000)*np.exp(-T(.28)*17)[:,None],b*B,.10,w=.6)
def rise(t1,d,g):
    r=filt(nz(d),900,None)*((T(d)/d)**2.6)[:,None]*np.minimum(1,(d-T(d))*150)[:,None];add(r,t1-d,g)
def hit(fr,g,big=0):
    add(boom(1.0+1.6*big,165,34 if big else 44,9 if big else 18),F(fr),g,w=.35)
    d=.5+1.6*big;add(filt(nz(d),70,5500)*np.exp(-T(d)*(9-6*big))[:,None],F(fr),g*(.22+.18*big),w=.7)
def fire(t,d,g):
    x=filt(nz(d),120,1500)*(np.minimum(1,T(d)*30)*np.exp(-T(d)*2.6/d))[:,None];add(x,t,g,w=.4)
    c=rng.standard_normal(int(d*SR))*(rng.random(int(d*SR))<.0009);add(filt(c,1500,9000)*np.exp(-T(d)*1.5/d),t,g*5)
# rewind sweep, then every picture event on its own frame
x=filt(nz(1.6),500,7000)*(np.sin(np.pi*T(1.6)/1.6)**2)[:,None];add(x,0,.10)
hit(38.4,.55);hit(43,.35)
add(filt(nz(.5),1800,11000)*(np.minimum(1,T(.5)*40)*np.exp(-T(.5)*7))[:,None],F(94),.24,w=.5);fire(F(96),1.8,.30);hit(96,.4)
for f in(144,163.2,182.4): hit(f,.62)
rise(F(201.6),1.6,.13);hit(201.6,1.0,1);fire(F(202),3.0,.34)
rise(F(278),.6,.10);hit(278,.75,.6)
for f in(298,307,317): fire(F(f),.9,.42);hit(f,.6)
for f in(324,331,337): add(filt(nz(.12),2500,None)*np.exp(-T(.12)*30)[:,None],F(f),.16,pan=.4)
rise(F(346),1.25,.17);hit(346,1.15,1);fire(F(346),4.2,.34)
for f,xp in((349,215),(353,880),(361,540),(373,900),(382,170),(394,640),(406,300),(412,900)):
    p=(xp-540)/600;add(boom(.4,130,60,25),F(f),.17,pan=p,w=.9)
    t=T(.9);cr=rng.standard_normal(len(t))*(rng.random(len(t))<.004)*np.exp(-((t-.45)/.25)**2);add(filt(cr,2500,None),F(f)+.15,.55,pan=p,w=.8)
# duck music slightly under the hits so they punch, without a hole
dk=np.ones(n)
for f,a in((201.6,.35),(278,.3),(346,.35),(144,.2),(163.2,.2),(182.4,.2)):
    i=int(F(f)*SR);m=min(n-i,int(.5*SR));dk[i:i+m]*=1-a*np.exp(-np.arange(m)/SR*9)
ir=nz(2.2)*np.exp(-T(2.2)*2.8)[:,None];ir=filt(ir,180,6500);ir/=np.sqrt((ir**2).sum(0))
W=wet+musw*dk[:,None]
R=np.stack([np.fft.irfft(np.fft.rfft(W[:,c])*np.fft.rfft(ir[:,c],n),n) for c in(0,1)],1)   # circular reverb
o=dry+mus*dk[:,None]*1.9+R*.55
o=np.tanh(o*1.0/np.percentile(abs(o),99.7)*.95);o*=.86/abs(o).max()
sf.write('score2.wav',o,SR,subtype='PCM_24')
w=int(.1*SR);r=20*np.log10(np.sqrt((o[:n//w*w].reshape(-1,w,2)**2).mean((1,2)))+1e-9)
print('quietest 0.1s',r.min().round(1),'at',r.argmin()/10,'s | loudest',r.max().round(1))
print('by second',[float(r[k*10:k*10+10].mean().round(1)) for k in range(19)])
print('seam jump',abs(o[0]-o[-1]).max().round(4),'typical step',np.percentile(abs(np.diff(o[:,0])),99).round(4))
# do the audible attacks land on the picture events?
mono=o.mean(1);h=240;q=np.sqrt(np.convolve(mono**2,np.ones(h)/h,'same')[::h]);dq=np.maximum(0,np.diff(q))
for f in(144,163.2,182.4,201.6,278,298,307,317,346):
    c=int(F(f)*200);s=slice(c-16,c+17);print('frame',f,'attack offset ms',(np.argmax(dq[s])-16)*5,end=' ; ')
