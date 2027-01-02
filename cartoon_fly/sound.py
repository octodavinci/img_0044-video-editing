"""Synthesise the soundtrack (all original). Usage: sound.py out.wav"""
import numpy as np, sys, wave
R=44100;N=R*10;out=np.zeros((N,2));rng=np.random.default_rng(4);T=np.arange(N)/R
def add(t,x,g=1,pan=0):
    i=int(t*R);x=x[:max(0,N-i)]
    out[i:i+len(x),0]+=x*g*(1-pan)**.5;out[i:i+len(x),1]+=x*g*(1+pan)**.5
def noise(n,lo,hi):
    f=np.fft.rfftfreq(n,1/R);X=np.fft.rfft(rng.normal(size=n));X*=np.exp(-(np.log(np.maximum(f,1)/np.sqrt(lo*hi))/np.log(hi/lo)*1.7)**2)
    x=np.fft.irfft(X,n);return x/np.abs(x).max()
def whoosh(d,lo,hi,pk=.4):
    n=int(d*R);u=np.arange(n)/n;return noise(n,lo,hi)*np.where(u<pk,u/pk,(1-u)/(1-pk))**2
def pluck(m,d=.7):
    n=int(d*R);t=np.arange(n)/R;f=440*2**((m-69)/12)
    return sum(np.sin(2*np.pi*f*k*t)*np.exp(-t*(5+k*3))/k**1.3 for k in range(1,6))*np.minimum(1,t*400)
def bell(m,d=1.6):
    n=int(d*R);t=np.arange(n)/R;f=440*2**((m-69)/12)
    return (np.sin(2*np.pi*f*t)+.35*np.sin(2*np.pi*f*2.76*t)*np.exp(-t*6))*np.exp(-t*3.5)*np.minimum(1,t*500)
# crickets fade as he leaves the ground
env=np.clip((4.2-T)/1.2,0,1)*np.clip(T*3,0,1)
cr=np.sin(2*np.pi*4300*T)*np.maximum(0,np.sin(2*np.pi*26*T))*(np.sin(2*np.pi*1.7*T)>.1)*env
out+=cr[:,None]*.022
# flaps follow the same speed curve as the picture
ks=[(0,0),(.9,0),(1.3,9),(2.5,24),(2.8,24),(3.1,17),(5,17),(5.6,8),(9,8)]
def sp(t):
    for (a,x),(b,y) in zip(ks,ks[1:]):
        if t<b:
            u=np.clip((t-a)/(b-a),0,1);return x+(y-x)*u*u*(3-2*u)
    return 8
prev=0
for i in range(0,800):
    t=i/100;ph=np.mean([sp(t*k/60) for k in range(60)])*t
    k=np.floor((ph-np.pi/2)/(2*np.pi))
    if i and k>prev and not 2.6<t<3.1: add(t,whoosh(.2,250,1400),.3 if t<5.3 else .2)
    prev=k
# tiptoe plucks, accelerating
t=.3
for j,m in enumerate([60,64,67,64,60,64,67,72,67,69,71]):
    add(t,pluck(m,.5),.16);t+=.27-.013*j
# squat creak (down) and slide whistle (up)
def slide(d,f0,f1,vib=0):
    n=int(d*R);u=np.arange(n)/n;f=f0*(f1/f0)**u*(1+vib*np.sin(2*np.pi*7*u*d));p=2*np.pi*np.cumsum(f)/R
    return (np.sin(p)+.2*np.sin(2*p))*np.minimum(1,np.minimum(u*25,(1-u)*9))
add(2.55,slide(.42,620,260),.14);add(3.08,slide(1.5,380,1900,.012),.13)
n=int(.5*R);u=np.arange(n)/R;add(3.08,np.sin(2*np.pi*(50*u+6*(1-np.exp(-u*18))))*np.exp(-u*8),.7)
add(3.05,whoosh(2.3,300,3200,.15),.5);add(5.15,whoosh(1.2,400,2500,.5),.3);add(8.1,whoosh(.9,700,5000,.7),.35)
# sky tune: C F G C, bouncy
B=.3
for b,(root,ch) in enumerate([(48,[60,64,67]),(53,[60,65,69]),(55,[62,67,71])]):
    for k in range(4):
        tt=4.95+(b*4+k)*B
        add(tt,pluck(root if k%2==0 else root+7,.6),.24)
        for m in ch:add(tt+B/2,pluck(m+12,.35),.07,.3)
for k,m in enumerate([79,76,79,84,81,77,81,84,83,79,83,86]):add(4.95+k*B,pluck(m,.6),.15,-.2)
for m in(48,60,64,67,72):add(8.55,pluck(m,1.4),.13)
for k,m in enumerate([84,88,91,96,100]):add(8.85+k*.055,bell(m),.13,(k-2)*.2)
out*=np.clip((10-T)/.4,0,1)[:,None]
out=np.tanh(out*1.25);out*=.84/np.abs(out).max()
with wave.open(sys.argv[1],'wb') as w:
    w.setnchannels(2);w.setsampwidth(2);w.setframerate(R);w.writeframes((out*32767).astype('<i2').tobytes())
