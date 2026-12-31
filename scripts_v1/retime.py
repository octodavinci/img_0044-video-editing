import sys,subprocess,os,cv2,numpy as np
sys.path.insert(0,'scripts')
from tl import *
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
R='rife/rife-ncnn-vulkan-20221029-ubuntu/'
def go(i):
    f=src(i);a=int(f);r=f-a;q=f'seq/{i:04d}.png'
    rd=lambda d,k:cv2.imread(f'{d}/{min(240,k):04d}.png')
    if i/FPS<1.6 or r<.04 or r>.96: cv2.imwrite(q,rd('src',round(f)));m=rd('matte',round(f))
    else:
        T=f'seq/p{i:04d}.png'
        subprocess.run([R+'rife-ncnn-vulkan','-g','-1','-j','1:1:1','-m',R+'rife-v4.6','-0',f'pad/{a:04d}.png','-1',f'pad/{a+1:04d}.png','-s',f'{r:.3f}','-o',T],capture_output=True)
        o=cv2.imread(T)[:,24:744];os.remove(T);cv2.imwrite(q,o)
        # corruption guard: must resemble the neighbours
        e=np.abs(o.astype(float)-rd('src',a)).mean()
        if e>12: print('BAD',i,round(e,1))
        m=(rd('matte',a)*(1-r)+rd('matte',a+1)*r).astype(np.uint8)
    cv2.imwrite(f'mseq/{i:04d}.png',m)
fr=[int(x) for x in sys.argv[1:]] or range(N)
with ThreadPoolExecutor(4) as e: list(e.map(go,fr))
