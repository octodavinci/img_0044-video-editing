import sys,time,cv2,numpy as np,onnxruntime as ort
a,b,warm=map(int,sys.argv[1:4])
so=ort.SessionOptions();so.intra_op_num_threads=2
s=ort.InferenceSession('models/rvm.onnx',so)
r=[np.zeros((1,1,1,1),np.float32)]*4
d=np.array([0.4],np.float32);t=time.time()
for i in range(max(1,a-warm),b+1):
    x=cv2.imread(f'src/{i:04d}.png')[...,::-1].astype(np.float32)/255
    o=s.run(None,dict(src=x.transpose(2,0,1)[None],r1i=r[0],r2i=r[1],r3i=r[2],r4i=r[3],downsample_ratio=d))
    r=o[2:6]
    if i>=a: cv2.imwrite(f'matte/{i:04d}.png',(o[1][0,0]*255).astype(np.uint8))
print(a,b,time.time()-t)
