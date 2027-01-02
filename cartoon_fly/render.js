// node render.js            -> video-only part0.mp4 (PART=k PARTS=n renders one of n equal slices)
// node render.js 0.5 3.2 .. -> still PNGs at those times
const {chromium}=require('playwright'),{spawn}=require('child_process'),path=require('path'),fs=require('fs');
(async()=>{const out=process.env.OUT||'.',K=+(process.env.PART||0),P=+(process.env.PARTS||1);const b=await chromium.launch(),p=await b.newPage({viewport:{width:1080,height:1920}});
p.on('pageerror',e=>{console.error(e);process.exit(1)});
await p.goto('file://'+path.join(__dirname,'scene.html'));
const grab=async(t,q)=>Buffer.from((await p.evaluate(([t,q])=>{draw(t);return document.getElementById('c').toDataURL('image/jpeg',q)},[t,q])).split(',')[1],'base64');
const ts=process.argv.slice(2).map(Number);
if(ts.length){for(const[i,t]of ts.entries())fs.writeFileSync(`${out}/s${String(i).padStart(2,'0')}.jpg`,await grab(t,.9))}
else{const f=spawn('ffmpeg',['-y','-loglevel','error','-f','image2pipe','-c:v','mjpeg','-r','30','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',out+`/part${K}.mp4`],{stdio:['pipe','inherit','inherit']});
for(let i=300*K/P;i<300*(K+1)/P;i++){if(!f.stdin.write(await grab(i/30,.96)))await new Promise(r=>f.stdin.once('drain',r))}f.stdin.end();await new Promise(r=>f.on('close',r))}
await b.close()})();
