/* تبدیل گفتار فارسی به متن روی همین دستگاه. مدل: Shenava v1.0 (Apache-2.0)، اجرا: ONNX Runtime Web */
(()=>{
const HF='https://huggingface.co/Reza2kn/',ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const MODELS={
 local:{u:HF+'Shenava-Rizeh-v1.0-ONNX-fp16/resolve/2835d71d2ea627f4a889b0112971f57d32c5956a/',f:'shenava-32m-v5_ctc_fixed2005_len_att70_13_fp16_full_io_embedded.onnx',mb:59},
 localbig:{u:HF+'Shenava-Koochik-v1.0-ONNX-fp16/resolve/9c0d63563596d2fdd071554c0b0c5807c6ac448c/',f:'shenava_koochik_1_0_ctc_fixed2005_len_att70_13_fp16_full_io_embedded.onnx',mb:230}};
function body(){
  let S,mel,tok;const N=512,cos=new Float64Array(256),sin=new Float64Array(256),win=new Float64Array(N),rev=new Uint16Array(N);
  for(let i=0;i<256;i++){cos[i]=Math.cos(2*Math.PI*i/N);sin[i]=-Math.sin(2*Math.PI*i/N)}
  for(let i=0;i<400;i++)win[i+56]=.5-.5*Math.cos(2*Math.PI*i/399);
  for(let i=0;i<N;i++){let r=0;for(let b=0;b<9;b++)r|=(i>>b&1)<<(8-b);rev[i]=r}
  const f32=new Float32Array(1),u32=new Uint32Array(f32.buffer);
  const half=v=>{f32[0]=v;const x=u32[0],s=x>>>16&0x8000,e=(x>>>23&255)-112;if(e<=0)return s;if(e>30)return s|0x7bff;const m=(x&0x7fffff)+0x1000;return s|((e<<10)+(m>>>13))};
  const unhalf=h=>{const e=h>>10&31,m=h&1023,v=e?(1+m/1024)*2**(e-15):m*2**-24;return h&0x8000?-v:v};
  /* دانلود تکه‌تکه: هر تکه جدا ذخیره می‌شود، قطعی چند بار دوباره امتحان می‌شود و دفعهٔ بعد از همان‌جا ادامه پیدا می‌کند */
  async function get(u,big){let c=null;try{c=await caches.open('model-v1');const h=await c.match(u);if(h)return await h.arrayBuffer()}catch{}
    const S=big?4e6:1e9;let n=0,tot=0,o=null;
    for(let i=0;!tot||n<tot;i++){const k=u+'?part='+i;let v=null,h=null;try{h=await c?.match(k)}catch{}
      if(h){v=await h.arrayBuffer();tot=+h.headers.get('x-total')}
      else for(let t=0;;t++){try{const r=await fetch(u,big?{headers:{range:'bytes='+n+'-'+(n+S-1)}}:{});if(!r.ok)throw Error('HTTP '+r.status);v=await r.arrayBuffer();tot=r.status===206?+r.headers.get('content-range')?.split('/')[1]||big:v.byteLength;
          if(r.status===206&&v.byteLength!==Math.min(S,tot-n))throw Error('short');if(r.status===200&&n)throw Error('range');
          if(big)try{await c?.put(k,new Response(v.slice(0),{headers:{'x-total':String(tot)}}))}catch{}break}
        catch(e){if(t>=7)throw e;if(t)postMessage({p:tot?Math.floor(100*n/tot):0,wait:1});await new Promise(z=>setTimeout(z,Math.min(8000,500*2**t)))}}
      /* مستقیم در یک حافظه، تا مدل بزرگ دو بار جا نگیرد */if(!o||o.length<n+v.byteLength){const z=new Uint8Array(Math.max(tot,n+v.byteLength));if(o)z.set(o.subarray(0,n));o=z}o.set(new Uint8Array(v),n);n+=v.byteLength;if(big)postMessage({p:Math.min(99,Math.floor(100*n/tot))})}
    return o?.byteLength===n?o.buffer:o.slice(0,n).buffer}
  async function load(d){importScripts(d.ort+'ort.wasm.min.js');ort.env.wasm.wasmPaths=d.ort;ort.env.wasm.numThreads=1;
    const J=b=>JSON.parse(new TextDecoder().decode(b));mel=J(await get(d.u+'mel_filters_slaney_80x257.json')).map(r=>{let a=r.findIndex(v=>v>0),z=r.length;while(z>a&&!(r[z-1]>0))z--;return[a,r.slice(a,z)]});
    tok=J(await get(d.u+'tokens.json')).tokens;const m=await get(d.u+d.f,d.mb*1e6);postMessage({p:100});S=await ort.InferenceSession.create(new Uint8Array(m),{executionProviders:['wasm']});postMessage({ready:1})}
  async function run(x){
    const L=x.length,n=Math.min(2005,Math.floor(L/160)+1),y=new Float64Array(L+N),out=new Uint16Array(80*2005),re=new Float64Array(N),im=new Float64Array(N),P=new Float64Array(257);
    for(let i=0;i<L;i++)y[i+256]=i?x[i]-.97*x[i-1]:x[0];for(let i=1;i<=256;i++){y[256-i]=y[256+Math.min(i,L-1)];y[255+L+i]=y[255+L-Math.min(i,L-1)]}
    for(let t=0;t<n;t++){for(let i=0;i<N;i++){re[rev[i]]=y[t*160+i]*win[i];im[i]=0}
      for(let s=1;s<N;s*=2)for(let k=0,q=256/s;k<N;k+=2*s)for(let j=0;j<s;j++){const a=k+j,b=a+s,c=cos[j*q],d=sin[j*q],r=re[b]*c-im[b]*d,i=re[b]*d+im[b]*c;re[b]=re[a]-r;im[b]=im[a]-i;re[a]+=r;im[a]+=i}
      for(let i=0;i<=256;i++)P[i]=re[i]*re[i]+im[i]*im[i];
      for(let b=0;b<80;b++){const[o,w]=mel[b];let v=0;for(let i=0;i<w.length;i++)v+=w[i]*P[o+i];out[b*2005+t]=half(Math.log(v+5.960464477539063e-8))}}
    const R=await S.run({processed_signal:new ort.Tensor('float16',out,[1,80,2005]),processed_signal_length:new ort.Tensor('int64',BigInt64Array.from([BigInt(n)]),[1])});
    const g=R.logits.data,V=R.logits.dims[2],T=Math.min(R.logits.dims[1],Number(R.encoded_lengths.data[0])),raw=g instanceof Uint16Array;let s='',p=-1;
    for(let t=0;t<T;t++){let k=0,m=-1e9;for(let i=0;i<V;i++){const v=raw?unhalf(g[t*V+i]):g[t*V+i];if(v>m){m=v;k=i}}if(k!==p&&k!==1024&&!/^<.*>$/.test(tok[k]))s+=tok[k];p=k}
    return s.replace(/▁/g,' ').trim()}
  let chain;onmessage=e=>{const d=e.data;if(d.u){chain=load(d);chain.catch(x=>postMessage({fail:String(x&&x.message||x)}));return}
    const go=chain.then(async()=>{const t=performance.now(),x=await run(d.x);postMessage({id:d.id,x,ms:Math.round(performance.now()-t)})});chain=go.catch(x=>{postMessage({id:d.id,err:String(x&&x.message||x)});if(!S)throw x})}}
let w=null,key='',id=0,ready=false,cb={},onp=()=>{};
function load(k,f){onp=f||onp;if(w&&key===k)return;w?.terminate();key=k;ready=false;cb={};const M=MODELS[k];w=new Worker(URL.createObjectURL(new Blob(['('+body+')()'],{type:'text/javascript'})));
  const die=m=>{w?.terminate();w=null;for(const i in cb)cb[i][1](Error(m));cb={};onp({fail:m})};w.onerror=e=>die(e.message||'worker');
  w.onmessage=({data:d})=>{if(d.fail)die(d.fail);else if(d.id){const c=cb[d.id];delete cb[d.id];d.err?c?.[1](Error(d.err)):c?.[0](d)}else{if(d.ready)ready=true;onp(d)}};
  w.postMessage({ort:ORT,...M})}
const run=x0=>new Promise((r,j)=>{if(!w){j(Error('no model'));return}const x=new Float32Array(x0.length+9600);x.set(x0);cb[++id]=[r,j];w.postMessage({id,x},[x.buffer])});
/* بریدن یک صدای کامل در مکث‌ها. آستانهٔ گفتار از نویز همان محیط حساب می‌شود تا صدای دور یا ضعیف سکوت حساب نشود */
function split(x,marks=[]){const B=1600,N=Math.ceil(x.length/B),R=new Float32Array(N),F=new Float32Array(N),out=[];
  for(let i=0;i<N;i++){let e=0,k=0;for(let j=i*B;j<Math.min(x.length,i*B+B);j++,k++)e+=x[j]*x[j];R[i]=Math.sqrt(e/k)}
  for(let i=0;i<N;i+=50){const w=Array.from(R.subarray(Math.max(0,i-275),Math.min(N,i+325))).filter(v=>v>1e-5).sort((p,q)=>p-q);F.fill(w[Math.floor(w.length*.1)]||0,i,i+50)}
  const loud=i=>R[i]>=Math.max(.0004,F[i]*2.2);
  let s=0,sil=0,sp=0;const take=e=>{if(sp>=2)out.push({a:s*B,b:Math.min(x.length,e*B)});s=e;sil=0;sp=0;for(let j=e;j<i1;j++){if(loud(j)){sp++;sil=0}else sil++}};let i1=0;
  /* عوض شدن گوینده: برش در کم‌صداترین لحظهٔ نزدیک به آن */
  const M=new Set(marks.map(t=>Math.floor(t*10)+3));
  for(let i=0;i<N;i++){i1=i+1;if(loud(i)){sp++;sil=0}else sil++;let n=i1-s;
    if(M.has(i)&&sp){let c=i1,l=1e9;for(let j=Math.max(s+1,i1-20);j<i1;j++)if(R[j]<=l){l=R[j];c=j+1}take(c);continue}
    if(!sp){if(n>10)s=i1-10;continue}
    if(sil>=15||(sil>=7&&n>=70)||(sil>=3&&n>=130))take(i1);
    else if(n>=190){let c=i1,l=1e9;for(let j=i1-60;j<i1-3;j++)if(R[j]<l){l=R[j];c=j+1}take(c)}}
  i1=N;if(s<N)take(N);
  /* هم‌سطح کردن بلندی: صدای ضعیف تا ۴۰ برابر تقویت می‌شود */
  for(const o of out)o.get=()=>{const y=x.slice(o.a,o.b),f0=o.a/B,g=[];for(let i=f0;i*B<o.b;i++){let e=Math.max(F[i]*2,.0008);for(let j=Math.max(f0,i-4);j<=i+4&&j*B<o.b;j++)e=Math.max(e,R[j]);g.push(Math.min(40,.1/e))}
    for(let i=0;i<y.length;i++){const p=i/B-.5,j=Math.max(0,Math.min(g.length-1,Math.floor(p))),k=Math.min(g.length-1,j+1),f=Math.max(0,Math.min(1,p-j)),v=y[i]*(g[j]*(1-f)+g[k]*f);y[i]=Math.abs(v)>.7?Math.sign(v)*(.7+.3*Math.tanh((Math.abs(v)-.7)/.3)):v}return y};
  return out}
async function decode(blob){const a=await new OfflineAudioContext(1,1,16000).decodeAudioData(await blob.arrayBuffer()),o=new Float32Array(a.length),C=a.numberOfChannels;for(let c=0;c<C;c++){const d=a.getChannelData(c);for(let i=0;i<o.length;i++)o[i]+=d[i]/C}return o}
window.ASR={MODELS,load,run,split,decode,ready:()=>ready,ok:!!(window.WebAssembly&&window.Worker&&window.AudioContext)};
})();
