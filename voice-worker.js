importScripts('ort.wasm.min.js');
const V={";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6, "—": 9, "…": 10, "\"": 11, "(": 12, ")": 13, "“": 14, "”": 15, " ": 16, "̃": 17, "ʣ": 18, "ʥ": 19, "ʦ": 20, "ʨ": 21, "ᵝ": 22, "ꭧ": 23, "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "ᵊ": 42, "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48, "h": 50, "i": 51, "j": 52, "k": 53, "l": 54, "m": 55, "n": 56, "o": 57, "p": 58, "q": 59, "r": 60, "s": 61, "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68, "ɑ": 69, "ɐ": 70, "ɒ": 71, "æ": 72, "β": 75, "ɔ": 76, "ɕ": 77, "ç": 78, "ɖ": 80, "ð": 81, "ʤ": 82, "ə": 83, "ɚ": 85, "ɛ": 86, "ɜ": 87, "ɟ": 90, "ɡ": 92, "ɥ": 99, "ɨ": 101, "ɪ": 102, "ʝ": 103, "ɯ": 110, "ɰ": 111, "ŋ": 112, "ɳ": 113, "ɲ": 114, "ɴ": 115, "ø": 116, "ɸ": 118, "θ": 119, "œ": 120, "ɹ": 123, "ɾ": 125, "ɻ": 126, "ʁ": 128, "ɽ": 129, "ʂ": 130, "ʃ": 131, "ʈ": 132, "ʧ": 133, "ʊ": 135, "ʋ": 136, "ʌ": 138, "ɣ": 139, "ɤ": 140, "χ": 142, "ʎ": 143, "ʒ": 147, "ʔ": 148, "ˈ": 156, "ˌ": 157, "ː": 158, "ʰ": 162, "ʲ": 164, "↓": 169, "→": 171, "↗": 172, "↘": 173, "ᵻ": 177, "↑": 170};let S=null;
async function get(u,share){const r=await fetch(u);if(!r.ok)throw Error(u);const t=share[1],rd=r.body.getReader(),c=[];let n=0;for(;;){const{done,value}=await rd.read();if(done)break;c.push(value);n+=value.length;share[2](Math.min(1,n/t))}
  const o=new Uint8Array(n);let k=0;for(const x of c){o.set(x,k);k+=x.length}return o}
(async()=>{try{
  const p=[0,0],up=i=>f=>{p[i]=f;postMessage({pct:Math.round((p[0]*10.5+p[1]*8.5)/19*100)})};
  const [w,m]=await Promise.all([get('ort-wasm-simd.wasm',[0,10551547,up(0)]),get('voice-model.onnx',[0,8461438,up(1)])]);
  ort.env.wasm.numThreads=1;ort.env.wasm.simd=true;ort.env.wasm.proxy=false;ort.env.wasm.wasmPaths={'ort-wasm-simd.wasm':URL.createObjectURL(new Blob([w],{type:'application/wasm'}))};
  S=await ort.InferenceSession.create(m,{executionProviders:['wasm']});await run('sa↓.wat↓.diː→');postMessage({ready:1});
}catch(e){postMessage({bad:String(e)})}})();
function trim(a){let m=0;for(const x of a)m=Math.max(m,Math.abs(x));const w=240,on=i=>{let s=0;for(let k=i;k<i+w&&k<a.length;k++)s+=a[k]*a[k];return Math.sqrt(s/w)>m*.012};
  let i=0,j=a.length-w;while(i<j&&!on(i))i+=w;while(j>i&&!on(j))j-=w;i=Math.max(0,i-360);j=Math.min(a.length,j+w+960);const o=a.slice(i,j),f=Math.min(240,o.length>>2);for(let k=0;k<f;k++){o[k]*=k/f;o[o.length-1-k]*=k/f}return o}
async function run(p){const ids=[0,...[...p].map(c=>V[c]).filter(x=>x!=null).slice(0,500),0];
  const o=await S.run({input_ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]),speed:new ort.Tensor('float32',[1],[1])});
  const a=trim(Float32Array.from(o.waveform.data));let r=0,m=0;for(const x of a){r+=x*x;m=Math.max(m,Math.abs(x))}r=Math.sqrt(r/a.length)||1;const g=Math.min(.16/r,.95/(m||1));for(let i=0;i<a.length;i++)a[i]*=g;return a}
let q=Promise.resolve();
onmessage=({data:d})=>{q=q.then(async()=>{let pcm=null;try{pcm=await run(d.p)}catch(e){}postMessage({id:d.id,pcm},pcm?[pcm.buffer]:[])})};
