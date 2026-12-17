import fs from 'node:fs';
function extended(receipt,cap=512){
  const M=1000000n;function trans(bit,o){return o===2?1-bit:o>=3?0:bit}
  function calc(q,word){let n=0n,d=1n,y=0;for(const o of word){n=BigInt(q[2*o])*d+BigInt(q[2*o+1]-q[2*o])*n;d*=M;y=trans(y,o)}return {label:y,prediction:+(2n*n>=d)}}
  function test(q){let d=1n,s=[{lo:0n,hi:0n,lw:"",hw:""},null];
    for(let depth=1;depth<=cap;depth++){
      const r=[null,null];
      for(let y=0;y<2;y++)if(s[y])for(let o=0;o<5;o++){
        const z=trans(y,o),a=BigInt(q[2*o]),b=BigInt(q[2*o+1]-q[2*o]);
        for(const [n,w] of [[s[y].lo,s[y].lw],[s[y].hi,s[y].hw]]){
          const v=a*d+b*n,word=w+o;if(!r[z])r[z]={lo:v,hi:v,lw:word,hw:word};
          if(v<r[z].lo){r[z].lo=v;r[z].lw=word}if(v>r[z].hi){r[z].hi=v;r[z].hw=word}
        }
      }
      s=r;d*=M;const bad0=2n*s[0].hi>=d,bad1=2n*s[1].lo<d;
      if(bad0||bad1){const word=(bad0?s[0].hw:s[1].lw).split("").map(Number),v=calc(q,word);if(v.label===v.prediction)throw Error("bad witness");return {safeThrough:depth-1,firstFailure:{depth,word,...v}}}
    }
    return {safeThrough:cap,firstFailure:null};
  }
  return {schema:"catloop.counterexample.extended_audit.v1",cap,evidence:"posthoc exact finite audit, no training; quantized model only",rows:receipt.results.filter(r=>r.arm==="counterexample").map(r=>({seed:r.seed,...test(r.endpoints)}))};
}
const receipt=JSON.parse(fs.readFileSync(new URL('./counterexample_summary.json',import.meta.url),'utf8'));
console.log(JSON.stringify(extended(receipt),null,2));
