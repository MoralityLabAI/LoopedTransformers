// CATLOOP-10: process supervision with exact certificates for quantized transition systems.
function catloopProcess() {
  const cfg={seeds:[107,119,143,167,197],updates:160,batch:16,lr:.8,readout:256,scale:1000000,certDepth:64,arms:["terminal","random_prefix","dense_prefix","teacher_transition"]};
  const check=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  const ri=(r,n)=>Math.floor(r()*n);
  const trans=(y,o)=>o===2?1-y:o===3||o===4?0:y;
  function labels(word){let y=0;return word.map(o=>(y=trans(y,o)))}
  function exact(word){let p=0;for(let i=word.length-1;i>=0;i--){if(word[i]>=3)break;if(word[i]===2)p^=1}return p}
  function root(r,n,id){const f=ri(r,4),target=ri(r,2);for(let attempt=0;attempt<256;attempt++){
    const word=Array.from({length:n},(_,i)=>{const ops=f===0?(i<n-4?[0,1,3,4]:[0,1,2,2]):f===1?[0,1,2,2,3,4]:f===2?(i<2?[3,4]:[0,1,2,2]):i%2===0?[0,1,2,3]:[0,1,2,2,4];return ops[ri(r,ops.length)]});
    const ys=labels(word);check(ys.at(-1)===exact(word),"oracle mismatch");
    if(ys.at(-1)===target)return {id,word,ys,pick:ri(r,n)};
  }throw Error("root generator bound")}
  const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
  const bce=(p,y)=>-y*Math.log(p)-(1-y)*Math.log1p(-p);
  function forward(w,word){const p=[0];for(const o of word){const a=sig(w[2*o]),b=sig(w[2*o+1]);p.push(a+(b-a)*p.at(-1))}return p}
  function objective(w,x,arm,g){
    const T=x.word.length,p=forward(w,x.word);
    let loss=0;
    if(arm==="teacher_transition"){
      const i=x.pick,o=x.word[i],previous=i===0?0:x.ys[i-1],j=2*o+previous,pr=sig(w[j]);if(g)g[j]+=pr-x.ys[i];return bce(pr,x.ys[i]);
    }
    const weight=i=>arm==="dense_prefix"?1/T:arm==="random_prefix"?+(i===x.pick):+(i===T-1);
    let adj=0;
    for(let i=T-1;i>=0;i--){
      const pr=p[i+1],y=x.ys[i],q=weight(i),o=x.word[i],a=sig(w[2*o]),b=sig(w[2*o+1]);
      if(q){loss+=q*bce(pr,y);adj+=q*(pr-y)/(pr*(1-pr))}
      if(g){g[2*o]+=adj*(1-p[i])*a*(1-a);g[2*o+1]+=adj*p[i]*b*(1-b)}
      adj*=b-a;
    }
    return loss;
  }
  const quantize=w=>Array.from(w,x=>Math.round(cfg.scale*sig(x)));
  function predict(q,word){let n=0n,d=1n,M=BigInt(cfg.scale);for(const o of word){const a=BigInt(q[2*o]),b=BigInt(q[2*o+1]);n=a*d+(b-a)*n;d*=M}return +(2n*n>=d)}
  // Exact interval reachability of the quantized one-dimensional affine system,
  // partitioned by the true state bit. Extremal words retained as witnesses.
  function certify(q,maxDepth){
    const M=BigInt(cfg.scale);let d=1n,states=[{lo:0n,hi:0n,lw:[],hw:[]},null],safeThrough=0,firstFailure=null,depths=[];
    for(let t=1;t<=maxDepth;t++){
      const next=[null,null];
      for(let y=0;y<2;y++)if(states[y])for(let o=0;o<5;o++){
        const a=BigInt(q[2*o]),b=BigInt(q[2*o+1]),s=states[y],ny=trans(y,o);
        for(const [v,w] of [[s.lo,s.lw],[s.hi,s.hw]]){
          const z=a*d+(b-a)*v,word=[...w,o];
          if(!next[ny])next[ny]={lo:z,hi:z,lw:word,hw:word};
          if(z<next[ny].lo){next[ny].lo=z;next[ny].lw=word}
          if(z>next[ny].hi){next[ny].hi=z;next[ny].hw=word}
        }
      }
      d*=M;states=next;
      const bad0=states[0]&&2n*states[0].hi>=d,bad1=states[1]&&2n*states[1].lo<d;
      const valid=!bad0&&!bad1;depths.push(valid);
      if(!firstFailure&&valid)safeThrough=t;
      if(!firstFailure&&!valid){const word=bad0?states[0].hw:states[1].lw;check(predict(q,word)!==exact(word),"counterexample replay");firstFailure={depth:t,word,expected:exact(word),predicted:predict(q,word)}}
    }
    return {safeThrough,firstFailure,depths};
  }
  // Compare exact reachability with full enumeration on a small domain.
  function brute(q,maxDepth){const pass=Array(maxDepth).fill(true);function walk(w){if(w.length){if(predict(q,w)!==exact(w))pass[w.length-1]=false}if(w.length<maxDepth)for(let o=0;o<5;o++)walk([...w,o])}walk([]);return pass}
  const qOracle=[0,cfg.scale,0,cfg.scale,cfg.scale,0,0,0,0,0];
  check(certify(qOracle,64).safeThrough===64,"exact transition oracle certificate");
  const example={word:[2,0,3,2,1,2,0],ys:labels([2,0,3,2,1,2,0]),pick:3};
  const gw=Float64Array.from({length:10},(_,i)=>(i-5)/10),gradientErrors={};
  for(const arm of cfg.arms){const g=new Float64Array(10);objective(gw,example,arm,g);let err=0;for(let j=0;j<10;j++){const old=gw[j],e=1e-5;gw[j]=old+e;const hi=objective(gw,example,arm,null);gw[j]=old-e;const lo=objective(gw,example,arm,null);gw[j]=old;err=Math.max(err,Math.abs((hi-lo)/(2*e)-g[j]))}check(err<1e-7,"gradient parity");gradientErrors[arm]=err}
  function sample(r,count,min,max,tag){return Array.from({length:count},(_,i)=>root(r,min+ri(r,max-min+1),tag+":"+i))}
  const results=[];
  for(const seed of cfg.seeds){
    const r=rng(seed+1000000),tr=Array.from({length:cfg.updates},(_,t)=>sample(r,cfg.batch,8,16,`${seed}:train:${t}`));
    const test=sample(rng(seed+2000000),cfg.readout,8,16,`${seed}:test`);
    const long=sample(rng(seed+3000000),cfg.readout,18,28,`${seed}:long`);
    const ir=rng(seed),initial=Float64Array.from({length:10},()=>.4*(ir()-.5));
    for(const arm of cfg.arms){
      const w=initial.slice();let targetLabels=0,oracleStateInputs=0;const trace=[];
      for(let t=0;t<cfg.updates;t++){
        const g=new Float64Array(10);let loss=0;
        for(const x of tr[t]){loss+=objective(w,x,arm,g);targetLabels+=arm==="dense_prefix"?x.word.length:1;oracleStateInputs+=+(arm==="teacher_transition"&&x.pick>0)}
        for(let j=0;j<10;j++)w[j]-=cfg.lr*g[j]/cfg.batch;
        trace.push(loss/cfg.batch);
      }
      const q=quantize(w),cert=certify(q,cfg.certDepth);
      check(JSON.stringify(cert.depths.slice(0,4))===JSON.stringify(brute(q,4)),"interval certificate exhaustive parity");
      const evaluate=roots=>{const outcomes=roots.map(x=>+(predict(q,x.word)===x.ys.at(-1)));return {accuracy:outcomes.reduce((s,x)=>s+x,0)/outcomes.length,outcomes}};
      const a=evaluate(test),b=evaluate(long);
      const transitionMaxError=Math.max(...q.map((p,i)=>Math.abs(p-qOracle[i])))/cfg.scale;
      results.push({seed,arm,accuracy:a.accuracy,oodAccuracy:b.accuracy,outcomes:a.outcomes,oodOutcomes:b.outcomes,quantizedTransitions:q,transitionMaxError,cert,targetLabels,oracleStateInputs,trace});
    }
  }
  const means=cfg.arms.map(arm=>{const rows=results.filter(x=>x.arm===arm);const avg=k=>rows.reduce((s,x)=>s+x[k],0)/rows.length;return {arm,accuracy:avg("accuracy"),oodAccuracy:avg("oodAccuracy"),targetLabels:avg("targetLabels"),oracleStateInputs:avg("oracleStateInputs"),transitionMaxError:avg("transitionMaxError"),safeDepths:rows.map(x=>x.cert.safeThrough)}});
  return {schema:"catloop.process.pilot.v1",config:cfg,parameters:10,gradientErrors,means,results,modelCalls:0,evidence:{unit:"paired initialization and separately generated public corpus",nUnits:5,nCasesPerArmPerSeed:256,primary:"quantized exact readout vs terminal; separate longer-word readout",physicalDose:"160 updates, 2560 root examples per arm; report target labels and teacher state inputs separately",minimumMeaningfulEffect:.05,matchedShamFloor:null,plannedComparisons:3,actualComparisons:3,readout:"public synthetic development diagnostic",power:"no prospective power or sealed readout",controls:"same root sequences, prefix picks, initialization, update count and optimizer; dense labels and teacher state inputs differ by design; no FLOP equivalence claim",verdict:"development_diagnostic; exact finite certificate is a separate evidence class",provenance:"exact integer arithmetic for quantized reachability; finite differences for floating training"}};
}
console.log(JSON.stringify(catloopProcess(),null,2));
