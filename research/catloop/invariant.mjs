// CATLOOP-12: inferred transition structure and exact all-depth invariants.
function catloopInvariant(){
  const cfg={seeds:[211,223,239,251,263,277,293,307],scale:1000000,updates:96,batch:16,lr:.8,readout:128,stressDepth:512,arms:["unconstrained","sign_projected","restored"]};
  const M=BigInt(cfg.scale),Q=cfg.scale,check=(x,m)=>{if(!x)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  const ri=(r,n)=>Math.floor(r()*n),clip=(x,l,h)=>Math.max(l,Math.min(h,x));
  const trueNext=(y,o)=>o===2?1-y:o>=3?0:y;
  function exact(word){let y=0;for(const o of word)y=trueNext(y,o);return y}
  const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x)),logit=p=>Math.log(p/(1-p));
  function observations(seed){
    const r=rng(seed+800000),rows=[];
    for(let i=0;i<cfg.updates*cfg.batch;i++){
      const prefix=Array.from({length:ri(r,17)},()=>ri(r,5)),o=ri(r,5),y=exact(prefix);
      rows.push({prefix,o,y,next:trueNext(y,o)});
    }
    return rows;
  }
  // The structural hypothesis is inferred only from observed state/next-state pairs.
  // No grammar table is consulted here; ties and missing cells fail closed.
  function infer(rows){
    const counts=Array.from({length:10},()=>[0,0]);
    for(const r of rows)counts[2*r.o+r.y][r.next]++;
    const table=counts.map(a=>a[0]===a[1]?null:+(a[1]>a[0]));
    return {counts,table,complete:table.every(x=>x!==null)};
  }
  function project(w,table,robust){
    for(let o=0;o<5;o++){
      const j=2*o,t0=table[j],t1=table[j+1],a=sig(w[j]),b=sig(w[j+1]);
      if(t0===t1){
        const lo=t0?(robust?.75:.500001):.000001,hi=t0?.999999:(robust?.25:.499999);
        w[j]=logit(clip(a,lo,hi));w[j+1]=logit(clip(b,lo,hi));
      }else{
        const v=clip((a+1-b)/2,t0?(robust?.875:.500001):.000001,t0?.999999:(robust?.125:.499999));
        w[j]=logit(v);w[j+1]=logit(1-v);
      }
    }
    return w;
  }
  function endpoints(w,table,arm){
    const q=Array.from(w,x=>Math.round(Q*sig(x)));
    if(arm!=="unconstrained")for(let o=0;o<5;o++)if(table[2*o]!==table[2*o+1])q[2*o+1]=Q-q[2*o];
    return q;
  }
  function signCertificate(q,table){
    if(!table.every((v,i)=>v===trueNext(i%2,Math.floor(i/2))))return false;
    for(let o=0;o<5;o++){
      const a=q[2*o],b=q[2*o+1],x=table[2*o],y=table[2*o+1];
      if(x!==y){if(a+b!==Q||a===b||+(a>Q/2)!==x)return false;}
      else if(x===0?Math.max(a,b)>=Q/2:Math.min(a,b)<=Q/2)return false;
    }
    return true;
  }
  // Exact rounded fixed-point arithmetic. All numerators nonnegative on [0,M].
  function round(n,d){check(n>=0n&&d>0n,"round domain");return (2n*n+d)/(2n*d)}
  function affine(q,o,p){return round(BigInt(q[2*o])*(M-p)+BigInt(q[2*o+1])*p,M)}
  function restore(p){return round(3n*p*p*M-2n*p*p*p,M*M)}
  function f(q,o,p,restored){const a=affine(q,o,p);return restored?restore(a):a}
  // Both affine+round and smoothstep+round are monotone (possibly decreasing
  // for affine). Endpoint image bounds thus certify the entire fixed-point interval.
  function marginCertificate(q,table,restored){
    const I=[[0n,M/4n],[3n*M/4n,M]],cells=[];
    let pass=true,minSlack=M;
    for(let o=0;o<5;o++)for(let y=0;y<2;y++){
      const target=trueNext(y,o),images=I[y].map(p=>f(q,o,p,restored)),lo=images[0]<images[1]?images[0]:images[1],hi=images[0]>images[1]?images[0]:images[1];
      const s1=lo-I[target][0],s2=I[target][1]-hi,slack=s1<s2?s1:s2;
      if(slack<minSlack)minSlack=slack;
      const ok=table[2*o+y]===target&&slack>=0n;pass&&=ok;cells.push({op:o,from:y,to:target,lo:Number(lo),hi:Number(hi),slack:Number(slack),passed:ok});
    }
    return {passed:pass,minSlack:Number(minSlack),cells};
  }
  function fixedScore(q,words,restored){
    let n=0;const outcomes=[];
    for(const word of words){let p=0n;for(const o of word)p=f(q,o,p,restored);const ok=+(+(p>=M/2n)===exact(word));n+=ok;outcomes.push(ok)}
    return {accuracy:n/words.length,outcomes};
  }
  function training(w,rows,table,arm){
    let preCert=false,trace=[];
    if(arm!=="unconstrained")project(w,table,arm==="restored");
    let initial=endpoints(w,table,arm);preCert=arm==="restored"?marginCertificate(initial,table,true).passed:signCertificate(initial,table);
    for(let t=0;t<cfg.updates;t++){
      let g=new Float64Array(10),loss=0;
      for(const r of rows.slice(t*cfg.batch,(t+1)*cfg.batch)){
        const j=2*r.o+r.y,p=sig(w[j]);
        // Local endpoint CE; restoration is a deployment operator. The constrained
        // arm projects after each identical gradient update.
        g[j]+=p-r.next;loss-=r.next*Math.log(p)+(1-r.next)*Math.log1p(-p);
      }
      for(let j=0;j<10;j++)w[j]-=cfg.lr*g[j]/cfg.batch;
      if(arm!=="unconstrained")project(w,table,arm==="restored");
      if((t+1)%16===0)trace.push({update:t+1,loss:loss/cfg.batch});
    }
    return {q:endpoints(w,table,arm),preCert,trace};
  }
  // Verify monotonicity of the integer rounded smoothstep on every grid point.
  let prev=-1n;for(let p=0n;p<=M;p++){const v=restore(p);check(v>=prev&&v>=0n&&v<=M,"restore monotonicity");prev=v}
  const results=[];
  for(const seed of cfg.seeds){
    const rows=observations(seed),inferred=infer(rows),r=rng(seed),initial=Float64Array.from({length:10},()=>.4*(r()-.5));
    check(inferred.complete,"missing transition observation");
    const heldout=rng(seed+900000),randomWords=Array.from({length:cfg.readout},()=>Array.from({length:cfg.stressDepth},()=>ri(heldout,5)));
    const stressWords=[];for(const neutral of [0,1])for(const k of [16,64,256,1024,4096]){stressWords.push(Array(k).fill(neutral),[2,...Array(k).fill(neutral)],[2,...Array(k).fill(neutral),2])}
    // Missing-coverage negative control: remove all source bit-1 rows for one op.
    check(!infer(rows.filter(x=>!(x.o===0&&x.y===1))).complete,"missing coverage not detected");
    for(const arm of cfg.arms){
      const fit=training(initial.slice(),rows,inferred.table,arm),q=fit.q,restored=arm==="restored";
      const sc=signCertificate(q,inferred.table),mc=marginCertificate(q,inferred.table,restored);
      const random=fixedScore(q,randomWords,restored),stress=fixedScore(q,stressWords,restored);
      // Corrupt a table cell; independent grammar checker must reject it.
      const bad=inferred.table.slice();bad[0]^=1;
      check(!signCertificate(q,bad)&&!marginCertificate(q,bad,restored).passed,"false table accepted");
      let loss=0;for(const row of rows){const p=clip(q[2*row.o+row.y]/Q,1e-12,1-1e-12);loss-=row.next*Math.log(p)+(1-row.next)*Math.log1p(-p)}
      results.push({seed,arm,table:inferred.table,counts:inferred.counts,endpoints:q,initialCertificate:fit.preCert,signCertificate:sc,marginCertificate:mc,randomAccuracy:random.accuracy,stressAccuracy:stress.accuracy,randomOutcomes:random.outcomes,stressOutcomes:stress.outcomes,localEndpointCE:loss/rows.length,trace:fit.trace});
    }
  }
  // Exact synthetic observable-quotient extraction. Use an integer unimodular
  // embedding x=P[s,n1,n2]. Each A=P diag(k,C) P^-1; one reset has k=0.
  // A known reset operation's unique left nullspace yields the readout up to scale.
  const mul=(A,B)=>A.map(a=>B[0].map((_,j)=>a.reduce((z,v,k)=>z+v*B[k][j],0)));
  const transpose=A=>A[0].map((_,j)=>A.map(a=>a[j]));
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),gcd=(a,b)=>b?gcd(b,a%b):Math.abs(a);
  const vScale=(a,k)=>a.map(v=>v*k);
  const quotient=[];
  for(let i=0;i<16;i++){
    const r=rng(99100+i);let P=[[1,0,0],[0,1,0],[0,0,1]],Pi=[[1,0,0],[0,1,0],[0,0,1]];
    for(let k=0;k<5;k++){let a=ri(r,3),b=(a+1+ri(r,2))%3,c=ri(r,5)-2;const E=[[1,0,0],[0,1,0],[0,0,1]],Ei=E.map(x=>x.slice());E[a][b]=c;Ei[a][b]=-c;P=mul(E,P);Pi=mul(Pi,Ei)}
    const ops=[1,1,-1,0,0].map((k,o)=>({A:mul(mul(P,[[k,0,0],[0,1,1+o],[0,0,1]]),Pi),b:mul(P,[[o>=3?-1:0],[o+2],[1]]).map(x=>x[0]),k,offset:o>=3?-1:0}));
    const cols=transpose(ops[3].A);let q=null;for(let a=0;a<3;a++)for(let b=a+1;b<3;b++){const c=cross(cols[a],cols[b]);if(c.some(Boolean))q=c}
    check(q!==null,"reset rank");const d=q.reduce((z,v)=>gcd(z,Math.abs(v)),0);q=q.map(v=>v/d);
    // Scale/sign calibrated by one labelled positive representative P e0.
    if(dot(q,P.map(x=>x[0]))<0)q=vScale(q,-1);
    check(dot(q,P.map(x=>x[0]))===1,"calibration");
    const verify=(q,ops)=>ops.every(({A,b,k,offset})=>mul([q],A)[0].every((v,j)=>v===k*q[j])&&dot(q,b)===offset);
    const pass=verify(q,ops);check(pass,"quotient extraction");
    const corrupt=ops.map(x=>({ ...x,A:x.A.map(y=>y.slice()),b:x.b.slice()}));
    const j=q.findIndex(Boolean);corrupt[0].A[j][0]+=1;
    check(!verify(q,corrupt),"leakage accepted");
    quotient.push({root:i,readout:q,operators:ops,passed:pass,leakageControlRejected:true});
  }
  const means=cfg.arms.map(arm=>{const r=results.filter(x=>x.arm===arm),avg=k=>r.reduce((s,x)=>s+x[k],0)/r.length;return {arm,signCertified:r.filter(x=>x.signCertificate).length,marginCertified:r.filter(x=>x.marginCertificate.passed).length,initialCertified:r.filter(x=>x.initialCertificate).length,randomAccuracy:avg("randomAccuracy"),stressAccuracy:avg("stressAccuracy"),localEndpointCE:avg("localEndpointCE"),minimumMarginSlack:Math.min(...r.map(x=>x.marginCertificate.minSlack))}});
  return {schema:"catloop.invariant.pilot.v1",config:cfg,means,results,quotient,integerRestoreMonotonicityGrid:Q+1,modelCalls:0,evidence:{unit:"8 paired initializations and training corpora; 16 constructed exact integer quotient fixtures",nUnits:8,primary:"all-depth fixed-point margin certificate after constrained learning",physicalDose:"96 updates, 1536 labelled local transitions per arm; identical data, optimizer, and update count; preceding state labels supplied",meaningfulEffect:"exact certificate with all ten transition cells passing",matchedShamFloor:null,comparisons:2,readout:"public development; exact certificate separate from sample performance",power:"no native model or causal inference",controls:"unconstrained local CE; sign projection; missing coverage and altered labels; exact quotient leakage control",verdict:"constructed finite algebra and exploratory structured training; semantic table learned from supervised local transitions; invariant correctness present before SGD once inferred table is projected"}};
}
console.log(JSON.stringify(catloopInvariant(),null,2));
