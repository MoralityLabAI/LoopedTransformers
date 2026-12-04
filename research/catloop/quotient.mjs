// CATLOOP-13: recurrent quotient development pilot.
function pilot13() {
  const cfg = {seeds:[401,419,443,467,491,503],width:6,updates:640,batch:12,lr:0.018,arms:["terminal","random_prefix","dense_prefix"],fit:120,dev:120,test:160,patch:64,dose:0.20};
  const H=cfg.width, B=H*H+H, head=6*B, P=head+H+1;
  const names=["neutral","flip_a","flip_b","swap","reset_a","reset_b"];
  function check(x,m){if(!x)throw Error(m)}
  function rng(seed){let s=seed>>>0;return function(){s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  function tr(s,o){if(o===0)return s;if(o===1)return s^2;if(o===2)return s^1;if(o===3)return ((s&1)<<1)|(s>>1);if(o===4)return s&1;return s&2}
  function oracle(w){return w.reduce(tr,0)}
  function reference(w){let a=0,b=0;for(const o of w){if(o===1)a=1-a;if(o===2)b=1-b;if(o===3){const t=a;a=b;b=t}if(o===4)a=0;if(o===5)b=0}return 2*a+b}
  let exactWords=0;
  function enumerate(w){check(oracle(w)===reference(w),"oracle parity");exactWords++;if(w.length<5)for(let o=0;o<6;o++)enumerate(w.concat(o))}
  enumerate([]);
  check(new Set([0,1,2,3].map(s=>[s>>1,tr(s,3)>>1].join(""))).size===4,"distinguishability");
  check(new Set([[],[1],[2],[1,2]].map(oracle)).size===4,"reachability");
  function bank(seed,n,lo,hi,tag,balanced,excluded){
    const r=rng(seed),rows=[],seen=new Set();
    for(let i=0;i<n;i++){
      let found=false;
      for(let j=0;j<4096;j++){
        const len=lo+Math.floor(r()*(hi-lo+1)),word=Array.from({length:len},()=>Math.floor(r()*6)),key=word.join("");
        if(excluded&&(excluded.has(key)||seen.has(key)))continue;
        let s=0;const ys=word.map(o=>(s=tr(s,o))>>1);
        if((balanced?s:s>>1)!==i%(balanced?4:2))continue;
        check(s===reference(word),"root label");
        rows.push({id:tag+":"+i,word,ys,state:s,pick:Math.floor(r()*len)});seen.add(key);found=true;break;
      }check(found,"sampling limit");
    }
    if(excluded)for(const k of seen)excluded.add(k);
    return {rows,seen};
  }
  const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
  const sp=x=>Math.max(0,x)+Math.log1p(Math.exp(-Math.abs(x)));
  const bit=x=>+(x>=0);
  function init(seed){const r=rng(seed),w=new Float64Array(P);for(let o=0;o<6;o++){const off=o*B;for(let j=0;j<H;j++){for(let k=0;k<H;k++)w[off+j*H+k]=(r()-.5)*.65+(j===k?0.55:0);w[off+H*H+j]=(r()-.5)*.25}}for(let j=0;j<H;j++)w[head+j]=(r()-.5)*.65;return w}
  function step(w,h,o){const a=new Float64Array(H),off=o*B;for(let j=0;j<H;j++){let z=w[off+H*H+j];for(let k=0;k<H;k++)z+=w[off+j*H+k]*h[k];a[j]=Math.tanh(z)}return a}
  function logit(w,h){let z=w[head+H];for(let j=0;j<H;j++)z+=w[head+j]*h[j];return z}
  function hidden(w,word){let h=new Float64Array(H);for(const o of word)h=step(w,h,o);return h}
  function loss(w,x,arm,g){
    const h=[new Float64Array(H)],T=x.word.length;
    for(const o of x.word)h.push(step(w,h[h.length-1],o));
    let adj=new Float64Array(H),v=0;
    for(let t=T-1;t>=0;t--){
      let sc=0;if(arm==="dense_prefix")sc=1/T;else if(arm==="random_prefix")sc=+(t===x.pick);else sc=+(t===T-1);
      if(sc){const z=logit(w,h[t+1]),y=x.ys[t],dz=sc*(sig(z)-y);v+=sc*(sp(z)-y*z);if(g){g[head+H]+=dz;for(let j=0;j<H;j++){g[head+j]+=dz*h[t+1][j];adj[j]+=dz*w[head+j]}}}
      if(g){const off=x.word[t]*B,next=new Float64Array(H);for(let j=0;j<H;j++){const q=adj[j]*(1-h[t+1][j]**2);g[off+H*H+j]+=q;for(let k=0;k<H;k++){g[off+j*H+k]+=q*h[t][k];next[k]+=q*w[off+j*H+k]}}adj=next}
    }return v;
  }
  const gradErrors={},sample=bank(123,1,6,6,"gradient",false,null).rows[0],w0=init(991);
  for(const arm of cfg.arms){
    const g=new Float64Array(P);loss(w0,sample,arm,g);let err=0;
    for(let j=0;j<P;j++){const a=w0[j],e=1e-5;w0[j]=a+e;const hi=loss(w0,sample,arm);w0[j]=a-e;const lo=loss(w0,sample,arm);w0[j]=a;err=Math.max(err,Math.abs((hi-lo)/(2*e)-g[j]))}
    check(err<1e-7,"BPTT numerical parity");gradErrors[arm]=err;
  }
  function train(w,rows,arm){
    const m=new Float64Array(P),v=new Float64Array(P),trace=[];let labels=0,tokens=0;
    for(let t=1;t<=cfg.updates;t++){
      const g=new Float64Array(P);let l=0;
      for(let i=(t-1)*cfg.batch;i<t*cfg.batch;i++){const x=rows[i];l+=loss(w,x,arm,g);tokens+=x.word.length;labels+=arm==="dense_prefix"?x.word.length:1}
      const c1=1-.9**t,c2=1-.999**t;
      for(let j=0;j<P;j++){const z=g[j]/cfg.batch;m[j]=.9*m[j]+.1*z;v[j]=.999*v[j]+.001*z*z;w[j]-=cfg.lr*(m[j]/c1)/(Math.sqrt(v[j]/c2)+1e-8)}
      if(t%80===0)trace.push(l/cfg.batch);
    }return {labels,tokens,trace};
  }
  function obs(w,h){return [bit(logit(w,h))].concat(names.map((_,o)=>bit(logit(w,step(w,h,o)))));}
  function capture(w,rows){return rows.map(x=>{const h=hidden(w,x.word);return {id:x.id,word:x.word,state:x.state,obs:obs(w,h),next:names.map((_,o)=>obs(w,step(w,h,o)))}})}
  const key=(ob,cols)=>cols.map(c=>ob[c]).join("");
  function groups(rows,cols){const g=new Map();for(const r of rows){const k=key(r.obs,cols);if(!g.has(k))g.set(k,[0,0,0,0]);g.get(k)[r.state]++}return g}
  function errors(rows,cols){let e=0;for(const a of groups(rows,cols).values())e+=a.reduce((s,x)=>s+x,0)-Math.max(...a);return e}
  function refine(rows){
    const cols=[0],trace=[];
    for(let round=0;round<2;round++){
      const before=errors(rows,cols);let best=-1,after=before;
      for(let c=1;c<=6;c++)if(!cols.includes(c)){const e=errors(rows,cols.concat(c));if(e<after){best=c;after=e}}
      if(best<0||(before-after)/rows.length<.02)break;
      let pair=null;
      for(let i=0;i<rows.length&&!pair;i++)for(let j=i+1;j<rows.length&&!pair;j++){
        const a=rows[i],b=rows[j];
        if(a.state!==b.state&&key(a.obs,cols)===key(b.obs,cols)&&a.obs[best]!==b.obs[best])pair=[a,b].map(x=>({id:x.id,word:x.word,state:x.state,obs:x.obs}));
      }
      check(pair,"missing alias witness");
      trace.push({suffix:names[best-1],beforeErrors:before,afterErrors:after,pair});cols.push(best);
    }return {cols,trace};
  }
  function fit(rows,cols){
    const dec=new Map(),counts=new Map(),tab=new Map();
    for(const [k,a] of groups(rows,cols))dec.set(k,a.indexOf(Math.max(...a)));
    for(const r of rows)for(let o=0;o<6;o++){
      const k=key(r.obs,cols)+":"+o,v=key(r.next[o],cols);if(!counts.has(k))counts.set(k,new Map());const m=counts.get(k);m.set(v,(m.get(v)||0)+1);
    }
    for(const [k,m] of counts){let best="",n=-1;for(const [v,c] of m)if(c>n||(c===n&&v<best)){best=v;n=c}tab.set(k,best)}
    return {dec,tab};
  }
  function assess(rows,cols,model){
    let vis=0,sem=0,cover=0,closure=0,successor=0;const outcomes=[];
    for(const r of rows){
      const k=key(r.obs,cols),v=+(r.obs[0]===(r.state>>1)),s=+(model.dec.get(k)===r.state);vis+=v;sem+=s;let bits="";
      for(let o=0;o<6;o++){
        const pred=model.tab.get(k+":"+o),known=+(pred!==undefined),closed=+(pred===key(r.next[o],cols)),correct=+(known&&model.dec.get(pred)===tr(r.state,o));
        cover+=known;closure+=closed;successor+=correct;bits+=""+known+closed+correct;
      }outcomes.push([r.id,r.state,k,v,s,bits]);
    }const n=rows.length;return {n,visible:vis/n,semantic:sem/n,coverage:cover/(6*n),closure:closure/(6*n),successorSemantic:successor/(6*n),alias:errors(rows,cols)/n,states:groups(rows,cols).size,outcomes};
  }
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.sqrt(dot(a,a));
  function project(v,axes){let u=v.slice();for(const a of axes){const d=dot(a,a);if(d>1e-20){const k=dot(u,a)/d;u=u.map((x,i)=>x-k*a[i])}}return u}
  function patchTest(w,rows,seed,cols){
    if(cols.length===1)return {available:false,rows:[],summary:[]};
    const o=cols[1]-1,axis=Array.from(w.slice(head,head+H)),r=rng(seed),out=[],labels=["aligned","random_null","double_null"];
    for(const x of rows){
      const h=hidden(w,x.word),hh=step(w,h,o),off=o*B;
      const g=Array.from({length:H},(_,k)=>{let z=0;for(let j=0;j<H;j++)z+=axis[j]*(1-hh[j]**2)*w[off+j*H+k];return z});
      const a=project(g,[axis]),raw=Array.from({length:H},()=>r()-.5),b=project(raw,[axis]),c=project(raw,[axis,a]);
      if([a,b,c,axis].some(v=>norm(v)<1e-9))continue;
      const current=logit(w,h),future=logit(w,hh),y=tr(x.state,o)>>1,base=bit(future)===y,edits=[];
      for(const [i,d] of [a,b,c].entries()){
        const orient=(y?-1:1)*(dot(g,d)<0?-1:1),delta=d.map(v=>v*cfg.dose*orient/norm(d)),p=Array.from(h,(v,j)=>v+delta[j]),gap=Math.abs(logit(w,p)-current),z=logit(w,step(w,p,o)),correct=bit(z)===y;
        check(gap<1e-10&&Math.abs(norm(delta)-cfg.dose)<1e-10,"matched edit");
        edits.push({arm:labels[i],gap,dose:norm(delta),futureGap:z-future,correct,corruption:base&&!correct,recovery:!base&&correct,offBox:p.some(v=>Math.abs(v)>1),radiusBefore:norm(h),radiusAfter:norm(p)})
      }out.push({id:x.id,baselineCorrect:base,edits});
    }
    const summary=[];for(const arm of labels){const v=out.flatMap(x=>x.edits).filter(x=>x.arm===arm);summary.push({arm,n:v.length,meanAbsFutureGap:v.reduce((s,x)=>s+Math.abs(x.futureGap),0)/Math.max(1,v.length),corruption:v.filter(x=>x.corruption).length,recovery:v.filter(x=>x.recovery).length,offBox:v.filter(x=>x.offBox).length,maxCurrentGap:Math.max(0,...v.map(x=>x.gap))})}
    return {available:true,suffix:names[o],rows:out,summary};
  }
  const results=[];
  for(const seed of cfg.seeds){
    const tb=bank(seed+100000,cfg.updates*cfg.batch,3,12,seed+":train",false,null),used=new Set(tb.seen);
    const f=bank(seed+200000,cfg.fit,6,16,seed+":fit",true,used).rows;
    const d=bank(seed+300000,cfg.dev,6,16,seed+":dev",true,used).rows;
    const t=bank(seed+400000,cfg.test,6,16,seed+":test",true,used).rows;
    const l=bank(seed+500000,cfg.test,24,40,seed+":long",true,used).rows;
    const p=bank(seed+600000,cfg.patch,6,16,seed+":patch",true,used).rows;
    check(used.size===tb.seen.size+cfg.fit+cfg.dev+2*cfg.test+cfg.patch,"split overlap");
    for(const arm of cfg.arms){
      const w=init(seed),training=train(w,tb.rows,arm),fc=capture(w,f),dc=capture(w,d),tc=capture(w,t),lc=capture(w,l),ref=refine(dc),base=fit(fc,[0]),fine=fit(fc,ref.cols);
      results.push({seed,arm,training:{...training,uniqueTrainWords:tb.seen.size},ref,base:assess(tc,[0],base),refined:assess(tc,ref.cols,fine),longBase:assess(lc,[0],base),longRefined:assess(lc,ref.cols,fine),patch:patchTest(w,p,seed+700000,ref.cols),weights:Array.from(w),decoder:[...fine.dec],table:[...fine.tab]});
    }
  }
  const means=[];
  for(const arm of cfg.arms){
    const r=results.filter(x=>x.arm===arm),avg=f=>r.reduce((s,x)=>s+f(x),0)/r.length;
    const edits=[];for(const a of ["aligned","random_null","double_null"]){
      const v=r.flatMap(x=>x.patch.summary).filter(x=>x.arm===a),n=v.reduce((s,x)=>s+x.n,0);
      edits.push({arm:a,n,meanAbsFutureGap:v.reduce((s,x)=>s+x.n*x.meanAbsFutureGap,0)/Math.max(1,n),corruption:v.reduce((s,x)=>s+x.corruption,0),recovery:v.reduce((s,x)=>s+x.recovery,0),offBox:v.reduce((s,x)=>s+x.offBox,0)})
    }
    means.push({arm,labels:avg(x=>x.training.labels),tokens:avg(x=>x.training.tokens),uniqueTrain:avg(x=>x.training.uniqueTrainWords),visible:avg(x=>x.refined.visible),baseSemantic:avg(x=>x.base.semantic),semantic:avg(x=>x.refined.semantic),closure:avg(x=>x.refined.closure),baseClosure:avg(x=>x.base.closure),successor:avg(x=>x.refined.successorSemantic),longVisible:avg(x=>x.longRefined.visible),longSemantic:avg(x=>x.longRefined.semantic),longClosure:avg(x=>x.longRefined.closure),suffixes:r.map(x=>x.ref.trace.map(z=>z.suffix)),edits});
  }
  return {schema:"catloop.quotient.pilot.v1",cfg,parameters:P,exactWords,oracleStates:4,oracleSuffixes:["empty","swap"],gradErrors,means,results,modelCalls:0,evidence:"public synthetic development; six paired seed/corpus units; word-disjoint readouts; no prospective power or universal certificate"};
}
console.log(JSON.stringify(pilot13()));
