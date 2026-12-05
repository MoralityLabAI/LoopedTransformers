import fs from 'node:fs';
function horizon16(teachers,probes){
 const cfg={teacherSeeds:[401,419,443,467,491,503],replicas:2,width:6,batch:12,lr:.018,auxWeight:.5,starts:[24,64],horizons:[1,4,16,32],targets:["clean","inverted","flip25","flip50","visible"],modes:["pulse","sustained"],calibration:96,test:192};
 const H=cfg.width,K=H*H+H,head=6*K,P=head+2*(H+1),check=(x,m)=>{if(!x)throw Error(m)};
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),bit=x=>+(x>=0),sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x)),sp=x=>Math.max(0,x)+Math.log1p(Math.exp(-Math.abs(x)));
 function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
 function tr(s,o){if(o===0)return s;if(o===1)return s^2;if(o===2)return s^1;if(o===3)return ((s&1)<<1)|(s>>1);if(o===4)return s&1;return s&2}
 function reference(w){let a=0,b=0;for(const o of w){if(o===1)a=1-a;if(o===2)b=1-b;if(o===3){const t=a;a=b;b=t}if(o===4)a=0;if(o===5)b=0}return 2*a+b}
 function bank(seed,n,lo,hi,tag,balanced,excluded,legacy=false){
  const r=rng(seed),rows=[],seen=new Set();
  for(let i=0;i<n;i++){
   let accepted=false;
   for(let j=0;j<4096;j++){
    const len=lo+Math.floor(r()*(hi-lo+1)),word=Array.from({length:len},()=>Math.floor(r()*6)),key=word.join("");
    if(excluded&&(excluded.has(key)||seen.has(key)))continue;
    const state=word.reduce(tr,0);
    if((balanced?state:state>>1)!==i%(balanced?4:2))continue;
    check(state===reference(word),"oracle parity");
    const pick=legacy?Math.floor(r()*len):1+Math.floor(r()*(len-2));
    rows.push({id:tag+":"+i,word,state,pick});seen.add(key);accepted=true;break;
   }check(accepted,"bank bound");
  }if(excluded)for(const k of seen)excluded.add(k);return {rows,seen};
 }
 function prior(seed){
  const c=teachers.cfg,old=bank(seed+100000,c.updates*c.batch,3,12,"13train",false,null,true),used=new Set(old.seen);
  for(const [offset,n,lo,hi] of [[200000,c.fit,6,16],[300000,c.dev,6,16],[400000,c.test,6,16],[500000,c.test,24,40],[600000,c.patch,6,16]])bank(seed+offset,n,lo,hi,"13",true,used,true);
  const s=seed+10000;
  bank(s+2000000,2304,6,12,"14train",false,used);bank(s+3000000,192,13,20,"14test",true,used);bank(s+4000000,192,32,48,"14long",true,used);
  for(let rep=0;rep<2;rep++){
   const z=seed+20000+rep*100000;
   bank(z+5000000,1152,6,12,"15train",false,used);
   for(let i=0;i<5;i++)bank(z+6000000+1000*i,32,32,48,"15goal",true,used);
   bank(z+7000000,192,13,20,"15test",true,used);bank(z+8000000,192,32,48,"15long",true,used);
  }return used;
 }
 function init(seed){
  const r=rng(seed),w=new Float64Array(P);
  for(let o=0;o<6;o++){const off=o*K;for(let j=0;j<H;j++){for(let k=0;k<H;k++)w[off+j*H+k]=(r()-.5)*.65+(j===k?.55:0);w[off+H*H+j]=(r()-.5)*.25}}
  for(let j=head;j<P;j++)w[j]=(r()-.5)*.65;return w;
 }
 function step(w,h,o){const a=new Float64Array(H),off=o*K;for(let j=0;j<H;j++){let z=w[off+H*H+j];for(let k=0;k<H;k++)z+=w[off+j*H+k]*h[k];a[j]=Math.tanh(z)}return a}
 function hidden(w,word){let h=new Float64Array(H);for(const o of word)h=step(w,h,o);return h}
 function logit(w,h,k=0){const off=head+k*(H+1);let z=w[off+H];for(let j=0;j<H;j++)z+=w[off+j]*h[j];return z}
 function assign(rows,teacher,probe,seed){
  const r=rng(seed+1600000),p=probe.headNull,axis=teacher.weights.slice(head,head+H);
  check(p.length===H+1&&Math.abs(dot(p.slice(0,H),axis))<1e-9,"head null");
  let agrees=0,visibleAgrees=0,flips25=0,flips50=0;
  for(const row of rows){
   const word=row.word.slice(0,row.pick+1),h=hidden(teacher.weights,word),s=reference(word),u=r();
   row.clean=bit(dot(p.slice(0,H),Array.from(h))+p[H]);row.inverted=1-row.clean;row.flip25=row.clean^+(u<.25);row.flip50=row.clean^+(u<.5);row.visible=bit(logit(teacher.weights,h));
   agrees+=+(row.clean===(s&1));visibleAgrees+=+(row.visible===(s>>1));flips25+=+(row.flip25!==row.clean);flips50+=+(row.flip50!==row.clean);
  }return {labels:rows.length,cleanAgreement:agrees/rows.length,visibleAgreement:visibleAgrees/rows.length,flip25:flips25/rows.length,flip50:flips50/rows.length};
 }
 function loss(w,row,target,g,mode="both"){
  const h=[new Float64Array(H)],T=row.word.length;for(const o of row.word)h.push(step(w,h[h.length-1],o));
  let adj=new Float64Array(H),value=0;
  for(let t=T-1;t>=0;t--){
   for(let k=0;k<2;k++){
    const sc=k===0?+(t===T-1&&mode!=="aux"):(target!=="terminal"&&t===row.pick&&mode!=="terminal"?cfg.auxWeight:0);
    if(!sc)continue;
    const y=k===0?row.state>>1:row[target],off=head+k*(H+1),z=logit(w,h[t+1],k),dz=sc*(sig(z)-y);
    value+=sc*(sp(z)-y*z);
    if(g){g[off+H]+=dz;for(let j=0;j<H;j++){g[off+j]+=dz*h[t+1][j];adj[j]+=dz*w[off+j]}}
   }
   if(g){const off=row.word[t]*K,next=new Float64Array(H);for(let j=0;j<H;j++){const q=adj[j]*(1-h[t+1][j]**2);g[off+H*H+j]+=q;for(let k=0;k<H;k++){g[off+j*H+k]+=q*h[t][k];next[k]+=q*w[off+j*H+k]}}adj=next}
  }return value;
 }
 function batch(w,rows,target,mode="both",gradient=true){
  const g=gradient?new Float64Array(P):null;let value=0;
  for(const row of rows)value+=loss(w,row,target,g,mode);
  if(g)for(let j=0;j<P;j++)g[j]/=rows.length;return {g,value:value/rows.length};
 }
 function adam(state,g,t){
  const w=state.w.slice(),m=state.m.slice(),v=state.v.slice(),delta=new Float64Array(P),c1=1-.9**t,c2=1-.999**t;
  for(let j=0;j<P;j++){m[j]=.9*m[j]+.1*g[j];v[j]=.999*v[j]+.001*g[j]*g[j];delta[j]=-cfg.lr*(m[j]/c1)/(Math.sqrt(v[j]/c2)+1e-8);w[j]+=delta[j]}
  return {w,m,v,delta};
 }
 function score(w,rows){
  let n=0,semantic=0,ce=0;const bits=[];
  for(const x of rows){const h=hidden(w,x.word),z=logit(w,h),y=x.state>>1,v=+(bit(z)===y),s=+(bit(logit(w,step(w,h,3)))===(x.state&1));n+=v;semantic+=v*s;ce+=sp(z)-y*z;bits.push(""+v+s)}
  return {accuracy:n/rows.length,semantic:semantic/rows.length,ce:ce/rows.length,bits};
 }
 function alignment(state,rows,goal,target,time){
  const gt=batch(state.w,rows,"terminal","terminal").g,ga=batch(state.w,rows,target,"aux").g,gg=batch(state.w,goal,"terminal","terminal").g,g=batch(state.w,rows,target).g;
  check(g.every((x,i)=>Math.abs(x-gt[i]-ga[i])<1e-10),"gradient decomposition");
  const full=adam(state,g,time),base=adam(state,gt,time),delta=full.delta.map((x,i)=>x-base.delta[i]),body=x=>x.slice(0,head);
  return {dot:dot(body(gg),body(ga)),cosine:dot(body(gg),body(ga))/Math.max(1e-20,Math.sqrt(dot(body(gg),body(gg))*dot(body(ga),body(ga)))),adam:-dot(body(gg),body(delta))};
 }
 function rollout(state,train,start,mode,target,cal,test){
  let s=state;const stages=[];let aux=0;
  for(let h=1;h<=32;h++){
   const active=mode==="sustained"||mode==="pulse"&&h===1,chosen=active?target:"terminal",rows=train.slice((start+h-1)*cfg.batch,(start+h)*cfg.batch);
   if(active)aux+=rows.length;
   s=adam(s,batch(s.w,rows,chosen).g,start+h);
   if(cfg.horizons.includes(h))stages.push({h,auxLabels:aux,cal:score(s.w,cal),test:score(s.w,test)});
  }return {mode,target,stages};
 }
 function ranks(fork,mode){
  const rows=fork.arms.filter(x=>x.mode===mode),base=fork.arms[0],at=(x,h)=>x.stages.find(z=>z.h===h);
  const values=rows.map(x=>({target:x.target,actual:at(base,32).test.ce-at(x,32).test.ce,dot:fork.alignment[x.target].dot,adam:fork.alignment[x.target].adam,h1:at(base,1).cal.ce-at(x,1).cal.ce,h4:at(base,4).cal.ce-at(x,4).cal.ce,h16:at(base,16).cal.ce-at(x,16).cal.ce}));
  const eps=1e-12,best=Math.max(...values.map(x=>x.actual)),forecasts=[];
  for(const method of ["dot","adam","h1","h4","h16"]){
   let concordant=0,comparable=0,predTies=0,actualTies=0;
   for(let i=0;i<values.length;i++)for(let j=0;j<i;j++){
    const a=values[i][method]-values[j][method],b=values[i].actual-values[j].actual;
    if(Math.abs(b)<=eps){actualTies++;continue}
    comparable++;if(Math.abs(a)<=eps){predTies++;concordant+=.5}else if(a*b>0)concordant++;
   }
   const chosen=values.reduce((best,x)=>x[method]>best[method]?x:best);
   forecasts.push({method,selected:chosen.target,selectedValue:chosen.actual,regret:best-chosen.actual,concordant,comparable,predTies,actualTies,concordance:comparable?concordant/comparable:null});
  }return {mode,values,forecasts};
 }
 check(teachers.schema==="catloop.quotient.pilot.v1"&&probes.schema==="bpd.catloop.direct_readout.v1","source schemas");
 const forks=[],custody=[],gradErrors={};
 for(const teacherSeed of cfg.teacherSeeds){
  const teacher=teachers.results.find(x=>x.seed===teacherSeed&&x.arm==="terminal"),probe=probes.results.find(x=>x.seed===teacherSeed&&x.trainingArm==="terminal");
  check(teacher&&probe&&teacher.weights.length===head+H+1,"teacher shape");
  const used=prior(teacherSeed),initialPrior=used.size;
  for(let rep=0;rep<cfg.replicas;rep++){
   const seed=teacherSeed+30000+rep*100000,priorCount=used.size;
   const train=bank(seed+10000000,96*cfg.batch,6,12,seed+":train",false,used).rows,cal=bank(seed+11000000,cfg.calibration,32,48,seed+":cal",true,used).rows,test=bank(seed+12000000,cfg.test,32,48,seed+":test",true,used).rows;
   check(used.size===priorCount+train.length+cal.length+test.length,"word custody");
   const info=assign(train,teacher,probe,seed);
   custody.push({teacherSeed,rep,seed,priorExcluded:initialPrior,previousReplicaExcluded:priorCount-initialPrior,...info,tokens:train.reduce((s,x)=>s+x.word.length,0)});
   if(teacherSeed===cfg.teacherSeeds[0]&&rep===0){
    for(const target of ["terminal",...cfg.targets]){
     const w=init(seed),g=new Float64Array(P),row=train[0];loss(w,row,target,g);let max=0;
     for(let j=0;j<P;j++){const z=w[j],e=1e-5;w[j]=z+e;const a=loss(w,row,target);w[j]=z-e;const b=loss(w,row,target);w[j]=z;max=Math.max(max,Math.abs((a-b)/(2*e)-g[j]))}
     check(max<1e-7,"finite difference");gradErrors[target]=max;
    }
   }
   let state={w:init(seed),m:new Float64Array(P),v:new Float64Array(P)};
   const snapshots=new Map();
   for(let t=1;t<=64;t++){state=adam(state,batch(state.w,train.slice((t-1)*cfg.batch,t*cfg.batch),"terminal").g,t);if(cfg.starts.includes(t))snapshots.set(t,state)}
   for(const start of cfg.starts){
    const snap=snapshots.get(start),first=train.slice(start*cfg.batch,(start+1)*cfg.batch);
    const fork={teacherSeed,rep,seed,start,initial:{cal:score(snap.w,cal),test:score(snap.w,test)},tokens:train.slice(start*cfg.batch,(start+32)*cfg.batch).reduce((s,x)=>s+x.word.length,0),alignment:{},arms:[]};
    for(const target of cfg.targets)fork.alignment[target]=alignment(snap,first,cal,target,start+1);
    fork.arms.push(rollout(snap,train,start,"baseline","terminal",cal,test));
    for(const mode of cfg.modes)for(const target of cfg.targets)fork.arms.push(rollout(snap,train,start,mode,target,cal,test));
    for(const target of cfg.targets){const a=fork.arms.find(x=>x.mode==="pulse"&&x.target===target),b=fork.arms.find(x=>x.mode==="sustained"&&x.target===target);check(JSON.stringify(a.stages[0])===JSON.stringify(b.stages[0]),"pulse/sustained first update");}
    fork.rankings=cfg.modes.map(mode=>ranks(fork,mode));forks.push(fork);
   }
  }
 }
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,means=[],rankSummary=[];
 for(const start of cfg.starts)for(const mode of ["baseline",...cfg.modes])for(const target of mode==="baseline"?["terminal"]:cfg.targets)for(const h of cfg.horizons){
  const a=forks.filter(x=>x.start===start).map(x=>{const r=x.arms.find(z=>z.mode===mode&&z.target===target).stages.find(z=>z.h===h),base=x.arms[0].stages.find(z=>z.h===h);return {accuracy:r.test.accuracy,semantic:r.test.semantic,ce:r.test.ce,accuracyGain:r.test.accuracy-base.test.accuracy,ceGain:base.test.ce-r.test.ce}});
  means.push({start,mode,target,h,accuracy:mean(a.map(x=>x.accuracy)),semantic:mean(a.map(x=>x.semantic)),ce:mean(a.map(x=>x.ce)),accuracyGain:mean(a.map(x=>x.accuracyGain)),ceGain:mean(a.map(x=>x.ceGain))});
 }
 for(const start of cfg.starts)for(const mode of cfg.modes)for(const method of ["dot","adam","h1","h4","h16"]){
  const a=forks.filter(x=>x.start===start).map(x=>x.rankings.find(z=>z.mode===mode).forecasts.find(z=>z.method===method));
  rankSummary.push({start,mode,method,meanConcordance:mean(a.filter(x=>x.concordance!==null).map(x=>x.concordance)),meanRegret:mean(a.map(x=>x.regret)),meanSelectedValue:mean(a.map(x=>x.selectedValue)),comparablePairs:a.reduce((s,x)=>s+x.comparable,0),predictionTies:a.reduce((s,x)=>s+x.predTies,0)});
 }
 const primary=forks.filter(x=>x.start===24).map(x=>{const f=target=>x.arms.find(z=>z.mode==="sustained"&&z.target===target).stages.at(-1).test.accuracy;return {teacherSeed:x.teacherSeed,rep:x.rep,seed:x.seed,clean:f("clean"),flip50:f("flip50"),delta:f("clean")-f("flip50")}});
 const clusters=cfg.teacherSeeds.map(s=>({teacherSeed:s,meanDelta:mean(primary.filter(x=>x.teacherSeed===s).map(x=>x.delta))}));
 return {schema:"catloop.horizon.pilot.v1",cfg,parameters:P,modelCalls:0,gradientErrors:gradErrors,custody,means,rankSummary,primary,clusters,forks,evidence:{unit:"12 student units nested in six fixed teacher clusters; two correlated forks per unit",primary:"start24 sustained clean vs flip50 long accuracy at H32",minEffect:.05,readout:"public development, new disjoint full words; no sealed confirmation",scope:"forecast scores are observational on known future training batches; H4/H16 require actual branch rollouts; regret uses independent readout hindsight, not deployment performance",dose:"within each mode equal labels; pulse uses 12 auxiliary labels; sustained uses 384 at H32; terminal has none"}};
}
if(process.argv.length!==4)throw Error('usage: node horizon.mjs quotient_summary.json direct_readout_summary.json');
console.log(JSON.stringify(horizon16(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),JSON.parse(fs.readFileSync(process.argv[3],'utf8')))));
