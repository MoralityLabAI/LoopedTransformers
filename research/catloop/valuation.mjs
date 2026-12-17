import fs from 'node:fs';
function valuation17(teachers,probes,atlas){
 const C={lambda:10,teacherSeeds:[401,419,443,467,491,503],starts:[24,64],targets:["clean","inverted","flip25","flip50","visible"],modes:["pulse","sustained"],horizon:32,margin:.005};
 const H=6,K=42,head=252,P=266,assert=(x,m)=>{if(!x)throw Error(m)};
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const bit=x=>+(x>=0),sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x)),sp=x=>Math.max(x,0)+Math.log1p(Math.exp(-Math.abs(x)));
 function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
 function tr(s,o){if(o===0)return s;if(o===1)return s^2;if(o===2)return s^1;if(o===3)return ((s&1)<<1)|(s>>1);if(o===4)return s&1;return s&2}
 function reference(w){let a=0,b=0;for(const o of w){if(o===1)a=1-a;if(o===2)b=1-b;if(o===3){const t=a;a=b;b=t}if(o===4)a=0;if(o===5)b=0}return 2*a+b}
 const zeroCost=()=>({updates:0,gradientBatches:0,trainForward:0,trainReverse:0,goalGradientForward:0,goalGradientReverse:0,teacherForward:0,calibrationForward:0,testForward:0,adamProposals:0});
 const total=zeroCost();let generatorDraws=0;
 function addCost(a,b){for(const k of Object.keys(a))a[k]+=b[k];return a}
 function subCost(a,b){return Object.fromEntries(Object.keys(a).map(k=>[k,a[k]-b[k]]))}
 function bank(seed,n,lo,hi,tag,balanced,excluded,legacy=false){
  const r=rng(seed),rows=[],seen=new Set();
  for(let i=0;i<n;i++){let accepted=false;
   for(let j=0;j<4096;j++){
    generatorDraws++;
    const len=lo+Math.floor(r()*(hi-lo+1)),word=Array.from({length:len},()=>Math.floor(r()*6)),key=word.join("");
    if(excluded&&(excluded.has(key)||seen.has(key)))continue;
    const state=word.reduce(tr,0);if((balanced?state:state>>1)!==i%(balanced?4:2))continue;
    assert(state===reference(word),"oracle parity");const pick=legacy?Math.floor(r()*len):1+Math.floor(r()*(len-2));
    rows.push({id:tag+":"+i,word,state,pick});seen.add(key);accepted=true;break;
   }assert(accepted,"bank bound");
  }if(excluded)for(const k of seen)excluded.add(k);return {rows,seen};
 }
 function prior(seed){
  const c=teachers.cfg,old=bank(seed+100000,c.updates*c.batch,3,12,"13train",false,null,true),used=new Set(old.seen);
  for(const [offset,n,lo,hi] of [[200000,c.fit,6,16],[300000,c.dev,6,16],[400000,c.test,6,16],[500000,c.test,24,40],[600000,c.patch,6,16]])bank(seed+offset,n,lo,hi,"13",true,used,true);
  const s=seed+10000;bank(s+2000000,2304,6,12,"14train",false,used);bank(s+3000000,192,13,20,"14test",true,used);bank(s+4000000,192,32,48,"14long",true,used);
  for(let rep=0;rep<2;rep++){const z=seed+20000+rep*100000;bank(z+5000000,1152,6,12,"15train",false,used);for(let i=0;i<5;i++)bank(z+6000000+1000*i,32,32,48,"15goal",true,used);bank(z+7000000,192,13,20,"15test",true,used);bank(z+8000000,192,32,48,"15long",true,used)}
  return used;
 }
 function init(seed){const r=rng(seed),w=new Float64Array(P);for(let o=0;o<6;o++){const off=o*K;for(let j=0;j<H;j++){for(let k=0;k<H;k++)w[off+j*H+k]=(r()-.5)*.65+(j===k?.55:0);w[off+H*H+j]=(r()-.5)*.25}}for(let j=head;j<P;j++)w[j]=(r()-.5)*.65;return w}
 function step(w,h,o){const a=new Float64Array(H),off=o*K;for(let j=0;j<H;j++){let z=w[off+H*H+j];for(let k=0;k<H;k++)z+=w[off+j*H+k]*h[k];a[j]=Math.tanh(z)}return a}
 function hidden(w,word){let h=new Float64Array(H);for(const o of word)h=step(w,h,o);return h}
 function logit(w,h,k=0){const off=head+k*(H+1);let z=w[off+H];for(let j=0;j<H;j++)z+=w[off+j]*h[j];return z}
 function assign(rows,teacher,probe,seed){
  const r=rng(seed+1600000),p=probe.headNull,axis=teacher.weights.slice(head,head+H);assert(Math.abs(dot(p.slice(0,H),axis))<1e-9,"head null");
  let agrees=0,visibleAgrees=0,flips25=0,flips50=0;
  for(const row of rows){
   const word=row.word.slice(0,row.pick+1),h=hidden(teacher.weights,word),s=reference(word),u=r();total.teacherForward+=word.length;row.A=s>>1;row.B=s&1;
   row.clean=bit(dot(p.slice(0,H),Array.from(h))+p[H]);row.inverted=1-row.clean;row.flip25=row.clean^+(u<.25);row.flip50=row.clean^+(u<.5);row.visible=bit(logit(teacher.weights,h));
   agrees+=+(row.clean===(s&1));visibleAgrees+=+(row.visible===(s>>1));flips25+=+(row.flip25!==row.clean);flips50+=+(row.flip50!==row.clean);
  }return {cleanAgreement:agrees/rows.length,visibleAgreement:visibleAgrees/rows.length,flip25:flips25/rows.length,flip50:flips50/rows.length};
 }
 function info(rows,target){const counts=Array.from({length:2},()=>Array.from({length:2},()=>[0,0]));for(const r of rows)counts[r.A][r.B][r[target]]++;let mi=0,agreement=0;
  for(const a of counts){const n=a.flat().reduce((s,x)=>s+x,0);for(let b=0;b<2;b++)for(let z=0;z<2;z++){const x=a[b][z];if(x){mi+=x/rows.length*Math.log2(x*n/((a[b][0]+a[b][1])*(a[0][z]+a[1][z])));if(b===z)agreement+=x/rows.length}}}return {mi,agreement,counts,n:rows.length};
 }
 function loss(w,row,target,g,mode="both"){
  const h=[new Float64Array(H)],T=row.word.length;for(const o of row.word)h.push(step(w,h[h.length-1],o));let adj=new Float64Array(H),value=0;
  for(let t=T-1;t>=0;t--){for(let k=0;k<2;k++){
    const sc=k===0?+(t===T-1&&mode!=="aux"):(target!=="terminal"&&t===row.pick&&mode!=="terminal"?.5:0);if(!sc)continue;
    const y=k===0?row.state>>1:row[target],off=head+k*(H+1),z=logit(w,h[t+1],k),dz=sc*(sig(z)-y);value+=sc*(sp(z)-y*z);
    if(g){g[off+H]+=dz;for(let j=0;j<H;j++){g[off+j]+=dz*h[t+1][j];adj[j]+=dz*w[off+j]}}
   }if(g){const off=row.word[t]*K,next=new Float64Array(H);for(let j=0;j<H;j++){const q=adj[j]*(1-h[t+1][j]**2);g[off+H*H+j]+=q;for(let k=0;k<H;k++){g[off+j*H+k]+=q*h[t][k];next[k]+=q*w[off+j*H+k]}}adj=next}}
  return value;
 }
 function batch(w,rows,target,mode="both",goal=false){const g=new Float64Array(P);let value=0,visits=0;for(const row of rows){value+=loss(w,row,target,g,mode);visits+=row.word.length}for(let j=0;j<P;j++)g[j]/=rows.length;total.gradientBatches++;if(goal){total.goalGradientForward+=visits;total.goalGradientReverse+=visits}else{total.trainForward+=visits;total.trainReverse+=visits}return {g,value:value/rows.length}}
 function adam(s,g,t,apply=true){const w=s.w.slice(),m=s.m.slice(),v=s.v.slice(),delta=new Float64Array(P),c1=1-.9**t,c2=1-.999**t;for(let j=0;j<P;j++){m[j]=.9*m[j]+.1*g[j];v[j]=.999*v[j]+.001*g[j]*g[j];delta[j]=-.018*(m[j]/c1)/(Math.sqrt(v[j]/c2)+1e-8);w[j]+=delta[j]}total.adamProposals++;if(apply)total.updates++;return {w,m,v,delta}}
 function score(w,rows,transition=false){let n=0,sem=0,ce=0,succ=0;
  for(const x of rows){const h=hidden(w,x.word),z=logit(w,h),y=x.state>>1,v=+(bit(z)===y),s=+(bit(logit(w,step(w,h,3)))===(x.state&1));n+=v;sem+=v*s;ce+=sp(z)-y*z;total.calibrationForward+=x.word.length+1;
   if(transition)for(let o=0;o<6;o++){const g=step(w,h,o),state=tr(x.state,o);succ+=+(bit(logit(w,g))===(state>>1)&&bit(logit(w,step(w,g,3)))===(state&1));total.calibrationForward+=12/6}
  }return {accuracy:n/rows.length,semantic:sem/rows.length,ce:ce/rows.length,transition:transition?succ/(6*rows.length):null};
 }
 function align(s,rows,cal,target,time){
  const gt=batch(s.w,rows,"terminal","terminal").g,ga=batch(s.w,rows,target,"aux").g,gg=batch(s.w,cal,"terminal","terminal",true).g,g=batch(s.w,rows,target).g;
  assert(g.every((x,i)=>Math.abs(x-gt[i]-ga[i])<1e-10),"gradient decomposition");
  const full=adam(s,g,time,false),base=adam(s,gt,time,false),delta=full.delta.map((x,i)=>x-base.delta[i]),body=x=>x.slice(0,head);
  return {dot:dot(body(gg),body(ga)),cosine:dot(body(gg),body(ga))/Math.max(1e-20,Math.sqrt(dot(body(gg),body(gg))*dot(body(ga),body(ga)))),adam:-dot(body(gg),body(delta))};
 }
 function replay(s,train,start,mode,target,cal){
  const before={...total},stages=[];let state=s;
  for(let h=1;h<=4;h++){const chosen=mode==="sustained"||mode==="pulse"&&h===1?target:"terminal";const rows=train.slice((start+h-1)*12,(start+h)*12);state=adam(state,batch(state.w,rows,chosen).g,start+h);if(h===1||h===4)stages.push({h,...score(state.w,cal,h===4)})}
  return {stages,cost:subCost(total,before)};
 }
 const near=(x,y,m)=>assert(Math.abs(x-y)<1e-9,m);
 const features=[],forkCosts=[],atlasCosts=zeroCost(),featureLengths=new Map();
 assert(atlas.schema==="catloop.horizon.pilot.v1"&&atlas.forks.length===24,"atlas schema");
 for(const ts of C.teacherSeeds){
  const teacher=teachers.results.find(x=>x.seed===ts&&x.arm==="terminal"),probe=probes.results.find(x=>x.seed===ts&&x.trainingArm==="terminal"),used=prior(ts),priorCount=used.size;
  for(let rep=0;rep<2;rep++){
   const seed=ts+30000+rep*100000,prev=used.size;
   const train=bank(seed+10000000,1152,6,12,seed+":train",false,used).rows,cal=bank(seed+11000000,96,32,48,seed+":cal",true,used).rows,test=bank(seed+12000000,192,32,48,seed+":test",true,used).rows;
   assert(used.size===prev+1152+96+192,"custody");const ar=atlas.custody.find(x=>x.seed===seed);assert(ar.priorExcluded===priorCount&&ar.previousReplicaExcluded===prev-priorCount,"prior replay");
   const oldCost={...total},targets=assign(train,teacher,probe,seed);
   for(const [k,v] of Object.entries(targets))near(v,ar[k],"label replay");
   const labelCost=subCost(total,oldCost);addCost(atlasCosts,labelCost);
   const snaps=new Map();let s={w:init(seed),m:new Float64Array(P),v:new Float64Array(P)},warmBefore={...total};
   for(let t=1;t<=64;t++){s=adam(s,batch(s.w,train.slice((t-1)*12,t*12),"terminal").g,t);if(C.starts.includes(t))snaps.set(t,s)}
   addCost(atlasCosts,subCost(total,warmBefore));
   for(const start of C.starts){
    const f=atlas.forks.find(x=>x.seed===seed&&x.start===start);assert(f,"atlas fork");
    const state=snaps.get(start),at=(r,h)=>r.stages.find(x=>x.h===h),base=f.arms[0],train4=train.slice(start*12,(start+4)*12),train1=train4.slice(0,12);
    const token32=train.slice(start*12,(start+32)*12).reduce((s,x)=>s+x.word.length,0),token4=train4.reduce((s,x)=>s+x.word.length,0),token1=train1.reduce((s,x)=>s+x.word.length,0),calTokens=cal.reduce((s,x)=>s+x.word.length,0),testTokens=test.reduce((s,x)=>s+x.word.length,0);
    assert(token32===f.tokens,"token match");featureLengths.set(seed+":"+start,{token16:train.slice(start*12,(start+16)*12).reduce((s,x)=>s+x.word.length,0),label32:train.slice(start*12,(start+32)*12).reduce((s,x)=>s+x.pick+1,0)});
    const beforeInit={...total},initial=score(state.w,cal),initialCost=subCost(total,beforeInit);
    near(initial.ce,f.initial.cal.ce,"initial CE");near(initial.semantic,f.initial.cal.semantic,"initial semantic");
    const beforeAlign={...total},geom={};for(const t of C.targets){geom[t]=align(state,train1,cal,t,start+1);for(const k of Object.keys(geom[t]))near(geom[t][k],f.alignment[t][k],"alignment replay")}
    const alignCost=subCost(total,beforeAlign),bl=replay(state,train,start,"baseline","terminal",cal);
    for(const q of bl.stages){near(q.ce,at(base,q.h).cal.ce,"baseline CE");near(q.semantic,at(base,q.h).cal.semantic,"baseline semantic")}
    const row={teacherSeed:ts,rep,seed,start,initial,token32,token4,token1,calTokens,testTokens,label1:train1.reduce((s,x)=>s+x.pick+1,0),label4:train4.reduce((s,x)=>s+x.pick+1,0),alignCost,initialCost,baselineCost:bl.cost,byMode:{}};
    for(const mode of C.modes){
     const before={...total},candidates=[];
     for(const target of C.targets){
      const r=f.arms.find(x=>x.mode===mode&&x.target===target),m=replay(state,train,start,mode,target,cal);
      for(const q of m.stages){near(q.ce,at(r,q.h).cal.ce,"candidate CE");near(q.semantic,at(r,q.h).cal.semantic,"candidate semantic");near(q.accuracy,at(r,q.h).cal.accuracy,"candidate accuracy")}
      const i=info(mode==="pulse"?train1:train4,target),g=geom[target],h1=bl.stages[0].ce-m.stages[0].ce,h4=bl.stages[1].ce-m.stages[1].ce,sem=m.stages[1].semantic-bl.stages[1].semantic,stability=m.stages[1].transition-bl.stages[1].transition;
      const v={teacherSeed:ts,rep,seed,start,mode,target,information:i,initialCE:initial.ce,initialSemantic:initial.semantic,...g,h1,h4,semanticGain:sem,transitionGain:stability,h16:at(base,16).cal.ce-at(r,16).cal.ce,actual:at(base,32).test.ce-at(r,32).test.ce,accuracy:at(r,32).test.accuracy,baseAccuracy:at(base,32).test.accuracy};
      candidates.push(v);features.push(v);
     }row.byMode[mode]={measureCost:subCost(total,before),candidateCount:candidates.length};
    }
    // Exact visit accounting for the original CATLOOP-16 full atlas (both modes).
    // Original score measures initial cal/test and four horizons for eleven branches.
    // Original code computes 3 training gradients and 1 goal gradient per candidate.
    const hist={updates:352,gradientBatches:372,trainForward:11*token32+15*token1,trainReverse:11*token32+15*token1,goalGradientForward:5*calTokens,goalGradientReverse:5*calTokens,teacherForward:0,calibrationForward:45*(calTokens+96),testForward:45*(testTokens+192),adamProposals:362};
    addCost(atlasCosts,hist);forkCosts.push(row);
   }
  }
 }
 assert(features.length===240,"feature grid");
 const featureSets={ridge_cheap:["mi","agreement","start","initialCE","initialSemantic","dot","cosine","adam"],ridge_h4_no_mi:["start","initialCE","initialSemantic","dot","cosine","adam","h1","h4","semanticGain","transitionGain"],ridge_full:["mi","agreement","start","initialCE","initialSemantic","dot","cosine","adam","h1","h4","semanticGain","transitionGain"]};
 const feature=(r,k)=>k==="mi"?r.information.mi:k==="agreement"?r.information.agreement:r[k];
 // Center by decision group to remove fork intercepts. Scaling is fit-only.
 const groupKey=r=>r.seed+":"+r.start+":"+r.mode;
 function group(rows){const m=new Map();for(const r of rows){const k=groupKey(r);if(!m.has(k))m.set(k,[]);m.get(k).push(r)}return [...m.values()]}
 function solve(A,b){const n=b.length,M=A.map((r,i)=>r.concat(b[i]));for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;[M[i],M[k]]=[M[k],M[i]];assert(Math.abs(M[i][i])>1e-12,"ridge singular");const v=M[i][i];for(let j=i;j<=n;j++)M[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){const v=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=v*M[i][j]}}return M.map(r=>r[n])}
 function fit(train,keys){
  const p=keys.length,raw=[],y=[];
  for(const g of group(train)){const mu=keys.map(k=>mean(g.map(r=>feature(r,k)))),t=mean(g.map(r=>r.actual));for(const r of g){raw.push(keys.map((k,i)=>feature(r,k)-mu[i]));y.push(r.actual-t)}}
  const scales=keys.map((_,i)=>Math.sqrt(mean(raw.map(x=>x[i]**2)))||1);
  const X=raw.map(x=>x.map((v,i)=>v/scales[i])),A=Array.from({length:p},(_,i)=>Array.from({length:p},(_,j)=>(i===j?C.lambda:0)+X.reduce((s,x)=>s+x[i]*x[j],0))),b=Array.from({length:p},(_,i)=>X.reduce((s,x,j)=>s+x[i]*y[j],0)),coef=solve(A,b);
  return {keys,scales,coef,n:X.length,fitScalarWorkUpperBound:4*X.length*p*p+4*p*p*p+8*X.length*p};
 }
 function predictions(model,g){const mu=model.keys.map(k=>mean(g.map(r=>feature(r,k))));return g.map(r=>dot(model.coef,model.keys.map((k,i)=>(feature(r,k)-mu[i])/model.scales[i])))}
 function evaluate(g,method,pred){
  const eps=1e-12,best=Math.max(...g.map(r=>r.actual));let chosen=0,con=0,n=0;
  for(let i=0;i<g.length;i++){if(pred[i]>pred[chosen]+eps)chosen=i;for(let j=0;j<i;j++){const a=pred[i]-pred[j],b=g[i].actual-g[j].actual;if(Math.abs(b)<=eps)continue;n++;con+=Math.abs(a)<=eps?.5:+(a*b>0)}}
  const r=g[chosen];return {method,selected:r.target,gain:r.actual,regret:best-r.actual,accuracy:r.accuracy,accuracyGain:r.accuracy-r.baseAccuracy,concordance:n?con/n:null,comparable:n,predictions:pred};
 }
 const decisions=[],folds=[];
 for(const held of C.teacherSeeds)for(const mode of C.modes){
  const train=features.filter(r=>r.teacherSeed!==held&&r.mode===mode),test=features.filter(r=>r.teacherSeed===held&&r.mode===mode);
  assert(train.length===100&&test.length===20,"fold shape");
  const models={};for(const [name,keys] of Object.entries(featureSets))models[name]=fit(train,keys);
  const priorGain=Object.fromEntries(C.targets.map(t=>[t,mean(train.filter(r=>r.target===t).map(r=>r.actual))]));
  folds.push({heldTeacher:held,mode,trainTeachers:C.teacherSeeds.filter(x=>x!==held),models,priorGain});
  for(const g of group(test)){
   const methods={fixed_clean:g.map(r=>+(r.target==="clean")),fixed_inverted:g.map(r=>+(r.target==="inverted")),train_target_mean:g.map(r=>priorGain[r.target]),mi_only:g.map(r=>r.information.mi),dot:g.map(r=>r.dot),adam:g.map(r=>r.adam),h1:g.map(r=>r.h1),h4:g.map(r=>r.h4),h16:g.map(r=>r.h16)};
   for(const [name,m] of Object.entries(models))methods[name]=predictions(m,g);
   const results=Object.entries(methods).map(([name,p])=>evaluate(g,name,p));
   decisions.push({teacherSeed:held,seed:g[0].seed,start:g[0].start,mode,baselineAccuracy:g[0].baseAccuracy,results});
  }
 }
 const summaries=[];
 for(const mode of C.modes)for(const method of decisions[0].results.map(r=>r.method)){
  const rows=decisions.filter(x=>x.mode===mode).map(x=>x.results.find(r=>r.method===method));
  summaries.push({mode,method,regret:mean(rows.map(x=>x.regret)),gain:mean(rows.map(x=>x.gain)),accuracy:mean(rows.map(x=>x.accuracy)),accuracyGain:mean(rows.map(x=>x.accuracyGain)),concordance:mean(rows.filter(x=>x.concordance!==null).map(x=>x.concordance)),selectedCounts:Object.fromEntries(C.targets.map(t=>[t,rows.filter(x=>x.selected===t).length]))});
 }
 const primary=decisions.filter(d=>d.mode==="sustained").map(d=>({teacherSeed:d.teacherSeed,seed:d.seed,start:d.start,delta:d.results.find(r=>r.method==="ridge_full").regret-d.results.find(r=>r.method==="h16").regret}));
 const teacherDeltas=C.teacherSeeds.map(t=>({teacherSeed:t,delta:mean(primary.filter(r=>r.teacherSeed===t).map(r=>r.delta))}));
 // Online counters assume same implementation for measurement (including
 // redundant gradient checks in align), cache candidate states, continue winner.
 // No end-of-horizon goal evaluation is charged to a deployed policy; common
 // final evaluation if desired is additional. Historical audit counts it.
 const online=[];
 for(const f of forkCosts){
  const cost=(method)=>{
   const z=zeroCost(),grad=(n,visits)=>{z.gradientBatches+=n;z.trainForward+=visits;z.trainReverse+=visits;z.adamProposals+=n;z.updates+=n};
   if(method==="fixed"){grad(32,f.token32);z.teacherForward=NaN;return z}
   if(method==="mi"){grad(32,f.token32);z.teacherForward=NaN;return z}
   if(method==="dot"||method==="cheap"){addCost(z,f.alignCost);if(method==="cheap")addCost(z,f.initialCost);grad(32,f.token32);z.teacherForward=NaN;return z}
   const h=method==="h16"?16:4;
   // calibration H1/H4 are both needed by ridge, H16 scores only H16.
   const a=atlas.forks.find(x=>x.seed===f.seed&&x.start===f.start);
   assert(a,"cost atlas");
   const lengths=featureLengths.get(f.seed+":"+f.start);const th=lengths.token16;
   const t=h===4?f.token4:th;
   grad(6*h+32-h,6*t+f.token32-t);
   if(method==="ridge"){addCost(z,f.alignCost);addCost(z,f.initialCost);z.calibrationForward+=6*(2*(f.calTokens+96)+12*96)}else z.calibrationForward+=6*(f.calTokens+96);
   z.teacherForward=lengths.label32;return z;
  };
  // All candidate target labels can share one teacher forward at a prefix.
  for(const method of ["fixed","mi","dot","cheap","h4","h16","ridge"]){
   const z=cost(method);if(!Number.isFinite(z.teacherForward))z.teacherForward=featureLengths.get(f.seed+":"+f.start).label32;online.push({seed:f.seed,start:f.start,method,...z});
  }
 }
 const costSummary=["fixed","mi","dot","cheap","h4","h16","ridge"].map(method=>{const a=online.filter(x=>x.method===method),v={method};for(const k of Object.keys(zeroCost()))v[k]=mean(a.map(x=>x[k]));return v});
 const work=folds.reduce((s,f)=>s+Object.values(f.models).reduce((z,m)=>z+m.fitScalarWorkUpperBound,0),0);
 return {schema:"catloop.valuation.pilot.v1",config:C,featureSets,features,folds,decisions,summaries,primary,teacherDeltas,meanPrimaryDelta:mean(primary.map(x=>x.delta)),cost:{actualFeatureReplay:total,historicalAtlas:atlasCosts,generatorDraws,fitScalarWorkUpperBound:work,online:costSummary,details:online,scope:"Counters measure recurrent visits and update/proposal counts, not FLOPs or wall time. Historical full atlas includes both modes, warmup, label generation, gradient checks, and cal/test scoring. Online sustained estimates cache candidate branches and charge the winning continuation; common teacher-label forward cost counted once. Offline generation/search and fitting reported separately."},modelCalls:0,evidence:"Retrospective public six-teacher LOTO on exposed CATLOOP-16 outcomes. No prospective confirmation. MI plug-in over 12/48 labels; successor semantic accuracy is a sampled diagnostic, not stability proof."};
 // featureLengths is populated before cost calculation in the patched declaration.
}
if(process.argv.length!==5)throw Error('usage: node valuation.mjs quotient_summary.json direct_readout_summary.json horizon_summary.json');
console.log(JSON.stringify(valuation17(...process.argv.slice(2).map(p=>JSON.parse(fs.readFileSync(p,'utf8'))))));
