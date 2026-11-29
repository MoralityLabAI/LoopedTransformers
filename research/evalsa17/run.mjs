// EVALSA-17 exact dyadic finite nonlinear controls. Node >=20.
import {readFileSync} from 'node:fs';
function check(p,m){if(!p)throw Error(m)}

function seq(n){return Array.from({length:n},(_,i)=>i)}

function sum(a){return a.reduce((s,x)=>s+x,0)}

function S(){return 2**24}

function mul(x,k){const z=x*k;check(Number.isSafeInteger(z)&&z%4===0,"non-dyadic arithmetic");return z/4}

function clip(x){return Math.max(-S(),Math.min(S(),x))}

function psi(v){return 2*Math.abs(v)-S()}

function f(p,h,a){const c=p.actions[a];return [clip(mul(h[0],c.lambda)+c.bias+mul(psi(h[1]),c.gamma)),clip(mul(h[1],c.mu)+mul(h[0],c.kappa)+c.shift)]}

function g(p,q,a){const c=p.actions[a];return clip(mul(q,c.lambda)+c.bias)}

function scaleInterval(I,k){const a=mul(I[0],k),b=mul(I[1],k);return [Math.min(a,b),Math.max(a,b)]}

function absRange(I){return [I[0]<=0&&I[1]>=0?0:Math.min(Math.abs(I[0]),Math.abs(I[1])),Math.max(Math.abs(I[0]),Math.abs(I[1]))]}

function plus(...xs){return [sum(xs.map(x=>x[0])),sum(xs.map(x=>x[1]))]}

function clipped(I){return I.map(clip)}

function intersection(A,B){const r=[Math.max(A[0],B[0]),Math.min(A[1],B[1])];check(r[0]<=r[1],"empty interval");return r}

function inside(x,I){return I[0]<=x&&x<=I[1]}

function propagate(p,Z,V,a){const c=p.actions[a],W=absRange(V).map(x=>2*x-S());return [clipped(plus(scaleInterval(Z,c.lambda),[c.bias,c.bias],scaleInterval(W,c.gamma))),clipped(plus(scaleInterval(V,c.mu),scaleInterval(Z,c.kappa),[c.shift,c.shift]))]}

function bound(p,E,a){const c=p.actions[a];return Math.min(2*S(),mul(E,Math.abs(c.lambda))+mul(S(),Math.abs(c.gamma)))}

function tube(q,E){return clipped([q-E,q+E])}

function act(p,z){return z>=p.stop?2:z<0?0:1}

function certify(p,I){const a=act(p,I[0]),b=act(p,I[1]);return a===b?a:-1}

function configs(){const a=[];for(const ls of [[2,2],[4,4],[8,8],[2,8],[8,2]])for(const gamma of [0.0625,0.25])for(const drift of [0,1])for(const threshold of [0.5,0.75]){const k=gamma*4;a.push({name:`${ls.join("-")}/${gamma}/${drift}/${threshold}`,stop:threshold*S(),actions:[{lambda:ls[0],bias:(drift?0.375:0.125)*S(),gamma:k,mu:2,kappa:1,shift:0.125*S()},{lambda:ls[1],bias:(drift?0.125:-0.125)*S(),gamma:-k,mu:2,kappa:-1,shift:-0.125*S()}]})}return a}

function roots(){return [-1,-.75,-.5,-.25,-.0625,0,.0625,.25,.5,.75,1].flatMap(z=>[-1,-.75,-.5,-.25,0,.25,.5,.75,1].map(v=>[z*S(),v*S()]))}

function exact(p,root,H){let h=root.slice(),trace=[];for(let t=0;t<=H;t++){const a=act(p,h[0]);trace.push(a);if(a===2||t===H)break;h=f(p,h,a)}return {trace,h}}

function naive(p,root,H){let q=root[0],trace=[];for(let t=0;t<=H;t++){const a=act(p,q);trace.push(a);if(a===2||t===H)break;q=g(p,q,a)}return trace}

function eq(a,b){return JSON.stringify(a)===JSON.stringify(b)}

function guarded(p,root,H,kind){let h=root.slice(),q=h[0],E=0,Z=[h[0],h[0]],V=[-S(),S()],trace=[],queries=0,certified=0,width=0,steps=0,stopQueries=0;for(let t=0;t<=H;t++){const T=tube(q,E);check(inside(h[0],T)&&inside(h[0],Z)&&inside(h[1],V),"guard containment");const I=kind==="scalar"?T:intersection(T,Z);let a=certify(p,I);width+=I[1]-I[0];steps++;if(a<0){queries++;q=h[0];E=0;Z=[q,q];a=act(p,q);if(a===2)stopQueries++}else certified++;check(a===act(p,h[0]),"unsafe guard decision");trace.push(a);if(a===2||t===H)break;[Z,V]=propagate(p,Z,V,a);q=g(p,q,a);E=bound(p,E,a);h=f(p,h,a)}return {trace,queries,certified,width,steps,stopQueries}}

function forced(p,root,H){let stats={prefixes:0,scalarWidth:0,intervalWidth:0,scalarCert:0,intervalCert:0,strictTight:0,clipTight:0,scalarError:0,marginChecks:0,residualChecks:0};function visit(h,q,E,Z,V,t){const T=tube(q,E),I=intersection(T,Z);check(inside(h[0],T)&&inside(h[0],Z)&&inside(h[1],V)&&inside(h[0],I),"forced containment");const a=act(p,h[0]),x=certify(p,T),y=certify(p,I);check((x<0||x===a)&&(y<0||y===a),"certificate sound");if(x>=0)check(y===x,"nested certificate");stats.prefixes++;stats.scalarWidth+=T[1]-T[0];stats.intervalWidth+=I[1]-I[0];stats.scalarCert+=x>=0?1:0;stats.intervalCert+=y>=0?1:0;stats.strictTight+=I[1]-I[0]<T[1]-T[0]?1:0;stats.clipTight+=T[1]-T[0]<2*E?1:0;stats.scalarError+=Math.abs(h[0]-q);if(t===H)return;for(const a of [0,1]){const h1=f(p,h,a),q1=g(p,q,a),E1=bound(p,E,a),[Z1,V1]=propagate(p,Z,V,a);const residual=Math.abs(h1[0]-g(p,h[0],a));check(residual<=mul(S(),Math.abs(p.actions[a].gamma)),"residual");check(Math.abs(h1[0]-q1)<=E1,"error recurrence");stats.residualChecks++;const k=act(p,q);const margins=k===2?[q-p.stop]:k===0?[-q]:[q,p.stop-q];if(margins.every(m=>m>E)){check(k===act(p,h[0]),"strict margin");stats.marginChecks++}visit(h1,q1,E1,Z1,V1,t+1)}}visit(root,root[0],0,[root[0],root[0]],[-S(),S()],0);return stats}

function rankOrder(){const e=0,contract={L:0.5,eps:0},expand={L:2,eps:0},lossy={L:1,eps:0.125};const prop=w=>w.reduce((x,a)=>a.L*x+a.eps,e);return {lossyThenContract:prop([lossy,contract]),contractThenLossy:prop([contract,lossy]),lossyThenExpand:prop([lossy,expand]),expandThenLossy:prop([expand,lossy])}}

function controls(){const S0=S(),p={stop:3*S0/4,actions:[{lambda:4,bias:0,gamma:0.25,mu:4,kappa:0,shift:0},{lambda:4,bias:0,gamma:0.25,mu:4,kappa:0,shift:0}]};const q=0,root=[0,0],next=f(p,root,1)[0],compressed=g(p,q,1);check(next===-S0/16&&compressed===0&&act(p,next)!==act(p,compressed),"routing flip");const p2={...p,stop:S0/2},root2=[S0/2-S0/32,S0],next2=f(p2,root2,1)[0],q2=g(p2,root2[0],1);check(act(p2,next2)===2&&act(p2,q2)!==2,"stop flip");return {routing:{trueZ:next/S0,compressedZ:compressed/S0,trueAction:act(p,next),compressedAction:act(p,compressed)},stopping:{trueZ:next2/S0,compressedZ:q2/S0,trueAction:act(p2,next2),compressedAction:act(p2,q2)},order:rankOrder()}}

function campaign(){let total={configs:0,roots:0,decisions:0,naiveTraceFailures:0,naiveStopMismatch:0,naiveFirstMismatch:0,scalarQueries:0,intervalQueries:0,scalarCertified:0,intervalCertified:0,scalarWidth:0,intervalWidth:0,scalarStopQueries:0,intervalStopQueries:0,intervalFewerQueries:0,intervalMoreQueries:0,intervalEqualQueries:0,forced:{prefixes:0,scalarWidth:0,intervalWidth:0,scalarCert:0,intervalCert:0,strictTight:0,clipTight:0,scalarError:0,marginChecks:0,residualChecks:0}};const results=[];const rs=roots(),H=8;for(const p of configs()){const r={name:p.name,roots:0,decisions:0,naiveTraceFailures:0,scalarQueries:0,intervalQueries:0};for(const h of rs){const truth=exact(p,h,H),n=naive(p,h,H),a=guarded(p,h,H,"scalar"),b=guarded(p,h,H,"interval");check(eq(truth.trace,a.trace)&&eq(truth.trace,b.trace),"closed loop trace");const fail=!eq(n,truth.trace);total.naiveTraceFailures+=fail?1:0;r.naiveTraceFailures+=fail?1:0;total.naiveStopMismatch+=(n.indexOf(2)!==truth.trace.indexOf(2))?1:0;if(fail){const k=seq(Math.max(n.length,truth.trace.length)).find(i=>n[i]!==truth.trace[i]);total.naiveFirstMismatch+=k}for(const [k,v] of [["scalar",a],["interval",b]]){total[k+"Queries"]+=v.queries;total[k+"Certified"]+=v.certified;total[k+"Width"]+=v.width;total[k+"StopQueries"]+=v.stopQueries;r[k+"Queries"]+=v.queries}if(b.queries<a.queries)total.intervalFewerQueries++;else if(b.queries>a.queries)total.intervalMoreQueries++;else total.intervalEqualQueries++;total.roots++;r.roots++;total.decisions+=truth.trace.length;r.decisions+=truth.trace.length;const z=forced(p,h,4);for(const k of Object.keys(z))total.forced[k]+=z[k]}total.configs++;results.push(r)}check(total.scalarQueries+total.scalarCertified===total.decisions&&total.intervalQueries+total.intervalCertified===total.decisions,"query accounting");check(total.forced.intervalCert>=total.forced.scalarCert,"prefix dominance");return {total,results,controls:controls(),scope:{maxClosedLoopVisits:H,forcedDepth:4,scale:S(),actionNames:["negative-route","nonnegative-route","stop"]}}}

export {configs,roots,f,g,propagate,bound,tube,certify,exact,naive,guarded,forced,campaign};
if(process.argv[2]==='--check'){const r=campaign(),old=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(eq(r,old),'receipt mismatch');console.log(JSON.stringify({total:r.total,controls:r.controls,scope:r.scope},null,2));}else if(process.argv[2])throw Error('unknown command');
