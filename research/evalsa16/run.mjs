// EVALSA-16 exact controlled recurrent quotient, Node >=20.
import {readFileSync,writeFileSync} from 'node:fs';
function seq(n){return Array.from({length:n},(_,i)=>i)}

function check(x,m){if(!x)throw Error(m)}

function sum(xs){return xs.reduce((a,b)=>a+b,0)}

function pop(x){let n=0;for(;x;x&=x-1)n++;return n}

function parity(x){return pop(x)&1}

function lin(rows,x){return rows.reduce((v,r,i)=>v|(parity(r&x)<<i),0)}

function comb(rows,c){let v=0;for(let i=0;i<rows.length;i++)if(c&(1<<i))v^=rows[i];return v}

function coord(rows,x){for(let c=0;c<2**rows.length;c++)if(comb(rows,c)===x)return c;return -1}

function basis(rows){const b=[];for(const r of rows)if(coord(b,r)<0)b.push(r);return b}

function rank(rows,n){const p=Array(n).fill(0);let r=0;for(let x of rows)for(let j=n-1;j>=0;j--)if(x&(1<<j)){if(p[j])x^=p[j];else{p[j]=x;r++;break}}return r}

function comp(A,B){return A.map(r=>comb(B,r))}

function equal(a,b){return JSON.stringify(a)===JSON.stringify(b)}

function bits(n){let b=0;while(2**b<n)b++;return b}

function int(x,l,h){return Number.isInteger(x)&&x>=l&&x<=h}

function validate(g){check(int(g.n,1,6)&&Array.isArray(g.actions)&&int(g.actions.length,1,8),"size");check(Array.isArray(g.seeds)&&g.seeds.length>0&&g.seeds.every(x=>int(x,0,2**g.n-1)),"seeds");check(Array.isArray(g.C)&&int(g.C.length,1,6)&&g.C.every(r=>int(r,0,2**g.n-1)),"readout");for(const a of g.actions){check(int(a.k,0,2)&&Array.isArray(a.A)&&a.A.length===g.n&&a.A.every(r=>int(r,0,2**g.n-1))&&Array.isArray(a.B)&&a.B.length===g.n&&a.B.every(r=>int(r,0,2**a.k-1)),"action maps")}}

function alphabet(g,shocks=true){return g.actions.flatMap((a,j)=>seq(shocks?2**a.k:1).map(u=>({a:j,u})))}

function step(g,x,a,u){const A=g.actions[a];return lin(A.A,x)^lin(A.B,u)}

function reach(g,shocks=true){const as=alphabet(g,shocks),seen=new Set(g.seeds),queue=[...seen];for(let i=0;i<queue.length;i++)for(const c of as){const y=step(g,queue[i],c.a,c.u);if(!seen.has(y)){seen.add(y);queue.push(y)}}return [...seen].sort((a,b)=>a-b)}

function observe(g){const layers=[basis(g.C)];let checks=0;for(;;){const old=layers.at(-1),rows=[...old,...g.actions.flatMap(a=>comp(old,a.A))],b=basis(rows);check(b.length===rank(rows,g.n),"Gaussian rank");checks++;if(b.length===old.length)break;layers.push(b)}check(layers.length-1<=g.n-layers[0].length,"stabilization");return {O:layers.at(-1),layers,checks}}

function labels(v){const m=new Map();return v.map(x=>{const k=JSON.stringify(x);if(!m.has(k))m.set(k,m.size);return m.get(k)})}

function classes(O,R){return labels(R.map(x=>lin(O,x)))}

function refine(g,R,as){const idx=new Map(R.map((x,i)=>[x,i]));const layers=[labels(R.map(x=>lin(g.C,x)))];for(;;){const old=layers.at(-1),p=labels(R.map((x,i)=>[old[i],...as.map(c=>{const j=idx.get(step(g,x,c.a,c.u));check(j!==undefined,"reach closure");return old[j]})]));if(equal(old,p))break;layers.push(p)}return layers}

function words(as,d){let out=[[]],l=[[]];for(let i=0;i<d;i++){l=l.flatMap(w=>as.map(a=>[...w,a]));out.push(...l)}return out}

function direct(g,R,as,d){const ws=words(as,d);return labels(R.map(x=>ws.map(w=>lin(g.C,w.reduce((h,c)=>step(g,h,c.a,c.u),x)))))}

function linearMachine(g,O){const out=g.C.map(r=>coord(O,r));check(out.every(x=>x>=0),"output factors");const actions=g.actions.map(a=>({T:comp(O,a.A).map(r=>coord(O,r)),J:comp(O,a.B),k:a.k}));check(actions.every(a=>a.T.every(x=>x>=0)),"transition factors");return {width:O.length,O,out,actions}}

function qstep(M,q,a,u){return lin(M.actions[a].T,q)^lin(M.actions[a].J,u)}

function table(g,R,O){const as=alphabet(g),p=classes(O,R),n=new Set(p).size,reps=seq(n).map(i=>R[p.indexOf(i)]),index=new Map(R.map((x,i)=>[x,p[i]]));const outputs=reps.map(x=>lin(g.C,x)),transitions=reps.map(x=>as.map(a=>index.get(step(g,x,a.a,a.u))));let checks=0;for(let i=0;i<R.length;i++){const c=p[i],x=R[i];check(outputs[c]===lin(g.C,x),"quotient readout");for(let j=0;j<as.length;j++){const a=as[j];check(transitions[c][j]===index.get(step(g,x,a.a,a.u)),"quotient update");checks++}}return {n,mutableBits:bits(n),reps,outputs,transitions,alphabet:as,seedCodes:g.seeds.map(x=>index.get(x)),checks,tableBits:n*(g.C.length+as.length*bits(n))}}

function affine(g,R,M){const base=lin(M.O,R[0]),rows=basis(R.map(x=>lin(M.O,x)^base)),r=rows.length,N=2**r;const as=alphabet(g),encode=x=>coord(rows,x^base),decode=q=>base^comb(rows,q);const outBase=lin(M.out,base),outCols=rows.map(x=>lin(M.out,x));const actions=as.map(c=>{const f=q=>encode(qstep(M,decode(q),c.a,c.u)),off=f(0);check(off>=0,"affine closure offset");const cols=seq(r).map(j=>{const z=f(1<<j);check(z>=0,"affine closure basis");return z^off});for(let q=0;q<N;q++)check(f(q)>=0,"closure");return {off,cols}});let checks=0;for(let q=0;q<N;q++){check(lin(M.out,decode(q))===(outBase^comb(outCols,q)),"affine readout");for(let j=0;j<as.length;j++){const a=actions[j],c=as[j];check(decode(a.off^comb(a.cols,q))===qstep(M,decode(q),c.a,c.u),"affine update");checks++}}for(const x of R)check(encode(lin(M.O,x))>=0,"reachable affine code");return {width:r,base,rows,outBase,outCols,actions,seedCodes:g.seeds.map(x=>encode(lin(M.O,x))),checks}}

function analyze(g,bruteDepth=false,verbose=false){validate(g);const as=alphabet(g),R=reach(g),R0=reach(g,false),O=observe(g),M=linearMachine(g,O.O),F=refine(g,R,as),Q=table(g,R,O.O),A=affine(g,R,M);const full=seq(2**g.n),fullClasses=new Set(full.map(x=>lin(O.O,x))).size;check(fullClasses===2**M.width,"full image size");let horizonChecks=0;for(let d=0;d<=g.n;d++){const p=classes(O.layers[Math.min(d,O.layers.length-1)],R),q=F[Math.min(d,F.length-1)];check(equal(p,q),"graded quotient refinement");horizonChecks++;if(bruteDepth&&d<=2){check(equal(p,direct(g,R,as,d)),"word enumeration");horizonChecks++}}let fullTransitionChecks=0;for(const x of full){const q=lin(O.O,x);check(lin(M.out,q)===lin(g.C,x),"linear output");for(const c of as){check(qstep(M,q,c.a,c.u)===lin(O.O,step(g,x,c.a,c.u)),"linear quotient update");fullTransitionChecks++}}
const N0=new Set(R0.map(x=>lin(O.O,x))).size,rawAffineRank=rank(R.map(x=>x^R[0]),g.n),rank0=rank(R0.map(x=>lin(O.O,x)^lin(O.O,R0[0])),O.O.length);check(Q.n>=N0&&A.width>=rank0&&Q.mutableBits<=A.width&&A.width<=M.width,"capacity ordering");if(R.length===2**rawAffineRank)check(Q.n===2**A.width,"affine-domain cardinality");
return {summary:{reach:R.length,ordinaryReach:R0.length,classes:Q.n,ordinaryClasses:N0,finiteBits:Q.mutableBits,ordinaryBits:bits(N0),affineBits:A.width,ordinaryAffineBits:rank0,fullBits:M.width,rawAffineRank,rounds:O.layers.length-1,horizonChecks,fullTransitionChecks,tableChecks:Q.checks,affineChecks:A.checks,rankChecks:O.checks,tableBits:Q.tableBits},...(verbose?{R,R0,M,Q,A,layers:O.layers}:{})}}

function matrix2(m){return [m&3,(m>>2)&3]}

function vec2(v){return [v&1,(v>>1)&1]}

function sweep(){const t={systems:0,fullTransitionChecks:0,tableChecks:0,affineChecks:0,horizonChecks:0,rankChecks:0,strictFiniteVsAffine:0,strictAffineVsFull:0,shockAddsBits:0,shockAddsRank:0,nonAffineReach:0,maxRounds:0,finiteBits:0,affineBits:0,fullBits:0,ordinaryBits:0,tableBits:0};function add(r){t.systems++;for(const k of ["fullTransitionChecks","tableChecks","affineChecks","horizonChecks","rankChecks","finiteBits","affineBits","fullBits","ordinaryBits","tableBits"])t[k]+=r[k];if(r.finiteBits<r.affineBits)t.strictFiniteVsAffine++;if(r.affineBits<r.fullBits)t.strictAffineVsFull++;if(r.finiteBits>r.ordinaryBits)t.shockAddsBits++;if(r.affineBits>r.ordinaryAffineBits)t.shockAddsRank++;if(r.reach!==2**r.rawAffineRank)t.nonAffineReach++;t.maxRounds=Math.max(t.maxRounds,r.rounds)}
for(let a=0;a<16;a++)for(let b=0;b<16;b++)for(let u=0;u<4;u++)for(let v=0;v<4;v++)for(let q=0;q<4;q++){const g={n:2,seeds:[0],C:[q],actions:[{A:matrix2(a),B:vec2(u),k:1},{A:matrix2(b),B:vec2(v),k:1}]};add(analyze(g,true).summary)}return t}

function rng(seed){let x=seed>>>0;return n=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x>>>8)%n}}

function randomGraph(n,i){const next=rng(20261129+1000*n+i),k=1+next(2);return {n,seeds:i%3?[0]:[next(2**n),next(2**n)],C:seq(1+next(3)).map(()=>next(2**n)),actions:seq(2+next(2)).map(()=>({k,A:seq(n).map(()=>next(2**n)),B:seq(n).map(()=>next(2**k))}))}}

function generated(){const t={systems:0,horizonChecks:0,tableChecks:0,affineChecks:0,fullTransitionChecks:0,finiteBits:0,affineBits:0,fullBits:0,ordinaryBits:0,tableBits:0,nonAffineReach:0,strictFiniteVsAffine:0,strictAffineVsFull:0,shockAddsBits:0,maxRounds:0};const witnesses=[];for(let n=3;n<=6;n++)for(let i=0;i<48;i++){const g=randomGraph(n,i),r=analyze(g).summary;t.systems++;for(const k of ["horizonChecks","tableChecks","affineChecks","fullTransitionChecks","finiteBits","affineBits","fullBits","ordinaryBits","tableBits"])t[k]+=r[k];if(r.reach!==2**r.rawAffineRank)t.nonAffineReach++;if(r.finiteBits<r.affineBits){t.strictFiniteVsAffine++;if(witnesses.length<4)witnesses.push({g,summary:r})}if(r.affineBits<r.fullBits)t.strictAffineVsFull++;if(r.finiteBits>r.ordinaryBits)t.shockAddsBits++;t.maxRounds=Math.max(t.maxRounds,r.rounds)}return {...t,witnesses}}

function linearMin(S,n){let best=n,bestRows=seq(n).map(j=>1<<j),tested=0;const forms=seq(2**n-1).map(i=>i+1);for(let m=0;m<2**forms.length;m++){if(pop(m)>=best)continue;const rows=forms.filter((_,i)=>m&(1<<i));tested++;if(new Set(S.map(x=>lin(rows,x))).size===S.length){best=rows.length;bestRows=rows}}return {width:best,rows:bestRows,tested}}

function resetSystem(n,S){return {n,seeds:[0],C:seq(n).map(j=>1<<j),actions:S.filter(x=>x).map(v=>({A:Array(n).fill(0),B:seq(n).map(i=>(v>>i)&1),k:1}))}}

function controls(){const gs=[{name:"nonlinear-code separation",g:resetSystem(4,[0,4,8,15,14,13])},{name:"sparse affine hull",g:resetSystem(3,[0,1,2,4])},{name:"delayed observation and repeated shock",g:{n:3,seeds:[0],C:[1],actions:[{A:[2,4,1],B:[0,0,1],k:1}]}}];return gs.map(({name,g})=>{const r=analyze(g,true,true),sig=[...new Set(r.R.map(x=>lin(r.M.O,x)))],diff=new Set();for(const a of sig)for(const b of sig)if(a!==b)diff.add(a^b);const l=linearMin(sig,r.M.width);if(name==="nonlinear-code separation")check(r.summary.classes===6&&r.summary.finiteBits===3&&r.summary.affineBits===4&&l.width===4&&diff.size===15,"nonlinear witness");if(name==="sparse affine hull")check(r.summary.classes===4&&r.summary.finiteBits===2&&r.summary.affineBits===3&&l.width===2,"sparse linear witness");if(name.includes("delayed"))check(r.summary.rounds===2&&r.summary.ordinaryBits===0&&r.summary.finiteBits===3,"shock witness");return {name,g,...r,linearMinimum:l,differenceSet:[...diff].sort((a,b)=>a-b)}})}

function campaign(){return {exhaustive:sweep(),generated:generated(),controls:controls()}}

export {analyze,reach,observe,linearMachine,table,affine,campaign};
const [cmd,...args]=process.argv.slice(2);
if(cmd==='--check'){const r=campaign(),old=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(equal(r,old),'receipt mismatch');console.log(JSON.stringify({exhaustive:r.exhaustive,generated:r.generated,controls:r.controls.map(c=>({name:c.name,summary:c.summary,linearMinimum:c.linearMinimum}))},null,2));}else if(cmd==='--compile'){const g=JSON.parse(readFileSync(args[0],'utf8'));writeFileSync(args[1],JSON.stringify(analyze(g,false,true),null,2)+'\n');}else if(cmd)throw Error('unknown command');
