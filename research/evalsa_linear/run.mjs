// EVALSA-LIN-01 exact GF(2) reference (Node >=20). Bit width <= 8.
import {readFileSync} from 'node:fs';
function seq(n){return Array.from({length:n},(_,i)=>i)}

function parity(x){let p=0;while(x){p^=1;x&=x-1}return p}

function mv(M,x){return M.reduce((out,r,i)=>out|(parity(r&x)<<i),0)}

function pull(r,M){return M.reduce((out,m,i)=>((r>>i)&1)?out^m:out,0)}

function compose(B,A){return B.map(r=>pull(r,A))}

function ident(n){return seq(n).map(i=>1<<i)}

function wordMap(maps,w,n){let M=ident(n);for(const a of w)M=compose(maps[a],M);return M}

function rankBasis(rows,n){const piv=Array(n).fill(0);for(let r of rows){for(let i=n-1;i>=0;i--)if(r&(1<<i)){if(piv[i])r^=piv[i];else{piv[i]=r;break}}}return piv.filter(Boolean)}

function ws(letters,d){let levels=[[""]];for(let i=0;i<d;i++)levels.push(levels[i].flatMap(w=>letters.map(a=>w+a)));return levels.flat()}

function obs(maps,Q,n,d){let R=rankBasis(Q,n);for(let k=0;k<d;k++)R=rankBasis([...R,...Object.values(maps).flatMap(M=>R.map(r=>pull(r,M)))],n);return R}

function signature(Q,x){return Q.map(r=>parity(r&x)).join("")}

function explicitClassCount(maps,Q,n,d){const words=ws(Object.keys(maps).sort(),d).map(w=>wordMap(maps,w,n));return new Set(seq(2**n).map(x=>words.map(M=>signature(Q,mv(M,x))).join("|"))).size}

function matrices(n){return seq(2**(n*n)).map(z=>seq(n).map(i=>(z>>(n*i))&((1<<n)-1)))}

function xorMatrix(A,B){return A.map((r,i)=>r^B[i])}

function projectedRank(maps,Q,n,a,b,s){const D=xorMatrix(wordMap(maps,a+b,n),wordMap(maps,b+a,n));const SM=wordMap(maps,s,n);return rankBasis(Q.map(r=>pull(pull(r,SM),D)),n).length}

function exactMismatch(maps,Q,n,a,b,s){const L=wordMap(maps,a+b+s,n),R=wordMap(maps,b+a+s,n);return seq(2**n).filter(x=>signature(Q,mv(L,x))!==signature(Q,mv(R,x))).length}

function perm(word){const out=[];function go(p,remaining){if(!remaining.length){out.push(p);return}for(const a of [...new Set(remaining)].sort()){const i=remaining.indexOf(a);go(p+a,remaining.slice(0,i)+remaining.slice(i+1))}}go("",word);return out}

function scheduleCounts(maps,Q,n,word,d){const R=obs(maps,Q,n,d),words=ws(Object.keys(maps).sort(),d);const schedules=perm(word);const lin=new Set(),direct=new Set();for(const w of schedules){const M=wordMap(maps,w,n);lin.add(JSON.stringify(R.map(r=>pull(r,M))));direct.add(JSON.stringify(seq(2**n).map(x=>words.map(s=>signature(Q,mv(wordMap(maps,w+s,n),x))))));}return {linear:lin.size,direct:direct.size}}

function check(x,m){if(!x)throw Error(m)}

function sweep(){let systems=0,quotientChecks=0,rankStability=0,swapChecks=0,indistinguishableSwaps=0,positiveSwaps=0;const ms=matrices(2);for(const A of ms)for(const B of ms)for(const q0 of seq(4))for(const q1 of seq(4)){const maps={A,B},Q=[q0,q1],n=2;systems++;for(let d=0;d<=2;d++){const R=obs(maps,Q,n,d);check(explicitClassCount(maps,Q,n,d)===2**R.length,"rank cardinality");quotientChecks++;}check(obs(maps,Q,n,2).length===obs(maps,Q,n,3).length,"rank stability");rankStability++;for(const s of ws(["A","B"],2)){const r=projectedRank(maps,Q,n,"A","B",s),count=exactMismatch(maps,Q,n,"A","B",s);check(count===2**n-2**(n-r),"rank mismatch count");swapChecks++;if(r)positiveSwaps++;else indistinguishableSwaps++;}}
const maps={A:[1,3,4],B:[1,2,6],C:[4,2,1]},Q=[1],n=3;const rankProfile=seq(4).map(d=>obs(maps,Q,n,d).length);const scheduleProfile=seq(4).map(d=>scheduleCounts(maps,Q,n,"AABBCC",d));for(const c of scheduleProfile)check(c.linear===c.direct,"schedule class count");
const witness={x:1,left:mv(wordMap(maps,"AB",n),1),right:mv(wordMap(maps,"BA",n),1),immediateRank:projectedRank(maps,Q,n,"A","B",""),futureRank:projectedRank(maps,Q,n,"A","B","C"),immediateMismatch:exactMismatch(maps,Q,n,"A","B",""),futureMismatch:exactMismatch(maps,Q,n,"A","B","C")};check(witness.immediateRank===0&&witness.futureRank===1,"linear delayed witness");return {scope:"GF(2) finite linear systems; exhaustive 2-bit systems, constructed 3-bit example",systems,quotientChecks,rankStability,swapChecks,indistinguishableSwaps,positiveSwaps,rankProfile,scheduleProfile,witness}}

export {obs,rankBasis,wordMap,projectedRank,exactMismatch,sweep};
if(process.argv.includes('--check')){const r=sweep();const old=JSON.parse(readFileSync(new URL('./report.json',import.meta.url),'utf8'));check(JSON.stringify(r)===JSON.stringify(old),'receipt mismatch');console.log(JSON.stringify(r,null,2));}
