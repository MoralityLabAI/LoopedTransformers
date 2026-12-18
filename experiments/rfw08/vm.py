"""RFW-08A typed discrete VM. No neural weights or oracle ownership mask in runtime."""
from dataclasses import dataclass
import random

N=32; V=16; OPS=('xor','add','sub','mul','min','max','eq','select','reset','release')
CAPS=(4,8,16,32)

@dataclass(frozen=True)
class Ins:
    op:int; a:int; b:int; d:int; pa:int=-1; pb:int=-1; pd:int=-1
    g:int=-1; parity:int=0; result_addr:bool=False; auth:bool=False; value:int=0
    def validate(self):
        if not (all(type(v)==int for v in (self.op,self.a,self.b,self.d,self.pa,self.pb,self.pd,self.g,self.parity,self.value))
                and type(self.result_addr)==bool and type(self.auth)==bool
                and 0<=self.op<len(OPS) and all(0<=v<N for v in (self.a,self.b,self.d))
                and all(-1<=v<N for v in (self.pa,self.pb,self.pd,self.g))
                and self.parity in (0,1) and 0<=self.value<V):
            raise ValueError('ill-typed instruction')


def sem(op,x,y):
    if op==0:return x^y
    if op==1:return (x+y)%V
    if op==2:return (x-y)%V
    if op==3:return (x*y)%V
    if op==4:return min(x,y)
    if op==5:return max(x,y)
    if op==6:return int(x==y)
    if op==7:return y if x&1 else x
    raise ValueError('not a value operation')


def addr(get,d,p):return (d+(get(p) if p>=0 else 0))%N


def local(get,i):
    return (get(addr(get,i.a,i.pa)),get(addr(get,i.b,i.pb)),get(i.pd) if i.pd>=0 else 0,get(i.g) if i.g>=0 else 0)


def writes(get,i,compute=sem):
    x,y,p,g=local(get,i)
    if i.g>=0 and g%2!=i.parity:return {}
    v=compute(i.op,x,y)
    if not 0<=v<V:raise ValueError('ill-typed consumer output')
    d=(i.d+p+(v if i.result_addr else 0))%N
    return {d:v}


def plan(base,slots,i,compute=sem):
    """Resolve both local write maps against the pre-state."""
    i.validate();get=lambda a:slots.get(a,base[a])
    if i.op==8:
        wb=we={i.d:i.value} if i.auth else {}
    elif i.op==9:
        wb={};we={i.d:base[i.d]} if i.auth else {}
    else:
        wb=writes(base.__getitem__,i,compute);we=writes(get,i,compute)
    return wb,we


def apply(base,slots,wb,we,touched):
    get=lambda a:slots.get(a,base[a]);b=list(base);s=dict(slots)
    for a,v in wb.items():b[a]=v
    for a in touched:
        # Preserve old effective value on a base-only write, and vice versa.
        e=we.get(a,get(a))
        if e==b[a]:s.pop(a,None)
        else:s[a]=e
    return b,s


def transition(base,slots,i,compute=sem):
    """Exact local shadow transition; no dense edited oracle."""
    wb,we=plan(base,slots,i,compute);touched=set(wb)|set(we);b,s=apply(base,slots,wb,we,touched)
    return b,s,touched,set(wb),set(we)


def guarded(base,slots,i,proposal,cap,compute=sem):
    """Transactional checker: exact mask or exact fallback; overflow abstains atomically."""
    if not isinstance(proposal,set) or any(type(a)!=int or not 0<=a<N for a in proposal):
        proposal=None
    if type(cap)!=int or not 0<=cap<=N or len(slots)>cap:raise ValueError('invalid capacity or prestate')
    wb,we=plan(base,slots,i,compute);foot=set(wb)|set(we);accepted=proposal==foot
    b,s=apply(base,slots,wb,we,proposal if accepted else foot)
    if len(s)>cap:return list(base),dict(slots),accepted,True
    return b,s,accepted,False


def dense_step(b,e,i,compute=sem):
    """Independent dense reference. Addresses resolved against PRE-state in each path."""
    i.validate();b2=list(b);e2=list(e);foot=set()
    if i.op in (8,9):
        if i.auth:
            foot.add(i.d)
            if i.op==8:b2[i.d]=e2[i.d]=i.value
            else:e2[i.d]=b[i.d]
        return b2,e2,foot
    for old,new in ((b,b2),(e,e2)):
        if i.g!=-1 and old[i.g]%2!=i.parity:continue
        u=(i.a+(0 if i.pa==-1 else old[i.pa]))%N
        v=(i.b+(0 if i.pb==-1 else old[i.pb]))%N
        result=compute(i.op,old[u],old[v]);dest=(i.d+(0 if i.pd==-1 else old[i.pd])+int(i.result_addr)*result)%N
        new[dest]=result;foot.add(dest)
    return b2,e2,foot


def effective(b,s):return [s.get(j,b[j]) for j in range(N)]


def pack(b,s,pc,cap):
    if len(b)!=N or any(not 0<=v<V for v in b) or not 0<=pc<=65535 or len(s)>cap:raise ValueError('state out of range')
    if any(not 0<=a<N or not 0<=v<V or v==b[a] for a,v in s.items()):raise ValueError('noncanonical overlay')
    entries=[v for a,c in sorted(s.items()) for v in (a,c)] + [255,0]*(cap-len(s))
    return bytes(b)+pc.to_bytes(2,'little')+bytes([len(s)]+entries)


def unpack(payload,cap):
    if len(payload)!=N+3+2*cap:raise ValueError('payload length')
    b=list(payload[:N]);pc=int.from_bytes(payload[N:N+2],'little');n=payload[N+2]
    if n>cap:raise ValueError('entry count')
    raw=list(zip(payload[N+3::2],payload[N+4::2]));s=dict(raw[:n])
    if len(s)!=n or pack(b,s,pc,cap)!=payload:raise ValueError('noncanonical encoding')
    return b,s,pc


def program(root,stress=False):
    r=random.Random(root);target=r.randrange(N);length=r.randint(25,48) if stress else r.randint(6,24);out=[]
    for j in range(length):
        a=target if r.random()<.55 else r.randrange(N);b=r.randrange(N);d=a if r.random()<.25 else r.randrange(N)
        def ptr():return -1 if r.random()<.45 else (target if r.random()<.4 else r.randrange(N))
        # No reserved output region: every address can be read or written.
        i=Ins(r.randrange(8),a,b,d,ptr(),ptr(),ptr(),ptr(),r.randrange(2),r.random()<.65)
        if j==length//3:i=Ins(8,0,0,target,auth=bool(root%2),value=r.randrange(V))
        if j==2*length//3:i=Ins(9,0,0,r.randrange(N),auth=bool((root//2)%2))
        out.append(i)
    return target,out


def initial(root,case,target):
    r=random.Random(root*1000003+case);b=[r.randrange(V) for _ in range(N)]
    return b,{target:(b[target]+r.randrange(1,V))%V}


def tests():
    # Base-only destination, alias, guard, release/reset, malformed proposal and overflow.
    b=[0]*N;s={0:1};i=Ins(1,0,1,4,result_addr=True)
    nb,ns,foot,_,_=transition(b,s,i);assert foot=={4,5} and ns=={0:1,5:1}
    b=[0]*N;b[1]=7;s={0:1};i=Ins(1,1,1,4,g=0,parity=0)
    nb,ns,foot,_,_=transition(b,s,i);assert ns[4]==0 and nb[4]==14
    x,y,accepted,abort=guarded(b,s,i,set(),1);assert abort and not accepted and (x,y)==(b,s)
    x,y,accepted,abort=guarded(b,s,i,{4},4);assert accepted and not abort and (x,y)==(nb,ns)
    assert transition(b,s,Ins(9,0,0,0,auth=True))[1]=={}
    assert transition(b,s,Ins(9,0,0,0,auth=False))[1]==s
    assert transition(b,s,Ins(8,0,0,0,auth=True,value=9))[1]=={}
    try:transition(b,s,Ins(99,0,0,0));raise AssertionError('bad op accepted')
    except ValueError:pass
    checks=0
    for root in range(128):
        t,p=program(root,root%2==0)
        for c in range(4):
            b,s=initial(root,c,t);e=effective(b,s)
            for pc,i in enumerate(p,1):
                nb,ns,f,_,_=transition(b,s,i);db,de,df=dense_step(b,e,i)
                assert nb==db and effective(nb,ns)==de and f==df
                assert unpack(pack(nb,ns,pc,N),N)==(nb,ns,pc)
                x,y,ok,abort=guarded(b,s,i,{N},N);assert not ok and not abort and (x,y)==(nb,ns)
                for cap in CAPS:
                    if len(s)>cap:continue
                    x,y,ok,abort=guarded(b,s,i,f,cap);assert ok and abort==(len(ns)>cap)
                    assert (x,y)==((b,s) if abort else (nb,ns))
                b,s,e=nb,ns,de;checks+=1
    print('PASS: independent dense vs sparse transition, atomic overflow, typed guard, canonical bytes;',checks,'transitions')
    return checks
