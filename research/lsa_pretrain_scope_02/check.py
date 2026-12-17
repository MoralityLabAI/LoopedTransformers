from itertools import combinations, product
from collections import Counter
from math import comb
from fractions import Fraction

def census():
    rows=[]
    for k in (2,3,4):
        for n in (6,8):
            a=b=c=0
            for w in product(range(k), repeat=n):
                if tuple(dict.fromkeys(w)) != tuple(range(k)):
                    continue
                a+=1
                counts=Counter(w)
                if max(counts.values())-min(counts.values())>1:
                    continue
                b+=1
                if any(all(w[i]==w[i%p] for i in range(n)) for p in range(1,n)):
                    continue
                c+=1
            rows.append((k,n,a,b,c))
    assert rows == [(2,6,31,10,4),(2,8,127,35,11),(3,6,90,15,10),(3,8,966,280,184),(4,6,65,45,38),(4,8,1701,105,85)]
    return rows

def coverage(n,b,d):
    N=1<<n
    masks=[sum(1<<x for x in range(N) if (x^y).bit_count()<=d) for y in range(N)]
    max_count=0
    num=0
    for book in combinations(range(N),1<<b):
        m=0
        for y in book:
            m |= masks[y]
        max_count=max(max_count,m.bit_count())
        num+=1
    bound=min(N,(1<<b)*sum(comb(n,i) for i in range(d+1)))
    assert max_count <= bound
    return (n,b,d,num,max_count,bound)

if __name__=='__main__':
    print('grammar',census())
    rows=[coverage(n,b,d) for n,b in [(3,1),(4,2)] for d in (0,1,2)]
    assert [x[4] for x in rows]==[2,8,8,4,16,16]
    print('cover',rows)
    print('16-bit example bound', Fraction(2**4*sum(comb(16,i) for i in range(3)),2**16))
    print('driver delta', Fraction(118-87,120))
    print('PASS: 6 census strata, 6 exhaustive covering cases, 2 exact arithmetic checks')
