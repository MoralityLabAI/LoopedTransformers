"""Physical-value-preserving wide-exponent binary64 reference.

Finite exponent/range guards are intentional. This is a scalar CPU reference,
not a production tensor kernel. Exact rational reductions round once to a
binary64 mantissa, rather than rounding every product or partial sum.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
from fractions import Fraction
import math

MAX_EXPONENT = 16384
MAX_REDUCTION = 4096
MAX_EXP_ARGUMENT = 10000


class RangeError(ArithmeticError):
    """An operation is outside the declared ledger contract."""


def pow2(exponent: int) -> Fraction:
    if type(exponent) is not int or abs(exponent) > 2*MAX_EXPONENT+256:
        raise RangeError("dyadic exponent exceeds cap")
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


@dataclass(frozen=True)
class Scale:
    """Canonical m * 2**e, zero or .5 <= abs(m) < 1."""
    m: float
    e: int = 0

    def __post_init__(self):
        if type(self.m) is not float or type(self.e) is not int or not math.isfinite(self.m):
            raise ValueError("finite float mantissa and integer exponent required")
        if abs(self.e) > MAX_EXPONENT:
            raise RangeError("stored exponent exceeds cap")
        if self.m == 0:
            if self.e != 0:
                raise ValueError("zero must have exponent zero")
        elif not .5 <= abs(self.m) < 1:
            raise ValueError("mantissa must be normalized")

    @classmethod
    def pack(cls, value: float, exponent: int = 0) -> Scale:
        if type(exponent) is not int or abs(exponent) > 2*MAX_EXPONENT:
            raise RangeError("input exponent exceeds cap")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("real scalar required")
        mantissa, shift = math.frexp(float(value))
        if not math.isfinite(mantissa):
            raise ValueError("nonfinite scalar")
        return cls(mantissa, exponent+shift if mantissa != 0 else 0)

    @classmethod
    def rounded(cls, value: Fraction) -> Scale:
        if not isinstance(value, Fraction):
            raise TypeError("exact rational required")
        if value == 0:
            return cls(0.0)
        # All callers are bounded by scalar exponent and reduction caps.
        if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 4*MAX_EXPONENT+512:
            raise RangeError("exact intermediate exceeds bit cap")
        magnitude = abs(value)
        e = magnitude.numerator.bit_length()-magnitude.denominator.bit_length()+1
        if magnitude < pow2(e-1):
            e -= 1
        if abs(e) > MAX_EXPONENT+1:
            raise RangeError("rounded result outside exponent range")
        return cls.pack(float(value/pow2(e)), e)

    def exact(self) -> Fraction:
        return Fraction.from_float(self.m)*pow2(self.e)

    def to_float(self, *, allow_underflow: bool = False) -> float:
        try:
            v = math.ldexp(self.m, self.e)
        except OverflowError as exc:
            raise RangeError("physical value overflows binary64") from exc
        if not math.isfinite(v):
            raise RangeError("physical value overflows binary64")
        if v == 0 and self.m != 0 and not allow_underflow:
            raise RangeError("physical value underflows binary64")
        return v

    def shift(self, exponent: int) -> Scale:
        if type(exponent) is not int:
            raise TypeError("integer exponent required")
        return Scale(self.m, self.e+exponent if self.m else 0)

    def __neg__(self):
        return Scale(-self.m, self.e)

    def __add__(self, other):
        return Scale.rounded(self.exact()+other.exact())

    def __sub__(self, other):
        return self+(-other)

    def __mul__(self, other):
        return Scale.rounded(self.exact()*other.exact())

    def __truediv__(self, other):
        if other.m == 0:
            raise ZeroDivisionError("ledger division by zero")
        return Scale.rounded(self.exact()/other.exact())

    def sqrt(self):
        if self.m < 0:
            raise ValueError("negative square root")
        if self.m == 0:
            return ZERO
        q, r = divmod(self.e, 2)
        return Scale.pack(math.sqrt(math.ldexp(self.m, r)), q)

    def key(self):
        if self.m > 0:
            return (1, self.e, self.m)
        if self.m < 0:
            return (-1, -self.e, self.m)
        return (0, 0, 0.0)


ZERO, ONE = Scale(0.0), Scale(.5, 1)


def total(values) -> Scale:
    values = tuple(values)
    if len(values) > MAX_REDUCTION:
        raise RangeError("too many reduction terms")
    return Scale.rounded(sum((x.exact() for x in values), Fraction(0)))


def dot(a, b, bias=ZERO) -> Scale:
    if len(a) != len(b) or not 1 <= len(a) <= MAX_REDUCTION:
        raise ValueError("bounded matching dot vectors required")
    acc = bias.exact()
    for x,y in zip(a,b,strict=True):
        acc += x.exact()*y.exact()
    return Scale.rounded(acc)


def exponential(x: Scale) -> Scale:
    # A tiny argument rounds exp(x) to one at binary64 mantissa precision.
    # Otherwise retain large negative exponents; reject unsupported ranges
    # rather than silently zeroing a possibly recoverable contribution.
    if x.m == 0 or x.e <= -55:
        return ONE
    if x.e > 14:
        raise RangeError("exponential argument outside configured range")
    v = x.to_float()
    if abs(v) > MAX_EXP_ARGUMENT:
        raise RangeError("exponential argument outside configured range")
    if abs(v) <= 600:
        return Scale.pack(math.exp(v))
    with localcontext() as ctx:
        ctx.prec = 70
        d, ln2 = Decimal.from_float(v), Decimal(2).ln()
        k = int((d/ln2).to_integral_value(rounding=ROUND_FLOOR))
        r = d-Decimal(k)*ln2
        return Scale.pack(float(r.exp()), k)


def sigmoid(x: Scale) -> Scale:
    if x.m >= 0:
        # exp(-40) is below half an ulp at one. Huge positive gates
        # saturate safely without materializing their physical value.
        if x.e > 6 or (x.e > 0 and x.to_float() >= 40):
            return ONE
        return ONE/(ONE+exponential(-x))
    q = exponential(x)
    return q/(ONE+q)


def silu(x: Scale) -> Scale:
    return x*sigmoid(x)


def rmsnorm(x, eps: Scale, gamma=None):
    if not x or len(x)>MAX_REDUCTION or eps.m<=0:
        raise ValueError("positive epsilon and bounded nonempty vector required")
    if gamma is not None and len(gamma)!=len(x):
        raise ValueError("RMS gain shape mismatch")
    denominator = (dot(x,x)/Scale.pack(len(x))+eps).sqrt()
    normalized = [z/denominator for z in x]
    return normalized if gamma is None else [a*b for a,b in zip(normalized,gamma,strict=True)]


def linear(x, weights, bias=None):
    if not weights or len(weights)>MAX_REDUCTION:
        raise ValueError("bounded nonempty output matrix required")
    if bias is not None and len(bias)!=len(weights):
        raise ValueError("bias shape mismatch")
    return [dot(x,row,ZERO if bias is None else bias[j]) for j,row in enumerate(weights)]


def softmax_weighted(scores, values):
    if not scores or len(scores)!=len(values) or len(scores)>MAX_REDUCTION:
        raise ValueError("bounded matching scores and values required")
    width=len(values[0])
    if not 1<=width<=MAX_REDUCTION or any(len(v)!=width for v in values):
        raise ValueError("value width mismatch")
    pivot=max(scores,key=Scale.key)
    # Compute all exponentials as scaled values. Never materialize the
    # small weights before multiplying by physical values.
    w=[exponential(s-pivot) for s in scores]
    z=total(w)
    return [dot(w,[row[j] for row in values])/z for j in range(width)]


def attention(q,k,v,*,causal=False):
    if not q or len(q)!=len(k) or len(q)!=len(v) or len(q)>64:
        raise ValueError("bounded matching token arrays required")
    width=len(q[0])
    if not 1<=width<=256 or any(len(row)!=width for row in (*q,*k)):
        raise ValueError("query/key shape mismatch")
    s=Scale.pack(width).sqrt()
    out=[]
    for i,row in enumerate(q):
        end=i+1 if causal else len(k)
        scores=[dot(row,key)/s for key in k[:end]]
        out.append(softmax_weighted(scores,v[:end]))
    return out


def rope(x,cos,sin):
    if len(x)!=len(cos) or len(x)!=len(sin) or not x or len(x)%2:
        raise ValueError("even matching rotary coordinates required")
    half=len(x)//2
    rotated=[-a for a in x[half:]]+list(x[:half])
    return [dot((a,b),(c,s)) for a,b,c,s in zip(x,rotated,cos,sin,strict=True)]
