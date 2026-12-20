"""Render the three-page review note with the Windows Cambria and Segoe font families."""

import argparse
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from lcgrt_v3.lean_orbit.sharp import EXAMPLE

from .explain import short_proof, witness_graph


def draw(out, fonts):
    W, H = 595.28, 841.89
    c = Canvas(str(out), pagesize=(W, H), pageCompression=1)
    c.setTitle("The smallest space for a 126-set closure orbit")
    c.setAuthor("Lean Orbit research notes")
    for f, src in {
        "serif": "cambria.ttc",
        "bold": "cambriab.ttf",
        "sans": "segoeui.ttf",
        "sb": "seguisb.ttf",
        "mono": "consola.ttf",
        "mb": "consolab.ttf",
        "symbol": "seguisym.ttf",
    }.items():
        fm.registerFont(TTFont(f, str(fonts / src)))
    navy = "#102E43"
    teal = "#086455"
    light = "#E3F3EB"
    pale = "#F1F5F7"
    grey = "#456073"
    line = "#CBD9DD"
    body = "#162D3B"
    white = "#FFFFFF"
    L = 43
    R = W - L
    M = R - L

    def label(x, y, s, f="sans", n=10, col=body, right=False):
        s = str(s)
        w = fm.stringWidth(s, f, n)
        if right:
            x -= w
        assert -0.1 <= x and x + w <= R + 1, (s, x, w)
        c.setFillColor(HexColor(col))
        c.setFont(f, n)
        c.drawString(x, H - y, s)

    def rule(y, x=L, w=M, col=line):
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(0.6)
        c.line(x, H - y, x + w, H - y)

    def rect(x, y, w, h, col):
        c.setFillColor(HexColor(col))
        c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def para(y, s, end=785, x=L, width=M, n=11.65, ld=15.8, f="serif", col=body):
        for row in simpleSplit(s, f, n, width):
            label(x, y, row, f, n, col)
            y += ld
        assert y - ld <= end, (s, y - ld, end)
        return y

    def title(y, s):
        label(L, y, s, "bold", 16.5, navy)

    def begin(i, section, name):
        label(L, 39, "LEAN ORBIT    /    TOPOLOGY", "sb", 9, teal)
        label(R, 39, section.upper(), "sb", 9, grey, True)
        rule(51)
        label(L, 93, name, "bold", 25, navy)
        rule(795)
        label(
            L,
            814,
            "Two comparable topologies     /     Research note     /     December 2026",
            "sans",
            8.7,
            grey,
        )
        label(R, 814, str(i) + "   /   3", "sb", 9, teal, True)

    def row(y, cols, keys, fill=None, head=False, n=10.8):
        if fill:
            rect(L, y, M, 20, fill)
        for i, (x, v) in enumerate(zip(cols, keys, strict=True)):
            f = "sb" if head else ("symbol" if v == "∅" else ("sb" if i == 0 else "mono"))
            label(x, y + 14, v, f, 9.4 if head else n, white if head else (teal if fill == light else navy))

    def end():
        c.showPage()

    begin(1, "01    /    theorem", "The smallest space for a 126-set orbit")
    rect(L, 118, M, 104, light)
    rect(L, 118, 3, 104, teal)
    label(L + 15, 140, "THEOREM", "sb", 9.4, teal)
    para(
        164,
        "Let two topologies on X be comparable by inclusion. If repeated closure in either topology and complementation generate 126 distinct sets from one set S, then X has at least 18 points. There is an example on exactly 18 points.",
        213,
        L + 15,
        M - 28,
        13.1,
        18.1,
        "bold",
        navy,
    )
    para(
        248,
        "Banakh and coauthors established the sharp orbit bound of 126 for two comparable topologies [1]. Here the question is how many points a space must contain to attain that bound from one starting set. All operations below act on subsets of the same space.",
        293,
    )
    title(324, "Notation and the finite reduction")
    para(
        346,
        "Write A for the coarser closure, B for the finer closure, and a and b for their respective interiors. Write I for the identity. Read compositions from the right. In particular, aB means take the finer closure and then the coarser interior. All four maps are monotone and idempotent.",
        400,
    )
    rect(L, 410, M, 33, pale)
    label(L + 130, 432, "a  ≤  b  ≤  I  ≤  B  ≤  A", "mb", 14.4, teal)
    para(
        465,
        "The order means pointwise inclusion. Complementation passes through a letter by changing its case. Two adjacent closures reduce to the larger one, and two adjacent interiors to the smaller one. There is one further reduction and its order dual.",
        516,
    )
    para(
        529,
        "For closures P, Q and interiors i, j with Q ≤ P and j ≤ i, the word PiQj reduces to Pj. Indeed, Pij ≤ PiQj ≤ PQj and both outside terms equal Pj. Exchanging interiors and closures and reversing the inequalities gives the dual rule.",
        575,
    )
    para(
        594,
        "Prepend each of the four letters to the empty word and then to each new reduced word until no new word appears. Reduce the leftmost eligible block first. This yields the following counts, which can also be checked from the finite transition table in Lean.",
        642,
    )
    row(
        650, [53, 190, 232, 274, 316, 358, 400, 442, 484], ["Word length", 0, 1, 2, 3, 4, 5, 6, 7], navy, True
    )
    row(
        670,
        [53, 190, 232, 274, 316, 358, 400, 442, 484],
        ["Representatives", 1, 4, 8, 16, 14, 12, 6, 2],
        pale,
    )
    para(
        718,
        "The 63 representatives, each with or without an outside complement, cover every word by induction. An orbit of size 126 therefore makes all their values distinct on S. In particular, every inclusion between two different reduced words becomes strict on this set.",
        775,
    )
    end()

    begin(2, "02    /    lower bound", "Fourteen disjoint regions force 18 points")
    para(
        119,
        "In each row take the points in P(S) but outside Q(S). The symbol X denotes the whole space. The final column lists the points in the example on page 3. The lower bound uses only the preceding columns.",
        162,
    )
    cols = [51, 82, 158, 235, 273, 345, 421, 466]
    row(172, cols, ["Row", "P", "Q", "Test T", "TQ", "TP", "Min.", "Example"], navy, True)

    def letter(w):
        return w if w else "I"

    for k, d in enumerate(short_proof(), 1):
        tests = [letter(d[j]) if d[j] != None else "-" for j in ("t", "tq", "tp")]
        row(
            172 + 20 * k,
            cols,
            [
                k,
                letter(d["p"]) if d["p"] != None else "X",
                letter(d["q"]) if d["q"] != None else "∅",
                *tests,
                d["minimum"],
                ", ".join(map(str, d["example"])),
            ],
            light if d["minimum"] == 2 else (pale if k % 2 == 0 else white),
        )
    rule(472)
    title(500, "Why every row is nonempty")
    para(
        521,
        "In rows 2 through 13, T is monotone and TQ is strictly below TP on S. If P(S) were contained in Q(S), applying T would give the opposite inclusion. At the ends, empty a(S) would make aBa(S) empty too, and A(S) = X would give AbA(S) = X.",
        563,
    )
    title(588, "Why the rows are disjoint")
    para(
        609,
        "Every earlier P is below every later Q. Check this using the order on page 1 and monotonicity. For a reproducible finite check, start with the five-term order applied to each representative. Close those pairs under transitivity and prepending each letter, reducing both words after each step. The 1,144 resulting pairs include all 91 earlier-to-later inclusions and all twelve test inequalities.",
        675,
    )
    title(698, "Why four rows count twice")
    para(
        719,
        "Rows 3, 4, 6 and 8 are coarsely open, since P is a coarser interior and Q a coarser closure. Each lies inside A(S) and outside a(S). Every nonempty open subset there meets both S and its complement. Hence the four shaded rows each contain at least two points. In total we need 10 + 4 × 2 = 18.",
        783,
    )
    end()

    begin(3, "03    /    sharpness", "An example on exactly 18 points")
    para(
        119,
        "Take X = {0, 1, ..., 17} and S = {2, 4, 5, 8, 9, 13, 14, 15, 16}. The two columns below give the successors of each point. In either topology an open set must contain all successors of each of its points. Each relation is reflexive and transitive, and the finer relation is contained in the coarser one.",
        172,
    )
    fine, coarse, start = EXAMPLE

    def items(m):
        return ", ".join(str(i) for i in range(18) if m >> i & 1)

    assert items(start) == "2, 4, 5, 8, 9, 13, 14, 15, 16"
    cols = [54, 116, 315]
    row(187, cols, ["Point", "Finer successors", "Coarser successors"], navy, True)
    for i in range(18):
        row(207 + 20 * i, cols, [i, items(fine[i]), items(coarse[i])], pale if i % 2 else white)
    rule(567)
    title(595, "Direct verification")
    para(
        616,
        "A point lies in the closure of a set exactly when its successor list meets that set. Start with S and apply both closures and complement to each newly seen subset. The search stops with 126 different subsets. This check uses the table above alone.",
        658,
    )
    para(
        679,
        "The standalone Lean proof verifies both relations and the orbit size. The lower bound applies to arbitrary comparable topologies, without assuming a finite preorder representation.",
        712,
    )
    rule(726)
    label(
        L,
        745,
        "[1]  T. Banakh et al.  Kuratowski monoids of n-topological spaces.  Topol. Algebra Appl. 6 (2018), 1-25.",
        "sans",
        9.1,
        grey,
    )
    label(L + 17, 763, "doi.org/10.1515/taa-2018-0001     /     arxiv.org/abs/1508.07703", "sb", 9.1, teal)
    c.linkURL("https://arxiv.org/abs/1508.07703", (L + 17, H - 768, R, H - 750), relative=0)
    end()
    assert len(witness_graph()) == 126
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    draw(args.out, args.fonts)
