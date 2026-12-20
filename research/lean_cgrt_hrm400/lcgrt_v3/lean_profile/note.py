"""Typeset the proof note. Requires ReportLab and Windows Cambria and Segoe fonts."""

import re
import sys
from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from .api import minimum
from .enumerate_space import orbit_limit


def draw(out, fonts):
    W, H = 595.28, 841.89
    for f, name in {
        "body": "cambria.ttc",
        "strong": "cambriab.ttf",
        "sans": "segoeui.ttf",
        "label": "seguisb.ttf",
        "mono": "consola.ttf",
    }.items():
        fm.registerFont(TTFont(f, str(fonts / name)))
    c = Canvas(str(out), pagesize=(W, H), pageCompression=1)
    c.setTitle("Minimum carriers for maximal closure-complement orbits")
    c.setAuthor("Lean research notes")
    navy = "#112D41"
    teal = "#086759"
    ink = "#142F3B"
    muted = "#4D6570"
    line = "#C4D6D7"
    pale = "#E6F4F0"
    white = "#FFFFFF"
    gray = "#F2F6F7"
    L = 46
    R = W - L
    M = R - L

    def text(x, y, s, f="sans", n=10, color=ink, align="left"):
        width = fm.stringWidth(s, f, n)
        if align == "right":
            x -= width
        if align == "center":
            x -= width / 2
        assert x >= L - 1 and x + width < R + 1, (s, x + width)
        c.setFillColor(HexColor(color))
        c.setFont(f, n)
        c.drawString(x, H - y, s)

    def box(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def begin(i, k, title, lemma):
        nonlocal y
        text(L, 37, "FINITE TOPOLOGY     /     RESEARCH NOTE", "label", 9, teal)
        text(R, 37, k.upper(), "label", 9, muted, "right")
        box(L, 49, M, 0.7, line)
        text(L, 90, title, "strong", 24.2, navy)
        box(L, 791, M, 0.7, line)
        text(L, 811, lemma, "mono", 9, muted)
        text(R, 811, f"{i}     /     5", "label", 9, teal, "right")
        y = 108

    def end():
        print("last baseline estimate", round(y))
        assert y <= 792, y
        c.showPage()

    def title(s):
        nonlocal y
        y += 19
        text(L, y, s, "strong", 15.6, teal)
        y += 10

    def para(s, n=12.1, ld=17.3, after=10, color=ink, face="body"):
        nonlocal y
        s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", escape(s))
        p = Paragraph(
            s, ParagraphStyle("note", fontName=face, fontSize=n, leading=ld, textColor=HexColor(color))
        )
        _, h = p.wrap(M, 1000)
        p.drawOn(c, L, H - y - h)
        y += h + after

    def equation(s, n=14.3):
        nonlocal y
        box(L, y, M, 34, pale)
        s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", escape(s))
        p = Paragraph(
            s,
            ParagraphStyle(
                "eq", fontName="body", fontSize=n, leading=n + 3, alignment=1, textColor=HexColor(navy)
            ),
        )
        _, h = p.wrap(M - 16, 70)
        assert h <= 24, (s, h)
        p.drawOn(c, L + 8, H - y - 24)
        y += 44

    def table(rows, x, ht=22):
        nonlocal y
        for i, row in enumerate(rows):
            box(L, y, M, ht, navy if not i else (gray if i % 2 else white))
            for j, (a, item) in enumerate(zip(x, row, strict=True)):
                text(
                    a,
                    y + ht * 0.69,
                    item,
                    "label" if not i or not j else "sans",
                    9.7 if not i else 10.4,
                    white if not i else teal if not j else ink,
                )
            y += ht
        box(L, y, M, 0.6, line)
        y += 10

    y = 0
    begin(
        1,
        "01   /   Result",
        "How many points realize a maximal orbit?",
        "Race.minimum   ·   Race.Chain.orbit_iff",
    )
    para(
        "Choose n comparable topologies on one space X and fix one subset S. Apply any of their closures and complement, in any order and as often as desired. Count each distinct subset once, including S itself.",
        13.0,
        17.8,
    )
    box(L, y, M, 82, pale)
    box(L, y, 3, 82, teal)
    text(L + 14, y + 19, "MINIMUM CARRIER THEOREM     /     n ≥ 1", "label", 9.4, teal)
    text(L + 14, y + 42, "The least number of points achieving the maximum orbit size is", "body", 13, navy)
    text(L + 14, y + 68, "3n² + 2n + 2.", "strong", 20.5, navy)
    y += 96
    para(
        "The maximum is taken over all spaces, including infinite spaces. We impose no separation axiom. The same starting set has to distinguish all the images. Allowing a different test set for each pair of transformations poses a different problem."
    )
    title("Small cases")
    table(
        [["Topologies", "Minimum points", "Distinct sets", "Unsigned images"]]
        + [
            [str(i), f"{minimum(i):,}", f"{orbit_limit(i):,}", f"{orbit_limit(i) // 2:,}"]
            for i in range(1, 6)
        ],
        [56, 165, 287, 415],
        23,
    )
    para(
        "The image counts are the sharp orbit bounds of Banakh and coauthors [1]. Direct traversal of the construction on page 3 also produces each count. The theorem above determines the minimum point count. Publication priority for that result has not been established."
    )
    title("Reading the proof")
    para(
        "Number the levels from 1 (finest) to n (coarsest). Write C_{k} for closure and I_{k} for interior at level k. Let C_{0} and I_{0} be the identity. A word acts on S from right to left. A complement moves to the outside by exchanging closures with interiors. It remains to study unsigned words, followed by an optional complement."
    )
    para(
        "Page 2 gives the information needed to evaluate every word. Page 3 builds a space that records exactly this information. Pages 4 and 5 show why any maximizing space needs at least as many points."
    )
    end()

    begin(
        2,
        "02   /   Word comparison",
        "Two scans determine a composition",
        "Race.System.sandwich   ·   Race.System.prefix_eq   ·   Race.System.eq_of_same",
    )
    para(
        "Record the largest interior and closure strengths in a word, with zero for an absent kind. For each pair of positive thresholds i, j, ignore all interiors below i and closures below j. Record whether the first remaining letter is a closure. Repeat from the other end. If nothing remains, the answer is false."
    )
    title("The absorption rule")
    para(
        "Let a and d be an interior and a closure, each at least as strong as every letter of its own kind in a middle word U. For either order of the two outside operations we have"
    )
    equation("a U d = a d                   and                   d U a = d a.")
    para(
        "Indeed a(T) ⊆ U(T) ⊆ d(T) for every T. Each letter maps this interval into itself by monotonicity and idempotence. Substitute d(T) and apply a to get the first identity. Substitute a(T) and apply d for the second."
    )
    title("Recovering a prefix")
    para(
        "Suppose a is the strongest interior and L precedes its first occurrence. The left records for thresholds i up to the strength of a determine L a. They also determine a followed by the reversal of L. To see this, set i to the strength of a. The largest j giving a closure win is the strongest closure d in L. If there is none, L disappears against a."
    )
    para(
        "Otherwise write L = P d U at the first such d. Absorption gives L a = P d a. For the reversed expression it removes the reversed U in the same way. To recover P d recursively, consider thresholds that activate d. Either an interior wins in P or a closure wins by d. These are complementary answers. An interior threshold above a cannot win. Thus we know all required records with the two operator kinds exchanged. Each recursive call shortens the prefix."
    )
    title("Joining the two ends")
    para(
        "Write W = L a U = V a R using the first and last strongest interior a. Let d be the strongest closure in W. If both kinds occur, then"
    )
    equation("W = L a d a R.")
    para(
        "Inserting d a just after the first a leaves W unchanged. If d occurs earlier, use d U′ a = d a on that side and d a d a = d a. If d occurs later, use a U′ d = a d on the other side. The new expression equals L a d W since d L a = d a, and d W = d a R. The one-kind case reduces to its strongest letter. The prefix argument now determines both outside factors."
    )
    end()

    begin(
        3,
        "03   /   Construction",
        "A finite space that reads both ends",
        "Race.Model.complete   ·   Race.Model.size   ·   Race.Chain.largest",
    )
    para(
        "At each strength k, give every point itself as a successor. Add the arrows in the table when k reaches their thresholds. A set is open when it contains every successor of each of its points. Closure tests whether some successor belongs to the set. Interior tests whether every successor does."
    )
    table(
        [
            ["Point", "Number", "Starts in S", "Additional arrows at strength k"],
            ["0 and 1", "2", "only 1", "none"],
            ["F(i)", "n", "yes", "to 0 if k ≥ i"],
            ["L(i, j)", "n(n + 1)", "no", "to 0 if k ≥ i and to 1 if k ≥ j"],
            ["R+(i, j)", "n²", "yes", "to R−(i, j) if k ≥ i"],
            ["R−(i, j)", "n²", "no", "to R+(i, j) if k ≥ j"],
        ],
        [56, 155, 231, 321],
        24,
    )
    para(
        "Indices i and j range from 1 through n. Only L allows the additional value i = n + 1, which disables its arrow to 0. The relations are transitive since an extra step either ends at a constant or returns along a pair. Increasing k adds arrows and makes the topology coarser."
    )
    title("How the points encode the records")
    para(
        "The two constant points retain their original values under every unsigned word. F(i) drops out exactly when an interior reaches i. At L(i, j), an active closure writes 1 and an active interior writes 0. Other letters preserve the bit. The last operation applied wins, hence this point reads the word from the left. With i = n + 1 it also detects the peak closure."
    )
    para(
        "In a right pair the first active operation applied makes both bits equal. An interior writes 0 and a closure writes 1. Once equal, both bits stay fixed. R− therefore reads from the right. If no letter acts, the two starting bits stay different. The constant points also distinguish an outer complement. The peak strengths settle any threshold above n, so no further test points are needed."
    )
    title("Why this orbit is largest")
    para(
        "Two signed words agreeing on this one example have equal signs and equal records. By page 2 they agree on every space. Send each image in this finite example to the image of the same word on any other starting set. This map is well-defined and surjective. Hence the example attains the maximum. For any other maximizer the map is bijective, so every difference in a record forces different sets there too."
    )
    end()

    begin(
        4,
        "04   /   Necessary points",
        "Counting inside the first closed set",
        "Race.Chain.inner   ·   Race.Chain.sweep   ·   Race.Chain.two",
    )
    para(
        "Take any finite maximizing space with starting set S. Use a = I_{n} and A = C_{n} for the coarsest interior and closure. All strictness claims below follow from the record comparison on page 3. Sets written as words are evaluated on S."
    )
    title("The inner chain")
    para(
        "The set aS is nonempty. Otherwise it would equal AaS, although their closure peaks differ. Start with aS and make one sweep for each i from n down to 0. For the first sweep set T = aS. In each later sweep set T = I_{i+1} AaS. In both cases consider"
    )
    equation("I_{i} C_{0} T   ⊆   I_{i} C_{1} T   ⊆   · · ·   ⊆   I_{i} C_{n} T   ⊆   I_{i} AaS.")
    para(
        "The initial set of each sweep is T. The last inclusion holds since T lies in the closed set AaS. Compare the terms for j and j + 1, with j from 0 to n − 1. Use the left record with interior threshold i + 1 and closure threshold j + 1. The leading I_{i} is ignored. C_{j+1} wins in the later term. In the earlier term C_{j} is ignored and T either starts with a qualifying interior or has no closure."
    )
    para(
        "Every sweep therefore contributes at least n new points. Its upper bound I_{i} AaS is the starting set for the next sweep. At i = 0 the upper bound is AaS. With n + 1 sweeps this gives"
    )
    equation("|AaS|  ≥  1 + (n + 1)n.")
    title("When a difference must contain two points")
    para(
        "Let P and Q be closed in the coarsest topology, with aS ⊆ P ⊆ Q ⊆ AS. Suppose aP and aQ differ. Then aQ cannot lie inside P, since it would be an open subset of P and hence lie in aP. Thus the following open set is nonempty."
    )
    equation("U = aQ \\ P    ⊆    AS \\ aS.")
    para(
        "For any x in U the neighborhood U meets S because x belongs to AS. It also meets the complement of S because x is outside aS. These two points are different and both belong to Q \\ P. Each such increase contributes at least two points."
    )
    end()

    begin(
        5,
        "05   /   Minimality",
        "The remaining layers",
        "Race.Chain.band   ·   Race.Chain.lower   ·   Race.minimum",
    )
    para(
        "Starting at AaS, pass from A I_{i+1} S to A I_{i} S for i = n − 1 down to 0. Within each layer form the following coarsely closed sets."
    )
    equation("Q_{j} = A I_{i+1} C_{j} I_{i} S,             0 ≤ j ≤ n.")
    para(
        "These sets increase with j. The first is A I_{i+1} S since two interiors compose to the stronger one. The last lies in A I_{i} S by idempotence and monotonicity of A. All lie between aS and AS."
    )
    title("Each layer contributes at least 2n + 1")
    para(
        "For j below n, the right records of aQ_{j} and aQ_{j+1} differ at interior threshold i + 1 and closure threshold j + 1. Scanning from the right ignores I_{i}. In the first word C_{j} is ignored too and I_{i+1} wins. In the second word C_{j+1} wins. So the two coarse interiors differ. Page 4 now gives two points for each of the n increases."
    )
    para(
        "There is one further point in A I_{i} S outside Q_{n}. Their peak interior strengths are i and i + 1. Finally, after all n layers, AS cannot be the whole space. Otherwise AS and aAS would agree despite having different peak interior strengths."
    )
    equation("|X|  ≥  1 + (n + 1)n + n(2n + 1) + 1  =  3n² + 2n + 2.")
    para(
        "The construction on page 3 has exactly this many points. This completes the minimum proof for every positive n."
    )
    title("A check at four levels")
    para(
        "The inner chain forces 21 points. Each of the four remaining layers adds nine points, and one more lies outside AS. Thus the lower bound is 21 + 36 + 1 = 58. On 58 points the construction gives 17,098 images of one starting set."
    )
    title("Verification and source")
    para(
        "The accompanying LeanProfile.lean proves the minimum by comparing with every chain directly. It also proves that the signed words give exactly the closure-complement orbit. The separate numerical formula for the orbit size is not needed for minimality. No model predictions enter the formal proof.",
        11.4,
        15.3,
    )
    para(
        "[1] T. Banakh, O. Chervak, T. Martynyuk, M. Pylypovych, A. Ravsky and M. Simkiv. Kuratowski monoids of n-topological spaces. Topological Algebra and its Applications 6 (2018), 1-25. See Theorems 1.1, 1.2 and 8.1 for the orbit bound and separation of words.",
        10.8,
        14.1,
        6,
        muted,
    )
    text(L, y + 10, "arXiv:1508.07703     /     doi.org/10.1515/taa-2018-0001", "label", 9.7, teal)
    c.linkURL("https://arxiv.org/abs/1508.07703", (L, H - y - 14, L + 260, H - y + 2), relative=0)
    y += 16
    end()
    c.save()


if __name__ == "__main__":
    draw(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("C:/Windows/Fonts"))
