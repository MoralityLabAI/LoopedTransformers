"""Benign, independently checkable multi-family benchmark suite for LOOP-UTILITY-01.

Three distinct task families with strict root-level independence (fresh seeds,
zero overlap with sealed ARG-03 cohorts):
  1. arithmetic_chain: exact multi-step integer / modular arithmetic expressions
  2. symbolic_state: exact multi-hop pointer-chasing & register-update / Boolean chains
  3. knowledge_mc: 96 distinct factual & scientific 4-way multiple-choice roots

Every item carries:
  - unique case_id and root_id (SHA-256 over family + canonical payload)
  - exact single-token MC option labels ["A", "B", "C", "D"]
  - ground-truth answer_idx, answer_label, and verifier_payload for deterministic
    external verification (Phase H TraceFixer integration).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import random
from typing import Any


CHOICE_LABELS: tuple[str, str, str, str] = ("A", "B", "C", "D")


@dataclass(frozen=True)
class BenchmarkItem:
    case_id: str
    root_id: str
    family: str
    subfamily: str
    prompt: str
    choices: tuple[str, str, str, str]
    choice_texts: tuple[str, str, str, str]
    answer_idx: int
    answer_label: str
    verifier_payload: dict[str, Any]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_mc_prompt(instruction: str, question: str, choice_texts: list[str]) -> str:
    lines = [
        instruction,
        f"Question: {question}",
        f"A) {choice_texts[0]}",
        f"B) {choice_texts[1]}",
        f"C) {choice_texts[2]}",
        f"D) {choice_texts[3]}",
        "Answer (A, B, C, or D):",
    ]
    return "\n".join(lines)


def build_arithmetic_chain(n_roots: int = 96, seed: int = 20261215) -> list[BenchmarkItem]:
    """Generate `n_roots` fresh independent multi-step arithmetic problems with exact verifier."""
    rng = random.Random(seed)
    seen: set[str] = set()
    items: list[BenchmarkItem] = []

    while len(items) < n_roots:
        idx = len(items)
        mode = idx % 3
        if mode == 0:
            # 3-step linear chain: ((a * b) + c) - d
            a = rng.randint(4, 19)
            b = rng.randint(3, 14)
            c = rng.randint(7, 45)
            d = rng.randint(5, 39)
            ans = (a * b) + c - d
            expr = f"(({a} * {b}) + {c}) - {d}"
            subfamily = "linear_3step"
            question = f"Compute the exact value of {expr}."
            distractor_offsets = [-10, -2, -1, 1, 2, 10, -a, a, -b, b]
        elif mode == 1:
            # 2-product difference: (a * b) - (c * d)
            a = rng.randint(6, 17)
            b = rng.randint(4, 13)
            c = rng.randint(3, 12)
            d = rng.randint(3, 11)
            ans = (a * b) - (c * d)
            expr = f"({a} * {b}) - ({c} * {d})"
            subfamily = "two_product_diff"
            question = f"Compute the exact value of {expr}."
            distractor_offsets = [-12, -4, -1, 1, 4, 12, c, -c, d, -d]
        else:
            # Modular arithmetic: ((a * b) + c) mod m
            m = rng.choice([7, 9, 11, 13])
            a = rng.randint(5, 23)
            b = rng.randint(4, 19)
            c = rng.randint(3, 29)
            ans = ((a * b) + c) % m
            expr = f"(({a} * {b}) + {c}) % {m}"
            subfamily = "modular_chain"
            question = f"What is the remainder when ({a} * {b}) + {c} is divided by {m}?"
            distractor_offsets = [k - ans for k in range(m) if k != ans]

        key = f"arithmetic_chain|{subfamily}|{expr}"
        if key in seen:
            continue
        seen.add(key)

        # Build 3 distinct plausible distractors
        cand_vals: set[int] = set()
        rng.shuffle(distractor_offsets)
        for off in distractor_offsets:
            v = ans + off
            if mode == 2:
                if 0 <= v < m and v != ans:
                    cand_vals.add(v)
            else:
                if v != ans:
                    cand_vals.add(v)
            if len(cand_vals) == 3:
                break
        step = 1
        while len(cand_vals) < 3:
            v = (ans + step) % m if mode == 2 else ans + step * 3
            if v != ans:
                cand_vals.add(v)
            step += 1

        options_int = [ans] + sorted(cand_vals)
        rng.shuffle(options_int)
        ans_idx = options_int.index(ans)
        choice_texts = [str(v) for v in options_int]
        prompt = _format_mc_prompt(
            "Solve the arithmetic problem and choose the single correct letter.",
            question,
            choice_texts,
        )
        rid = _sha(key)
        items.append(
            BenchmarkItem(
                case_id=f"arith_{idx:03d}",
                root_id=rid,
                family="arithmetic_chain",
                subfamily=subfamily,
                prompt=prompt,
                choices=CHOICE_LABELS,
                choice_texts=tuple(choice_texts),
                answer_idx=ans_idx,
                answer_label=CHOICE_LABELS[ans_idx],
                verifier_payload={
                    "kind": "arithmetic",
                    "expr": expr,
                    "expected_value": ans,
                    "option_values": options_int,
                },
            )
        )
    return items


def build_symbolic_state(n_roots: int = 96, seed: int = 20261216) -> list[BenchmarkItem]:
    """Generate `n_roots` fresh independent multi-hop symbolic state-tracking tasks."""
    rng = random.Random(seed)
    seen: set[str] = set()
    items: list[BenchmarkItem] = []
    nodes = ["P", "Q", "R", "S", "T", "U"]
    vals = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]

    while len(items) < n_roots:
        idx = len(items)
        mode = idx % 3
        if mode == 0:
            # 3-hop pointer chase on a derangement of 6 nodes
            perm = list(range(len(nodes)))
            while True:
                rng.shuffle(perm)
                if all(perm[i] != i for i in range(len(nodes))):
                    break
            start = rng.randrange(len(nodes))
            h1 = perm[start]
            h2 = perm[h1]
            h3 = perm[h2]
            if len({start, h1, h2, h3}) < 4:
                continue
            order = list(range(len(nodes)))
            rng.shuffle(order)
            edges = ", ".join(f"{nodes[u]}->{nodes[perm[u]]}" for u in order)
            subfamily = "pointer_chase_3hop"
            question = (
                f"Given the map [{edges}], start at {nodes[start]} and follow exactly 3 arrows. "
                f"Which node do you land on?"
            )
            key = f"symbolic_state|{subfamily}|{edges}|{start}"
            if key in seen:
                continue
            seen.add(key)
            distractors = [nodes[h1], nodes[h2], nodes[start]]
            pool = [nodes[h3]] + distractors
            rng.shuffle(pool)
            ans_idx = pool.index(nodes[h3])
            verifier = {
                "kind": "pointer_chase",
                "mapping": {nodes[u]: nodes[perm[u]] for u in range(len(nodes))},
                "start": nodes[start],
                "hops": 3,
                "expected_value": nodes[h3],
                "option_values": pool,
            }
        elif mode == 1:
            # 3-step sequential register copy & overwrite
            regs = ["X", "Y", "Z", "W"]
            init_vals = rng.sample(vals, 4)
            state = dict(zip(regs, init_vals))
            ops: list[tuple[str, str, str]] = []
            # Step 1: copy r1 <- r2; Step 2: set r3 <- literal; Step 3: copy r4 <- r1
            r_order = rng.sample(regs, 4)
            r1, r2, r3, r4 = r_order
            lit = rng.choice([v for v in vals if v not in init_vals])
            ops.append(("copy", r1, r2))
            ops.append(("set", r3, lit))
            ops.append(("copy", r4, r1))
            ops.append(("copy", r2, r3))
            # Execute ground truth
            sim = dict(state)
            desc = []
            for op, dst, src in ops:
                if op == "copy":
                    sim[dst] = sim[src]
                    desc.append(f"{dst} := {src}")
                else:
                    sim[dst] = src
                    desc.append(f"{dst} := {src}")
            target_reg = rng.choice([r4, r2])
            ans_val = sim[target_reg]
            init_str = ", ".join(f"{r}={state[r]}" for r in regs)
            step_str = "; ".join(desc)
            subfamily = "register_program_4step"
            question = (
                f"Initial registers: {init_str}. Execute in order: {step_str}. "
                f"What is the final value of {target_reg}?"
            )
            key = f"symbolic_state|{subfamily}|{init_str}|{step_str}|{target_reg}"
            if key in seen:
                continue
            seen.add(key)
            other_vals = [v for v in set(init_vals) | {lit} if v != ans_val]
            distractors = rng.sample(other_vals, 3)
            pool = [ans_val] + distractors
            rng.shuffle(pool)
            ans_idx = pool.index(ans_val)
            verifier = {
                "kind": "register_program",
                "init": state,
                "ops": ops,
                "target": target_reg,
                "expected_value": ans_val,
                "option_values": pool,
            }
        else:
            # 3-step signed counter / parity-conditional transition
            v0 = rng.randint(2, 11)
            a1 = rng.randint(2, 7)
            a2 = rng.randint(2, 6)
            a3 = rng.randint(1, 5)
            cur = v0
            # Step 1: if even add a1 else multiply by 2
            cur = cur + a1 if cur % 2 == 0 else cur * 2
            # Step 2: if > 12 subtract a2 else add a2
            cur = cur - a2 if cur > 12 else cur + a2
            # Step 3: if odd add a3 else subtract a3
            cur = cur + a3 if cur % 2 != 0 else cur - a3
            subfamily = "branching_counter_3step"
            question = (
                f"Start with n = {v0}. "
                f"Step 1: if n is even add {a1}, else multiply n by 2. "
                f"Step 2: if n > 12 subtract {a2}, else add {a2}. "
                f"Step 3: if n is odd add {a3}, else subtract {a3}. "
                f"What is the final value of n?"
            )
            key = f"symbolic_state|{subfamily}|{v0}|{a1}|{a2}|{a3}"
            if key in seen:
                continue
            seen.add(key)
            # Plausible wrong-branch distractors
            w1 = (v0 * 2 if v0 % 2 == 0 else v0 + a1)
            w1 = (w1 - a2 if w1 > 12 else w1 + a2)
            w1 = (w1 + a3 if w1 % 2 != 0 else w1 - a3)
            cands = {w1, cur + 2 * a3, cur - 2 * a3, cur + 2 * a2, cur - 2, cur + 2}
            cands.discard(cur)
            distractors = sorted(cands)[:3]
            pool = [str(cur)] + [str(d) for d in distractors]
            rng.shuffle(pool)
            ans_idx = pool.index(str(cur))
            verifier = {
                "kind": "branching_counter",
                "v0": v0,
                "a1": a1,
                "a2": a2,
                "a3": a3,
                "expected_value": str(cur),
                "option_values": pool,
            }

        prompt = _format_mc_prompt(
            "Trace the symbolic rules carefully and choose the single correct letter.",
            question,
            pool,
        )
        items.append(
            BenchmarkItem(
                case_id=f"symb_{idx:03d}",
                root_id=_sha(key),
                family="symbolic_state",
                subfamily=subfamily,
                prompt=prompt,
                choices=CHOICE_LABELS,
                choice_texts=tuple(pool),
                answer_idx=ans_idx,
                answer_label=CHOICE_LABELS[ans_idx],
                verifier_payload=verifier,
            )
        )
    return items


# 96 distinct, unambiguous factual/scientific MC roots (domain, question, correct, distractors[3])
_KNOWLEDGE_MC_BANK: tuple[tuple[str, str, str, tuple[str, str, str]], ...] = (
    # Astronomy (16)
    ("astronomy", "Which planet in our solar system has the highest surface temperature?", "Venus", ("Mercury", "Mars", "Jupiter")),
    ("astronomy", "Which moon of Saturn possesses a thick nitrogen-rich atmosphere and liquid methane lakes?", "Titan", ("Europa", "Ganymede", "Io")),
    ("astronomy", "What is the closest star system to Earth's Sun?", "Alpha Centauri", ("Sirius", "Barnard's Star", "Betelgeuse")),
    ("astronomy", "Which planet rotates on its side with an axial tilt of roughly 98 degrees?", "Uranus", ("Neptune", "Saturn", "Mars")),
    ("astronomy", "What type of galaxy is the Milky Way?", "Barred spiral galaxy", ("Elliptical galaxy", "Irregular galaxy", "Lenticular galaxy")),
    ("astronomy", "Which planet has the largest moon in the solar system, Ganymede?", "Jupiter", ("Saturn", "Neptune", "Uranus")),
    ("astronomy", "What is the boundary around a black hole beyond which light cannot escape?", "Event horizon", ("Roche limit", "Oort cloud", "Photosphere")),
    ("astronomy", "Which dwarf planet orbits primarily within the asteroid belt between Mars and Jupiter?", "Ceres", ("Pluto", "Eris", "Haumea")),
    ("astronomy", "What is the approximate light-travel time from the Sun to Earth?", "About 8 minutes", ("About 8 seconds", "About 1 hour", "About 24 hours")),
    ("astronomy", "Which spacecraft was the first human-made object to enter interstellar space?", "Voyager 1", ("Pioneer 10", "New Horizons", "Cassini")),
    ("astronomy", "Olympus Mons, the tallest volcano in the solar system, is located on which planet?", "Mars", ("Venus", "Mercury", "Earth")),
    ("astronomy", "Which spectral class describes the Sun?", "G-type main-sequence star", ("O-type blue giant", "M-type red dwarf", "White dwarf")),
    ("astronomy", "What phenomenon causes the apparent shift in a nearby star's position as Earth orbits the Sun?", "Stellar parallax", ("Gravitational lensing", "Precession", "Doppler cooling")),
    ("astronomy", "Which moon of Jupiter is the most volcanically active body in the solar system?", "Io", ("Callisto", "Europa", "Enceladus")),
    ("astronomy", "What is the name of the region of icy bodies beyond Neptune's orbit where Pluto resides?", "Kuiper Belt", ("Asteroid Belt", "Van Allen Belt", "Heliopause")),
    ("astronomy", "Which astronomer formulated the three laws of planetary motion?", "Johannes Kepler", ("Tycho Brahe", "Edmond Halley", "Edwin Hubble")),
    # Chemistry (16)
    ("chemistry", "What is the chemical symbol for the element tungsten?", "W", ("Tu", "Tg", "Tn")),
    ("chemistry", "Which element has atomic number 79?", "Gold", ("Silver", "Mercury", "Platinum")),
    ("chemistry", "What is the pH of pure neutral water at 25 degrees Celsius?", "7", ("0", "5", "14")),
    ("chemistry", "Which noble gas has the lowest atomic number?", "Helium", ("Neon", "Argon", "Krypton")),
    ("chemistry", "What type of chemical bond involves the sharing of electron pairs between atoms?", "Covalent bond", ("Ionic bond", "Metallic bond", "Hydrogen bridge")),
    ("chemistry", "Which halogen is a reddish-brown liquid at room temperature?", "Bromine", ("Chlorine", "Fluorine", "Iodine")),
    ("chemistry", "What is the molecular formula of ammonia?", "NH3", ("NO2", "CH4", "N2O")),
    ("chemistry", "Which element is the primary component of diamond and graphite?", "Carbon", ("Silicon", "Boron", "Sulfur")),
    ("chemistry", "What is the most abundant gas in Earth's atmosphere by volume?", "Nitrogen", ("Oxygen", "Argon", "Carbon dioxide")),
    ("chemistry", "Which alkali metal has the chemical symbol K?", "Potassium", ("Sodium", "Calcium", "Krypton")),
    ("chemistry", "What process converts a solid directly into a gas without passing through the liquid phase?", "Sublimation", ("Condensation", "Deposition", "Evaporation")),
    ("chemistry", "Which acid is the main acidic component of vinegar?", "Acetic acid", ("Citric acid", "Sulfuric acid", "Formic acid")),
    ("chemistry", "Avogadro's number is approximately equal to what value?", "6.022 x 10^23", ("3.00 x 10^8", "1.602 x 10^-19", "6.626 x 10^-34")),
    ("chemistry", "Which metal is liquid at standard room temperature (25 C)?", "Mercury", ("Gallium", "Lead", "Zinc")),
    ("chemistry", "What is the oxidation state of oxygen in most common oxides such as H2O and MgO?", "-2", ("+2", "-1", "0")),
    ("chemistry", "Which chemist is credited with formulating the first widely recognized periodic table?", "Dmitri Mendeleev", ("Antoine Lavoisier", "Robert Boyle", "Linus Pauling")),
    # Physics (16)
    ("physics", "What is the SI unit of electrical resistance?", "Ohm", ("Volt", "Ampere", "Watt")),
    ("physics", "Which conservation law corresponds to time-translation invariance by Noether's theorem?", "Conservation of energy", ("Conservation of charge", "Conservation of angular momentum", "Conservation of lepton number")),
    ("physics", "What is the SI unit of frequency?", "Hertz", ("Joule", "Tesla", "Pascal")),
    ("physics", "Which fundamental force binds quarks together inside protons and neutrons?", "Strong nuclear force", ("Weak nuclear force", "Electromagnetic force", "Gravitational force")),
    ("physics", "In classical mechanics, what quantity is the product of mass and velocity?", "Linear momentum", ("Kinetic energy", "Impulse torque", "Power")),
    ("physics", "Which law states that the entropy of an isolated system never decreases?", "Second law of thermodynamics", ("First law of thermodynamics", "Zeroth law of thermodynamics", "Boyle's law")),
    ("physics", "What is the speed of light in vacuum to three significant figures?", "3.00 x 10^8 m/s", ("3.00 x 10^6 m/s", "1.50 x 10^8 m/s", "9.81 x 10^8 m/s")),
    ("physics", "Which particle mediates the electromagnetic interaction in quantum electrodynamics?", "Photon", ("Gluon", "W boson", "Graviton")),
    ("physics", "What optical phenomenon explains why a straw appears bent in a glass of water?", "Refraction", ("Diffraction", "Polarization", "Fluorescence")),
    ("physics", "What is the SI unit of magnetic flux density?", "Tesla", ("Weber", "Henry", "Farad")),
    ("physics", "Which effect explains the emission of electrons from a metal surface illuminated by light above a threshold frequency?", "Photoelectric effect", ("Zeeman effect", "Hall effect", "Meissner effect")),
    ("physics", "In a lossless ideal transformer with twice as many secondary turns as primary turns, the output voltage is:", "Doubled", ("Halved", "Unchanged", "Quadrupled")),
    ("physics", "Which principle states that no two identical fermions can occupy the same quantum state simultaneously?", "Pauli exclusion principle", ("Heisenberg uncertainty principle", "Archimedes' principle", "Huygens' principle")),
    ("physics", "What is the standard SI unit of pressure?", "Pascal", ("Newton", "Bar", "Joule")),
    ("physics", "Which physical quantity is measured in farads?", "Capacitance", ("Inductance", "Conductance", "Magnetic flux")),
    ("physics", "Sound waves traveling through air are primarily what kind of wave?", "Longitudinal mechanical waves", ("Transverse electromagnetic waves", "Standing surface waves", "Torsional shear waves")),
    # Biology (16)
    ("biology", "Which organelle is primarily responsible for ATP synthesis via oxidative phosphorylation in eukaryotes?", "Mitochondrion", ("Golgi apparatus", "Lysosome", "Peroxisome")),
    ("biology", "In DNA base pairing, which nitrogenous base pairs with guanine?", "Cytosine", ("Adenine", "Thymine", "Uracil")),
    ("biology", "Which blood vessels carry oxygenated blood away from the human heart to systemic tissues?", "Arteries", ("Veins", "Venules", "Lymphatics")),
    ("biology", "What is the process by which plants convert light energy into chemical energy?", "Photosynthesis", ("Fermentation", "Glycolysis", "Chemosynthesis")),
    ("biology", "Which macromolecule class do enzymes primarily belong to?", "Proteins", ("Lipids", "Polysaccharides", "Steroids")),
    ("biology", "How many chromosomes are normally present in a diploid human somatic cell?", "46", ("23", "44", "48")),
    ("biology", "Which RNA base replaces thymine found in DNA?", "Uracil", ("Cytosine", "Guanine", "Inosine")),
    ("biology", "What is the largest internal organ in the human body by mass?", "Liver", ("Heart", "Kidney", "Pancreas")),
    ("biology", "Which part of the human brain primarily coordinates fine motor balance and posture?", "Cerebellum", ("Hippocampus", "Amygdala", "Medulla oblongata")),
    ("biology", "Which cellular process produces four genetically distinct haploid gametes from one diploid cell?", "Meiosis", ("Mitosis", "Binary fission", "Budding")),
    ("biology", "Which pigment gives green plants their color and absorbs light for photosynthesis?", "Chlorophyll", ("Hemoglobin", "Melanin", "Keratin")),
    ("biology", "What protein in red blood cells binds and transports oxygen?", "Hemoglobin", ("Collagen", "Insulin", "Albumin")),
    ("biology", "Which taxon rank lies immediately above Genus in standard biological classification?", "Family", ("Order", "Class", "Species")),
    ("biology", "In eukaryotic cells, where does transcription of nuclear DNA into pre-mRNA occur?", "Nucleus", ("Ribosome", "Rough ER", "Cytosol")),
    ("biology", "Which vitamin is primarily synthesized in human skin upon exposure to UVB sunlight?", "Vitamin D", ("Vitamin C", "Vitamin B12", "Vitamin K")),
    ("biology", "Which scientist proposed the theory of evolution by natural selection in 1859?", "Charles Darwin", ("Gregor Mendel", "Louis Pasteur", "Carl Linnaeus")),
    # Computer Science & Mathematics (16)
    ("cs_math", "What is the worst-case time complexity of binary search on a sorted array of n elements?", "O(log n)", ("O(1)", "O(n)", "O(n log n)")),
    ("cs_math", "Which data structure operates strictly on a Last-In, First-Out (LIFO) principle?", "Stack", ("Queue", "Min-heap", "Hash table")),
    ("cs_math", "What is the derivative of sin(x) with respect to x?", "cos(x)", ("-cos(x)", "-sin(x)", "tan(x)")),
    ("cs_math", "In a connected undirected tree with V vertices, how many edges does it have?", "V - 1", ("V", "V + 1", "2V - 2")),
    ("cs_math", "What is the value of the base-2 logarithm log_2(64)?", "6", ("5", "7", "8")),
    ("cs_math", "Which sorting algorithm has guaranteed O(n log n) worst-case time complexity?", "Merge sort", ("Quicksort", "Insertion sort", "Bubble sort")),
    ("cs_math", "What is the determinant of the 2x2 identity matrix?", "1", ("0", "2", "-1")),
    ("cs_math", "Which graph traversal algorithm uses a FIFO queue to explore nodes level by level?", "Breadth-first search", ("Depth-first search", "Topological sort", "Kruskal's algorithm")),
    ("cs_math", "In propositional logic, the contrapositive of 'if P then Q' is:", "If not Q then not P", ("If Q then P", "If not P then not Q", "P and not Q")),
    ("cs_math", "What is the sum of the interior angles of any Euclidean triangle?", "180 degrees", ("90 degrees", "270 degrees", "360 degrees")),
    ("cs_math", "Which HTTP status code indicates that a requested resource was not found?", "404", ("200", "301", "500")),
    ("cs_math", "What is the smallest prime number?", "2", ("1", "3", "0")),
    ("cs_math", "In relational databases, what does ACID stand for (first two letters A and C)?", "Atomicity and Consistency", ("Availability and Caching", "Authentication and Compression", "Aggregation and Concurrency")),
    ("cs_math", "Which theorem guarantees that every integer greater than 1 has a unique prime factorization?", "Fundamental theorem of arithmetic", ("Fermat's little theorem", "Chinese remainder theorem", "Bayes' theorem")),
    ("cs_math", "What is the rank of a 4x4 matrix whose rows are all identical and nonzero?", "1", ("0", "2", "4")),
    ("cs_math", "Which algorithm finds shortest paths from a single source in a graph with non-negative edge weights?", "Dijkstra's algorithm", ("Prim's algorithm", "Floyd-Warshall", "Ford-Fulkerson")),
    # Geography & History (16)
    ("geo_history", "Which river is the longest river in South America?", "Amazon River", ("Parana River", "Orinoco River", "Sao Francisco River")),
    ("geo_history", "What is the capital city of Australia?", "Canberra", ("Sydney", "Melbourne", "Brisbane")),
    ("geo_history", "Which mountain range forms a natural border between France and Spain?", "Pyrenees", ("Alps", "Apennines", "Carpathians")),
    ("geo_history", "In which year did the Berlin Wall fall?", "1989", ("1979", "1991", "1985")),
    ("geo_history", "Which desert is the largest hot desert in the world?", "Sahara Desert", ("Gobi Desert", "Arabian Desert", "Kalahari Desert")),
    ("geo_history", "What is the capital city of Canada?", "Ottawa", ("Toronto", "Vancouver", "Montreal")),
    ("geo_history", "Which strait separates Europe (Spain) from Africa (Morocco)?", "Strait of Gibraltar", ("Bosphorus Strait", "Strait of Hormuz", "Strait of Malacca")),
    ("geo_history", "Which ancient civilization built the citadel of Machu Picchu?", "Inca", ("Maya", "Aztec", "Olmec")),
    ("geo_history", "Which ocean is the deepest and largest on Earth?", "Pacific Ocean", ("Atlantic Ocean", "Indian Ocean", "Southern Ocean")),
    ("geo_history", "What is the capital city of Japan?", "Tokyo", ("Kyoto", "Osaka", "Yokohama")),
    ("geo_history", "Which document was signed by King John of England in 1215 limiting royal power?", "Magna Carta", ("Treaty of Westphalia", "Bill of Rights", "Edict of Nantes")),
    ("geo_history", "Which African country is completely surrounded by South Africa?", "Lesotho", ("Botswana", "Namibia", "Malawi")),
    ("geo_history", "Which Renaissance inventor and printer popularized movable-type printing in Europe around 1440?", "Johannes Gutenberg", ("Galileo Galilei", "Leonardo da Vinci", "Nicolaus Copernicus")),
    ("geo_history", "Lake Baikal, the world's deepest freshwater lake, is located in which country?", "Russia", ("Mongolia", "Kazakhstan", "Canada")),
    ("geo_history", "Which empire constructed the Colosseum in Rome?", "Roman Empire", ("Byzantine Empire", "Ottoman Empire", "Carthaginian Empire")),
    ("geo_history", "What is the capital city of Brazil?", "Brasilia", ("Rio de Janeiro", "Sao Paulo", "Salvador")),
)


def build_knowledge_mc(n_roots: int = 96, seed: int = 20261217) -> list[BenchmarkItem]:
    """Return up to 96 distinct factual/scientific multiple-choice roots."""
    if n_roots > len(_KNOWLEDGE_MC_BANK):
        raise ValueError(f"requested {n_roots} knowledge roots, bank has {len(_KNOWLEDGE_MC_BANK)}")
    rng = random.Random(seed)
    items: list[BenchmarkItem] = []
    for idx, (subfamily, question, correct, distractors) in enumerate(_KNOWLEDGE_MC_BANK[:n_roots]):
        pool = [correct, distractors[0], distractors[1], distractors[2]]
        rng.shuffle(pool)
        ans_idx = pool.index(correct)
        prompt = _format_mc_prompt(
            "Answer the multiple-choice question by choosing the single correct letter.",
            question,
            pool,
        )
        key = f"knowledge_mc|{subfamily}|{question}"
        items.append(
            BenchmarkItem(
                case_id=f"know_{idx:03d}",
                root_id=_sha(key),
                family="knowledge_mc",
                subfamily=subfamily,
                prompt=prompt,
                choices=CHOICE_LABELS,
                choice_texts=tuple(pool),
                answer_idx=ans_idx,
                answer_label=CHOICE_LABELS[ans_idx],
                verifier_payload={
                    "kind": "knowledge_key",
                    "expected_value": correct,
                    "option_values": pool,
                },
            )
        )
    return items


def build_dev_suite(n_per_family: int = 96, seed_base: int = 20261215) -> list[BenchmarkItem]:
    """Build the full 3-family root-independent development suite."""
    items = (
        build_arithmetic_chain(n_roots=n_per_family, seed=seed_base)
        + build_symbolic_state(n_roots=n_per_family, seed=seed_base + 1)
        + build_knowledge_mc(n_roots=n_per_family, seed=seed_base + 2)
    )
    roots = [it.root_id for it in items]
    if len(set(roots)) != len(roots):
        raise RuntimeError("root_id collision detected in benchmark suite")
    return items


def verify_item_choice(item: BenchmarkItem, chosen_idx: int) -> tuple[bool, str]:
    """Independent deterministic verifier for arithmetic & symbolic items (Phase H)."""
    vp = item.verifier_payload
    kind = vp["kind"]
    if not (0 <= chosen_idx < 4):
        return False, "invalid_choice_index"
    chosen_val = vp["option_values"][chosen_idx]
    if kind == "arithmetic":
        # Re-evaluate arithmetic expression safely using only allowed AST nodes
        import ast
        tree = ast.parse(vp["expr"], mode="eval")
        def _eval(node: ast.AST) -> int:
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, int):
                return node.value
            if isinstance(node, ast.BinOp):
                l, r = _eval(node.left), _eval(node.right)
                if isinstance(node.op, ast.Add): return l + r
                if isinstance(node.op, ast.Sub): return l - r
                if isinstance(node.op, ast.Mult): return l * r
                if isinstance(node.op, ast.Mod): return l % r
            raise ValueError("disallowed AST node")
        exact = _eval(tree)
        return (chosen_val == exact), f"exact={exact}"
    if kind == "pointer_chase":
        cur = vp["start"]
        for _ in range(vp["hops"]):
            cur = vp["mapping"][cur]
        return (chosen_val == cur), f"exact={cur}"
    if kind == "register_program":
        sim = dict(vp["init"])
        for op, dst, src in vp["ops"]:
            sim[dst] = sim[src] if op == "copy" else src
        exact = sim[vp["target"]]
        return (chosen_val == exact), f"exact={exact}"
    if kind == "branching_counter":
        cur = vp["v0"]
        cur = cur + vp["a1"] if cur % 2 == 0 else cur * 2
        cur = cur - vp["a2"] if cur > 12 else cur + vp["a2"]
        cur = cur + vp["a3"] if cur % 2 != 0 else cur - vp["a3"]
        return (str(chosen_val) == str(cur)), f"exact={cur}"
    if kind == "knowledge_key":
        # Knowledge items have no algorithmic verifier without external KB; return key check
        return (chosen_val == vp["expected_value"]), "key_lookup_only"
    raise ValueError(f"unknown verifier kind: {kind}")


def suite_manifest(items: list[BenchmarkItem]) -> dict[str, Any]:
    raw = json.dumps([asdict(it) for it in items], sort_keys=True, separators=(",", ":")).encode("utf-8")
    by_family: dict[str, int] = {}
    for it in items:
        by_family[it.family] = by_family.get(it.family, 0) + 1
    return {
        "n_cases": len(items),
        "n_unique_roots": len({it.root_id for it in items}),
        "by_family": by_family,
        "suite_sha256": hashlib.sha256(raw).hexdigest(),
    }
