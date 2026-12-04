"""Unit tests for the propositions the code relies on (no network needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eulerrag.baselines import max_contradiction, triad_imbalance  # noqa: E402
from eulerrag.claims import Claim, Relation, build_signed_claim_sheaf  # noqa: E402
from eulerrag.magic import parse_triples  # noqa: E402
from eulerrag.metrics import localisation  # noqa: E402
from eulerrag.sheaf import CellularSheaf  # noqa: E402


def constant_sheaf(n_vertices, edges, d=1):
    S = CellularSheaf()
    for i in range(n_vertices):
        S.add_vertex(str(i), d)
    I = np.eye(d)
    for u, v in edges:
        S.add_edge(str(u), str(v), I, I)
    return S


def test_euler_identity_and_cycle_capacity():
    # triangle + pendant: |V|=4, |E|=4, one independent cycle
    for d in (1, 3):
        S = constant_sheaf(4, [(0, 1), (1, 2), (2, 0), (2, 3)], d)
        assert S.h0() - S.capacity() == S.euler_characteristic()      # Prop. 3
        assert S.capacity() == d * (4 - 4 + 1)                       # d * beta_1


def test_tree_has_zero_capacity():
    S = constant_sheaf(5, [(0, 1), (1, 2), (1, 3), (3, 4)], 2)       # Prop. 4(b)
    assert S.capacity() == 0
    rng = np.random.default_rng(0)
    for e in S.edges:
        e.y = rng.normal(size=e.dim)                                  # any evidence
    _, _, inc, _ = S.residual()
    assert inc < 1e-12                                               # always consistent


def test_identity_maps_without_observations_never_flag():
    # Prop. 7(a): constant sheaf, identity maps, y = 0 -> residual is zero
    S = constant_sheaf(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    _, _, inc, _ = S.residual()
    assert inc == 0.0


def test_odd_cycle_is_frustrated_even_cycle_is_not():
    def signed(signs):
        S = CellularSheaf()
        for i in range(3):
            S.add_vertex(str(i), 1)
        for (u, v), s in zip([(0, 1), (1, 2), (2, 0)], signs):
            S.add_edge(str(u), str(v), -1.0 if s < 0 else 1.0, 1.0)
        return S
    assert signed([+1, -1, -1]).frustration() < 1e-9                 # balanced
    assert signed([+1, +1, -1]).frustration() > 1e-3                 # odd -> frustrated


def test_pairwise_contradiction_detected_and_localised():
    a = Claim("ctx1:0", "Guy Williams", "is different from", "Gus Williams", "ctx1")
    b = Claim("ctx2:0", "Guy Williams", "is the same person as", "Gus Williams", "ctx2")
    c = Claim("ctx1:1", "Guy Williams", "member of", "Baltimore Bullets", "ctx1")
    d = Claim("ctx2:1", "Guy Williams", "member of", "Baltimore Bullets", "ctx2")
    rels = [Relation(a.cid, b.cid, "contradict", 0.9), Relation(c.cid, d.cid, "support", 0.9)]
    S = build_signed_claim_sheaf([a, b, c, d], rels)
    _, _, inc, _ = S.residual()
    assert inc > 0.05
    edge, _ = S.localize(labels={"contradict"})
    assert {edge.meta["a"], edge.meta["b"]} == {a.cid, b.cid}
    # consistent version
    S2 = build_signed_claim_sheaf([c, d], [rels[1]])
    assert S2.residual()[2] < 1e-12
    assert max_contradiction(rels) == 0.9


def test_triad_baseline_counts_imbalance():
    a1 = Claim("ctx1:0", "A", "r", "B", "ctx1")
    a2 = Claim("ctx1:1", "B", "s", "C", "ctx1")
    b = Claim("ctx2:0", "A", "r", "B", "ctx2")
    rels = [Relation(a1.cid, b.cid, "contradict", 1.0), Relation(a2.cid, b.cid, "support", 1.0)]
    assert triad_imbalance([a1, a2, b], rels) == 1.0


def test_parse_triples_formats():
    assert parse_triples([["a", "r", "b"], ["c", "s", "d"]]) == [("a", "r", "b"), ("c", "s", "d")]
    assert parse_triples({"subject": "a", "relation": "r", "object": "b"}) == [("a", "r", "b")]
    assert parse_triples("('a', 'r', 'b')") == [("a", "r", "b")]
    assert parse_triples(["a", "r", "b"]) == [("a", "r", "b")]


def test_magic_string_format():
    from eulerrag.magic import parse_conflicts
    s = "(charles alexandre de croy, marquis d’havre | father | charles philippe (x))"
    assert parse_triples(s) == [("charles alexandre de croy, marquis d’havre", "father", "charles philippe (x)")]
    three = ["(a | r | b)", "(b | s | c)", "(c | t | d)"]            # 3 strings are 3 triples
    assert parse_triples(three) == [("a", "r", "b"), ("b", "s", "c"), ("c", "t", "d")]
    assert parse_conflicts(three) == [[("a", "r", "b"), ("b", "s", "c"), ("c", "t", "d")]]
    assert parse_conflicts([["(a | r | b)"], ["(c | s | d)"]]) == [[("a", "r", "b")], [("c", "s", "d")]]


def test_localisation_metric():
    gold = [[("Guy Williams", "same as", "Gus Williams")], [("A", "brother", "B")]]
    both = [("Guy Williams", "same as", "Gus Williams"), ("A", "brother", "B")]
    assert localisation(both, gold)["loc_all"] == 1.0
    one = localisation(both[:1] + [("Bilecik", "merged with", "Anadolu")], gold)
    assert one["loc_all"] == 0.0 and one["loc_any"] == 1.0 and one["precision"] == 0.5
    assert localisation([("A", "father", "B")], gold)["loc_any"] == 0.0           # relation differs
    assert localisation([("A", "not brother", "B")], gold)["loc_any"] == 0.0       # negation differs


def test_pipeline_end_to_end_with_stub_llm():
    from eulerrag.pipeline import score_pair

    class Stub:
        def extract_triples(self, t):
            return []

        def judge_pairs(self, pairs, batch=40):
            out = []
            for a, b in pairs:
                rr = a.relation + b.relation
                if a.relation == b.relation and a.obj == b.obj:
                    out.append(Relation(a.cid, b.cid, "support", 0.9))
                elif "same" in rr and "different" in rr:
                    out.append(Relation(a.cid, b.cid, "contradict", 0.9))
                else:
                    out.append(Relation(a.cid, b.cid, "neutral", 0.5))
            return out

        def direct_detect(self, a, b):
            return {"conflict": False, "confidence": 0.1, "conflicts": []}

    t1 = [("Guy Williams", "is different from", "Gus Williams"),
          ("Guy Williams", "member of", "Baltimore Bullets")]
    t2 = [("Guy Williams", "is the same person as", "Gus Williams"),
          ("Guy Williams", "member of", "Baltimore Bullets")]
    r = score_pair(Stub(), "c1", "c2", t1, t2)
    assert r["score_sheaf_inc"] > 0.05
    assert localisation(r["pred_sheaf"], [[t2[0]]])["loc_all"] == 1.0
    r0 = score_pair(Stub(), "c1", "c2", t1[1:], t2[1:])
    assert r0["score_sheaf_inc"] < 1e-9 and r0["pred_sheaf"] == []
