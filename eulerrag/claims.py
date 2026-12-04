"""Signed claim sheaf (Paper A, Section 5, instantiation 1).

Vertices: one per claim (stalk R, value = truth in [-1, 1]) plus a ground vertex.
Edges:
  * observation  claim -> ground      : the source asserts the claim (y = +1)
  * support      claim_i -- claim_j   : x_j - x_i = 0      (maps  1,  1)
  * contradict   claim_i -- claim_j   : x_j + x_i = 0      (maps -1,  1)
  * part_of      claim   -- path node : a path claim is true only with its parts
Two asserted claims joined by a contradiction edge form an odd cycle through the
ground vertex, so the residual is non-zero and the conflict is localised there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

from .sheaf import CellularSheaf

GROUND = "__ground__"


@dataclass(frozen=True)
class Claim:
    cid: str
    subject: str
    relation: str
    obj: str
    source: str               # e.g. "ctx1" / "ctx2"
    parts: Tuple[str, ...] = ()   # non-empty for 2-hop path claims

    @property
    def text(self) -> str:
        return f"{self.subject} | {self.relation} | {self.obj}"


@dataclass
class Relation:
    a: str                    # claim id
    b: str                    # claim id
    kind: str                 # "support" | "contradict" | "neutral"
    confidence: float = 1.0
    rationale: str = ""


def build_signed_claim_sheaf(
    claims: Iterable[Claim],
    relations: Iterable[Relation],
    observe_paths: bool = False,
) -> CellularSheaf:
    S = CellularSheaf()
    S.add_vertex(GROUND, 1)
    claims = list(claims)
    for c in claims:
        S.add_vertex(c.cid, 1)
    for c in claims:
        if c.parts:
            # a path claim agrees with each of its parts
            for p in c.parts:
                S.add_edge(p, c.cid, 1.0, 1.0, 0.0, label="part_of")
            if observe_paths:
                S.add_edge(GROUND, c.cid, 0.0, 1.0, 1.0, label="observation", claim=c.cid)
        else:
            # ground edge: x_c - 0 = 1  (restriction from ground is the zero map)
            S.add_edge(GROUND, c.cid, 0.0, 1.0, 1.0, label="observation", claim=c.cid)
    for r in relations:
        if r.kind == "support":
            S.add_edge(r.a, r.b, 1.0, 1.0, 0.0, weight=r.confidence, label="support", a=r.a, b=r.b)
        elif r.kind == "contradict":
            S.add_edge(r.a, r.b, -1.0, 1.0, 0.0, weight=r.confidence, label="contradict", a=r.a, b=r.b)
    return S


def two_hop_paths(claims: List[Claim], max_paths: int = 200) -> List[Claim]:
    """Compose a -> m -> b paths inside one source into path claims."""
    out: List[Claim] = []
    by_src = {}
    for c in claims:
        if not c.parts:
            by_src.setdefault(c.source, []).append(c)
    for src, cs in by_src.items():
        for c1 in cs:
            for c2 in cs:
                if c1.cid == c2.cid:
                    continue
                if norm(c1.obj) == norm(c2.subject):
                    out.append(Claim(
                        cid=f"{c1.cid}+{c2.cid}",
                        subject=c1.subject,
                        relation=f"{c1.relation} -> {c1.obj} -> {c2.relation}",
                        obj=c2.obj,
                        source=src,
                        parts=(c1.cid, c2.cid),
                    ))
                    if len(out) >= max_paths:
                        return out
    return out


def norm(s: str) -> str:
    return " ".join(str(s).lower().replace("_", " ").split())


def entities(c: Claim) -> set:
    return {norm(c.subject), norm(c.obj)}


def candidate_pairs(claims: List[Claim], src_a: str = "ctx1", src_b: str = "ctx2") -> List[Tuple[Claim, Claim]]:
    """Cross-source pairs that share at least one entity (incl. path claims)."""
    A = [c for c in claims if c.source == src_a]
    B = [c for c in claims if c.source == src_b]
    pairs = []
    for a in A:
        ea = entities(a)
        for b in B:
            if ea & entities(b):
                pairs.append((a, b))
    return pairs
