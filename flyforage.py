"""Foraging on Kenyon-cell barcodes produced by FlyWire's olfactory circuit.

Every object is a sparse binary code over 5,177 Kenyon cells. One rewarded object
is enough to re-score all the others: the next move goes to whoever overlaps most
with everything found so far.
"""
from __future__ import annotations
import itertools
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
VESSEL_ACTS = {"beber", "llenar", "verter"}      # drink | fill | pour


def catalogue() -> tuple[list[str], np.ndarray]:
    """80 object names and a boolean mask: which of them hold liquid."""
    objs = json.loads((DATA / "objetos.json").read_text())["objetos"]
    names = [o["clave"] for o in objs]
    vessel = np.array([bool(set(o["actos"]) & VESSEL_ACTS) for o in objs])
    return names, vessel


def barcodes(arm: str = "real") -> np.ndarray:
    """[80, 5177] booleans. arm='real' = FlyWire circuit, 'plantilla' = random projection."""
    key = {"real": "cod_R", "plantilla": "cod_P"}[arm]
    return np.load(DATA / "kenyon.npz")[key].astype(bool)


def overlap(codes: np.ndarray) -> np.ndarray:
    """Jaccard between every pair of barcodes."""
    n = len(codes)
    S = np.zeros((n, n))
    for a, b in itertools.combinations(range(n), 2):
        S[a, b] = S[b, a] = (codes[a] & codes[b]).sum() / max((codes[a] | codes[b]).sum(), 1)
    return S


def forage(S: np.ndarray, vessel: np.ndarray, rng: np.random.Generator,
           steps: int = 79) -> list[int]:
    """Start somewhere at random; after the first vessel, always move to the
    object that overlaps most with the vessels found so far.
    Returns the step at which each vessel was collected."""
    pool = np.zeros(len(S))
    start = int(rng.integers(len(S)))
    seen, found = {start}, []
    if vessel[start]:
        pool = pool + S[start]
        found.append(0)
    for t in range(1, steps + 1):
        free = [j for j in range(len(S)) if j not in seen]
        if not free:
            break
        if pool.max() > 0:
            score = pool.copy()
            score[list(seen)] = -np.inf
            j = int(np.argmax(score))
        else:
            j = int(rng.choice(free))          # no evidence yet: pure chance
        if vessel[j]:
            pool = pool + S[j]
            found.append(t)
        seen.add(j)
    return found


def chance(vessel: np.ndarray, rng: np.random.Generator) -> list[int]:
    """The same walk with no compass at all: a uniformly random order."""
    return sorted(np.where(vessel[rng.permutation(len(vessel))])[0].tolist())


def collection_curve(runs: int = 4000, arm: str = "real", seed: int = 62800):
    """Mean step at which the k-th vessel is collected, compass vs chance."""
    names, vessel = catalogue()
    S = overlap(barcodes(arm))
    k = int(vessel.sum())
    rng = np.random.default_rng(seed)
    A = np.full((runs, k), np.nan)
    B = np.full((runs, k), np.nan)
    for r in range(runs):
        f = forage(S, vessel, rng)
        A[r, :len(f)] = f[:k]
        c = chance(vessel, rng)
        B[r, :len(c)] = c[:k]
    return np.nanmean(A, axis=0), np.nanmean(B, axis=0)
