#!/usr/bin/env python3
"""Reproduces the headline numbers. Takes about a minute."""
import numpy as np
import flyforage as ff

names, vessel = ff.catalogue()
codes = ff.barcodes("real")

print(f"objects {len(names)} · Kenyon cells {codes.shape[1]} · "
      f"cells on per object {codes.sum(1).mean():.1f} ({100*codes.mean():.2f} %)")
print(f"vessels {int(vessel.sum())}: {', '.join(n for n, v in zip(names, vessel) if v)}\n")

S = ff.overlap(codes)
mug = names.index("mug")
near = sorted(((S[mug, j], names[j]) for j in range(len(names)) if j != mug), reverse=True)
print("overlap with mug, top 5:  " + " · ".join(f"{n} {v:.4f}" for v, n in near[:5]))
print("                  shoes:  " + f"{S[mug, names.index('shoes')]:.4f}\n")

comp, rand = ff.collection_curve()
print(f"{'k':>3s} {'compass':>9s} {'chance':>8s} {'speed-up':>9s}")
for i, (a, b) in enumerate(zip(comp, rand), 1):
    print(f"{i:3d} {a:9.1f} {b:8.1f} {b/a:8.2f}x")
k = 8
print(f"\nfirst {k} of {int(vessel.sum())} vessels: "
      f"{comp[k-1]:.0f} steps vs {rand[k-1]:.0f} by chance = {rand[k-1]/comp[k-1]:.2f}x "
      f"({rand[k-1]-comp[k-1]:.0f} steps saved)")
