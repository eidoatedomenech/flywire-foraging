import numpy as np
import flyforage as ff

def test_catalogue():
    names, vessel = ff.catalogue()
    assert len(names) == 80 and int(vessel.sum()) == 13
    assert names[1] == "mug" and vessel[names.index("cup")]

def test_barcodes():
    c = ff.barcodes("real")
    assert c.shape == (80, 5177)
    assert abs(c.mean() - 0.07547) < 1e-4          # 7.55 % of cells on

def test_overlap():
    names, _ = ff.catalogue()
    S = ff.overlap(ff.barcodes("real"))
    assert abs(S[names.index("mug"), names.index("cup")] - 0.1565) < 1e-3
    assert abs(S[names.index("mug"), names.index("shoes")] - 0.0810) < 1e-3

def test_speedup():
    comp, rand = ff.collection_curve(runs=600, seed=1)
    assert rand[7] / comp[7] > 1.4                 # eighth vessel, well ahead of chance
    assert abs(comp[0] - rand[0]) < 1.5            # the first one is at chance


if __name__ == "__main__":                      # runs without pytest too
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok  {name}")
