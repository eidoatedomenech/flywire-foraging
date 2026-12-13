# flywire-foraging

**Pairwise similarity between Kenyon-cell barcodes makes an agent find liquid-holding
objects 1.68× faster than chance.**

Each of 80 objects in a 3D-scanned room is turned into a sparse binary code over the
**5,177 Kenyon cells** of *Drosophila*, produced by FlyWire's olfactory circuit —
685 antennal-lobe projection neurons with the APL feedback loop, leaving **7.55 %** of
cells active per object, the density measured in live flies.

One rewarded object is all it takes. Every other object is then re-scored by how much of
its barcode it shares with everything found so far, and the agent moves to the highest.
Those shared pairs are the reward: they are what shortens the search.

## Result

```
  k   compass   chance  speed-up
  1       4.8      4.9     1.02x
  2       7.6     10.8     1.42x
  4      14.3     22.3     1.56x
  6      20.9     33.7     1.61x
  8      26.9     45.3     1.68x
```

**The first 8 of 13 vessels in 27 steps instead of 45 — 18 steps saved.**
4,000 runs, random start, 80 objects. The first vessel is found at chance because no pair
exists yet to learn from; from the second onward the pairs do the work.

The pairs that carry it, for `mug`:

```
jug 0.1724 · holder 0.1710 · cup 0.1565 · remote 0.1400 · bag 0.1396 · ... · shoes 0.0810
```

`cup` is never rewarded and never seen. It rises because it shares 15.65 % of its code
with the object that worked, and `shoes` only 8.10 %.

## The rule

> **What worked lifts everything that shares its barcode, in proportion to how much it shares.**

```python
pool = pool + overlap[found_vessel]      # one line
next_object = argmax(pool over unvisited)
```

## Run it

```bash
pip install -r requirements.txt
python run.py          # ~1 min, prints the table above
pytest tests/          # 4 checks, including that step 1 lands on chance
```

## What is in `data/`

| file | what |
|---|---|
| `kenyon.npz` | the 80 × 5,177 barcodes. `cod_R` from FlyWire's circuit, `cod_P` from a random projection |
| `objetos.json` | the 80 objects and the acts each affords; a vessel is one that affords drink, fill or pour |
| `marcas_w8aspike.npz` | the 80 × 3,584 language-model signatures the circuit reads |
| `kenyon_procedencia.json` | how the barcodes were produced: 685 ALPN → 5,177 KC → 2 APL, 349,281 synapses |

Barcodes were derived once by running the leaky integrate-and-fire model of Shiu et al.
over the FlyWire v783 connectome; a cell is on when it fires at least twice in 300 ms.
They are shipped here so the result reproduces without downloading the connectome.
