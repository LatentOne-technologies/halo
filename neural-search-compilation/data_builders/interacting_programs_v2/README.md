# interacting-programs-v2 generator (stage 1 data)

Our own generator for the 1,200 "interacting-programs-v2" rows in the stage 1 mix (mix-800). Standard library only, no network, no model calls.
The code is copied unchanged from our private research tree: `nsc/arc/interacting.py` is the generator, the rest of the package is what it imports.

Files (all under `src/nsc/`): `arc/interacting.py`, `arc/procedural.py`, `arc/answer_only.py`, `arc/teacher.py`, `arc/leakage.py`, `arc/provenance.py`, `arc/splits.py`, and the two `__init__.py` files.

Regenerate (CPU only, from this folder):

    PYTHONPATH=src python3 -m nsc.arc.interacting --out /tmp/interacting-programs-v2 --seed 1729 --train-rows 12000 --held-out-rows 600

It writes synthetic_train.jsonl, synthetic_dev.jsonl, composition_ood.jsonl, depth_ood.jsonl and manifest.json. The manifest holds each split's sha256 and the sha256 of interacting.py itself.
The stage 1 builder (`../../build_arc_mix.py`) reads synthetic_train.jsonl from `<project>/data/teacher_cache/interacting-programs-v2/` and samples 1,200 rows from it.
License: Apache-2.0 (our own code and rows).
