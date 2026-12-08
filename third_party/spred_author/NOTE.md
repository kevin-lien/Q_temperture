# Author code (unchanged)

These files come from the authors' repository
<https://github.com/YujieZhu7/SPReD> at commit `4a94e99da64523da66c07fa73355ab2bfb31b301`.
They are kept byte-for-byte unchanged. `repro/s1_checks.py` verifies their hashes against
`artifacts/s0/source-before.json`.

| File | What it is | Used by this reproduction? |
| --- | --- | --- |
| `README.md`, `image.png` | The authors' README and its results figure | No (reference only) |
| `requirements.txt` | The authors' package list | No. We use the pinned `repro/requirements.lock.txt` (see `repro/deviations.md`) |
| `Standard_test.py` | The authors' training loop for the Fetch tasks | Not executed. It is cited as evidence (HER, normaliser, `train(iterations=2)` once per episode at lines 175–178), and `repro/s1_checks.py` reads its normaliser functions |
| `Stacking_test.py` | The authors' training loop for the stacking tasks | No |
| `.ipynb_checkpoints/` | Jupyter autosave copies that were in the authors' repo | No. Kept because the S0 provenance record includes them |

**`SPReD.py` is not here.** It stays at the repository root because training imports it
(`repro/agents/deterministic.py`: `import SPReD as author`, which provides the actor and the vectorised
critics of SPReD-E, TD3 and Q-filter). It is also part of the implementation hash that every run records.

To run an author script directly (not part of the reproduction pipeline), run it from the repository
root, because it imports `SPReD`:

```bash
PYTHONPATH=. python third_party/spred_author/Standard_test.py --env FetchPush-v2
```
