"""Evaluation: logical error rates of trained decoders.

- `rates`: per-round rates of shot failure rates, and the stopping rule.
- `tasks`: the sinter task of a memory experiment, and the rows files.
- `forms`: the forms of a trained decoder (`Deployed`, `form`) that `eval` and `bench` run.
- `sample`: `evaluate`, the score of a form at one point.
- `streaming`: the decoder on long shots, one window of rounds at a time.
- `__main__`: the `python -m cascade.eval` command line.
"""
