# Contributing

## Workflow

1. Branch from `main` (`feature/<short-name>`).
2. `make setup` once; `make rebuild` after editing `.cu`/`.cpp` (the editable install
   does not rebuild on import).
3. `make lint` and `make test-cpu` before every push; `make test` on a GPU box for
   anything touching a backend; `make test-pisa` for the PiSA backend (it runs from the
   nunchux-omni venv, whose kernels are not a dependency here).
4. Open a pull request with a Summary and a Validation section (the commands you ran
   and their outcome, including which GPU and whether it was shared).

## Commits

`type(scope): subject`, with `type` in `feat, fix, build, test, docs, refactor, perf,
chore`. One logical change per commit. No AI attribution trailers or generated-with
lines in commit messages or pull request bodies.

## Adding a backend

1. Create `src/nunchux/attnbwd/backends/<name>.py` with a class deriving from
   `BackwardBackend` (and/or `ForwardBackend`; `CoupledBackend` when the two cannot be
   separated), declaring `Capabilities` and implementing `not_supported_reasons` and
   `backward` under the contract in `backends/base.py`.
2. Register a lazy constructor in `registry.py` and place the name in the per-arch
   priority tables in `select.py` if it should be auto-selectable.
3. Add `tests/attnbwd/backends/test_<name>.py` following the noise-floor convention in
   `tests/_helpers.py`, and a row in `docs/backends.md`.

External packages can register backends through the `nunchux.attnbwd.backends`
entry-point group without touching this repo.
