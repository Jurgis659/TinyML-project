# Proposal benchmark measurements

Run from the repository root with `PYTHONPATH=.:src:benchmarks:tests`. Use a clean output directory for each invocation. A result is published only after its complete workload passes the finite-value checks. Reuse an existing directory only for new method/case combinations. Running a completed combination again requires a fresh destination.

The proposal uses `vc` (the training prototype), `fa2` (dense FlashAttention-2), `sparse-fa4` (the FA4 exact retained-block path), and `pisa-fa4` (FA4 for the exact half, with virtual-chunk compensation). The later meeting added comparisons to default dense FA4, a PiSA CUDA engine and SageAttention. In this harness their names are `dense-fa4`, `pisa-single`, and `sagebwd-study`. The SageBwd implementation is an independent reconstruction of the published training algorithm. Its results do not measure an author-released training kernel.

## Numerical checks

```sh
python -m benchmarks.study_evaluation.run numerics --methods vc fa2 sparse-fa4 pisa-fa4 \
    --lengths 512 1024 --densities 0.25 0.5 --cases random peaked --output results/numerics
python -m benchmarks.study_evaluation.run numerics --methods vc fa2 sparse-fa4 pisa-fa4 \
    --cases captured --fixture results/qwen-qkv.pt --output results/captured
```

All methods see the same BF16 inputs and the same upstream gradient. The peaked case uses positively correlated matching keys and queries, and the result records the observed mean maximum dense attention probability on up to 32 query rows. All comparisons include the output and gradients of Q, K and V. Each sparse method is tested with the same fixed keep set, and VC uses the same fixed value permutation in its oracle. Separate results compare against the method's FP64 surrogate and dense FP64 attention. The plain-BF16 reference error is recorded per tensor alongside the kernel-to-floor ratio. A ratio is omitted when the floor is exactly zero. The repeat checks include automatic grouping or gating.

The pretrained fixture must contain unpadded BF16 Q/K/V tensors in batch, sequence, head, dimension order. It uses real model activations with a separately drawn upstream gradient. The result records the fixture's hash and supplied provenance. A random fixture is not a substitute for the pretrained test.

## Timings

```sh
python -m benchmarks.study_evaluation.run timing --methods vc fa2 sparse-fa4 pisa-fa4 \
    --lengths 512 1024 2048 --densities 0.25 0.5 --warmup 3 --repeats 15 --output results/timing
```

One process times one GPU. Each measurement stores raw synchronized wall times and the median. The forward and fresh forward-plus-backward calls recompute normal preprocessing. The backward-only call reuses a single saved forward graph. Peak PyTorch allocator memory is reported in bytes, both absolute and above the starting allocation for that phase. These figures omit driver allocations outside the PyTorch allocator.

## Four regression problems

```sh
python -m benchmarks.study_evaluation.run toy --methods fp32 vc fa2 sparse-fa4 pisa-fa4 \
    --steps 250 --toy-density 0.25 --toy-length 512 --output results/toy
```

This reuses the team's Fourier-feature attention regressor. Each run uses the same FP32 initial parameters and 250 fresh draws of 512 scalar inputs. BF16 attention and FP32 parameter updates are used for the candidate methods. The FP32 control retains FP32 projected inputs. Each output stores the complete training loss curve, held-out pointwise predictions, MSE and R² plus average wall time per training step. Warmup evaluates gradients without updating parameters. CPU reference runs can check training quality and reproducibility. Wall-time comparisons must use matched GPU runs.

## Review tables and figures

```sh
MPLBACKEND=Agg python -m benchmarks.study_evaluation.summarize results \
    --hardware 'NVIDIA B200' --output review-b200
```

The summarizer imports published measurements only and checks comparable hardware, software, seeds, initial weights and held-out targets where applicable. It writes CSV tables for all supplied phases and generates figures for toy loss and timing. Its ten-step loss bins smooth the scatter from fresh sample locations. Nominal keep rates apply to sparse methods. Dense methods have a single row per sequence length.

Each JSON is serialized before publication. A sibling exclusive lock protects the final rename from concurrent writers. An interrupted process can leave a `.lock` file but cannot publish a partial JSON file. Confirm the original process is terminal before recovering a stale lock or choosing a new output directory.
