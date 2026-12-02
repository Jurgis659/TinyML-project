# Running the proposal experiments on Modal

The launcher uses the workspace named in `MODAL_PROFILE`. Each remote experiment requests one B200, sets a maximum duration, and disables automatic retries. Distinct run IDs keep logs, results and checkpoints in separate directories of the `tinyml-jurgis-proposal-results` volume. The CUDA stack shares its base layers with the strong-scaling experiment.

## Cache the public model

```sh
export MODAL_PROFILE=jurgis659
uv run --isolated --no-project --python 3.13 --with modal==1.7.0 python benchmarks/modal_proposal.py \
    cache-model --receipt /tmp/qwen-cache-receipt.json
```

This is a billable CPU task. It downloads the Apache-2.0 Qwen-Image pipeline at revision `75e0b4be04f60ec59a75f475837eced720f823b6` and verifies each file's size, each LFS digest, and all indexed weight shards. The snapshot occupies about 57.7 GB in `tinyml-jurgis-qwen-image-weights`. GPU containers mount that volume read-only. They load Qwen from the local snapshot with Hugging Face networking disabled.

## Run checks and training

The script paths and example run IDs below are relative to the repository root. Choose an unused run ID per invocation. Arguments after the separator go to the selected study script.

```sh
runner() {
    uv run --isolated --no-project --python 3.13 --with modal==1.7.0 python benchmarks/modal_proposal.py "$@"
}

runner experiment --entry benchmarks/proposal_vc_preflight.py --run-id vc-check --timeout-seconds 600 \
    -- --output /results/vc-check/vc.json
runner experiment --entry benchmarks/check_proposal_baselines.py --run-id baseline-check --timeout-seconds 600 \
    -- --output /results/baseline-check/baselines.json
runner experiment --entry benchmarks/study_evaluation/run.py --run-id numerical-check --timeout-seconds 1200 \
    -- numerics --methods vc fa2 sparse-fa4 pisa-fa4 --lengths 512 --cases random peaked \
    --output /results/numerical-check/data
```

Prepare the fixed prompt embedding and VAE target once. Commit its volume before running any optimizers. This retains a single conditioning input for every comparison.

```sh
runner experiment --entry benchmarks/qwen_image/train.py --run-id qwen-prepare --timeout-seconds 1200 -- \
    --model /models/Qwen-Image --method fa2 --prepare-only --target benchmarks/qwen_study_inputs/target.png \
    --prompt-file benchmarks/qwen_study_inputs/prompt.txt --output /results/qwen-prepare/training \
    --conditioning-cache /results/qwen-prepare/conditioning.pt

runner experiment --entry benchmarks/qwen_image/train.py --run-id qwen-fa2 --timeout-seconds 7200 -- \
    --model /models/Qwen-Image --method fa2 --target benchmarks/qwen_study_inputs/target.png \
    --prompt-file benchmarks/qwen_study_inputs/prompt.txt --output /results/qwen-fa2/training \
    --conditioning-cache /results/qwen-prepare/conditioning.pt --steps 1000 --checkpoints 0 100 500 1000 \
    --sample-steps 25
```

Repeat with fresh run IDs for `sparse-fa4`, `pisa-fa4`, and `vc`, retaining the same model, prompt, input image, seeds, training steps and sample checkpoints. Test a short run before committing the full budget. Numerical, toy and image-training jobs can use different GPUs concurrently. Performance timings should run on one otherwise idle GPU per comparison.

## Recover evidence

```sh
runner retrieve --run-id qwen-fa2 --output /tmp/qwen-fa2
```

The download includes measurements, samples, logs and the execution manifest. The manifest identifies the GPU model, software versions, inputs and source hashes. `--include-weights` also retrieves checkpoint and activation files. Failed or interrupted calls may leave partial artifacts in the volume. A completed process has both a successful execution manifest and the study script's expected result files.
