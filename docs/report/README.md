# Written report

The editable report is `report.tex`. It loads the unchanged official NeurIPS 2026 style in named preprint mode. The [official template ZIP](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) has SHA-256 `82473931e3ef710fcd3f4a8cd4119b9de32e56825f90f9e5a6d55f2d01b817d9`. The unmodified `neurips_2026.sty` in this directory has SHA-256 `c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a`.

The build uses Python with Matplotlib, NumPy and Pillow and a TeX Live installation with `pdflatex`, `environ` and `trimspaces`. On a minimal TeX installation, place the two missing style files from the official CTAN TeX Live packages in the ignored project-local `.texlocal/` directory. From the repository root:

```sh
python docs/report/build_report.py --final --output docs/report/group22-report.pdf
```

Without `--final` the title block reads WORKING VERSION.

## Where the numbers come from

The report describes the VC CUDA kernels and compares them with dense FlashAttention-4 only. Its tables are written in `report.tex` from the measured results below; the builder generates the two sample figures and the appendix's two prototype checks.

| Part of the report | Evidence |
| --- | --- |
| Backward kernel latency (Table 1) | [`vc-cuda-latency`](../../benchmarks/results/proposal-study/vc-cuda-latency/README.md) |
| Whole-call latency, gradient accuracy and toy regression (Tables 2, 4 and 5) | [`vc-cuda-kernels`](../../benchmarks/results/proposal-study/vc-cuda-kernels/README.md) |
| Forward kernel of the internal implementation (Table 3) | [`vc-internal-forward`](../../benchmarks/results/proposal-study/vc-internal-forward/README.md) |
| Qwen-Image fine-tune against FA4 (Table 6, Figure 2) | [`vc-cuda-kernels/qwen-fa4`](../../benchmarks/results/proposal-study/vc-cuda-kernels/qwen-fa4/README.md) |
| Kernel diagram (Figure 1) | `docs/poster/vc-backward-diagram.png` |
| Appendix: prototype preflight and the V-Smooth / ExpCast ablation | `docs/evidence/vc-training-preflight-b200.json`, [`vc-ablation`](../../benchmarks/results/proposal-study/vc-ablation/README.md) |

The earlier study of the Triton prototype against FA2, sparse FA4, PiSA and SageBwd is no longer part of the report. Its measurements remain under `benchmarks/results/proposal-study`.
