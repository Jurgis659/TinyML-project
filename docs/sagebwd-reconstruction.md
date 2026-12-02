# SageBwd comparison

The optional SageAttention training comparator is an independent reconstruction of SageBwd. The authors describe the backward pass in Appendix A, Algorithm 2. Their public Blackwell SageAttention3 release provides inference code, and their SageBwd release request remained open on November 30, 2026. Report benchmark rows as **SageBwd (team reconstruction)**. Timings measure this implementation and hardware. [Paper and algorithms](https://arxiv.org/html/2603.02170v1#A1) · [Authors’ release thread](https://github.com/thu-ml/SageAttention/issues/229)

The implementation centers K over real key tokens, uses non-causal attention and processes 64-token tiles. It uses round-to-nearest-even symmetric INT8 quantization with FP32 scales. Q, K and V share one scale per tile and head. In forward, each query row has its own attention-probability scale within each key tile. Both forward matmuls use INT8 operands with INT32 accumulation. The unfused CPU oracle computes the same dequantized tile products in FP64 from a materialized softmax.

Backward recomputes the probabilities from the saved log normalizer and quantized Q and K. It computes dP with FP16 operands and FP32 accumulation. The dV, dQ and dK products use INT8 operands and INT32 accumulation. The returned dK includes the derivative of global K centering. Our two Triton backward traversals recompute score tiles separately for dQ and dK/dV to avoid atomics. Storage can be FP16 or BF16. The BF16 option casts the dP operands to FP16 internally. These explicit choices make it possible to reproduce the results without the authors’ kernel.

From the repository root, run:

```sh
PYTHONPATH=src python benchmarks/check_sagebwd.py --device cpu --output /tmp/sagebwd-reference.json
PYTHONPATH=src python benchmarks/check_sagebwd.py --device cuda --output /tmp/sagebwd-gpu.json
```

The CPU run checks finite outputs, centering, zero-input behavior, and records surrogate error against dense FP64 autograd. The GPU run also checks outputs and all three gradients against the independent oracle and checks bitwise repeatability. Both cover normal, sharply peaked, zero and partial-tile inputs in both storage precisions. The relative-L2 tolerance for the kernel/oracle check is 0.025. Rounding near INT8 bin edges and transcendental differences make exact equality to the reference an inappropriate cross-device criterion.

The [B200 check](../benchmarks/results/sagebwd/b200-oracle-check.json) passed all eight cases. Maximum relative L2 discrepancy from the rounded FP64 oracle was 0.169% for the output, 0.768% for dQ, 0.800% for dK and 0.278% for dV. Every repeated output and gradient was bitwise identical. These discrepancies measure implementation fidelity. The `quantization_vs_dense_fp64` fields separately measure the approximation relative to dense attention.
