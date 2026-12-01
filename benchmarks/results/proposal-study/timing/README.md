# Attention timing and memory on B200

A synchronized wall-clock sweep measured 50 configurations, each with five warmup calls and 30 timed calls for forward, backward and a fresh forward-plus-backward. The audit checked all 4,500 positive finite samples and recomputed every median. Inputs were BF16 with batch 1, two heads and width 128 on one NVIDIA B200, driver 595.112.07, PyTorch 2.14.0+cu130. Sequence lengths were 512, 1,024, 2,048, 4,096 and 8,192. Sparse methods were measured at both 25% and 50% retained blocks.

![Proposal-method latency and memory](proposal-tradeoff.png)

## Proposal methods

| Sequence length | Dense FA2 full (ms) | VC full (ms) | VC / FA2 full time | Dense FA2 backward (ms) | VC backward (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1.491 | 6.271 | 4.21× | 1.152 | 1.748 |
| 1,024 | 1.510 | 6.440 | 4.26× | 1.120 | 1.820 |
| 2,048 | 1.281 | 6.729 | 5.25× | 1.153 | 1.782 |
| 4,096 | 1.531 | 7.323 | 4.78× | 1.137 | 1.776 |
| 8,192 | 1.270 | 7.573 | 5.96× | 1.132 | 3.523 |

The VC training prototype was slower than dense FA2 in both backward-only and combined attention at each sampled length. At 8,192 tokens VC's combined incremental peak was 56.5 MiB versus 24.1 MiB for dense FA2. With 25% of key chunks retained, Sparse (FA4) took 9.992 ms combined and used 32.3 MiB, while PiSA (FA4) took 15.715 ms and used 121.9 MiB.

## Later meeting comparisons

At 8,192 tokens, dense FA4 measured 2.034 ms combined. The single-pass PiSA CUDA backend, with its PyTorch reference forward and 25% retention, measured 10.803 ms combined and 2.949 ms backward. Our independent SageBwd reconstruction measured 4.091 ms combined and 2.993 ms backward. These observations come from the implementations on this machine. The team’s previous B300, eight-head backward-only study has a different workload.

The forward and combined phases include normal grouping, gating and packing. The backward-only phase uses the graph saved from one forward. Each phase was timed independently; its median does not have to add exactly to another phase’s median. At 8,192 tokens the central combined FA2 samples span roughly 0.96–1.53 ms, and VC roughly 7.02–8.09 ms. Peak memory is the PyTorch allocator high-water mark, with both absolute and incremental values in the [full table](metrics.csv); it excludes memory managed outside that allocator. An attention time does not establish whole-model training speed.

The [all-method latency figure](latency.png) and [raw samples](raw) provide all lengths, phases and densities.
