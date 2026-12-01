# Pretrained Qwen-Image strong scaling

These runs shared one 8-B200 host and the pinned weights and conditioning from the four-way image study. Each optimizer update used eight seeded noise/timestep examples across ranks. We timed 15 updates after 5 warmups. FSDP shards the BF16 backbone. The FP32 LoRA gradients are averaged before each update.

| Attention | B200s | ms / update | Examples / s | Same-host speedup | Peak GiB / rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense FA2 | 1 | 4544.06 | 1.76 | 1.00× | 39.04 |
| Dense FA2 | 2 | 2641.03 | 3.03 | 1.72× | 21.98 |
| Dense FA2 | 4 | 1315.10 | 6.08 | 3.46× | 12.47 |
| Dense FA2 | 8 | 692.53 | 11.55 | 6.56× | 7.63 |
| VC prototype | 1 | 6123.38 | 1.31 | 1.00× | 39.06 |
| VC prototype | 2 | 3289.32 | 2.43 | 1.86× | 22.01 |
| VC prototype | 4 | 1699.79 | 4.71 | 3.60× | 12.49 |
| VC prototype | 8 | 897.42 | 8.91 | 6.82× | 7.65 |

Timing includes model communication, gradient reduction and optimizer work. It excludes model loading, initial sharding, warmups and checkpoint sampling. The single-GPU reference uses the same eight-example global batch. [Reproduction instructions](../../../../qwen_image/FSDP.md).
