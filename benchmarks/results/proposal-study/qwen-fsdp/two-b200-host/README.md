# Pretrained Qwen-Image strong scaling

These runs shared one 2-B200 host and the pinned weights and conditioning from the four-way image study. Each optimizer update used eight seeded noise/timestep examples across ranks. We timed 15 updates after 5 warmups. FSDP shards the BF16 backbone. The FP32 LoRA gradients are averaged before each update.

| Attention | B200s | ms / update | Examples / s | Same-host speedup | Peak GiB / rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense FA2 | 1 | 2654.84 | 3.01 | 1.00× | 39.04 |
| Dense FA2 | 2 | 1437.99 | 5.56 | 1.85× | 21.98 |
| VC prototype | 1 | 3446.10 | 2.32 | 1.00× | 39.06 |
| VC prototype | 2 | 1864.42 | 4.29 | 1.85× | 22.01 |

Timing includes model communication, gradient reduction and optimizer work. It excludes model loading, initial sharding, warmups and checkpoint sampling. The single-GPU reference uses the same eight-example global batch. [Reproduction instructions](../../../../qwen_image/FSDP.md).
