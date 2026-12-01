# Pretrained Qwen-Image strong scaling

These runs shared one 4-B200 host and the pinned weights and conditioning from the four-way image study. Each optimizer update used eight seeded noise/timestep examples across ranks. We timed 15 updates after 5 warmups. FSDP shards the BF16 backbone. The FP32 LoRA gradients are averaged before each update.

| Attention | B200s | ms / update | Examples / s | Same-host speedup | Peak GiB / rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense FA2 | 1 | 4895.62 | 1.63 | 1.00× | 39.04 |
| Dense FA2 | 4 | 1326.45 | 6.03 | 3.69× | 12.47 |
| VC prototype | 1 | 6279.92 | 1.27 | 1.00× | 39.06 |
| VC prototype | 4 | 1745.90 | 4.58 | 3.60× | 12.49 |

Timing includes model communication, gradient reduction and optimizer work. It excludes model loading, initial sharding, warmups and checkpoint sampling. The single-GPU reference uses the same eight-example global batch. [Reproduction instructions](../../../../qwen_image/FSDP.md).
