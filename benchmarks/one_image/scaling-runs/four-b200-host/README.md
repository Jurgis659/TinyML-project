# B200 strong scaling

Each optimizer step processed eight 512-query microbatches. All runs in this table used the same B200 host, seed, image and train/held-out split. The timed region covered 1,000 full training steps after three untimed backward passes. Speedup uses each method’s own one-GPU time when measured on this host.

| Method | GPUs | ms/step | Speedup | Queries/s | Train PSNR (dB) | Held-out PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense FA4 | 4 | 3.72 | — | 1,099,967 | 45.95 | 18.49 |
| PiSA single-pass | 4 | 8.78 | — | 466,636 | 20.90 | 17.17 |
