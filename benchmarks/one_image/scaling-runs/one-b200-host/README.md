# B200 strong scaling

Each optimizer step processed eight 512-query microbatches. All runs in this table used the same B200 host, seed, image and train/held-out split. The timed region covered 1,000 full training steps after three untimed backward passes. Speedup uses each method’s own one-GPU time.

| Method | GPUs | ms/step | Speedup | Queries/s | Train PSNR (dB) | Held-out PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense FA4 | 1 | 6.46 | 1.00× | 634,429 | 45.37 | 18.46 |
| PiSA single-pass | 1 | 21.42 | 1.00× | 191,247 | 20.95 | 17.23 |
