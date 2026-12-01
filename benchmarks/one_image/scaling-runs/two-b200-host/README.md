# B200 strong scaling

Each optimizer step processed eight 512-query microbatches. All runs in this table used the same B200 host, seed, image and train/held-out split. The timed region covered 1,000 full training steps after three untimed backward passes. Speedup uses each method’s own one-GPU time when measured on this host.

| Method | GPUs | ms/step | Speedup | Queries/s | Train PSNR (dB) | Held-out PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense FA4 | 1 | 6.88 | 1.00× | 595,615 | 45.37 | 18.46 |
| Dense FA4 | 2 | 9.67 | 0.71× | 423,389 | 46.34 | 18.48 |
| PiSA single-pass | 1 | 26.79 | 1.00× | 152,866 | 20.95 | 17.23 |
| PiSA single-pass | 2 | 15.10 | 1.77× | 271,173 | 20.90 | 17.19 |
