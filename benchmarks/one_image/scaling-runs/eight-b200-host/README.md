# B200 strong scaling

Each optimizer step processed eight 512-query microbatches. All runs in this table used the same B200 host, seed, image and train/held-out split. The timed region covered 1,000 full training steps after three untimed backward passes. Speedup uses each method’s own one-GPU time when measured on this host.

| Method | GPUs | ms/step | Speedup | Queries/s | Train PSNR (dB) | Held-out PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense FA4 | 1 | 6.76 | 1.00× | 606,070 | 45.37 | 18.46 |
| Dense FA4 | 2 | 9.44 | 0.72× | 433,771 | 46.34 | 18.48 |
| Dense FA4 | 4 | 3.68 | 1.84× | 1,112,803 | 45.95 | 18.49 |
| Dense FA4 | 8 | 3.00 | 2.25× | 1,363,881 | 45.98 | 18.49 |
| PiSA single-pass | 1 | 25.61 | 1.00× | 159,908 | 20.95 | 17.23 |
| PiSA single-pass | 2 | 14.45 | 1.77× | 283,548 | 20.90 | 17.19 |
| PiSA single-pass | 4 | 8.73 | 2.94× | 469,384 | 20.90 | 17.17 |
| PiSA single-pass | 8 | 5.85 | 4.38× | 700,287 | 20.90 | 17.16 |
