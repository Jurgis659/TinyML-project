# Four fresh-point function fits on B200

Eight attention implementations trained on each of four one-dimensional functions for 250 optimizer steps. Each step drew 512 new locations uniformly on [−2, 2]. All 32 runs had the same initial model parameters (SHA-256 `774d2494c05fde8ab20cf3f9e2b16bd2721f7a8f46240c4ef17d133fcd54e901`), fresh-point schedule, held-out 512 locations, and Adam optimizer. The Fourier-feature model's predictions pass through one attention call with two heads of width 128. The candidate backends use BF16 attention with FP32 parameter updates. Sparse methods used 25% retention. The FP32 control kept FP32 projected Q/K/V and disabled TF32. Warmup took three forward/backward passes without parameter updates.

| Method | Line R² | Sine + slope R² | Quadratic R² | Sine + cosine R² | Mean full step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 control | .999682 | .994453 | .997763 | .997524 | 1.910 |
| VC prototype | .999690 | .994564 | .997408 | .997836 | 3.119 |
| Dense FA2 | .999678 | .994533 | .997745 | .997526 | 1.598 |
| Sparse (FA4) | .994746 | .986237 | .993646 | .997028 | 4.694 |
| PiSA (FA4) | .999465 | .995457 | .991375 | .996638 | 6.567 |
| Dense FA4 | .999679 | .994539 | .997743 | .997522 | 1.772 |
| PiSA CUDA single-pass | .999471 | .995497 | .991257 | .996646 | 4.325 |
| SageBwd independent reconstruction | .999668 | .994536 | .997634 | .997513 | 2.011 |

R² is measured on the withheld locations; 1.0 is exact agreement. Full-step time is the mean of the four task-specific elapsed times divided by 250. VC reached R² ≥ .99456 across the four tasks and finished within 0.00036 of the FP32 control’s R² on each task. Its mean full step took 1.95 times as long as dense FA2's. This experiment uses a single initialization and shared draws. It measures fit to simple functions in one attention layer; the pretrained Qwen-Image experiment has its own evidence.

![Fresh-point loss curves](regression-loss.png)

The [summary CSV](metrics.csv) includes the exact held-out MSE, R², final training MSE, and task-specific timing. The [loss curves](loss_curves.csv) contain every optimizer step. The [raw files](raw) include the actual predictions and targets; all 32 held-out scores were independently recomputed from these values. Timing used a single NVIDIA B200, driver 620.70.06. The matched toy runs were separate from the backward-only latency sweep.
