# GPT-2 (124M) Training Benchmarks

## Environment & Precision Notes
- **GPU:** NVIDIA Tesla T4 (15,360 MiB VRAM, Turing architecture, compute capability 7.5; Driver 580.82.07, CUDA 13.0)
- **Quantization:** None (standard floating-point training; INT8 is not used in the training loop)
- **Precision modes compared:**
  - **FP32 (`norm`):** Standard `float32` forward/backward. (`torch.set_float32_matmul_precision('high')` is kept as a forward-compatible flag for Ampere+ GPUs, but has no Tensor Core TF32 speedup on T4.)
  - **FP16 + `GradScaler` (`scaler`):** `torch.amp.autocast('cuda', dtype=torch.float16)` with `GradScaler` and FP32 master weights/optimizer state.

## 50-Step Run (338,025 tokens, 165 batches/epoch)

| Run | Precision / Quantization | Step 0 Time (tok/s) | Steps 1-49 Time Range | Steps 1-49 tok/s Range | Step 49 Loss |
| --- | --- | --- | --- | --- | --- |
| `norm` | FP32 (no quantization) | 922.47 ms (2.22) | 642.61-671.17 ms | 3.05-3.19 | 34.76 |
| `scaler` | FP16 mixed precision + `GradScaler` | 700.45 ms (2.92) | 281.74-313.86 ms | 6.55-7.27 | 34.79 |

## Theoretical Peak vs. Actual Speedup (Notes)
- **Datasheet ceiling:** 8.1 TFLOPS (FP32) -> 65 TFLOPS (FP16/FP32 Tensor Cores, ~8x peak).
- **Measured training speedup:** ~2.2x-2.3x steady-state (steps 1-49, B=4, T=32).
- **Main gap drivers:** Memory/launch overhead, GradScaler bookkeeping, Python head loop, and non-matmul ops (LayerNorm, softmax, masking, loss, AdamW updates).
- **Scaling note:** Larger models increase the matmul share relative to non-matmul ops, though T4 VRAM (~15 GB) and memory bandwidth limit how far that holds.
