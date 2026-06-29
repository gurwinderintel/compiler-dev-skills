"""
Template benchmark sweep for a triton-xpu compiler optimization.

Usage:
    set TRITON_BACKENDS_IN_TREE=1
    C:\\Repo\\winxpu\\Scripts\\python.exe benchmark_extensive.py > results.txt 2>&1

Run twice — once with the optimization disabled (baseline), once enabled — and
diff the outputs.

Adjust the SIZES / BLOCK_K / TILES grids for the optimization being tested.
"""
import os
os.environ.setdefault('TRITON_BACKENDS_IN_TREE', '1')

import time
import torch
import triton
import triton.language as tl

NUM_WARMUP = 10
NUM_ITERS = 50
NUM_TRIALS = 3

# Sweep grid — edit for the optimization you're testing
SIZES = [256, 512, 1024, 2048]
BLOCK_K_VALUES = [16, 32, 64]
TILES = [(64, 64), (128, 128)]
DTYPES = [(torch.float16, "fp16")]
NUM_WARPS = 4


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=offs_k[None, :] + k < K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] + k < K, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def bench_one(M, N, K, BM, BN, BK, dtype, num_warps):
    a = torch.randn((M, K), device='xpu', dtype=dtype)
    b = torch.randn((K, N), device='xpu', dtype=dtype)
    c = torch.zeros((M, N), device='xpu', dtype=dtype)

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

    # Compile + warmup
    for _ in range(NUM_WARMUP):
        matmul_kernel[grid](
            a, b, c, M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=num_warps,
        )
    torch.xpu.synchronize()

    # Correctness check
    ref = (a.float() @ b.float()).to(dtype)
    err = (c - ref).abs().max().item()
    if err > 1e-1:
        return None, f"ERR={err:.4f}"

    # Timed trials
    trial_means = []
    for _ in range(NUM_TRIALS):
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(NUM_ITERS):
            matmul_kernel[grid](
                a, b, c, M, N, K,
                a.stride(0), a.stride(1),
                b.stride(0), b.stride(1),
                c.stride(0), c.stride(1),
                BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
                num_warps=num_warps,
            )
        torch.xpu.synchronize()
        t1 = time.perf_counter()
        trial_means.append((t1 - t0) / NUM_ITERS * 1000.0)  # ms

    mean = sum(trial_means) / len(trial_means)
    std = (sum((x - mean) ** 2 for x in trial_means) / len(trial_means)) ** 0.5
    tflops = (2 * M * N * K) / (mean / 1000.0) / 1e12
    return (mean, std, min(trial_means), max(trial_means), tflops), "OK"


def header():
    print(f"Triton {triton.__version__} | Torch {torch.__version__} | "
          f"{torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'CPU'}")
    print(f"Warmup: {NUM_WARMUP} | Iterations: {NUM_ITERS} | Trials: {NUM_TRIALS}\n")


def section(title):
    print("=" * 120)
    print(title)
    print("=" * 120)
    print(f"{'Problem':18} {'Dtype':6} {'Tile':16} {'nw':4} {'Mean(ms)':10} {'Std':8} "
          f"{'Min':10} {'Max':10} {'TFLOPS':8} Status")
    print("-" * 120)


def row(M, N, K, dtype_name, BM, BN, BK, num_warps, result, status):
    problem = f"{M}x{N}x{K}"
    tile = f"{BM}x{BN}x{BK}"
    if result is None:
        print(f"{problem:18} {dtype_name:6} {tile:16} {num_warps:4} "
              f"{'---':10} {'---':8} {'---':10} {'---':10} {'---':8} FAIL:{status[:30]}")
        return
    mean, std, mn, mx, tflops = result
    print(f"{problem:18} {dtype_name:6} {tile:16} {num_warps:4} "
          f"{mean:<10.3f} {std:<8.3f} {mn:<10.3f} {mx:<10.3f} {tflops:<8.4f} {status}")


def main():
    header()

    section("TEST 1: Square matmul, 64x64 tile, varying BLOCK_K")
    for size in SIZES:
        for BK in BLOCK_K_VALUES:
            for dtype, dtype_name in DTYPES:
                try:
                    res, status = bench_one(size, size, size, 64, 64, BK, dtype, NUM_WARPS)
                except Exception as e:
                    res, status = None, f"{type(e).__name__}: {e}"
                row(size, size, size, dtype_name, 64, 64, BK, NUM_WARPS, res, status)
        print()

    section("TEST 2: Square matmul, 128x128 tile, varying BLOCK_K")
    for size in SIZES:
        for BK in BLOCK_K_VALUES:
            for dtype, dtype_name in DTYPES:
                try:
                    res, status = bench_one(size, size, size, 128, 128, BK, dtype, NUM_WARPS)
                except Exception as e:
                    res, status = None, f"{type(e).__name__}: {e}"
                row(size, size, size, dtype_name, 128, 128, BK, NUM_WARPS, res, status)
        print()


if __name__ == "__main__":
    main()
