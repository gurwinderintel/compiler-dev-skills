---
name: compiler-pass-dev
description: >-
  Write or modify a TTGIR/TTIR compiler pass for Triton Intel XPU. Use when:
  adding a new optimization pass; modifying one that fires incorrectly or not
  at all; wiring a pass into the pipeline; writing a lit test; designing a cost
  model; or debugging why a pass silently skips on real hardware. Covers
  TableGen, CMakeLists, Python binding, pipeline position, hardware gating
  (DPAS vs FMA, SPIR-V vs GenISA), and real-hardware verification.
---

# Compiler Pass Development — Intel XPU Triton Backend

## Pass skeleton (4 files)

**1. `third_party/intel/include/.../Passes.td`**
```tablegen
def MyPass : Pass<"tritonintelgpu-my-pass", "mlir::ModuleOp"> {
  let summary = "One-line description";
  let description = [{ Long description. }];
  let dependentDialects = [
    "mlir::arith::ArithDialect", "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect", "mlir::triton::gpu::TritonGPUDialect"
  ];
}
```

**2. `third_party/intel/lib/.../MyPass.cpp`**
```cpp
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h"
namespace mlir::triton::gpu::intel {
#define GEN_PASS_DEF_TRITONINTELGPUMYPASS
#include "intel/include/Dialect/TritonIntelGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu::intel
// ... pass implementation ...
```

**3. `CMakeLists.txt`** — add `MyPass.cpp` alphabetically in the sources list

**4. `third_party/intel/triton_xpu.cc`**
```cpp
ADD_PASS_WRAPPER_0("add_my_pass", gpu::intel::createTritonIntelGPUMyPass);
```

**5. `third_party/intel/backend/compiler.py`** — insert in the pipeline:
```python
intel.passes.ttgpuir.add_accelerate_matmul(pm)
intel.passes.ttgpuir.add_my_pass(pm)        # ← new
intel.passes.ttgpuir.add_materialize_block_pointer(pm)
```

## Hardware checklist — run before coding, not after review

Every pass must answer:
- **DPAS hardware (PVC/BMG/Xe2):** Does the pass skip DPAS-encoded dots?
  Gate with `mod->hasAttr(ttgi::TritonIntelGPUDialect::getSupportDPASAttrName())`
  or check `isa<DpasEncodingAttr>(resultType.getEncoding())`.
- **FMA hardware (ARL-S/MTL/iGPU):** Does the pass fire on `BlockedEncodingAttr`
  dots? These lower via FMA and are the motivation for most register-pressure passes.
- **Both lowering paths (AOT + JIT):** If the pass touches error classification,
  regex, or exception handling — check both `compiler.py` (ocloc) and
  `driver.py`/`driver.c` (Level Zero) paths.
- **SPIR-V vs GenISA:** Does the pass produce ops that lower differently under
  LTS drivers? Check `is_lts` gating in the lowering layer.

## Cost model for register-pressure passes

When a pass reduces register pressure (K-tiling, operand sharing, etc.):

```
# Pressure estimate for BlockedEncoding dot:
ctaTileM = spt_M * tpw_M * wpc_M
ctaTileN = spt_N * tpw_N * wpc_N
mReps = M / ctaTileM;  nReps = N / ctaTileN
aBytes = mReps * spt_M * K * elemBytes
bBytes = K * nReps * spt_N * elemBytes
cBytes = mReps * spt_M * nReps * spt_N * accBytes
total = aBytes + bBytes + cBytes
```

Gate the pass when `total > threshold` (empirical; 4096 bytes is a good start).
Use the **result** encoding (not operand encoding) to get spt/tpw/wpc — the
result encoding's M/N dims map to the accumulator, which is what you're measuring.

## Lit test structure

```mlir
// RUN: triton-opt %s -split-input-file --tritonintelgpu-my-pass | FileCheck %s

// Test 1: should fire (include comment with pressure calculation)
#blocked = #ttg.blocked<{sizePerThread=[1,1], threadsPerWarp=[2,16], warpsPerCTA=[4,1], order=[1,0]}>
module attributes {"ttg.num-warps"=4:"ttg.threads-per-warp"=32} {
  // CHECK-LABEL: @should_fire
  // CHECK: scf.for
  tt.func public @should_fire(...) { ... }
}
// -----
// Test 2: should NOT fire (small K, below threshold)
// CHECK-LABEL: @should_not_fire
// CHECK-NOT: scf.for
// -----
// Test 3: DPAS hardware — pass skips entirely
// module attributes {..., "ttig.support_subgroup_matrix_multiply_accumulate"}
// CHECK-NOT: scf.for
```

Run: `triton-opt test.mlir -split-input-file --<pass-flag> | FileCheck test.mlir --enable-var-scope`

## Verifying on real hardware (not just lit tests)

The pass may not fire on real workloads even when lit tests pass. Common causes:
- `traceToLoad` doesn't recognize all intermediate ops (`tt.fp_to_fp`,
  `arith.extf`, `ttg.convert_layout`) — extend the traversal
- `selectKTile` uses the wrong encoding dimension — result encoding has no K
  dim; use operand-A encoding or compute per-iteration pressure directly
- Loads live inside `scf.for` block args — `traceToLoad` doesn't cross block
  argument boundaries by default

Dump TTGIR to verify: `MLIR_ENABLE_DUMP=1 python kernel.py 2>ir.txt`
Then grep for `IR Dump Before <PassName>` and inspect the dot's operand types
and encoding in that snapshot.

## Anti-patterns

- Using result encoding's `[kDim]` index to compute per-CTA K tile — the result
  has no K dimension; you get the N-dim slot, which gives wrong `perCTAK`
- Shipping without testing on real hardware workloads (lit tests use artificial
  encodings; real pipeline picks different encodings)
- Missing `dependentDialects` in TableGen — causes assertion failure at runtime
  when the pass creates ops from an undeclared dialect
