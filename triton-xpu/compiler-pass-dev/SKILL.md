---
name: compiler-pass-dev
description: >-
  Write or modify a TTGIR/TTIR compiler pass for the Triton Intel XPU backend.
  Use when: adding a new optimization pass; a pass fires incorrectly or not at
  all; wiring a pass into the pipeline; writing a lit test; or the pass passes
  lit tests but silently skips on real hardware. Covers the 5-file skeleton,
  hardware gating (DPAS vs FMA, SPIR-V vs GenISA), and lit-test structure.
---

# Compiler Pass Development — Intel XPU Triton Backend

## Pass skeleton (5 files)

**1. `third_party/intel/include/.../Passes.td`**
```tablegen
def MyPass : Pass<"tritonintelgpu-my-pass", "mlir::ModuleOp"> {
  let summary = "One-line description";
  let dependentDialects = [   // MISSING these = runtime assertion failure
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
```

**3. `CMakeLists.txt`** — add `MyPass.cpp` alphabetically.

**4. `third_party/intel/triton_xpu.cc`**
```cpp
ADD_PASS_WRAPPER_0("add_my_pass", gpu::intel::createTritonIntelGPUMyPass);
```

**5. `third_party/intel/backend/compiler.py`** — insert in the pipeline at the
right position relative to `add_accelerate_matmul` /
`add_materialize_block_pointer`.

## Hardware checklist — answer BEFORE coding

- **DPAS hardware (PVC/BMG/Xe2):** does the pass skip DPAS-encoded dots? Gate
  with `mod->hasAttr(...getSupportDPASAttrName())` or
  `isa<DpasEncodingAttr>(resultType.getEncoding())`.
- **FMA hardware (ARL-S/MTL/iGPU):** does it fire on `BlockedEncodingAttr` dots?
  These lower via FMA and motivate most register-pressure passes.
- **Both lowering paths:** if touching error classification / regex / exceptions
  — check both `compiler.py` (ocloc AOT) and `driver.py/driver.c` (Level Zero JIT).
- **SPIR-V vs GenISA:** does it produce ops that lower differently under LTS
  drivers? Check `is_lts` gating.

## Lit test structure

```mlir
// RUN: triton-opt %s -split-input-file --tritonintelgpu-my-pass | FileCheck %s
// Test 1: should fire   // CHECK-LABEL: @should_fire   // CHECK: scf.for
// -----
// Test 2: below threshold  // CHECK-LABEL: @should_not_fire  // CHECK-NOT: scf.for
// -----
// Test 3: DPAS hardware — pass skips entirely  // CHECK-NOT: scf.for
```
Run: `triton-opt test.mlir -split-input-file --<pass-flag> | FileCheck test.mlir --enable-var-scope`

## Deeper procedures (read on demand)

- **Cost model for register-pressure passes** (pressure-estimate formula, which
  encoding to read) → `references/cost-model.md`.
- **Verifying on real hardware** when lit passes but the pass doesn't fire on
  real workloads (traceToLoad gaps, wrong encoding dim, loads in `scf.for` block
  args) → `references/cost-model.md`.

## Anti-patterns

- Using the result encoding's `[kDim]` index for per-CTA K tile — the result has
  no K dim; you get the N-dim slot (wrong `perCTAK`). Use operand-A encoding.
- Shipping without testing on real workloads — lit uses artificial encodings;
  the real pipeline picks different ones.
- Missing `dependentDialects` — runtime assertion when the pass creates ops from
  an undeclared dialect.
