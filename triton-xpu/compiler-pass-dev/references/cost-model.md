# Cost model + real-hardware verification for register-pressure passes

## Pressure estimate for a BlockedEncoding dot

```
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

## Verifying on real hardware (not just lit tests)

The pass may not fire on real workloads even when lit tests pass. Common causes:

- `traceToLoad` doesn't recognize all intermediate ops (`tt.fp_to_fp`,
  `arith.extf`, `ttg.convert_layout`) — extend the traversal.
- `selectKTile` uses the wrong encoding dimension — the result encoding has no K
  dim; use operand-A encoding or compute per-iteration pressure directly.
- Loads live inside `scf.for` block args — `traceToLoad` doesn't cross block
  argument boundaries by default.

Dump TTGIR to verify: `MLIR_ENABLE_DUMP=1 python kernel.py 2>ir.txt`, then grep
for `IR Dump Before <PassName>` and inspect the dot's operand types and encoding
in that snapshot.
