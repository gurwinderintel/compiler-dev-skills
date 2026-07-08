# Tensor-descriptor (TD) loads with non-power-of-2 dims

Triton's `make_tensor_descriptor` requires **every `block_shape` dim to be a
power of 2** (the middle dim of a 3D descriptor too — verified). So a TD load/
store over `num_queries_per_kv` heads is gated off when the GQA ratio isn't pow2
(e.g. Qwen2-7B 28/4=7), forcing the slow pointer path.

Pattern to enable it:

- **Load can pad:** read `NQ_PADDED = next_pow2(nq)` columns (the descriptor
  zero-pads past the real extent, like `HEAD_SIZE_PADDED`), pack
  `BLOCK_M = BLOCK_Q * NQ_PADDED`, and **mask** the padding head slots
  (`head_in_group < nq`) so they don't alias the next group. Triton rejects a
  static slice `x[:, :nq, :]` — use masking, not slicing.
- **Store cannot pad** — a padded TD store corrupts neighbouring heads. Gate it
  to pow2 nq only and fall back to the masked pointer store otherwise.
- Anything deriving `BLOCK_Q` from `BLOCK_M // nq` (e.g. loop-bound helpers) must
  switch to `BLOCK_Q - 1` style math, since `(BLOCK_M-1)//nq` overshoots once
  BLOCK_M is padded. Confirm the change is a **no-op for pow2**
  (NQ_PADDED == nq) — both arithmetically and by diffing kernel output against
  baseline.
