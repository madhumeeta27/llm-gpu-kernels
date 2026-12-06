"""Sparse matrix-vector multiply in CSR format: y = A x. Tests irregular access
and load imbalance (row lengths vary)."""
import numpy as np

SPEC = {
    "name": "spmv",
    "description": "Sparse matrix-vector multiply y = A * x with A in CSR format. "
                   "A has `rows` rows and `cols` columns. For each row r: "
                   "y[r] = sum of vals[k] * x[col_idx[k]] for row_ptr[r] <= k < row_ptr[r+1]. "
                   "Row lengths vary (mean about 16, some rows much longer).",
    "args": [
        {"name": "y", "kind": "array", "dtype": "float32", "len": "rows", "dir": "out"},
        {"name": "row_ptr", "kind": "array", "dtype": "int32", "len": "rows + 1", "dir": "in"},
        {"name": "col_idx", "kind": "array", "dtype": "int32", "len": "nnz", "dir": "in"},
        {"name": "vals", "kind": "array", "dtype": "float32", "len": "nnz", "dir": "in"},
        {"name": "x", "kind": "array", "dtype": "float32", "len": "cols", "dir": "in"},
        {"name": "rows", "kind": "scalar", "dtype": "int32"},
        {"name": "cols", "kind": "scalar", "dtype": "int32"},
        {"name": "nnz", "kind": "scalar", "dtype": "int32"},
    ],
    # vals + col_idx + row_ptr + y, plus x read once per nonzero in the worst case.
    "bytes": "8 * nnz + 4 * (rows + 1) + 4 * rows + 4 * nnz",
    "flops": "2 * nnz",
    "rtol": 1e-4,
    "atol": 1e-5,
}

SIZES = {"test": 512, "small": 1 << 16, "medium": 1 << 20, "large": 1 << 21}


def generate(size, rng):
    rows = SIZES[size]
    cols = rows
    # Lognormal row lengths: mean about 16, long tail, clipped to [1, 512].
    lengths = np.clip(rng.lognormal(mean=2.4, sigma=0.8, size=rows), 1, 512).astype(np.int64)
    row_ptr = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(lengths, out=row_ptr[1:])
    nnz = int(row_ptr[-1])
    col_idx = rng.integers(0, cols, size=nnz, dtype=np.int32)
    # Sort columns inside each row, as real CSR matrices usually are.
    order = np.lexsort((col_idx, np.repeat(np.arange(rows), lengths)))
    col_idx = col_idx[order]
    vals = (rng.random(nnz, dtype=np.float32) * 2 - 1).astype(np.float32)
    x = rng.random(cols, dtype=np.float32)
    return {
        "row_ptr": row_ptr.astype(np.int32),
        "col_idx": col_idx.astype(np.int32),
        "vals": vals,
        "x": x,
        "rows": np.int32(rows),
        "cols": np.int32(cols),
        "nnz": np.int32(nnz),
    }
