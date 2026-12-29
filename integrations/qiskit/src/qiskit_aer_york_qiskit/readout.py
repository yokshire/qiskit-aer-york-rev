# Licensed under the Apache License, Version 2.0.
"""Shared reduction and inverse-CDF kernels for the CUDA and OpenCL providers.

Use the inactive complex gate buffer as a binary tree of real numbers. No
histogram, state vector or cumulative distribution is downloaded for sampling.
"""

import numpy as np

from qiskit_aer_york import SimulationError

# Each provider supplies real_t, complex_t (with x and y), launch qualifiers
# and a 64-bit unsigned index type. No vendor-only intrinsics are needed.
KERNELS = r"""
KERNEL void weights(GLOBAL const complex_t *state, GLOBAL real_t *tree,
                    index_t n, int mixed, index_t mask, index_t selected) {
    index_t i = INDEX;
    if (i >= n) return;
    complex_t a = state[mixed ? i * (n + 1) : i];
    real_t value = mixed ? a.x : (a.x * a.x + a.y * a.y);
    tree[n + i] = ((i & mask) == selected) ? value : (real_t)0;
}

KERNEL void pauli_terms(GLOBAL const complex_t *state, GLOBAL real_t *tree,
                        index_t n, int mixed, GLOBAL const index_t *masks,
                        GLOBAL const real_t *coeffs, int terms, int append) {
    index_t i = INDEX;
    if (i >= n) return;
    real_t sum = append ? tree[n + i] : 0;
    for (int k = 0; k < terms; k++) {
        index_t xs = masks[3 * k], zs = masks[3 * k + 1];
        int phase = (int)masks[3 * k + 2];
        index_t j = i ^ xs;
        // psi_i * conj(psi_j), or rho[i, j] in column-major layout.
        complex_t a = state[mixed ? (i + n * j) : i];
        real_t re = a.x, im = a.y;
        if (!mixed) {
            complex_t b = state[j];
            re = a.x * b.x + a.y * b.y;
            im = a.y * b.x - a.x * b.y;
        }
        index_t parity = i & zs;
        parity ^= parity >> 32;
        parity ^= parity >> 16;
        parity ^= parity >> 8;
        parity ^= parity >> 4;
        parity ^= parity >> 2;
        parity ^= parity >> 1;
        // i^phase from the Ys, times (-1)^parity from the Z mask.
        real_t term = (phase & 1) ? -im : re;
        sum += coeffs[k] * ((((phase >> 1) ^ parity) & 1) ? -term : term);
    }
    tree[n + i] = sum;
}

KERNEL void reduce_level(GLOBAL real_t *tree, index_t first) {
    index_t i = INDEX;
    if (i >= first) return;
    i += first;
    tree[i] = tree[i * 2] + tree[i * 2 + 1];
}

KERNEL void draw_samples(GLOBAL const real_t *tree, GLOBAL const real_t *draws,
                         GLOBAL index_t *samples, index_t n, index_t count) {
    index_t i = INDEX;
    if (i >= count) return;
    real_t value = draws[i] * tree[1];
    index_t node = 1;
    while (node < n) {
        node *= 2;
        real_t left = tree[node];
        // Also handle a uniform rounded to 1.0 in single precision.
        if (value >= left && tree[node + 1] > 0) {
            value -= left;
            node++;
        }
    }
    samples[i] = node - n;
}
"""


def kernel_source(backend):
    if backend == "opencl":
        preamble = """
#define KERNEL __kernel
#define GLOBAL __global
#define INDEX get_global_id(0)
typedef ulong index_t;
"""
    else:
        preamble = """
#define KERNEL extern "C" __global__
#define GLOBAL
#define INDEX ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x)
typedef unsigned long long index_t;
"""
    return preamble + KERNELS


class DeviceReadout:
    """Mixin for API-1 states with launch(), scalar() and draw() primitives."""

    def _total(self, n):
        width = n // 2
        while width:
            self._launch("reduce_level", width, self.spare, np.uint64(width))
            width //= 2
        return self._scalar()

    def probability(self, n, mixed, mask=0, selected=0):
        self._launch(
            "weights",
            n,
            self.current,
            self.spare,
            np.uint64(n),
            np.int32(mixed),
            np.uint64(mask),
            np.uint64(selected),
        )
        return self._total(n)

    def expectation(self, n, mixed, terms):
        # Fuse a weighted Pauli sum on the selected device. Cap input staging
        # at 64 masks per launch and return only one scalar per observable.
        if not terms:
            return 0.0
        for start in range(0, len(terms), 64):
            masks, coeffs = zip(*terms[start : start + 64])
            self._launch(
                "pauli_terms",
                n,
                self.current,
                self.spare,
                np.uint64(n),
                np.int32(mixed),
                self._upload(np.asarray(masks, dtype=np.uint64)),
                self._upload(np.asarray(coeffs, dtype=self.real_dtype)),
                np.int32(len(masks)),
                np.int32(start != 0),
            )
        self.metadata["observable_reductions"] = self.metadata.get("observable_reductions", 0) + 1
        self.metadata["pauli_terms"] = self.metadata.get("pauli_terms", 0) + len(terms)
        return self._total(n)

    def sample_blocks(self, n, mixed, rng, shots, block_size, tolerance):
        norm = self.probability(n, mixed)
        if not np.isfinite(norm) or abs(norm - 1) > tolerance:
            raise SimulationError(f"Quantum state lost normalization: {norm}")
        for start in range(0, shots, block_size):
            draws = rng.random(min(shots - start, block_size))
            # Preserve the public seeded NumPy random stream. Probability
            # construction and sampled basis selection execute entirely on device.
            yield self._draw(n, draws.astype(self.real_dtype, copy=False))
