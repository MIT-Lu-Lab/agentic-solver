/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

/* What HDF5 does to a chunk besides the compression: the shuffle filter undone, and the checksum of a zlib stream (inflate.py). */
#include <cuda_runtime.h>
#include <cstdio>

typedef unsigned char byte;
typedef unsigned long long u64;
#define TPB 256
#define SEG 16384                                       /* bytes of a chunk that a block of threads adds up */

/* byte s of element j of a chunk lies at s * cs + j */
template <class T>
__global__ void i_unshuffle(long long n, long long cs, long long stride, const byte* raw, T* out) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const byte* p = raw + e / cs * stride + e % cs;
    T y = 0;
    for (int s = 0; s < (int)sizeof(T); ++s) y |= (T)p[s * cs] << (8 * s);
    out[e] = y;
}

/* sum d_i and sum (n - i) d_i over the n bytes d_i of every chunk */
__global__ void i_sums(long long n, long long stride, int parts, const byte* raw, u64* sums) {
    const long long c = blockIdx.x / parts, a = (long long)(blockIdx.x % parts) * SEG, b = a + SEG < n ? a + SEG : n;
    const byte* d = raw + c * stride;
    u64 s = 0, t = 0;
    for (long long i = a + threadIdx.x; i < b; i += blockDim.x) { s += d[i]; t += (u64)(n - i) * d[i]; }
    atomicAdd(sums + 2 * c, s);
    atomicAdd(sums + 2 * c + 1, t);
}

static void check(cudaError_t e) { if (e != cudaSuccess) fprintf(stderr, "radopt_gpu: CUDA error %d in inflate.cu\n", (int)e); }

extern "C" {
/* n elements of `size` bytes (4 or 8) in shuffled chunks of cs elements, the chunks `stride` bytes apart */
void in_unshuffle(long long n, int size, long long cs, long long stride, const byte* raw, void* out) {
    const long long grid = (n + TPB - 1) / TPB;
    if (n && size == 8) i_unshuffle<<<grid, TPB>>>(n, cs, stride, raw, (u64*)out);
    if (n && size == 4) i_unshuffle<<<grid, TPB>>>(n, cs, stride, raw, (unsigned*)out);
    check(cudaGetLastError());
}
/* the two sums of the Adler-32 checksum of k chunks of n bytes, not yet reduced modulo 65521 */
void in_sums(int k, long long n, long long stride, const byte* raw, u64* sums) {
    const int parts = (int)((n + SEG - 1) / SEG);
    check(cudaMemset(sums, 0, sizeof(u64) * 2 * k));
    if (k && n) i_sums<<<(long long)k * parts, TPB>>>(n, stride, parts, raw, sums);
    check(cudaGetLastError());
}
}
