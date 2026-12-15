#ifndef SQ_CUDA_LIMITS_H
#define SQ_CUDA_LIMITS_H

/* Launch limits and K1 variants the CLI validates against. Plain constants, so
   a CPU-only build reads them without the CUDA header. */

#define SQ_CUDA_MAX_BLOCK_SIZE 1024
#define SQ_CUDA_MAX_GRID_SIZE 65535

/* K1 variants. Reference and optimized write the same scale bit for bit;
   unordered is benchmark-only and uses CUB DeviceReduce::Sum for Pass 2. */
enum {
  SQ_CUDA_K1_REFERENCE = 0,
  SQ_CUDA_K1_OPTIMIZED = 1,
  SQ_CUDA_K1_UNORDERED = 2
};

#endif
