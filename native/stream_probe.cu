// Device-attribute and streaming-read probe retained for benchmark support
// (issue #23).
//
// Reads a float32 buffer once with a grid-stride float4 kernel and reports the
// best time over repetitions (the STREAM convention) at each power-of-two size.
// Prints one JSON object on stdout.
//
//     build/stream_probe.exe [--min-exp 10] [--max-exp 26] [--reps 50]
//     [--discard 10]

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                            \
  do {                                                                         \
    cudaError_t check_error = (call);                                          \
    if (check_error != cudaSuccess) {                                          \
      (void)fprintf(stderr, "%s failed: %s\n", #call,                          \
                    cudaGetErrorString(check_error));                          \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ static void read_kernel(const float4 *values, size_t count4,
                                   float *sink) {
  float acc = 0.0f;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count4;
       i += stride) {
    const float4 v = values[i];
    acc += fabsf(v.x) + fabsf(v.y) + fabsf(v.z) + fabsf(v.w);
  }
  // Never true for a zeroed buffer; keeps the loads live.
  if (acc == 12345.0f) {
    *sink = acc;
  }
}

// The device name goes into JSON, so quotes, backslashes, and control bytes are
// dropped.
static void json_safe_name(const char *name, char *out, size_t size) {
  size_t j = 0;
  for (size_t i = 0; name[i] != '\0' && j + 1 < size; i++) {
    const unsigned char c = (unsigned char)name[i];
    if (c >= 0x20 && c != '"' && c != '\\') {
      out[j++] = (char)c;
    }
  }
  out[j] = '\0';
}

static int parse_int(int argc, char **argv, int *i, int *out) {
  if (*i + 1 >= argc) {
    return 0;
  }
  const char *text = argv[++*i];
  char *end = NULL;
  errno = 0;
  const long value = strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value < INT_MIN ||
      value > INT_MAX) {
    return 0;
  }
  *out = (int)value;
  return 1;
}

static int probe(int argc, char **argv) {
  int min_exp = 10, max_exp = 26, reps = 50, discard = 10;
  bool device_only = false;
  for (int i = 1; i < argc; i++) {
    int ok = 0;
    if (strcmp(argv[i], "--min-exp") == 0) {
      ok = parse_int(argc, argv, &i, &min_exp);
    } else if (strcmp(argv[i], "--max-exp") == 0) {
      ok = parse_int(argc, argv, &i, &max_exp);
    } else if (strcmp(argv[i], "--reps") == 0) {
      ok = parse_int(argc, argv, &i, &reps);
    } else if (strcmp(argv[i], "--discard") == 0) {
      ok = parse_int(argc, argv, &i, &discard);
    } else if (strcmp(argv[i], "--device-only") == 0) {
      device_only = true;
      ok = 1;
    }
    if (!ok) {
      (void)fprintf(
          stderr, "usage: stream_probe [--min-exp N] [--max-exp N] [--reps N] "
                  "[--discard N]\n");
      return 2;
    }
  }
  if (min_exp < 2 || max_exp > 30 || min_exp > max_exp || discard < 0 ||
      reps <= discard) {
    (void)fprintf(stderr, "invalid probe range\n");
    return 2;
  }

  int device = 0, clock_khz = 0, bus_bits = 0, l2_bytes = 0, sms = 0, major = 0,
      minor = 0;
  int runtime_version = 0, driver_version = 0;
  cudaDeviceProp prop;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaGetDeviceProperties(&prop, device));
  CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device));
  CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth,
                               device));
  CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
  CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               device));
  CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                               device));
  CHECK(cudaRuntimeGetVersion(&runtime_version));
  CHECK(cudaDriverGetVersion(&driver_version));

  if (device_only) {
    char name[sizeof prop.name];
    char pci_bus_id[32] = "";
    char safe_pci_bus_id[32] = "";
    json_safe_name(prop.name, name, sizeof name);
    if (cudaDeviceGetPCIBusId(pci_bus_id, (int)sizeof pci_bus_id, device) ==
        cudaSuccess) {
      json_safe_name(pci_bus_id, safe_pci_bus_id, sizeof safe_pci_bus_id);
    }
    printf("{\"name\":\"%s\",\"compute_capability\":\"%d.%d\","
           "\"pci_bus_id\":\"%s\","
           "\"memory_clock_khz\":%d,\"bus_width_bits\":%d,\"l2_bytes\":%d,"
           "\"multiprocessors\":%d,\"cuda_runtime_version\":%d,"
           "\"cuda_driver_version\":%d}\n",
           name, major, minor, safe_pci_bus_id, clock_khz, bus_bits, l2_bytes,
           sms, runtime_version, driver_version);
    return 0;
  }

  const size_t max_count = (size_t)1 << max_exp;
  float *values = NULL, *sink = NULL;
  CHECK(cudaMalloc(&values, max_count * sizeof(float)));
  CHECK(cudaMalloc(&sink, sizeof(float)));
  CHECK(cudaMemset(values, 0, max_count * sizeof(float)));
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  const int multipliers[] = {4, 8, 16, 32};
  char name[sizeof prop.name];
  json_safe_name(prop.name, name, sizeof name);

  printf(
      "{\"device\":{\"name\":\"%s\",\"compute_capability\":\"%d.%d\","
      "\"memory_clock_khz\":%d,\"bus_width_bits\":%d,\"l2_bytes\":%d,"
      "\"multiprocessors\":%d,\"cuda_runtime_version\":%d,\"cuda_driver_"
      "version\":%d},"
      "\"method\":{\"kernel\":\"grid-stride float4 read, 256 threads per "
      "block\","
      "\"grids_per_multiprocessor\":[4,8,16,32],\"reps\":%d,\"discarded\":%d,"
      "\"statistic\":\"best time over kept reps and grids\"},\"sizes\":[",
      name, major, minor, clock_khz, bus_bits, l2_bytes, sms, runtime_version,
      driver_version, reps, discard);
  for (int e = min_exp; e <= max_exp; e++) {
    const size_t count = (size_t)1 << e;
    float best_ms = 1e30f;
    int best_grid = 0;
    float best_grid_median_ms = 0.0f;
    for (int m : multipliers) {
      const int grid = sms * m;
      std::vector<float> kept;
      for (int r = 0; r < reps; r++) {
        CHECK(cudaEventRecord(start));
        read_kernel<<<grid, 256>>>((const float4 *)values, count / 4, sink);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r >= discard) {
          kept.push_back(ms);
        }
      }
      std::sort(kept.begin(), kept.end());
      if (kept.front() < best_ms) {
        best_ms = kept.front();
        best_grid = grid;
        const size_t half = kept.size() / 2;
        best_grid_median_ms = kept.size() % 2 != 0
                                  ? kept[half]
                                  : 0.5f * (kept[half - 1] + kept[half]);
      }
    }
    const double bytes = (double)count * sizeof(float);
    printf(
        "%s{\"count\":%zu,\"bytes\":%.0f,\"best_ms\":%.6f,\"best_gbps\":%.3f,"
        "\"best_grid\":%d,\"best_grid_median_ms\":%.6f}",
        e == min_exp ? "" : ",", count, bytes, best_ms, bytes / best_ms / 1e6,
        best_grid, best_grid_median_ms);
  }
  printf("]}\n");
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaFree(values));
  CHECK(cudaFree(sink));
  return 0;
}

// std::vector reports allocation failure by throwing.
int main(int argc, char **argv) {
  try {
    return probe(argc, argv);
  } catch (const std::exception &error) {
    (void)fprintf(stderr, "stream_probe: %s\n", error.what());
    return 1;
  }
}
