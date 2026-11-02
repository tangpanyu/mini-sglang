#pragma once
#include <cuda_runtime.h>

struct TileCoord {
  int m, n;
};

template <bool Grouped>
__host__ __device__ inline TileCoord tile_coord(int task, int mm, int nn) {
  if constexpr (!Grouped) return {task / nn, task % nn};
  int first_m = task / (8 * nn) * 8;
  int rows = mm - first_m < 8 ? mm - first_m : 8;
  int offset = task % (8 * nn);
  return {first_m + offset % rows, offset / rows};
}
