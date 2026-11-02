#include <array>
#include <cassert>
#include <cute/tensor.hpp>
#include <iostream>
#include <vector>
#include "tile_order.h"
using namespace cute;
int main() {
  auto mma = make_tiled_mma(SM90_64x128x32_F32E4M3E4M3_SS_TN<>{}, Layout<Shape<_2, _1, _1>>{});
  std::array<int, 128 * 128> coverage{};
  for (int t = 0; t < 256; ++t) {
    auto c = mma.get_slice(t).partition_C(make_identity_tensor(Shape<_128, _128>{}));
    assert(size(c) == 64);
    for (int r = 0; r < 2; ++r) {
      int row = get<0>(c(r * 2));
      assert(row / 64 == t / 128);
      for (int j = 0; j < 16; ++j) {
        int col0 = get<1>(c(j * 4 + r * 2));
        int col1 = get<1>(c(j * 4 + r * 2 + 1));
        assert(col0 % 2 == 0 && col1 == col0 + 1);
        for (int p = 0; p < 2; ++p) {
          int i = j * 4 + r * 2 + p;
          assert(get<0>(c(i)) == row);
          ++coverage[row * 128 + get<1>(c(i))];
        }
      }
      for (int peer = 0; peer < 4; ++peer) {
        auto cp = mma.get_slice((t / 4) * 4 + peer)
                      .partition_C(make_identity_tensor(Shape<_128, _128>{}));
        assert(get<0>(cp(r * 2)) == row);
      }
    }
  }
  for (int count : coverage) assert(count == 1);
  for (int mm : {1, 2, 3, 7, 8, 9, 16, 17, 64}) {
    for (int nn : {1, 2, 3, 96, 97}) {
      std::vector<int> visited(mm * nn);
      for (int task = 0; task < mm * nn; ++task) {
        auto tile = tile_coord<true>(task, mm, nn);
        assert(tile.m >= 0 && tile.m < mm && tile.n >= 0 && tile.n < nn);
        ++visited[tile.m * nn + tile.n];
      }
      for (int count : visited) assert(count == 1);
    }
  }
  std::cout << "PASS: 16384 unique outputs; WG row ownership and 4-lane amax groups\n";
  std::cout << "PASS: every FP8 store pair is adjacent and begins at an even column\n";
  std::cout << "PASS: grouped tile traversal covers every output once, including tails\n";
}
