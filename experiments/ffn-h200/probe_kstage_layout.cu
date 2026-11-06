// CPU-only ownership/address check; it does not execute an SM90 kernel.
#include "gemm_kstage.cu"
#include <cassert>
#include <cstdio>
#include <vector>

template <int Chunks, int Stages, int OutputMode = 0> void check_layout() {
  using C = KStageConfig<Chunks, Stages, OutputMode>;
  if constexpr (C::WgScales) {
    // Each WG's 128 threads load two halves of its own 256-element cache.
    // Check the writer mapping and disjoint cache addresses independently.
    for (int nk : {1, 3, 32, 129, 256, 257, 513}) {
      for (int k = 0; k < nk; k += 256) {
        std::vector<int> writers(512);
        for (int tid = 0; tid < 256; ++tid)
          for (int offset : {0, 128}) {
            int local = tid % 128 + offset;
            if (k + local < nk) ++writers[tid / 128 * 256 + local];
          }
        for (int wg = 0; wg < 2; ++wg)
          for (int i = 0; i < 256; ++i)
            assert(writers[wg * 256 + i] == (k + i < nk ? 1 : 0));
      }
    }
  }
  if constexpr (OutputMode != 0) {
    alignas(typename C::Storage) unsigned char bytes[sizeof(typename C::Storage)];
    auto* storage = reinterpret_cast<typename C::Storage*>(bytes);
    auto base = reinterpret_cast<uintptr_t>(storage);
    auto output = reinterpret_cast<uintptr_t>(storage->output);
    assert(output % 1024 == 0);
    assert(output - base >= sizeof(typename C::InputStorage));
    if constexpr (C::WgOutput) {
      assert(reinterpret_cast<uintptr_t>(&storage->grant[0]) % 8 == 0);
      assert(reinterpret_cast<uintptr_t>(&storage->filled) + sizeof(storage->filled) <= output);
    }
  }
  typename C::Layout layout;
  std::vector<int> seen(cosize_v<typename C::Layout>);
  for (int s = 0; s < Stages * Chunks; ++s)
    for (int m = 0; m < 128; ++m)
      for (int k = 0; k < 128; ++k) {
        int off = layout(m, k, s);
        assert(off >= s * 16384 && off < (s + 1) * 16384);
        assert(++seen.at(off) == 1);
      }
  std::vector<int> owned(128 * 128);
  typename C::Mma mma;
  for (int half = 0; half < (OutputMode == 5 || C::WgOutput ? 2 : 1); ++half) {
    std::vector<int> outputs(C::OutputElements);
    for (int tid = 0; tid < 256; ++tid) {
      if constexpr (C::WgOutput) if (tid / 128 != half) continue;
      auto thr = mma.get_slice(tid);
      auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
      for (int i = 0; i < size(coord); i += 2) {
        int r = get<0>(coord(i)), c = get<1>(coord(i));
        if constexpr (OutputMode == 5) if (c / 64 != half) continue;
        assert(get<0>(coord(i + 1)) == r && get<1>(coord(i + 1)) == c + 1);
        int local_row = r;
        if constexpr (C::WgOutput) {
          assert(r / 64 == tid / 128);
          local_row -= half * 64;
        }
        int base = OutputMode == 5 ? 0 : (c / 64) * (C::WgOutput ? 4096 : 8192);
        int off;
        if constexpr (C::WgOutput) off = base + typename C::WgOutputLayout{}(local_row, c % 64);
        else off = base + typename C::OutputLayout{}(local_row, c % 64);
        // Independent TMA 128B contract: XOR the 16-byte bank group with row%8.
        int expected = base + local_row * 64 + ((c % 64) ^ ((local_row % 8) * 8));
        assert(off == expected);
        assert(off % 2 == 0);
        for (int j = 0; j < 2; ++j) {
          assert(++outputs.at(off + j) == 1);
          assert(++owned.at(r * 128 + c + j) == 1);
        }
      }
    }
    for (int n : outputs) assert(n == 1);
  }
  for (int n : owned) assert(n == 1);
  if constexpr (C::DirectDesc) {
    // Check the exact descriptor-iterator offsets used by the original gemm()
    // against the explicit atom path, for every consumer and input slot.
    alignas(1024) Fp8 input[cosize_v<typename C::Layout>];
    auto tensor = make_tensor(make_smem_ptr(input), typename C::Layout{});
    for (int tid = 0; tid < 256; ++tid) {
      auto thr = mma.get_slice(tid);
      auto check_offsets = [&](auto partition) {
        auto layout = replace<0>(recast<uint128_t const>(partition).layout(), Layout<_1, _0>{});
        GmmaDescriptor base{};
        base.reg32_[0] = 0x10000;
        base.reg32_[1] = 0x40000040;
        auto desc = make_tensor(GMMA::DescriptorIterator{base}, layout);
        for (int s = 0; s < Chunks * Stages; ++s)
          for (int kk = 0; kk < 4; ++kk) {
            auto actual = desc(_, _, kk, s).data().desc_;
            assert(actual.reg32_[0] == base.reg32_[0] + s * 1024 + kk * 2);
            assert(actual.reg32_[1] == base.reg32_[1]);
          }
      };
      check_offsets(thr.partition_A(tensor));
      check_offsets(thr.partition_B(tensor));
    }
  }
  std::printf("PASS chunks=%d stages=%d output_mode=%d smem=%zu bytes input_slots=%d output_bytes=%d\n",
      Chunks, Stages, OutputMode, sizeof(typename C::Storage), Chunks * Stages,
      C::OutputElements * int(sizeof(Bf16)));
}
int main() {
  check_layout<1, 5>();
  check_layout<1, 6>();
  check_layout<2, 3>();
  check_layout<2, 2>();
  check_layout<2, 2, 1>();
  check_layout<2, 2, 2>();
  check_layout<2, 2, 3>();
  check_layout<2, 2, 4>();
  check_layout<2, 2, 5>();
  check_layout<2, 3, 5>();
  check_layout<2, 3, 6>();
  check_layout<2, 3, 8>();
  check_layout<2, 3, 9>();
  check_layout<2, 3, 10>();
  check_layout<2, 3, 11>();
  check_layout<2, 3, 12>();
  check_layout<2, 3, 13>();
  check_layout<2, 3, 14>();
}
