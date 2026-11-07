#pragma once

// A completed acc is consumed in the next wave's prologue, before acc is cleared.
// part is never rotated: its K128 scale promotion finishes before its next writer.
template<int Wave, class Acc>
CUTE_DEVICE void m256_pack_gate(Acc const& acc, uint32_t (&gate)[64]) {
#pragma unroll
  for (int i = 0; i < 64; i += 2)
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(gate[Wave * 32 + i / 2])
                 : "f"(acc(i,Wave)), "f"(acc(i+1,Wave)));
}

CUTE_DEVICE float2 m256_unpack_gate(uint32_t packed) {
  float2 v;
  asm volatile("shl.b32 %0, %2, 16; and.b32 %1, %2, 0xffff0000;"
               : "=f"(v.x), "=f"(v.y) : "r"(packed));
  return v;
}

template<int Wave, int Batch>
CUTE_DEVICE void m256_activate_batch(uint32_t (&gate)[64]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    constexpr int base = Wave * 32 + Batch * 8;
    float2 v = m256_unpack_gate(gate[base+i]);
    // Unpacked values already crossed the GEMM -> BF16 boundary.
    v.x = fminf(v.x, 10.f); v.y = fminf(v.y, 10.f);
    v.x = __fdividef(v.x, 1.f + __expf(-v.x));
    v.y = __fdividef(v.y, 1.f + __expf(-v.y));
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(gate[base+i]) : "f"(v.x), "f"(v.y));
  }
}

template<int Wave>
CUTE_DEVICE void m256_activate_prologue(uint32_t (&gate)[64], int k, int nk) {
  // Four small batches; a short K drains the remaining batches in its final group.
  if (k == 0) m256_activate_batch<Wave,0>(gate);
  if (k == 1 || (nk == 1 && k == 0)) m256_activate_batch<Wave,1>(gate);
  if (k == 2 || (nk <= 2 && k == nk-1)) m256_activate_batch<Wave,2>(gate);
  if (k == 3 || (nk <= 3 && k == nk-1)) m256_activate_batch<Wave,3>(gate);
}

template<int Wave, class C, class Coord, class Acc>
CUTE_DEVICE void m256_output_prologue(typename C::Storage& sm, int wg, bool leader,
    int row, int col, Coord const& coord, Acc& acc, uint32_t (&gate)[64], uint32_t& phase) {
#pragma unroll
  for (int i = 0; i < 64; i += 2) {
    float2 g = m256_unpack_gate(gate[Wave*32+i/2]);
    acc(i,0) = g.x * kstage_up_value(acc(i,0));
    acc(i+1,0) = g.y * kstage_up_value(acc(i+1,0));
  }
  if (leader) { sm.row[wg] = row + wg * 64; sm.col[wg] = col; }
  sm.ready[wg].arrive();
  sm.grant[wg].wait(phase); phase ^= 1;
#pragma unroll
  for (int i = 0; i < 64; i += 2) {
    int r = get<0>(coord(i)) - wg * 64, c = get<1>(coord(i));
    int offset = (c / 64) * 64 * 64 + typename C::OutLayout{}(r, c % 64);
    *reinterpret_cast<__nv_bfloat162*>(sm.output + offset) = __floats2bfloat162_rn(acc(i,0), acc(i+1,0));
  }
  tma_store_fence();
  sm.filled.arrive();
}

template<int Schedule, int Waves, int Chunks, class C, class Pipe, class State, class Coord, class Acc, class Prologue>
CUTE_DEVICE void m256_compute_rotated(GemmKStageArgs const& a, typename C::Storage& sm,
    Pipe& pipe, State& state, int wg, int tn, int nk, Coord const& coord,
    GmmaDescriptor ad, GmmaDescriptor bd, Acc& acc, Prologue prologue) {
  constexpr bool Gate = Waves == 2;
  const uint32_t alo = ad.reg32_[0], blo = bd.reg32_[0];
  auto part = make_tensor<float>(Shape<_64>{});
  cutlass::ConsumerToken next{cutlass::BarrierStatus::WaitAgain};
  auto stage = [&](int k, auto first, auto last) {
    if ((Gate || nk > 256) && k % 256 == 0) {
      cutlass::arch::NamedBarrier::sync(128, wg);
      int lane = threadIdx.x % 128;
#pragma unroll
      for (int off = 0; off < 256; off += 128) {
        int i = k + lane + off;
        if (i < nk) {
          sm.sg[wg][lane + off] = a.sg[size_t(tn) * nk + i];
          sm.su[wg][lane + off] = a.su[size_t(tn) * nk + i];
        }
      }
      cutlass::arch::NamedBarrier::sync(128, wg);
    }
    pipe.consumer_wait(state, next);
    int slot = state.index() * Chunks;
#pragma unroll
    for (int half = 0; half < Chunks; ++half) {
      // Every caller supplies a valid first half; only K256's second half can be a tail.
      if (half != 0 && k + half >= nk) break;
#pragma unroll
      for (int wave = 0; wave < Waves; ++wave) {
        uint32_t aa = alo + ((slot + half) * (128 * Waves) * 128 + wave * 128 * 128) / 16;
        uint32_t bb = blo + (slot + half) * 128 * 128 / 16;
        if constexpr (Schedule == 1) prologue(k + half, wave, first, last);
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          ad.reg32_[0] = aa + q * 2; bd.reg32_[0] = bb + q * 2;
          kstage_wgmma(ad, bd, part, q != 0, cute::make_index_sequence<64>{});
        }
        warpgroup_commit_batch();
        if constexpr (Schedule == 2) prologue(k + half, wave, first, last);
        float ws = Gate ? sm.sg[wg][(k + half) % 256] : sm.su[wg][(k + half) % 256];
        float sf0 = sm.sx[(slot + half) * (128 * Waves) + wave * 128 + get<0>(coord(0))] * ws;
        float sf1 = sm.sx[(slot + half) * (128 * Waves) + wave * 128 + get<0>(coord(2))] * ws;
        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        if (wave == Waves - 1 && (half == Chunks - 1 || k + half + 1 == nk)) {
          pipe.consumer_release(state); ++state;
          next = pipe.consumer_try_wait(state, k + Chunks >= nk);
        }
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          float scale = i % 4 < 2 ? sf0 : sf1;
          if constexpr (decltype(first)::value) {
            if (half == 0) {
              // Create acc only after the old epilogue and the Q result are done.
              asm("fma.rn.f32 %0, %1, %2, 0f00000000;" : "=f"(acc(i,wave)) : "f"(part(i)), "f"(scale));
            } else acc(i,wave) = fmaf(part(i), scale, acc(i,wave));
          } else acc(i,wave) = fmaf(part(i), scale, acc(i,wave));
        }
      }
    }
  };
  if (nk <= Chunks) {
    stage(0, cute::true_type{}, cute::true_type{});
  } else {
    stage(0, cute::true_type{}, cute::false_type{});
    int k = Chunks;
    for (; k + Chunks < nk; k += Chunks)
      stage(k, cute::false_type{}, cute::false_type{});
    stage(k, cute::false_type{}, cute::true_type{});
  }
}

template<int Schedule, int UChunks, class C, class GP, class GS, class UP, class US, class Coord>
CUTE_DEVICE void m256_rotated_consumer(GemmKStageArgs const& a, typename C::Storage& sm,
    GP& gp, GS& gs, UP& up, US& us, int wg, bool leader, int tasks, int mm, int nn, int nk,
    Coord const& coord, GmmaDescriptor ad, GmmaDescriptor bg, GmmaDescriptor bu, uint32_t& phase) {
  auto acc = make_tensor<float>(Shape<_64,_2>{});
  uint32_t gate[64];
  bool pending = false;
  int old_row = 0, old_col = 0;
  for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
    auto tile = tile_coord<true>(task, mm, nn);
    auto gate_head = [&](int k, int wave, auto first, auto last) {
      if constexpr (decltype(first)::value) if (wave == 0 && pending)
        m256_output_prologue<1,C>(sm,wg,leader,old_row+128,old_col,coord,acc,gate,phase);
      // Only the final K has a complete first M wave to convert.
      if constexpr (decltype(last)::value) if (wave == 1) m256_pack_gate<0>(acc,gate);
    };
    m256_compute_rotated<Schedule,2,1,C>(a,sm,gp,gs,wg,tile.n,nk,coord,ad,bg,acc,gate_head);
    auto up0_head = [&](int k, int wave, auto first, auto last) {
      if constexpr (decltype(first)::value) if (k == 0) m256_pack_gate<1>(acc,gate);
      m256_activate_prologue<0>(gate,k,nk);
    };
    m256_compute_rotated<Schedule,1,UChunks,C>(a,sm,up,us,wg,tile.n,nk,coord,ad,bu,acc,up0_head);
    auto up1_head = [&](int k, int wave, auto first, auto last) {
      if constexpr (decltype(first)::value) if (k == 0) m256_output_prologue<0,C>(sm,wg,leader,tile.m*256,tile.n*128,coord,acc,gate,phase);
      m256_activate_prologue<1>(gate,k,nk);
    };
    m256_compute_rotated<Schedule,1,UChunks,C>(a,sm,up,us,wg,tile.n,nk,coord,ad,bu,acc,up1_head);
    pending = true; old_row = tile.m * 256; old_col = tile.n * 128;
  }
  if (pending) m256_output_prologue<1,C>(sm,wg,leader,old_row+128,old_col,coord,acc,gate,phase);
}
