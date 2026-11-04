// Included by mma_exp_store_volume.cu with -DVOLUME_SM_PROBE=1.
// Same MMA inputs, exp, C formula and 16-copy store family as document 20.
// The grouped store helper is retained from mma_dynamic_stride_grouped.cu.
#include <numeric>
#include <random>
#include <string>

__device__ __forceinline__ void sm_store_grouped16(
    float* out, int round, const Result& c, int amount, int copy_stride, int lane) {
  float* base = out + round * (kCopies * kTile) + lane * 4;
#pragma unroll
  for (int copy = 0; copy < kCopies; copy += 16) {
    float* d0 = base + (copy + 0) * copy_stride;
    float* d1 = base + (copy + 1) * copy_stride;
    float* d2 = base + (copy + 2) * copy_stride;
    float* d3 = base + (copy + 3) * copy_stride;
    float* d4 = base + (copy + 4) * copy_stride;
    float* d5 = base + (copy + 5) * copy_stride;
    float* d6 = base + (copy + 6) * copy_stride;
    float* d7 = base + (copy + 7) * copy_stride;
    float* d8 = base + (copy + 8) * copy_stride;
    float* d9 = base + (copy + 9) * copy_stride;
    float* d10 = base + (copy + 10) * copy_stride;
    float* d11 = base + (copy + 11) * copy_stride;
    float* d12 = base + (copy + 12) * copy_stride;
    float* d13 = base + (copy + 13) * copy_stride;
    float* d14 = base + (copy + 14) * copy_stride;
    float* d15 = base + (copy + 15) * copy_stride;
    asm volatile(
        "{ .reg .pred p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15; .reg .u32 i1,i2,i3,i4,i5,i6,i7,i8,i9,i10,i11,i12,i13,i14,i15;\n"
        "setp.lt.u32 p0, %20, %21;\n"
        "add.u32 i1, %20, 1; setp.lt.u32 p1, i1, %21;\n"
        "add.u32 i2, %20, 2; setp.lt.u32 p2, i2, %21;\n"
        "add.u32 i3, %20, 3; setp.lt.u32 p3, i3, %21;\n"
        "add.u32 i4, %20, 4; setp.lt.u32 p4, i4, %21;\n"
        "add.u32 i5, %20, 5; setp.lt.u32 p5, i5, %21;\n"
        "add.u32 i6, %20, 6; setp.lt.u32 p6, i6, %21;\n"
        "add.u32 i7, %20, 7; setp.lt.u32 p7, i7, %21;\n"
        "add.u32 i8, %20, 8; setp.lt.u32 p8, i8, %21;\n"
        "add.u32 i9, %20, 9; setp.lt.u32 p9, i9, %21;\n"
        "add.u32 i10, %20, 10; setp.lt.u32 p10, i10, %21;\n"
        "add.u32 i11, %20, 11; setp.lt.u32 p11, i11, %21;\n"
        "add.u32 i12, %20, 12; setp.lt.u32 p12, i12, %21;\n"
        "add.u32 i13, %20, 13; setp.lt.u32 p13, i13, %21;\n"
        "add.u32 i14, %20, 14; setp.lt.u32 p14, i14, %21;\n"
        "add.u32 i15, %20, 15; setp.lt.u32 p15, i15, %21;\n"
        "@p0 st.global.v4.f32 [%0], {%16,%17,%18,%19};\n"
        "@p1 st.global.v4.f32 [%1], {%16,%17,%18,%19};\n"
        "@p2 st.global.v4.f32 [%2], {%16,%17,%18,%19};\n"
        "@p3 st.global.v4.f32 [%3], {%16,%17,%18,%19};\n"
        "@p4 st.global.v4.f32 [%4], {%16,%17,%18,%19};\n"
        "@p5 st.global.v4.f32 [%5], {%16,%17,%18,%19};\n"
        "@p6 st.global.v4.f32 [%6], {%16,%17,%18,%19};\n"
        "@p7 st.global.v4.f32 [%7], {%16,%17,%18,%19};\n"
        "@p8 st.global.v4.f32 [%8], {%16,%17,%18,%19};\n"
        "@p9 st.global.v4.f32 [%9], {%16,%17,%18,%19};\n"
        "@p10 st.global.v4.f32 [%10], {%16,%17,%18,%19};\n"
        "@p11 st.global.v4.f32 [%11], {%16,%17,%18,%19};\n"
        "@p12 st.global.v4.f32 [%12], {%16,%17,%18,%19};\n"
        "@p13 st.global.v4.f32 [%13], {%16,%17,%18,%19};\n"
        "@p14 st.global.v4.f32 [%14], {%16,%17,%18,%19};\n"
        "@p15 st.global.v4.f32 [%15], {%16,%17,%18,%19}; }"
        :: "l"(d0), "l"(d1), "l"(d2), "l"(d3), "l"(d4), "l"(d5), "l"(d6), "l"(d7), "l"(d8), "l"(d9), "l"(d10), "l"(d11), "l"(d12), "l"(d13), "l"(d14), "l"(d15),
           "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]),
           "r"(copy), "r"(amount) : "memory");
  }
}

__device__ __forceinline__ Operands sm_load_operands(const __half* x, const __half* w, int lane) {
  const int group = lane / 4, pair = 2 * (lane % 4);
  Operands p;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = group + (i % 2) * 8, col = pair + (i / 2) * 8;
    p.x[i] = pack(x[row * 16 + col], x[row * 16 + col + 1]);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = pair + i * 8, col = group;
    p.w[i] = pack(w[row * 8 + col], w[(row + 1) * 8 + col]);
  }
  return p;
}
// Runtime B length keeps register allocation and instruction order identical
// throughout the length sweep. Every B iteration still contributes to C.
__device__ __forceinline__ Result sm_compute_c(
    const Operands& pa, const Operands& pb, int round, int b_steps) {
  float sa = float(round) * 0x1p-12f, sb = float(round) * 0x1p-13f;
  Result a{{sa, sa, sa, sa}}, b{{sb, sb, sb, sb}}, c;
  mma(a, pa);
#pragma unroll
  for (int i = 0; i < 4; ++i) a.v[i] = __expf(a.v[i]);
#pragma unroll 1
  for (int j = 0; j < b_steps; ++j) mma(b, pb);
#pragma unroll
  for (int i = 0; i < 4; ++i) c.v[i] = __fadd_rn(a.v[i], b.v[i]);
  return c;
}

template<bool Grouped>
__device__ __forceinline__ void sm_store(
    float* out, int r, const Result& c, int amount, int stride, int lane) {
  if constexpr (Grouped) {
    sm_store_grouped16(out, r, c, amount, stride, lane);
  } else {
    // store_c uses threadIdx.x. Remove its warp offset because out already
    // points at this warp's independent [round, copy, lane, component] region.
    store_c<1>(out - (threadIdx.x / 32) * kTile, r, c, amount, 4, stride);
  }
}

template<bool Rotated, bool Grouped, bool KeepOldC>
__device__ __forceinline__ void sm_body(
    const __half* inputs, float* out, float* final_c, unsigned long long* timing,
    unsigned* placement, int rounds, int b_steps, int amount, int stride) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  inputs += warp * 768;
  out += warp * rounds * kCopies * kTile;
  const auto pa = sm_load_operands(inputs, inputs + 256, lane);
  const auto pb = sm_load_operands(inputs + 384, inputs + 640, lane);
  // One block: all four warps are resident on the same SM. No barriers or
  // clocks inside the measured loop; all warps start after this common barrier.
  __syncthreads();
  const auto begin = phase_clock();
  Result c;
  if constexpr (Rotated) {
    c = sm_compute_c(pa, pb, 0, b_steps);
#pragma unroll 1
    for (int r = 1; r < rounds; ++r) {
      sm_store<Grouped>(out, r - 1, c, amount, stride, lane);
      Result next = sm_compute_c(pa, pb, r, b_steps);
      if constexpr (KeepOldC) {
        // Runtime-disabled observation keeps OLD C and the final store address
        // live until NEW C exists. Unlike an empty asm, this survives into PTX.
        // Valid test amounts are 0..16, so this candidate store is never active.
        float* last_address = out + (r-1)*kCopies*kTile + 15*stride + lane*4;
        asm volatile("{ .reg .pred keep,disabled,ready;\n"
                     "setp.eq.u32 disabled,%5,0xffffffff;\n"
                     "setp.ne.f32 ready,%6,0f00000000;\n"
                     "and.pred keep,disabled,ready;\n"
                     "@keep st.global.v4.f32 [%0],{%1,%2,%3,%4}; }"
          :: "l"(last_address), "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]),
             "f"(c.v[3]), "r"(amount), "f"(next.v[0]) : "memory");
      }
      c = next;
    }
    sm_store<Grouped>(out, rounds - 1, c, amount, stride, lane);
  } else {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      c = sm_compute_c(pa, pb, r, b_steps);
      sm_store<Grouped>(out, r, c, amount, stride, lane);
    }
  }
  const auto issued = phase_clock();
  asm volatile("membar.gl;" ::: "memory");
  const auto end = phase_clock();
  store_all(final_c + threadIdx.x * 4, c);
  if (lane == 0) {
    timing[warp * 3] = begin;
    timing[warp * 3 + 1] = issued;
    timing[warp * 3 + 2] = end;
    unsigned sm, hw_warp;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(hw_warp));
    placement[warp * 2] = sm;
    placement[warp * 2 + 1] = hw_warp;
  }
}
#define SM_KERNEL(name, rotated, grouped, keep)                                \
extern "C" __global__ void name(const __half* inputs, float* out, float* final,   \
    unsigned long long* timing, unsigned* placement, int rounds, int b_steps,   \
    int amount, int stride) {                                                  \
  sm_body<rotated,grouped,keep>(inputs,out,final,timing,placement,rounds,b_steps, \
                          amount,stride);                                     \
}
SM_KERNEL(volume_sm_direct, false, false, false)
SM_KERNEL(volume_sm_rotated, true, false, false)
SM_KERNEL(volume_sm_grouped_direct, false, true, false)
SM_KERNEL(volume_sm_grouped_rotated, true, true, false)
SM_KERNEL(volume_sm_live_rotated, true, true, true)
#undef SM_KERNEL
// Distinct copies at compile-time offsets remove per-copy address updates.
extern "C" __global__ void volume_sm_fixed_stride_live(
    const __half* inputs, float* out, float* final,
    unsigned long long* timing, unsigned* placement, int rounds, int b_steps,
    int amount, int stride) {
  sm_body<true,true,true>(inputs,out,final,timing,placement,rounds,b_steps,amount,kTile);
}

#ifndef VOLUME_SM_DEVICE_ONLY
constexpr int SmMaxWarps = 4, SmMaxRounds = 1024;
constexpr int SmModes = 6;
const char* sm_names[] = {"direct", "rotated", "grouped_direct", "grouped_rotated", "live_rotated", "fixed_stride_live"};
struct SmBuffers {
  __half* input; float *out, *final_c;
  unsigned long long* timing; unsigned* placement;
  std::vector<__half> host_input;
  SmBuffers() : host_input(SmMaxWarps * 768) {
    uint32_t seed = 0x8a53c117;
    if (const char* s = std::getenv("VOLUME_SEED")) seed = std::strtoul(s,nullptr,0);
    for (auto& x : host_input) {
      seed = seed * 1664525u + 1013904223u;
      x = __float2half(float(int((seed >> 16) % 15) - 7) / 64.f);
    }
    CUDA(cudaMalloc(&input,host_input.size()*sizeof(__half)));
    CUDA(cudaMemcpy(input,host_input.data(),host_input.size()*sizeof(__half),cudaMemcpyHostToDevice));
    CUDA(cudaMalloc(&out,(SmMaxWarps*SmMaxRounds*kCopies*kTile+2*kGuard)*sizeof(float)));
    CUDA(cudaMalloc(&final_c,SmMaxWarps*kTile*sizeof(float)));
    CUDA(cudaMalloc(&timing,SmMaxWarps*3*sizeof(*timing)));
    CUDA(cudaMalloc(&placement,SmMaxWarps*2*sizeof(*placement)));
  }
  ~SmBuffers() { cudaFree(input); cudaFree(out); cudaFree(final_c); cudaFree(timing); cudaFree(placement); }
};
void sm_launch(SmBuffers& d,int mode,int warps,int rounds,int steps,int amount,int stride) {
#define SM_RUN(name) name<<<1,warps*32>>>(d.input,d.out+kGuard,d.final_c,d.timing,d.placement,rounds,steps,amount,stride)
  switch(mode) {
    case 0: SM_RUN(volume_sm_direct); break;
    case 1: SM_RUN(volume_sm_rotated); break;
    case 2: SM_RUN(volume_sm_grouped_direct); break;
    case 3: SM_RUN(volume_sm_grouped_rotated); break;
    case 4: SM_RUN(volume_sm_live_rotated); break;
    case 5: SM_RUN(volume_sm_fixed_stride_live); break;
    default: std::abort();
  }
#undef SM_RUN
  CUDA(cudaGetLastError());
}
std::array<unsigned,8> sm_placement(SmBuffers& d,int warps) {
  std::array<unsigned,8> result{};
  CUDA(cudaMemcpy(result.data(),d.placement,warps*2*sizeof(unsigned),cudaMemcpyDeviceToHost));
  for(int w=1;w<warps;++w) if(result[w*2]!=result[0]) std::abort();
  return result;
}
void sm_check(SmBuffers& d,int warps,int rounds,int steps) {
  const size_t count=size_t(warps)*rounds*kCopies*kTile+2*kGuard;
  std::vector<float> blank(count,kCanary),expected(count),actual(count),final(warps*kTile);
  std::vector<float> reference(warps*rounds*kTile),last(warps*kTile);
  CUDA(cudaMemcpy(d.out,blank.data(),count*sizeof(float),cudaMemcpyHostToDevice));
  sm_launch(d,0,warps,rounds,steps,1,kTile);
  CUDA(cudaMemcpy(actual.data(),d.out,count*sizeof(float),cudaMemcpyDeviceToHost));
  for(int w=0;w<warps;++w) for(int r=0;r<rounds;++r)
    std::copy_n(actual.data()+kGuard+(w*rounds+r)*kCopies*kTile,kTile,
                reference.data()+(w*rounds+r)*kTile);
  double max_error=0;
  for(int w=0;w<warps;++w) for(int lane=0;lane<32;++lane) for(int v=0;v<4;++v) {
    int row=lane/4+(v/2)*8,col=(lane%4)*2+v%2;
    const __half* x=d.host_input.data()+w*768;
    double a=0,b=0;
    for(int k=0;k<16;++k) {
      a+=double(__half2float(x[row*16+k]))*__half2float(x[256+k*8+col]);
      b+=double(__half2float(x[384+row*16+k]))*__half2float(x[640+k*8+col]);
    }
    for(int r=0;r<rounds;++r) {
      double want=std::exp(a+double(r)/4096)+steps*b+double(r)/8192;
      float got=reference[(w*rounds+r)*kTile+lane*4+v];
      max_error=std::max(max_error,std::abs(got-want));
      if(!std::isfinite(got)||std::abs(got-want)>2e-6+2e-6*std::abs(want)) {
        std::fprintf(stderr,"CPU FAIL w=%d r=%d b=%d got=%.9g want=%.9g\n",w,r,steps,got,want);std::exit(2);
      }
    }
    last[w*kTile+lane*4+v]=reference[(w*rounds+rounds-1)*kTile+lane*4+v];
  }
  int comparisons=0;
  for(int amount:{0,1,16}) for(int stride:{0,kTile}) {
    expected=blank;
    for(int w=0;w<warps;++w) for(int r=0;r<rounds;++r) for(int c=0;c<amount;++c)
      std::copy_n(reference.data()+(w*rounds+r)*kTile,kTile,
        expected.data()+kGuard+(w*rounds+r)*kCopies*kTile+c*stride);
    for(int mode=0;mode<SmModes;++mode) {
      if(mode==5 && stride!=kTile) continue;
      CUDA(cudaMemcpy(d.out,blank.data(),count*sizeof(float),cudaMemcpyHostToDevice));
      sm_launch(d,mode,warps,rounds,steps,amount,stride);
      CUDA(cudaMemcpy(actual.data(),d.out,count*sizeof(float),cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(final.data(),d.final_c,final.size()*sizeof(float),cudaMemcpyDeviceToHost));
      if(std::memcmp(actual.data(),expected.data(),count*sizeof(float)) ||
         std::memcmp(final.data(),last.data(),last.size()*sizeof(float))) {
        std::fprintf(stderr,"OUTPUT FAIL warps=%d r=%d b=%d mode=%s amount=%d stride=%d\n",warps,rounds,steps,sm_names[mode],amount,stride);std::exit(2);
      }
      sm_placement(d,warps); ++comparisons;
    }
  }
  std::printf("CHECK warps=%d rounds=%d B=%d comparisons=%d cpu_fp64=PASS bitwise=PASS untouched=PASS canaries=PASS same_sm=PASS max_abs=%.9g\n",warps,rounds,steps,comparisons,max_error);
}
struct SmCell {int mode,steps,amount,stride;};
void sm_bench(SmBuffers& d,int warps,int rounds,int samples,int max_b) {
  std::vector<SmCell> cells;
  int selected_mode=std::getenv("VOLUME_MODE")?std::atoi(std::getenv("VOLUME_MODE")):-1;
  if(selected_mode < -1 || selected_mode >= SmModes) {
    std::fprintf(stderr,"VOLUME_MODE must be 0..%d\n",SmModes-1);
    std::exit(2);
  }
  for(int steps:{1,8,32,128,512}) if(steps<=max_b)
    for(int mode=0;mode<SmModes;++mode) for(int stride:{0,kTile}) for(int amount:{0,1,16})
      if((selected_mode<0||mode==selected_mode) && (mode!=5||stride==kTile))
        cells.push_back({mode,steps,amount,stride});
  std::vector<std::vector<double>> ticks(cells.size()),issued(cells.size());
  std::vector<int> order(cells.size());std::iota(order.begin(),order.end(),0);
  std::mt19937 rng(1234567);
  for(int warm=0;warm<3;++warm) for(auto c:cells)
    sm_launch(d,c.mode,warps,rounds,c.steps,c.amount,c.stride);
  CUDA(cudaDeviceSynchronize());
  for(int rep=0;rep<samples;++rep) {
    std::shuffle(order.begin(),order.end(),rng);
    for(int idx:order) {
      auto c=cells[idx];sm_launch(d,c.mode,warps,rounds,c.steps,c.amount,c.stride);
      std::array<unsigned long long,12> ts{};
      CUDA(cudaMemcpy(ts.data(),d.timing,warps*3*sizeof(*d.timing),cudaMemcpyDeviceToHost));
      auto begin=ts[0],end=ts[2],issue=ts[1];
      for(int w=1;w<warps;++w) {begin=std::min(begin,ts[w*3]);end=std::max(end,ts[w*3+2]);issue=std::max(issue,ts[w*3+1]);}
      ticks[idx].push_back(double(end-begin)/rounds);
      issued[idx].push_back(double(issue-begin)/rounds);
    }
  }
  auto placement=sm_placement(d,warps);
  for(size_t idx=0;idx<cells.size();++idx) {
    auto c=cells[idx];auto sorted=ticks[idx],sorted_i=issued[idx];
    std::sort(sorted.begin(),sorted.end());std::sort(sorted_i.begin(),sorted_i.end());
    std::printf("RESULT {\"warps\":%d,\"rounds\":%d,\"B\":%d,\"mode\":\"%s\",\"amount\":%d,\"stride\":%d,\"cycles_per_round\":%.6f,\"issued_cycles_per_round\":%.6f,\"p10\":%.6f,\"p90\":%.6f,\"samples\":[",warps,rounds,c.steps,sm_names[c.mode],c.amount,c.stride,sorted[samples/2],sorted_i[samples/2],sorted[samples/10],sorted[samples*9/10]);
    for(int j=0;j<samples;++j)std::printf("%s%.6f",j?",":"",ticks[idx][j]);
    std::printf("],\"last_placement\":[");
    for(int w=0;w<warps;++w)std::printf("%s[%u,%u]",w?",":"",placement[w*2],placement[w*2+1]);
    std::puts("]}");
  }
}
int main(int argc,char** argv) {
  std::string action=argc>1?argv[1]:"";
  int warps=argc>2?std::atoi(argv[2]):4;
  if(warps!=1 && warps!=4) return 2;
  cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));
  if(prop.major!=8||prop.minor!=6){std::fprintf(stderr,"Requires SM86\n");return 2;}
  std::printf("DEVICE %s sm_86 block_threads=%d clocks=unlocked\n",prop.name,warps*32);
  SmBuffers d;
  if(action=="--check") {
    for(int r:{1,2,17})for(int b:{1,8,32,128,512})sm_check(d,warps,r,b);
    for(int b:{1,512})sm_check(d,warps,1024,b);
  } else if(action=="--bench") {
    int rounds=argc>3?std::atoi(argv[3]):1024,samples=argc>4?std::atoi(argv[4]):51,max_b=argc>5?std::atoi(argv[5]):512;
    if(rounds<1||rounds>1024||samples<3||samples>101||max_b<1||max_b>512)return 2;
    sm_bench(d,warps,rounds,samples,max_b);
  } else if(action=="--profile" && argc==7) {
    int mode=std::atoi(argv[3]),steps=std::atoi(argv[4]),amount=std::atoi(argv[5]),stride=std::atoi(argv[6]);
    if(mode<0||mode>=SmModes||steps<1||steps>512||(amount!=0&&amount!=1&&amount!=16)||(stride!=0&&stride!=128))return 2;
    if(mode==5 && stride!=kTile)return 2;
    sm_launch(d,mode,warps,1024,steps,amount,stride);CUDA(cudaDeviceSynchronize());
    auto where=sm_placement(d,warps);
    for(int w=0;w<warps;++w)std::printf("PLACEMENT warp=%d sm=%u hardware_warp=%u\n",w,where[w*2],where[w*2+1]);
  } else {std::fprintf(stderr,"Usage: %s --check [1|4] | --bench [warps rounds samples max_B] | --profile warps mode B amount stride\n",argv[0]);return 2;}
}
#endif
