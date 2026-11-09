# 来源与对照口径

`build_instruction_probe.py` / `modal_instruction_probe.py` / `summarize_instruction_probe.py` 是本地 SM90a 指令依赖和重叠微基准。生成独立 CUDA 可执行程序，普通链测 FFMA/FMUL/FADD、EX2、RCP+FADD、BF16x2、整数与共享指针追踪；WGMMA 使用 PTX `m64n128k32.f32.e4m3.e4m3`，SW128 descriptor 的位定义与现有 CuTe 内核一致。没有复制第三方 GEMM 内核，也不改变正式 FFN。借用本仓库 `patch_v10_scale_sass.py` 的 ELF 读取器，对重复函数的 Q 顺序作局部二进制对照，保留物理寄存器、所有算术及不缩短非 Q 固定延迟的控制位。结果是特定编译序列的有效周期，并非 NVIDIA 保证的 ISA latency；近似 SiLU 不包括正式后处理全部 BF16/clamp/特殊值分支，两个 WG 也不等于完整流水中的占用率。

`m256_rotation.cuh` 是本地 M256 融合核的循环旋转对照，不是 DeepGEMM 移植。独立 `libgemm_m256.so` 的 variant2/3 分别将上一组完整结果的后处理放在下一组源码开头、或四条 WGMMA 提交之后；最终机器指令次序仍由 ptxas 决定。G0 的 BF16 打包移入 G1 最后一组，G1 打包移入 U0 首组，SiLU 分批放进 U 计算；U0 完整后处理移入 U1 首组，U1 后处理移入下一 task 的 G 首组，最后单独补写。原 K128 scale promotion 保持在 `part` 复用前，数值边界、输入 stage 数和单 16KiB 输出仲裁协议不变。首末 stage 特化和首 K 直接初始化累加器用于结束旧寄存器的生命周期；仅 K256 第二半保留越界分支。variant0/1 保留原算法，没有手改这些新核的 SASS。

`bench_m256_rotation.py`、`modal_m256_rotation.py`、`summarize_m256_rotation.py` 对比上述两版、冻结的 M256 v6、原融合19及固定 DeepGEMM+vLLM。Graph 是含 scale 准备和 SwiGLU 的 BF16 前半段，不含 Wdown。三项 sanitizer、奇数 K128/短 K、M 尾部、persistent 多 task、最终补写、Graph scale 修改和主尺寸逐位对照作为性能采集门槛；构建、源码、下载报告和捕获的关键 SASS 均核对哈希或指令。沿用下文第三方版本及许可证，不把 source-head 或 issue-first 的名字当作硬件重叠或加速证明。

`gemm_m256.cu` 新增独立融合候选，沿用本目录 CuTe MMA、BF16 clamp/SiLU 边界与 tile 顺序。导出兼容 `GemmKStageArgs` 的 `gemm_kstage_run`，但此独立动态库的 variant0/1 专指 G M256/K128/S4 + 两次 U M128/K128/S6 或 K256/S3，不能混用旧库编号。G 两波共128个FP32累加器，转SiLU后显式打包64个uint32；U每波复用64个FP32累加器和64个part。输入arena在G/U之间别名复用，全部旧empty完成才改布局；两个pipe控制状态独立且跨task连续。新输出协议为ready[2]→单输出warp仲裁→grant[owner]→128次filled→TMA wait.read，metadata在grant前快照，单16KiB槽无CAS；双方未就绪时64ns nanosleep。该协议为本地实现，不是复制DeepGEMM输出调度。新代码只使用PTX和CuTe，没有手补新库SASS；四组UR descriptor以最终SASS为准。

`bench_m256_front_half.py`、`modal_m256_front_half.py`、`summarize_m256_front_half.py` 使用同轮完整前半段Graph与单独NCU主核口径，对照原融合19、固定DeepGEMM+vLLM以及CUTLASS M256+vLLM。继承下文公开源码版本/许可证；三项sanitizer和相同构建hash验证后才允许采集，保留忙轮询构建作同步消融。不能把这些有限候选比较称为穷举SOTA。

`gemm_kstage.cu` 的 variant19（output mode15）在已验证16的K256/S3流水上恢复 BF16 SwiGLU：G完成后按旧FFN的BF16/clamp/SiLU/BF16边界计算，每线程打包32个寄存器跨U保留；U完成后BF16/clamp、逐元素相乘，沿原WG mbarrier/TMA路径只输出H。G不参与输出grant/filled交接，`up`字段在19中表示H，`gate`不写且可为空。独立`gemm_kstage_swiglu`入口给16和DeepGEMM提供相同后处理作为对照；本轮不含FP8量化和down投影。`prepare_kstage_swiglu.py`固定NVCC 13.2.86二进制SHA，验证旧36个GEMM text不变，再把上一轮descriptor准备重排适配到新核的UR20基址和新PC；只改完整K特化，尾部仍用编译器代码。沿用的DeepGEMM思路和MIT来源见下文，没有复制其完整M256调度。`bench_kstage_swiglu.py`验证逐位输出、CPU参考、边界、Graph scale更新和无G写回，`modal_kstage_swiglu.py`以三项sanitizer为性能采集门槛；`summarize_kstage_swiglu.py`核对实际SASS/源码及GEMM工作量、输出TMA减半。历史16和失败预取候选保持原有证据。

`patch_kstage_v16_schedule.py` 延续同一 SHA256 固定构建，对 variant16（完整 K256、output mode12）增加 Q4/LDS 和跨 K128 descriptor 的独立/组合对照。Q4 使用 UR40–43，允许原 UR8–11 先计算 scale 地址；descriptor 候选再使用 UR32/36 两组，在对应 QGMMA 用完后提前准备下一 K128 的偏移，首波 Q1 位置保持原样。该思路参考下述固定 DeepGEMM SASS 中四组 descriptor 的使用后更新；此处沿 K 推进必须更新 A/B，DeepGEMM 跨 M wave 的 B 复用没有照搬。没有增加或删除算术指令，也没有改输入/输出协议。脚本检查消费者 CFG 的空闲 UR、每条指令的定义/使用、窗口出口值、分支入口、原 descriptor 定义到使用的固定间距和修改字节范围，cuobjdump 再核对；这些检查不代替 H200 数值及 sanitizer。仅测试完整 K 特化的调度修改，尾部原样保留；`--suite v16-schedule` 采四个本地对照与 DeepGEMM。另有第二K128 A-scale预取的诊断候选在主尺寸逐位验证失败，未测速，已从可运行入口撤回，失败源码/二进制仅保留在本地证据目录；sanitizer通过不代表数值正确。源行号未重建，以 `patch.json` 的 PC 映射为准。

`patch_kstage_scale_schedule.py` 是同二进制局部调度诊断，只接受 SHA256 `c5ba21524bacfc678d532c03992d2fcfe72dca83cb64ef3288840ccf1a16b956` 的已验证 NVCC 13.2.86 构建。它只改 variant18 的完整 K256 kernel，比较 FMUL 后移、A-scale LDS 穿插于 Q1/Q2 后，以及可选的四组 descriptor；B-scale 预读、算术顺序、输入/输出同步和其余 35 个完整/尾部 kernel 保持原样。前两版仅重排指令并补足固定调度间隔；四 descriptor 版将后续三组定义和 QGMMA 操作数改到消费者路径未使用的 UR32–43，准备放在 Q1 前，保留所有 R 分配和最大 UR 编号。该局部方案没有复制 DeepGEMM 跨 M wave 的准备工作。物理操作数字段和 stall 位来自本目录已有 ELF/SASS 补丁工具及 cuobjdump 核对，不作为 NVIDIA 公开 ISA 保证；依赖/分支检查、定义到使用的间隔、原始 PC→新 PC、每库 SHA 都写入 `patch.json`。原行号表保留，调度分析必须用 PC 映射。H200 上需通过数值、memcheck、synccheck、racecheck 后才进入 Graph/full NCU；`--suite scale-schedule` 为对应入口。二进制改动可复现，不代表性能改善。

`gemm_kstage.cu` 的 variant16/18 descriptor 调用与 variant17/18 scale 加载顺序参考 DeepGEMM `5081f8513af57e61696de4f4f04b0e707ffb503e` 的 `mma/sm90.cuh`、`ptx/ld_st.cuh` 和 `sm90_fp8_gemm_1d2d.cuh`：将 64 个 FP32 累加寄存器展开后调用同一个 CuTe MMA atom，descriptor 低 32 位加 16 字节单位的 stage/K 偏移；B scale 从已发布缓存读取，A scale 等输入 full 后读取。没有复制其 M256 任务调度或输出协议。上游 MIT 许可证见 `licenses/DeepGEMM.txt`。`prepare_kstage_align.py` 只核对和打包原始机器码，不实施 SASS 重排；`patch.json` 中 `changed_bytes=0`。

`gemm_kstage.cu` 是从本目录 v10 顺序 G/U GEMM 和提前 full 查询方式整理的独立诊断。M128、K128/S5、K128/S6 与 K256/S3 共用模板；K256 由两套 K128 TMA 副本组成，每个 K128 独立 scale 累加。CUTLASS/CuTe 版本同下文固定 commit。BF16 输出使用 CuTe 的 128B swizzle 布局和 SM90 TMA store 包装，每个写者做 proxy fence，288 个参与线程通过 named barrier 交接，生产者等待 TMA source read 后允许复用输入 shared。此实现不是从 DeepGEMM 移植输出流水线。`patch_kstage_sass.py` 为记录 SHA 的构建将 Q4 放到 scale FMUL 前；保留 QGMMA 顺序，奇数 K128 尾块特化不改。K256/up 第一半块额外把 VIADD 的 stall 1 改为 5，以保留其结果到下一条 R2UR 的固定延迟；其余控制位不变，补丁清单逐项记录。

`ffn_v10_waves.cuh` 从本目录 v10 的 gate/up 顺序、FP8 scale promotion 和 CuTe TMA 流水线整理而来，只用于无后处理诊断。`--v10-block-m 128/256` 使用同一循环骨架，两个计算 WG 各做一波/两波 M=64 的 WGMMA，所有 wave 共用每线程 64 个 `part`，另保留 64/128 个 FP32 长期累计结果。四 stage、提前 full 查询；只有最后一个 wave 完成后才释放输入 stage。G/U 不同时保留，数值校验使用可选 debug 输出。此方案参考 DeepGEMM `5081f85` 的 M-wave 划分，但未移植其调度器或 epilogue。`patch_v10_scale_sass.py --wave-m` 只接受记录过 SHA 的构建，保持全部 QGMMA 的 K 顺序，M256 第二波将 Q2/Q3/Q4 整段移到 scale FMUL 前；第一波原已提前发出，无需修改。补丁与原二进制、行号映射均保留于 builds。

`ffn_ablation.cu` 的 `FFN_DEEPGEMM_SCALE_ORDER` 诊断开关参考 DeepGEMM `5081f85` 的 `sm90_fp8_gemm_1d2d.cuh`：先读权重 scale，等待 full barrier 后读输入 scale，再提交四条 WGMMA。`load_scale_shared` 沿用其 `ld.shared.f32` 内联 PTX 写法。上游 MIT 许可证保存在 `licenses/DeepGEMM.txt`；该选项只作用于 v10，最终指令位置以各构建 SASS 为准。

`build_wgmma_scale_probe.py` 在构建目录中给固定版本 DeepGEMM `5081f85` 的 `sm90_fp8_gemm_1d2d.cuh` 添加分段时钟和启动相位对照；保留源文件与补丁哈希，不修改原 checkout 或已安装库。`wgmma_scale_probe.cu` 独立实例化相同配置。上游 MIT 许可证见 `licenses/DeepGEMM.txt`。

`build_deepgemm_r2s_probe.py` 与 `deepgemm_r2s_probe.cu` 沿用上述固定来源及启动配置，只给任务边界、最终 BF16 转换、STSM、同步和输出 TMA 提交加时钟。固定输入为 M=2048、N=24576、K=4096，tile 为 256×128×128；每 CTA 最多 12 个任务、8 个计算 warp，时钟最后统一导出。`bench_deepgemm_r2s_probe.py` 检查数值并采集 Graph/NCU，`summarize_deepgemm_r2s_probe.py` 按同一 CTA 的最早起点和最晚终点统计，不能将 8 个 warp 的时间相加。模式 0 的指令及机器码已与 `wgmma-scale-probe-v4` 模式 0 核对一致；模式 1 是有扰动的分段诊断。此实验不修改正式 FFN。

本目录的融合主循环以本地 `docs/ffn.md` 为设计依据，使用 CuTe C++；原来 `/home/tpy/reps/cutlass/ffn.cu` 的学习草稿未修改。最终确认的执行顺序是 gate → up。消费者 WG0/1 沿 token 行分工，WG2 只负责输入 TMA。

- CUTLASS 头文件和 baseline 配置来自本地 commit `91843b71d90737e0a9b86f7d9df213cff5a3526f`。`cutlass_baseline.cu` 改编 example 67 的 Hopper groupwise 配置，scale 粒度为 `(1,128,128)`；保留 BSD-3-Clause 许可证于 `licenses/CUTLASS.txt`。分别编译 M tile=128 和 256、N tile=128、cluster=1×2 的 cooperative 路径。
- DeepGEMM 对照固定官方 commit `5081f8513af57e61696de4f4f04b0e707ffb503e`，版本 2.8.2。仅在远端 CPU 下载、编译 host extension；Hopper kernel 的首次 JIT 在基准 warmup 中进行，计入租用成本，不计入稳态 CUDA Event 延迟。第三方 checkout 未放到本地工作树。
- 第一次尝试使用 `sgl-kernel 0.3.21` 携带的 DeepGEMM 动态库，遇到缺少 CUDA 12 runtime 和 PyTorch ABI 不匹配。该路径没有得到有效性能结果，已换为上述源码构建。失败日志保留。
- Mini 的数值参考来自 `python/minisgl/models/glm5_flash.py` 的 `MLP.forward`：BF16 gate/up，clamp，BF16 SiLU 输出，再做 BF16 乘积。独立公共 epilogue 和融合版都保留这些边界。
- 本地 SGLang commit `f93a6ba0047416b08202a3524580842413eb2036` 的 `silu_and_mul_contig_post_quant` 默认把 SiLU 和乘积留在 FP32 再量化，与上述 Mini 数值路径不同。因此本次使用相同语义的公共 epilogue，比的是主流 GEMM 后端组成的完整前半段，不声称测了完整 SGLang 原生 MLP 或服务吞吐。

参考链接：

- [DeepGEMM 固定版本](https://github.com/deepseek-ai/DeepGEMM/tree/5081f8513af57e61696de4f4f04b0e707ffb503e)
- [CUTLASS example 67](https://github.com/NVIDIA/cutlass/tree/91843b71d90737e0a9b86f7d9df213cff5a3526f/examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling)
- [FlashInfer 的 Hopper blockscale 接口](https://docs.flashinfer.ai/generated/flashinfer.gemm.fp8_blockscale_gemm_sm90.html)：有 SM90 路径，不能把仅支持其他架构的通用 blockscale 接口直接当成 Hopper 对照。
- [Modal 价格](https://modal.com/pricing)：2026-10-29 核对 H200 $0.001261/s、CPU $0.0000131/core/s、内存 $0.00000222/GiB/s。实际费用以按 app 汇总的账单为准。

初始工作树和未采用的打包 DeepGEMM 记录见 `../../artifacts/ffn-h200/evidence/source-provenance.json`；最终采用的二进制、远端上游 DeepGEMM 动态库、harness 和账单快照见 `source-provenance-final.json`，各构建细节见对应 `build.json`。初始记录中的 bundled DeepGEMM 不是最终被测版本。主流库的作者性能数字没有混入本机测量。


## Public BF16 front-half comparison (2026-11-06)

`build_public_swiglu.py` extracts the original device bodies from vLLM `11199bcb7872a7d5bd39a59c81402ef3edc6f434` (`csrc/activation_kernels.cu` plus unchanged `cuda_vec_utils.cuh`) and SGLang `0afb736d0aab96e3ab80b4c54a376213a1db67a6` (`python/sglang/kernels/jit/csrc/deepseek_v4/silu_and_mul_masked_post_quant.cuh`). Both are Apache-2.0; see `licenses/vLLM-public-activation.txt` and `licenses/SGLang-public-activation.txt`. The build preserves downloaded files, licenses, commit URLs and SHA256 in `build.json`. Only a C ABI launch adapter is supplied; SGLang additionally uses a BF16-only type/cast adapter, its original integer-storage `AlignedVector` from `sgl_kernel/vec.cuh`, and disables PDL. The initial floating-storage compatibility vector scalarized and is retained only as superseded evidence; v2 restores the upstream vector before the final rerun. The original kernel arithmetic and thread/grid formulas are preserved. This is a public device-kernel extraction, not a benchmark of installed full vLLM/SGLang frameworks.

vLLM's vector path rounds SiLU to BF16 before multiplication and matches our existing numerical boundaries. SGLang keeps that intermediate in FP32 and is explicitly a separate semantic comparison. Both clamp G above 10 and U to [-10,10]. `bench_front_half_public.py` checks edge shapes, clamp values and guard regions, compares complete main-shape outputs, and measures input-scale preparation + GEMM + activation to BF16 H, without output quantization or Wdown. DeepGEMM remains pinned to `5081f8513af57e61696de4f4f04b0e707ffb503e`; the existing CUTLASS example-67 adapter is additionally rebuilt against independent current checkout `b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd` for M128/M256. These are bounded candidate comparisons, not an exhaustive SOTA search or a claim that every CUTLASS schedule has been tuned.

## Paired G64/U64 SM90 blockwise SwiGLU (2026-11-09)

`cutlass_paired_swiglu.cu` reuses CUTLASS commit `91843b71d90737e0a9b86f7d9df213cff5a3526f` example-67 cooperative blockwise mainloop and persistent scheduler, with a local paired epilogue. Its weight/scale pack and H200 comparison are in `bench_cutlass_paired.py`; `modal_cutlass_paired.py` gates timing on sanitizer checks. The copied file under `cutlass_overrides/` retains CUTLASS's BSD-3-Clause header and changes the N128/N64 B-scale producer to one copying lane after H200 racecheck reported simultaneous writes. It is included ahead of upstream headers only for this experiment; the external CUTLASS checkout is not modified. License: `licenses/CUTLASS.txt`. Build hashes and resource data are in `artifacts/ffn-h200/builds/cutlass-paired-swiglu-m{128,256}-v4/build.json`. After the fix, small-input memcheck, racecheck and synccheck passed; full-shape output/graph checks and paired timings are in `artifacts/ffn-h200/evidence/ffn-cutlass-paired-m128-m256-m1024-d4096-i3072-graph-02/bench.json`.

`build_cutlass_paired.py --tag <new-tag>` builds both tile sizes against the pinned CUTLASS checkout without changing it, checks the compiler's spill report and validates the host-side layout mapping. It refuses to overwrite existing build artifacts. The optional output slots use one private 8 KiB slot per consumer warpgroup; the benchmark excludes the one-time weight and scale packing.
