# RTX 3070 寄存器依赖与分阶段计时

两个独立的单 warp 微基准，不修改 FFN，不启动云端任务：

- `store_compute_phases.cu`：计算 A → 16 条 A store → 独立 FMA/MMA → 再写 A 寄存器 → B store。
- `register_compute_phases.cu`：shared scale → 寄存器 → 乘法/exp2 → 独立 MMA → C=A+B → C store。

每个都比较有/无阶段时钟的版本。前者用于看区间，后者用于判断收益；时钟读数本身不保证前面的计算或写回完成。

## 运行

在仓库根目录执行，使用 CUDA 13.2、SM86 和 Python 标准库：

```bash
python experiments/ffn-h200/run_store_compute_phases.py \
  --output artifacts/register-overlap/store-new --samples 21 --rounds 1024
python experiments/ffn-h200/run_register_compute_phases.py \
  --output artifacts/register-overlap/compute-new --samples 21 --rounds 1024
```

第一个脚本完整扫描 546 组；`--quick` 缩小 B 长度集合。第二个扫描 64 组。GPU 任务串行且有超时；每组先检查全部输出及两端哨兵，预热 8 次，再计时。写回实验与 CPU 参考逐位比较；exp2 实验使用 `max(1e-6, abs(reference)*3e-7)` 容差。

生成 `source.cu`、构建命令、cubin、SASS、依赖控制字段、修改清单、原始样本和汇总。使用新的输出目录保留历史证据。

## 对照改变了什么

写回实验的 `phase_*` 是基线；`guard_*` 在相同位置增加空 asm 的 `+f` 读写约束；`live_*` 让写地址在 B 之后仍有实际用途。后者也改变输出布局，不能将 `phase` 与 `live` 的全部差值归因于一个寄存器。

同一个 kernel 的运行时 `mask` 控制有效写入：`0` 全关、`0xffff` 开 A 的 16 条、`0x10000` 只开 B、`0x1ffff` 全开。关闭谓词不删除地址、谓词及 store 指令。编译时定义 `OMIT_OUTPUT_STORES` 才真正删除循环内两类 store；相应运行必须使用 mask=0。

`early.cubin` 仅在 A store 后的一个无谓词指令上增加 read-barrier 等待位。原有等待全部保留，没有移动指令或改寄存器。计算实验则给 LDS / MUFU 的 write-barrier 增加提前等待。它们是诊断对照，不是源码约束 API。字段定义依据固定版本 [CuAssembler](third_party/cuassembler/README.md)，并非 NVIDIA 公开 SASS 规范；工具对本次编译形态做断言，不支持任意 kernel 的自动改写。

计算实验 plain 版的 SFU 提前等待放在进入 B 后的首条 IMAD：B=0 会跳过它，所以该点不能作为 SFU 提前等待的对照。最初把等待位放在紧邻的 MOV / 谓词 BRA 上没有测到变化，最终选择由计时和 NCU 确认生效的位置；不能用那个失败对照推断延迟为零。

## 原始数字的含义

每个 `samples` 行有 9 项，全是整数 SM clock 周期：

```text
[循环窗口, 最后 fence 窗口, 两者合计, 阶段0, 阶段1, …, 阶段5]
```

阶段数据是各轮区间之和。写回实验依次为 A计算、A写回、B计算、再次计算A、B写回、计时累加；计算实验依次为 LDS发射、scale/exp、B、A+B、C写回、计时累加。阶段之间还有未划入的循环/计时控制，不能要求六项之和等于整核时间。

汇总除 fence 项外均除以 rounds，单位 cycles/轮；fence 是一次 kernel 末尾的 cycles。无插桩版阶段项为 0。`membar.gl` 测的是内存排序完成到随后读时钟的窗口，不能叫数据抵达 DRAM 的时刻。CUDA Event 时间包含额外的结果记录及完整 kernel，不能与内部区间直接相减。

## 单独检查或采集 NCU

```bash
# store-new 是上面的输出目录；十七轮用于小规模检查。
compute-sanitizer --tool memcheck --error-exitcode 9 \
  artifacts/register-overlap/store-new/run \
  artifacts/register-overlap/store-new/early.cubin live_mma_plain 17 3 16 1 0xffff

# 1 次正确性运行 + 8 次预热后，采集第一个计时 launch。
ncu --set full --clock-control none --cache-control none \
  --launch-skip 9 --launch-count 1 \
  --metrics smsp__warps_issue_stalled_long_scoreboard.sum \
  --export artifacts/register-overlap/store-new/store-sm86-r1024-b32-a16-early-full-01 \
  artifacts/register-overlap/store-new/run \
  artifacts/register-overlap/store-new/early.cubin live_mma_plain 1024 32 16 1 0xffff
```

本地实验报告与原始测量保存在 `docs/glm53_flash/24_register_overlap_phases_3070.md` 和 `artifacts/store-compute-overlap-3070/20261104-phases-v1/`，按项目约定不随源码提交。结果仅限单 warp SM86；Hopper WGMMA 的 group 提交/等待需要另行验证。
