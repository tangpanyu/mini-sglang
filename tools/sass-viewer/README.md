# CUDA 汇编阅读器

把自己的 `.cubin` 或包含 CUDA 镜像的 `.so` 导入，选择 GPU 架构和 kernel，用浏览器查看源码、PTX、SASS 以及基本块的前驱和后继。生成的 HTML 包含已加载的源码，可以单独复制并离线打开。

这个目录可单独复制到其他工程；不依赖 FFN 文件或 Python 第三方包。需要 Python 3.9+ 和 CUDA Toolkit 的 `nvdisasm`、`cuobjdump`；`cu++filt` 用于显示解码后的 C++ 函数名。导入时不执行你的算子，也不要求本机有对应型号的 GPU。

## 启动与使用

在仓库根目录运行：

```bash
python tools/sass-viewer/sass_viewer.py
```

程序监听 `http://127.0.0.1:8765` 并尝试打开浏览器。粘贴本机二进制文件路径，点击“读取 kernel 列表”，选择 GPU 镜像和 kernel，再点“打开所选 kernel”。可按函数名、模板参数或 ELF 符号编号筛选。

源码目录可填多个，一行一个。它限定工具允许打包的源码范围，不会按同名文件猜配。比如编译记录为 `/build/project/kernel.cu`，实际文件在 `/home/me/project/kernel.cu`，在高级输入填写：

```text
/build/project => /home/me/project
```

这样只把原路径的目录前缀替换成明确指定的本地目录。文件按加载时的内容嵌入 HTML，并标为“当前文件，未核对原构建版本”。若已有保存哈希的 `source-map.json`，可直接提供该清单；生成时会检查哈希。CUTLASS 和 CUDA 头文件不在指定目录里时会显示缺失，SASS 阅读仍可使用。

在阅读器中点击 SASS、源码行或 PTX 查看关联；点击前驱、后继或分支目标继续走控制流。默认显示源码与 SASS，PTX 用按钮展开。右上角可导出完整 HTML；离线文件里的代码和跳转可用，原始证据文件链接需要保留生成目录中的其他文件。

输入副本和报告默认放在 `~/.cache/sass-viewer`，每次导入/生成使用独立 ID。关闭终端或按 Ctrl+C 停止服务，已导出的 HTML 不受影响。可指定目录和端口：

```bash
python tools/sass-viewer/sass_viewer.py --workspace /tmp/my-sass serve --port 8766 --no-open
```

## 它需要理解多少 SASS

机器码解码由 `nvdisasm` 完成，基本块与控制流来自 `nvdisasm -bbcfg -poff`。阅读器保存每条指令的原文、地址和谓词，再索引节点和边；未知操作码也能原样展示，不需要自己实现全部指令集。

源码与 PTX 的关联依赖编译器留下的行号和内联调用链。行号是地址区间，不能自动当作逐条语义对应。例如 `LDS` 后插入 `QGMMA`，但没有新的行号记录，这条 `QGMMA` 就只能标为区间参考。工具将行号起点、继承的区间位置、附近同尺寸的 WGMMA 候选分别显示，不按距离强行配对。输入 PTX 的行数和全部非空内嵌行都会与 cubin 核对。

寄存器依赖分析是另外一层，需要准确理解每种指令及其宽度、谓词和隐式操作数。目前没有这层功能。例如 `FFMA R4, R5, R6, R7` 写 `R4`、读后三个寄存器；`STG.E.128 [R20.64], R8` 则读地址寄存器对和数据寄存器组，写的是内存。不能把所有指令都按“第一个寄存器是输出”来解析。以后可逐类覆盖，但未知指令必须标为未分析，不能当作没有依赖；静态依赖也不能直接给出实际等待周期。

## 输入边界

- 已验证 SM86、SM90a，包含带/不带 `-lineinfo` 的独立 cubin 和多架构 `.so`。其他架构取决于安装的 CUDA 工具和输出格式，未逐一验收。
- 缺少行号时可以看 SASS 与基本块，不能恢复源码对应。仅有 `.cu` 或 PTX 的文件需要先自行编译出 cubin；本工具不自动编译用户项目。
- `.so` 内出现同名镜像时，保留可验证的未压缩 ELF 镜像及其文件偏移。重名又含压缩镜像、无法区分全部镜像时会明确报错，请提供独立 cubin。不会默默用被覆盖的同名文件。
- 当前单文件导入上限 1 GiB，读取/反汇编任务串行执行并有工具调用超时。

## 命令行与开发验证

无需网页也能导入和生成。第一条命令打印项目 ID、镜像 ID 和 kernel 的 ELF 符号编号，第二条填写这些值：

```bash
python tools/sass-viewer/sass_viewer.py inspect /path/to/kernel.cubin
python tools/sass-viewer/sass_viewer.py build PROJECT_ID --image image-0 --kernel 13 --source-root /path/to/project
```

`--source-root`、`--remap '旧目录=本机目录'` 可以重复；`--source-map` 接显式源码清单，`--ptx` 接同构建 PTX。这些参数不会改变已导入的二进制。

解析和路径匹配回归不需要 GPU 或 nvcc：

```bash
python -m unittest discover -s tools/sass-viewer -p 'test_*.py' -v
```

下面会编译小型双 kernel 样例，生成 SM86、SM90a 和无行号对照，再检查导入/生成；不会启动 GPU kernel：

```bash
python tools/sass-viewer/tests/validate.py --output /tmp/sass-viewer-check
python tools/sass-viewer/sass_viewer.py --workspace /tmp/sass-viewer-check/workspace serve --no-open
```

另一个终端运行浏览器检查，需要 Node 22+ 和 Chrome，可用 `CHROME` 指定浏览器路径：

```bash
node tools/sass-viewer/tests/browser.mjs http://127.0.0.1:8765 /tmp/sass-viewer-check
```

浏览器检查使用独立临时 profile，覆盖导入、架构/kernel 选择、源码/PTX 阅读、导出后离线打开、缺行号、错误输入和接口边界；截图与 JSON 结果保存在指定输出目录。旧的 `experiments/ffn-h200/sass_navigator.py` 和相关 Python 导入入口保留为兼容转发。
