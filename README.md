# PUWG · Parallel Urban Weather Generator
**并行城市天气生成器** · C++17 / CUDA · Windows x64

[Quick start 快速运行](#start) · [Inputs & outputs 输入输出](#data) · [Papers 论文](#papers) · [English figures 英文插图](docs/figures.md) · [BibTeX](references.bib)

PUWG simulates urban canopy air temperature, humidity, wind, outdoor thermal comfort and building energy use for multiple grid cells in parallel. Each cell combines weather forcing with urban geometry, vegetation, building schedules and anthropogenic heat. The solver advances in five-minute steps and exports hourly results.

PUWG 在 GPU 上并行模拟多个网格的城市冠层气温、湿度、风速、室外热舒适和建筑用能。每个网格结合气象驱动、城市形态、植被、建筑使用时刻表和人为热，以 5 分钟为步长计算，逐小时输出结果。

![PUWG model improvements, performance and planning applications · 模型改进、性能与规划应用](docs/figures/mechanisms.png)

*Guangzhou study, manuscript Fig. 14 · 广州研究英文稿图 14。[Wu et al., SCS](https://doi.org/10.1016/j.scs.2026.107635)*

<a id="start"></a>
## Quick start · 快速运行

Use a CUDA-capable NVIDIA GPU and a compatible driver. The tested configuration is Windows x64, Visual Studio 2022 (MSVC 19.38, Desktop development with C++), CUDA Toolkit 11.8 with Visual Studio integration, CMake 3.27 and an RTX 4060 Ti. CMake 3.24 or newer is required. JsonCpp and fmt build from the included sources.

请使用支持 CUDA 的 NVIDIA 显卡及匹配的驱动。实测环境为 Windows x64、Visual Studio 2022（MSVC 19.38，安装“使用 C++ 的桌面开发”）、含 VS 集成的 CUDA Toolkit 11.8、CMake 3.27 和 RTX 4060 Ti。CMake 最低版本为 3.24。仓库已附带 JsonCpp 和 fmt 源码。

Run in **Developer PowerShell for VS 2022**. If you downloaded a ZIP, open the extracted repository root and skip the first two lines.

在 **VS 2022 开发者 PowerShell** 中运行。下载 ZIP 的读者请先进入解压后的仓库根目录，跳过前两行。

```powershell
git clone https://github.com/RenzhiWuSCUT/PUWG.git
cd PUWG
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -T cuda=11.8 -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --config Release --parallel
.\build\Release\puwg.exe examples/two-cells/paths.json
```

**Expected result · 预期结果** [Two synthetic cells](examples/two-cells) produce 24 hourly pairs for each of nine variables. Look for the following file. A repeat run with the same date and duration overwrites it.

[两个合成网格](examples/two-cells)各输出 24 小时的 9 项指标。结果保存在下列文件中。相同起始日期和天数的运行会覆盖原结果。

```text
examples/two-cells/PUWG Output Dir/PUWG Simulation Result_20220102-1.json
```

To verify the build with Python 3.9+ (standard library only), run the following command. The test uses separate temporary directories for three GPU simulations and checks output shape, finite values, the January 1 boundary, cell-specific traffic and failure on missing input.

使用 Python 3.9 及以上版本即可运行下面的测试，无需安装第三方包。测试在临时目录中分别执行三次 GPU 模拟，核对输出维度、数值有效性、元旦边界、网格间交通输入的独立性和缺失文件报错。

```powershell
python tests/smoke.py
```

<a id="data"></a>
## Inputs & outputs · 输入输出

Start with [paths.json](examples/two-cells/paths.json). Relative paths in both JSON and CSV resolve from the **working directory**. Keep cell columns in the same order in both CSVs. See the [data guide](docs/data.md) for field definitions and model conventions.

从 [paths.json](examples/two-cells/paths.json) 开始。JSON 和 CSV 中的相对路径均以**运行命令时所在的目录**为基准。网格参数表和交通表的网格列必须同序。字段定义和模型约定见[数据说明](docs/data.md)。

| File 文件 | Purpose 用途 |
|---|---|
| [global.csv](examples/two-cells/global.csv) | EPW path, start date and number of days · 气象文件、开始日期和模拟天数 |
| [synthetic.epw](examples/two-cells/synthetic.epw) | Two days of artificial weather for testing · 两天合成气象数据，仅用于测试 |
| [pixels.csv](examples/two-cells/pixels.csv) | One parameter per row, one column per cell · 每行一个参数，每列一个网格 |
| [traffic.csv](examples/two-cells/traffic.csv) | Three 24-hour traffic profiles · 三类日型各 24 小时的交通系数 |
| [synthetic/](examples/two-cells/synthetic) | Four artificial building tables for testing · 用于测试的四份合成建筑参数表 |

**Output example · 结果读取** `result["canTempL"]["1"][0]` gives the first cell’s canopy air temperature in °C for the first simulated hour. Hour keys are strings. Sort them numerically before plotting.

`result["canTempL"]["1"][0]` 表示首个模拟小时、第一个网格的冠层气温（°C）。小时键为字符串，绘图前请按数值排序。

<a id="papers"></a>
## Papers and citation · 论文与引用

If you use the PUWG code in your research, we recommend citing the two papers below. The first describes the development and validation of PUWG in Guangzhou. The second applies PUWG to assess heat, outdoor thermal comfort and building cooling demand at the block scale in Kunming. [Download both BibTeX records](references.bib) with complete author lists.

如果您在研究中使用了 PUWG 代码，建议引用以下两篇论文。第一篇以广州为例，介绍 PUWG 的开发与验证。第二篇以昆明为例，应用 PUWG 在街区尺度评估气温、室外热舒适和建筑制冷需求。[两篇论文的 BibTeX](references.bib) 包含完整作者名单。

### 1 · Guangzhou 广州 — model development and validation 模型开发与验证

Renzhi Wu, Genyu Xu, Shuang Liu, Xiaoshan Fang, Shuyan Zhu, Xue Zhong, Junsong Wang, Huiwang Peng, Robert Brown, Qinglin Meng. [PUWG-based workflow for rapid, evidence-based urban thermal assessment: A case study of central Guangzhou, China](https://doi.org/10.1016/j.scs.2026.107635). *Sustainable Cities and Society*, **148** (2026), 107635. DOI [10.1016/j.scs.2026.107635](https://doi.org/10.1016/j.scs.2026.107635).

![Simulation time and GPU memory · 模拟耗时与显存](docs/figures/performance.png)

*Manuscript Fig. 6 · 英文稿图 6。The benchmarks reflect the paper’s experiments. 图中性能数据来自论文实验。*

### 2 · Kunming 昆明 — morphology and future climates 城市形态与未来气候

Genyu Xu, Yongjun Ji, Yexuan Zhao, Yanzhe Wang, Jingfan Hu, Hongshuo Pan, Zhaoji Wu, Jinglei Li, Lingye Yao, Hao Li, Jian Xu, Ruiqu Ma, Wenlei Ding, Yaoning Yang, Renzhi Wu. [Divergent heat, comfort, and cooling-demand responses to urban morphology in a warming highland metropolis: A PUWG-based assessment](https://doi.org/10.1016/j.buildenv.2026.115442). *Building and Environment*, **307** (2027), 115442. Online 17 October 2026 · 2026 年 10 月 17 日在线发表。DOI [10.1016/j.buildenv.2026.115442](https://doi.org/10.1016/j.buildenv.2026.115442).

![Kunming block-level study from climate forcing to thermal and energy outcomes · 昆明街区尺度研究流程](docs/figures/kunming-workflow.png)

*Manuscript Fig. 1 · 英文稿图 1。[All six figures · 查看六张英文插图](docs/figures.md)*

## Scope and provenance · 版本与适用范围

This repository packages the PUWG3 solver. It includes a synthetic example for checking installations. Reproducing the city studies requires their meteorological, spatial and scenario inputs. The published figures come from the authors’ English manuscripts. Figure numbers refer to those versions.

本仓库整理自 PUWG3 求解器，合成算例用于验证安装。复现两篇论文的城市尺度结果还需要相应的气象、空间和情景数据。插图来自作者英文稿，图号沿用稿件版本。

Two changes can affect comparisons with older runs. Traffic now uses the current cell and simulated day. At the beginning of January 1, the EPW reader reuses the first available observation for the missing previous hour. See [implementation notes](docs/data.md) and [third-party notices](THIRD_PARTY.md).

与旧版对比时请注意两处可能影响结果的修正。交通系数现在按当前网格和模拟日取值。1 月 1 日起算时，气象读取器以首条观测补足缺失的前一小时。详见[实现说明](docs/data.md)和[第三方组件说明](THIRD_PARTY.md)。
