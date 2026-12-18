# Data guide · 数据说明

[README](../README.md) · [Working example 可运行算例](../examples/two-cells) · [Model constants 模型常量](../src/UtilData/DataGlobalConstants.hh)

## Prepare a case · 配置算例

1. Copy [the example](../examples/two-cells) to a separate directory. Update the four file or directory paths in `paths.json` and the EPW path in `global.csv`. Use forward slashes in JSON. Paths are relative to the directory from which you launch PUWG.<br>
   复制算例目录，修改 `paths.json` 中的四项路径和 `global.csv` 内的气象文件路径。JSON 推荐使用正斜杠，所有相对路径均以程序启动目录为基准。
2. Set `year`, `month`, `day` and `nday`. The EPW must start on January 1 and cover the requested hours, with eight header rows and ground temperature records. The supplied 48 hours cover January 1–2 only. Use non-leap years for comparisons because the device calendar assumes 365 days.<br>
   设置年份、月、日及模拟天数。EPW 需从 1 月 1 日起连续覆盖模拟时段，并包含八行表头及土壤温度记录。示例仅含 1 月 1 至 2 日共 48 小时。设备端日历按 365 天计算，建议使用平年。
3. Retain the row names in [pixels.csv](../examples/two-cells/pixels.csv). Each grid cell occupies a column. Cover values are fractions. Building, tree and water dimensions are in metres. Street orientation is in degrees.<br>
   保留网格参数表的原始行名，每个网格占一列。覆盖率以小数表示，建筑高度、树高及水深以米计，街道方向以度计。
4. Supply 72 rows after the header in [traffic.csv](../examples/two-cells/traffic.csv). Each set of 24 rows runs from hour 0 to 23, in weekday, Saturday and Sunday order. The model assigns these profiles using the zero-based day of year modulo seven, with day 0 treated as Sunday. This convention can differ from local civil dates.<br>
   交通表首行放网格名，随后依次填写工作日、周六、周日三组系数，每组从 0 时到 23 时。模型以从零起算的年内日序对 7 取余选择日型，日序 0 视为周日，可能与实际日历不同。
5. Run `puwg.exe path/to/paths.json` from the same working directory. Results go into `PUWG Output Dir` next to the global CSV. Use different directories for scenarios with the same dates.<br>
   使用同一工作目录运行程序。输出目录位于全局参数表旁。相同日期的多个情景请使用不同目录，避免覆盖。

### Building tuples · 建筑组合

```text
"(('Low', 'pst80', 0.7, 1.0, 1.0, 0), ('HighS', 'pst80', 0.3, 1.0, 1.0, 0))"
```

Each tuple contains type, era, share, electric multiplier, other-energy multiplier and the integer population parameter, in that order. Quote the whole CSV field. Use at most 15 tuples per cell, with shares summing to one for built cells. Types are listed in [REF_BLDTYPE](../src/UtilData/DataGlobalConstants.hh). The era codes are `pre80`, `pst80` and `new`. In research mode PUWG loads all 15 reference folders on startup.

每个元组依次表示建筑类型、年代、占比、电力倍率、其他能源倍率和整数人口参数。用双引号包住整个 CSV 字段。每个网格最多 15 个元组，有建筑的网格内占比之和应为 1。类型名见 [REF_BLDTYPE](../src/UtilData/DataGlobalConstants.hh)，年代取值为 `pre80`、`pst80` 和 `new`。研究模式启动时会读取全部 15 个目录。

### Demo and research data · 示例与研究数据

The example sets `"Use Synthetic Building": true`. It assigns one illustrative building and schedule to all 15 type slots. These four [test tables](../examples/two-cells/synthetic) are deliberately simplified. Replace them before any scientific application.

示例将 `"Use Synthetic Building"` 设为 `true`。15 类建筑均使用同一组虚构的建筑参数和日程。[四份测试表](../examples/two-cells/synthetic)仅用于检查程序运行，开展研究时请替换为实际参数。

For a research run, remove the flag or set it to `false` and point `DOE Reference Path` at your own calibrated tables. Use directories named `BLD1-HighS` through `BLD15-SH` in the order defined by `REF_BLDTYPE`. In each directory replace the `Demo_` filename prefix with the directory name and an underscore, e.g. `BLD1-HighS/BLD1-HighS_Schedules.csv`. Keep row and column positions consistent with the [importer](../src/PUWGManager.cpp).

研究运行时请删除该开关或设为 `false`，将 `DOE Reference Path` 指向自行标定的原型库。各目录按 `REF_BLDTYPE` 顺序命名，从 `BLD1-HighS` 到 `BLD15-SH`。文件名前缀由 `Demo_` 替换为目录名加下划线，例如 `BLD1-HighS/BLD1-HighS_Schedules.csv`。行列位置须与[读取程序](../src/PUWGManager.cpp)一致。

## Hourly JSON · 逐小时结果

The outer key is the variable, the next key is the **one-based simulated hour**, and the array follows the pixel columns from left to right. Power terms are instantaneous model outputs sampled hourly. Check the model’s area basis before comparing across studies.

外层键名是变量，内层键名是**从 1 开始的模拟小时序号**，数组顺序对应网格参数表从左至右的网格列。功率项为逐小时采样的模型值。跨研究比较前请核对面积基准。

| Key | Meaning 含义 |
|---|---|
| `canTempL` | Canopy air temperature (°C) · 冠层气温 |
| `canRHumL` | Relative humidity (%) · 相对湿度 |
| `canWindL` | Canopy wind speed (m/s) · 冠层风速 |
| `canLSTL` | Road surface temperature (°C) · 道路表面温度 |
| `COMFAL` | COMFA energy budget (W/m²) · 人体热平衡 |
| `ElecTotalL` | Plug load `Q_elecPlug` · 插座设备用电功率 |
| `Q_elecCoolingL` | Cooling electricity demand · 制冷用电功率 |
| `Q_elecHeatingL` | Heating electricity demand · 供热用电功率 |
| `EnergyTotalL` | Cooling electricity + lights + plugs + gas · 制冷用电、照明、插座设备及燃气之和，供热单列 |

See [the CUDA solver and JSON exporter](../src/cudaMain.cu) for the source expressions. In particular, the historical name `ElecTotalL` refers only to plug loads and `EnergyTotalL` excludes the separately exported heating term.

具体计算式见 [CUDA 求解及输出代码](../src/cudaMain.cu)。请特别注意两个历史字段名，`ElecTotalL` 仅对应插座负荷，`EnergyTotalL` 未计入单列的供热项。

## Runtime notes · 运行提示

- The code needs an NVIDIA GPU. The small example can still allocate several GiB. Close other GPU workloads if memory is scarce.<br>
  模型依赖 NVIDIA 显卡，小算例也可能占用数 GiB 显存。显存不足时请减少并行运行的其他 GPU 程序。
- Output size grows with hours × cells. The exporter builds the JSON in host memory, so start with short runs.<br>
  数据量随模拟小时数与网格数的乘积增长。程序先在主机内存中构造 JSON，建议先用较短时段试算。
- The release keeps the PUWG3 previous-hour forcing convention, with a boundary check for the first record. The traffic lookup now uses the time-major array index `profileHour * cellCount + cell` and the evolving simulation day.<br>
  公开版保留 PUWG3 前一小时气象驱动约定，并增加首条记录边界处理。交通系数按时间优先的数组布局读取，索引为 `日型小时序号 × 网格总数 + 网格索引`，日型随模拟日变化。
