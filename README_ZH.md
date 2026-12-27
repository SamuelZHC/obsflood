# ObsFlood

**Planning reference samples for area estimates from Sentinel-1 flood and burned-area maps**

Ningsheng Liao、Haocheng Zhao、Bo Peng、Mi Zhu · [English](README.md)

用 Sentinel-1 地图报告水体或过火面积前，需要核查多少个参考点？ObsFlood 比较有无新增参考点时的面积区间，估算达到给定区间宽度所需的点数，并模拟逐次增加样本的调查。

每场事件最多选取 64 个图块，统计参考产品标为水体或过火区域的有效像素。部分洪水产品包含永久水体，重叠图块可能重复计入同一位置，结果仅描述这些图块上的观测面积。参考点标签来自已有掩膜，实验没有测量真实人工判读的耗时或可靠性。

我们于 2026 年 11 月 19 日完成[留出集评估](docs/METHODS.md#frozen-confirmation-and-subsequent-analyses)（补充材料 S2）。[首个公开代码快照](https://github.com/SamuelZHC/obsflood/tree/8b9982aba19dee47958d161f585999f587a952a8)的日期为 12 月 15 日。12 月下旬，我们利用已保存的分层计数和事件汇总，进一步分析了样本量和分配规则（补充材料 S5）。

如只复算抽样规划，可从[匿名数据发布页](https://github.com/SamuelZHC/obsflood/releases/tag/sampling-data-2026-12-27)下载 **ObsFlood_Sampling_Data.zip**，解压后按[五条独立命令](tools/planning/README.md)操作。下面的完整随稿附件另含历史记录和核验程序。

## 复算抽样规划结果

当前脚本会自动识别[两种附件目录结构](docs/REPRODUCIBILITY.md#manuscript-attachment)。请分别解压各压缩包，保留包内原有目录名。

使用[源码仓库](https://github.com/SamuelZHC/obsflood)和随稿附件 `ObsFlood_Reproducibility_Materials.zip`。先解压附件，把下方 `EVIDENCE` 改为包含 `MANIFEST.json` 的目录。用 Python 3.11 或更高版本在仓库根目录执行。此流程只需 CPU 和已提供的计数及事件汇总，无须原始影像或训练模型。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
EVIDENCE=/path/to/ObsFlood_Reproducibility_Materials
python -B "$EVIDENCE/tools/verify_attachment.py"
OUT=$(mktemp -d)
python -B tools/planning/diagnostics.py --archive "$EVIDENCE" --out "$OUT/diagnostics"
printf 'Results: %s\n' "$OUT/diagnostics"
```

第一项检查附件完整性并重算部分表格。第二项默认读取已保存的规划结果，进行补充验证。若要从分层计数重新计算样本量、重绘**图 3–5**、复算**表 2–3 和表 S18–S32**，请按[复现指南](docs/REPRODUCIBILITY.md#manuscript-attachment)操作。新结果应放在附件目录之外。

## 主要发现

- **预设检验。** 开发集包含 140 场洪水和 187 场火灾。无参考点的区间在留出集上覆盖 52/64 场洪水和 38/42 场火灾。洪水主检验 C1 未通过。将 50 或 100 个点等额分配到地图标出的目标区与背景区，名义水平 90% 时，Wilson 型与校准差分区间的平均抽样覆盖率为 91–94%。事后分析发现，取 100 个点时，只有 15 场洪水和 12 场火灾的 Wilson 型区间中位半宽不超过参考面积的 20%。
- **探索性规划。** 分层计数完整的开发事件包括 107 场洪水和 165 场火灾，其中两场火灾的参考面积为零，计算相对参考面积的精度时剔除。将 30% 的点分配到地图标出的目标区，要使抽样中位半宽达到参考面积的 20%，从预测占比高组到低组，洪水的组内样本量中位数从 85 点增至 1,885 点，火灾从 79 点增至 663 点。单次调查需要的点数可能更高。
- **跨事件分配。** 以各折预测中位需求之和为总点数时，按预测中位需求全额分配可以提高低占比组达标率，但总体低于均分。随后增加的平方根分配使洪水总体达标率从均分时的 65.8% 升至 71.1%，火灾两种方案均约为 58.7%。两类灾害的低占比组均有改善，高占比组则有损失。总点数降至该基准的一半或四分之一时，两类灾害的平方根分配总体达标率都低于均分。该分析仅使用开发集。
- **停止条件。** 模拟调查从 50 点开始，视区间半宽逐次加倍，最多 1,600 点。实际停止时按当前样本估计面积判定是否够窄。事后还可用参考总面积检验精度。判断区间是否包含参考总量需要另算覆盖率。

预算和停止分析均在留出集评价之后进行，不改变 C1–C3 的预设判定。详见[结果说明](docs/PAPER_CHANGES.md)、[方法](docs/METHODS.md)和[数据限制](docs/DATA.md)。

## 运行制图流程

若要运行完整程序，可另行安装依赖并查看命令。上面的抽样复算可以独立完成。

```bash
python -m pip install -e '.[test]'
python -m obsflood paper --help
python -m obsflood paper record --help
python -m obsflood paper audit --help
```

在线准备语料时，另装 `python -m pip install -e '.[fetch]'`。复制本机路径模板并填写资产路径，然后预览依赖关系。

```bash
cp configs/local_paths.example.yaml configs/local_paths.yaml
python -m obsflood paper run --profile full --dry-run
```

完整流程需要准备好的数据集和编码器。完整流程与合成流程均可触发模型训练，指定 `--only` 时也可能自动训练尚未完成的依赖模型。若要核查既有实验，请使用独立记录目录并参见[只读审计说明](docs/REPRODUCIBILITY.md#read-only-audits-of-existing-sources)。为保持与已存记录的对应关系，保留了历史命令别名和配置键。

[requirements-review.txt](requirements-review.txt) 列出复核环境中的直接依赖。原始训练环境和 GEOID-Flood 数据版本记录不完整。公开源码不含影像、掩膜及模型权重。随稿附件可用来复算基于派生数据的分析。

## 目录

| 路径 | 用途 |
|---|---|
| [tools/planning/](tools/planning/) | 样本预算、分配、停止、敏感性分析和论文图表 |
| [obsflood/](obsflood/) | 数据准备、制图、抽样和冻结评价流程，另见[模块职责](docs/METHODS.md#code-map) |
| [configs/](configs/) | 研究配置、共享数据设置、合成测试配置和本机路径模板 |
| [tests/](tests/) | 公式、抽样、数据访问及集成测试，参见 [CI](.github/workflows/tests.yml) 和[运行状态](https://github.com/SamuelZHC/obsflood/actions/workflows/tests.yml) |
| [tools/](tools/) | 观测域对比、留出结果汇总、后台核查和[源码导出](docs/REPRODUCIBILITY.md#clean-source-export-and-release) |
| [docs/dev/](docs/dev/) | 工作目录中的历史协议，核对原始评价请使用随稿附件中与登记记录绑定的快照 |

源码和文档采用 [MIT 许可证](LICENSE)。数据和预训练资产遵循各自提供者的条款。软件引用和论文署名见 [CITATION.cff](CITATION.cff)。
