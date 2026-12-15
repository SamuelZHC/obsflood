# ObsFlood

**Sentinel-1 洪水与火烧迹地图面积区间的覆盖率与精度** [English](README.md)

相关论文作者依次为 Ningsheng Liao、Haocheng Zhao、Bo Peng 和 Mi Zhu。参见[论文结果说明](docs/PAPER_CHANGES.md)和[用随稿附件复算图 8、表 S18 至 S20](docs/REPRODUCIBILITY.md#manuscript-attachment)。

源码及随附文档采用[MIT许可证](LICENSE)，软件引用信息见[CITATION.cff](CITATION.cff)。

源码仓库：[SamuelZHC/obsflood](https://github.com/SamuelZHC/obsflood)。

ObsFlood 比较两类信息条件下的面积区间：新事件没有参考标签，以及新事件具有少量分层抽样参考点。目标是在评分图块上，参考产品赋予水体或火烧迹地的面积。研究使用140场洪水和187场过火开发事件，并在流程冻结后评估64场洪水和42场过火留出事件。

这里的面积属于有限的评分观测域，不等于灾害物理范围，也不一定等于去除地理重叠后的唯一区域面积。参考点由已有掩膜模拟抽取，研究没有验证真实独立判读的效果。

## 主要结果及边界

名义覆盖率为90%时，无参考点的主区间覆盖52/64场留出洪水和38/42场过火事件。**主检验C1在洪水上失败，原判定保留。** 使用50或100个点时，冻结的Wilson变体和校准差分区间的平均抽样覆盖约为91–94%。但100点Wilson只有24/64场洪水、25/42场过火事件的中位半宽不超过预测面积尺度的20%。若以参考面积为分母，达标数分别为 15/64 和 12/42。参考总量只能在事后用于这项比较。

实际交叉拟合流程按经验结果评价，理想共形定理不会自动为它提供覆盖保证。Wilson使用冻结的**端点方差变体**，与标准Yan–Su形式不同。留出记录中的`design-based Normal`是**差分估计量的残差正态区间**，不是直接分层比例Wald。Wilson与差分法采用相同设计和预算，但使用独立的抽点随机流。详见[方法说明](docs/METHODS.md)与[论文结果说明](docs/PAPER_CHANGES.md)。

[CI](.github/workflows/tests.yml) 使用 Python 3.11 和 3.12 执行接口与审计测试。Python 3.12 还使用 CPU 版 PyTorch 在小型模拟总体上检查 Wilson 空间去重分析。运行状态见[GitHub Actions](https://github.com/SamuelZHC/obsflood/actions/workflows/tests.yml)。

## 安装

要求Python 3.11或更新版本。在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m obsflood paper --help
```

在线构建语料另需`fetch`可选依赖；读取已有结果表不需要下载原始数据：

```bash
python -m pip install -e '.[fetch]'
```

依赖版本下限不是原始训练环境的锁定清单。[requirements-review.txt](requirements-review.txt)记录2026年12月审查环境中已安装的直接依赖，既不是历史训练锁，也未锁定全部传递依赖。干净源码导出不包含原始数据或训练权重；所需资产及当前缺项见[数据说明](docs/DATA.md)和[复现指南](docs/REPRODUCIBILITY.md)。

## 核验已有结果

`paper`是公开入口，`r12`保留为兼容别名。配置中的`r12.*`和已有结果目录名称继续保留，以免破坏记录对应关系。

```bash
python -m obsflood paper record --help
python -m obsflood paper audit --help
python -m obsflood paper audit --runs-root /path/to/recorded_runs --out /path/to/new_audit
```

默认审计只读取已经保存的匿名CSV，输出新增的描述性表格；不训练、不打开留出标签数组、不修改预设判决。输出必须是记录目录之外的新目录。地理重叠和受限开发集支持审计使用独立模式，其输入与限制见[复现指南](docs/REPRODUCIBILITY.md)。

## 运行研究

复制并填写本机路径，再查看计划：

```bash
cp configs/local_paths.example.yaml configs/local_paths.yaml
python -m obsflood paper run --profile full --dry-run
```

完整运行需要[数据说明](docs/DATA.md)列出的准备数据和预训练编码器，并可能训练大量模型。完整合成流程同样会训练，不是轻量安装检查。`--only`会补齐依赖，因此在新结果目录中也可能启动训练。执行前请先按[复现指南](docs/REPRODUCIBILITY.md)核对任务范围和计算资源。

已经完成的阶段可以复用，报告可以重建。原始确认记录及暴露台账应保留；后续分析或代码整理不会使已经看过的事件重新成为未见测试集。

## 目录

| 路径 | 用途 |
|---|---|
| `obsflood/` | 论文流程、统计方法、数据构建与共用运行代码；[模块职责](docs/METHODS.md#code-map) |
| `configs/` | 论文设置、继承的core/data配置、测试fixture设置和本机路径模板 |
| `tests/` | 公式、抽样、访问守卫和合成集成检查；通过测试不等于复现真实数据实验 |
| `tools/` | 干净源码导出和受控审查/后台工具 |
| [docs/METHODS.md](docs/METHODS.md) | 目标量、估计量、指标、实现限制与原始结果 |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | 安装、审计、运行、输出位置和证据核验 |
| [docs/DATA.md](docs/DATA.md) | 标签含义、空间支持、重叠、必要资产和版本缺项 |
| [docs/PAPER_CHANGES.md](docs/PAPER_CHANGES.md) | 预设检验和探索性分析的结果及适用范围 |
| `docs/dev/*_SPEC.md` | 保留原路径的工作树历史协议；不能替代登记绑定的冻结快照 |

## 准备公开源码快照

```bash
python tools/export_public.py --dry-run
python tools/export_public.py --out /path/to/ObsFlood-public
```

不提供`--out`时默认只预览。导出排除`.git`、`legacy/`、本机配置、数据、权重、缓存及运行输出，并生成文件摘要清单。应从审阅过的导出目录初始化新Git仓库；`.gitignore`不能删除旧历史中的文件，不要把私有开发仓库原有历史直接推到新公开仓库。[发布流程](docs/REPRODUCIBILITY.md#clean-source-export-and-release)只准备本地快照与提交，不执行push。

干净源码不代替论文数值证据包或原始冻结代码。数据及预训练资产仍遵循各自提供者的许可。论文复现附件提供匿名结果、汇总计数和核验脚本。源码仓库不含模型权重或原始影像。
