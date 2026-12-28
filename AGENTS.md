# AGENTS.md：在本仓库工作的 Agent 指南

本文件面向所有在本仓库中修改代码、结果或文档的 AI Agent。开始工作前先读本页；涉及具体分支时，再按“按任务查阅文档”的指针读取对应文件，不需要每次全文加载所有文档。

## 1. 项目定位与不可混淆的边界

本仓库是机器之心文章《154字节就能做一个AI模型？仅三行代码，准确率高达95%》的**可复现实验台、核验仓库与数学教学材料**，不是通用 MNIST 训练框架。

核心资产是四个模型，任何改动都不能混淆它们的口径：

| 内部名 | 本质 | 体积口径 | 验证结果（官方 MNIST） |
|---|---|---|---:|
| `cranmer_154` | 原始 Python + NumPy 分类器 | 三行 ASCII 共 154 字节；57 字节 key | 训练 56731/60000；测试 **9511/10000 = 95.11%** |
| `challenger_147` | 原挑战者的 Python + NumPy 分类器 | 三行 ASCII 共 147 字节；54 字节 key、54 个特征 | 训练 56687/60000；测试 **9526/10000 = 95.26%** |
| `jelly_130` | 原挑战者的 Jelly 程序 | **130 个 Jelly 码表字节 / 130 字符 / 242 个 UTF-8 字节** | 测试 **9666/10000 = 96.66%**；本仓库不报它的训练集准确率 |
| `own_trained_154` | 本仓库独立训练的新 57 字节 key | 154 字节源码、57 字节 key | 训练 56647/60000；测试 **9476/10000 = 94.76%** |

长期有效的口径规则：

- **154/147 与 130 不是同一算法**：154/147 是 `gradient` 两次、`irfftn`、57/54 特征、`int64` 幂权重；130 是 Jelly 程序，无 import，使用去倾斜梯度投影特征与 `sin(c^m)` 权重（64 字节 key）。不要写“130 只是 154 的压缩版”。
- **原作者的 Astra + PySR 训练代码与 130 的搜索代码未公开**。本仓库的训练器是独立复现，只固定架构并搜索 57 个字节，不能宣称复刻了原始训练过程或搜回了原始 key。
- **147 并非严格更优架构**：它比 154 少 3 个特征和 3 个 key 字节，测试高 0.15 个百分点，小于 1 个标准误。不要用这 15 张图断言“删特征一定更好”。
- **993 字节（99.25%）和 1957 字节（99.41%）是文章背景条目，本仓库没有复现**。不要把它们写进本仓库的复现结果。
- 研究论文/文章原文引用、作者规则、训练自述与图片证据，以 `docs/evidence/` 下的离线文件为准；这些是**只读证据**，不要为了措辞好看而改写原始文本。

## 2. 按任务查阅文档（触发条件）

| 何时必须读 | 读什么 | 它能回答什么 |
|---|---|---|
| 修改特征、张量形状、索引切片、FFT、权重溢出、损失或数学解释 | [docs/02-math.md](docs/02-math.md) | 公式、张量轴顺序、57/54 的精确来历、闭式推导与一页核对清单 |
| 回答“为什么”“是否用了测试集”“130 为什么不是 Python”“精度如何解释”等提问，或新增常见问题 | [docs/03-qa.md](docs/03-qa.md) | 34 条问答与统一口径；当前措辞和数字应对齐此处 |
| 修改/运行训练器、处理 C++ 编译器、PySR/Julia、重训 key | [docs/04-training.md](docs/04-training.md) | 搜索算法、文件地图、耗时、Windows 适配、公式筛选与连续松弛实验、MIT 许可说明 |
| 修改或核对文章结论、字节数、原帖文字、作者规则、训练公开程度 | [docs/01-article-review.md](docs/01-article-review.md) 与 [docs/evidence/tweets.md](docs/evidence/tweets.md) | 逐项事实核验、原始推文全文、截图与数据口径 |
| 需要完整命令、结果表或第一次接触仓库 | [README.md](README.md) | 入口命令、结果总表、项目结构与复现说明 |

不要把这些文档中的大段公式和表格复制到代码注释或本文件里；需要细节时链接到对应章节，保持单一事实来源。

## 3. 环境、命令与完成标准

### 3.1 环境管理

- 一律用 `uv` 管理环境；不要手建 `venv`、不要直接用 `pip install` 改环境。
- Python 由 [.python-version](.python-version) 固定为 3.13；依赖版本由 [uv.lock](uv.lock) 锁定。当前验证环境为 Python 3.13.17、NumPy 2.5.5（64 位 Windows）；关键整数语义依赖 NumPy `int64`，不要假定 32 位环境行为相同。
- 完整环境（包含 scikit-learn 与 PySR 可选依赖）：

  ```bash
  uv sync --all-extras
  ```

- 仅推理、评测和测试所需的最小环境：

  ```bash
  uv sync --group dev
  ```

  该环境足以通过现有测试；需要运行 `baseline` / `formula_screen` 时再安装完整 extras。
- 改依赖时编辑 [pyproject.toml](pyproject.toml)，随后重新同步并提交更新后的 `uv.lock`；验证 `uv lock --check` 通过。不要手工编辑锁文件。

### 3.2 数据准备

```bash
uv run python -m mnist_golf.data
```

- 官方四个 IDX gzip 文件由 [src/mnist_golf/data.py](src/mnist_golf/data.py) 下载并做大小与 SHA-256 校验；`data/raw/` 已被 `.gitignore` 忽略。
- 结果必须为 60,000 张训练图、10,000 张测试图，形状 `(N, 28, 28)`、dtype `uint8`。若校验失败或数量不对，先修数据问题，不要继续调参或改测试期望。
- 特征是生成缓存（`artifacts/features_mnist_154.npz` / `..._147.npz`），不要提交；缺失时管线会自动重建，首次约需几十秒。

### 3.3 评测、重跑与图表

```bash
uv run python -m mnist_golf.evaluate
uv run python -m mnist_golf.visualize
```

- `evaluate` 默认 `--jelly auto`：复用已提交的 `results/jelly_130_predictions.npy`，几秒内生成 [results/metrics.json](results/metrics.json)。`--jelly skip` 跳过 130，`--jelly run` 用内置 Jelly 解释器完整重跑 10,000 张图，约 4 分钟。
- 只有修改了 130 的原文/运行器、怀疑缓存失效或需要从头验证时，才运行 `--jelly run`；默认测试用缓存加抽样子集，不做 4 分钟全量重跑。
- 修改模型/特征/权重/指标后：重跑 `evaluate` 和 `visualize`，同步结果、文档数字和测试；不能只手改 `results/metrics.json` 或只改文档。

### 3.4 从零训练

```bash
uv run python -m mnist_golf.train --outdir artifacts/own_train --trials 4
```

- 训练需要本机 C++20 编译器（`g++` 或 `clang++`）；Windows 上使用 MSYS2 UCRT64 的 `g++`。`src/mnist_golf/independent_search/blocks.py` 已处理 MinGW DLL 搜索路径、`winmode=0` 加载与系统临时目录缓存构建。
- 建议设置 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1` 降低浮点/调度差异；当前机器约 13 秒/组，4 组约 1 分钟，8 组约 110 秒。
- 训练入口只写训练子集 `train.npz`，不写测试集；模型按**训练集**间隔损失选择。测试集只用于最终报告，任何选择/调参都不得使用测试准确率。
- 离散搜索对编译器、`-march=native`、浮点顺序与随机种子敏感；重训得到不同但同量级的 key 属于预期行为，不要通过改测试把某一次 key 硬编码成唯一答案。当前提交的自训产物在 `artifacts/own_train/`，对应文档中的 94.76%。

### 3.5 辅助实验

```bash
uv run python -m mnist_golf.baseline          # 57 维无约束逻辑回归上限，期望 97.51%
uv run python -m mnist_golf.formula_screen    # 固定候选公式筛选，只用前 5000 张训练图
uv run python -m mnist_golf.relaxation_demo   # 连续松弛教学基线，约 65 秒，期望测试 85.52%
```

- `formula_screen` 是固定公式对照，不是 PySR/Astra；当前环境未完成 PySR/Julia 后端启动，不能把任何未实际运行的 PySR 结果写成已验证结论。
- 只有改动特征、基线、训练或文档需要时运行对应辅助实验；它们参与结果文件更新，但不是默认 CI 的必备步骤。

### 3.6 测试与“完成”标准

```bash
uv run pytest
```

当前基线是 **17 passed**。一组改动只有在以下条件全部满足时才算完成：

1. 相关测试与全量 `uv run pytest` 通过；没有通过删除/放宽断言来掩盖回归。
2. 若改动影响推理结果、字节数、图表或文档数字，`evaluate`/`visualize` 与文档同步完成，且表内数字与 `results/metrics.json` 一致。
3. 若改训练器，至少跑通一次相关冒烟/完整路径，并记录实际验证范围与耗时；不要伪造未运行的训练结果。
4. `git status` 中没有意料之外的未跟踪文件；没有把 `.venv/`、`data/raw/`、特征 `.npz`、`current.npy` 等忽略物加入暂存区。
5. 提交说明使用中文并写清改了什么、为什么、如何验证。

## 4. 目录与职责（改哪里）

```text
src/mnist_golf/
├── data.py                    官方 MNIST 下载、SHA-256、IDX 解析（数据口径来源）
├── features.py                154/147 特征提取、张量形状与缓存
├── models.py                  原始代码/字符串、int64 权重、154/147 推理与逐字执行校验
├── jelly.py                   130 个 Jelly 码表字符、Jelly 解释器入口
├── _jelly/                    上游 Jelly 解释器（MIT；保留 LICENSE.txt）
├── evaluate.py                统一评测、snippet 对照、写 results/metrics.json
├── visualize.py               权重、特征、混淆矩阵、准确率图
├── baseline.py                无约束线性上限（需 scikit-learn）
├── formula_screen.py          固定公式筛选（需 scikit-learn）
├── relaxation_demo.py         连续松弛 + 坐标下降教学基线
├── train.py                   训练入口
└── independent_search/        独立 57 字节离散搜索（MIT 改编，保留 LICENSE）
    ├── prepare.py             只写训练集 NPZ
    ├── blocks.py              教师模型、曲率、C++ 引擎加载与修补
    ├── blocks.cpp             退火与块搜索 C++20 核心
    └── search.py              多 trial 流程与训练摘要
```

修改归属与来源约束：

- **特征公式/切片形状**只在 `features.py` 修改；权重生成与推理契约只在 `models.py` 维护；不要在多个脚本里各写一份“近似版本”。
- **130 文本、码表解码和输入约定**在 `jelly.py`；`_jelly/` 是上游 MIT 代码，除非修兼容/安全问题，否则保持原样并保留许可证。修改后必须重新核对 130 字符、130 码表字节、242 UTF-8 字节。
- **训练器**保留上游 MIT `LICENSE` 与改编说明；任何 Windows/编译修补优先放在 `blocks.py` 的 `build_engine()`，不要要求用户手工复制 DLL。
- `results/metrics.json`、预测缓存、图表是规范结果；`artifacts/logs/*.log` 保存人工运行捕获的日志。它们都是证据/生成物，不要手工改其中的计数或哈希；若必须重生成，提交相应产物及说明。
- `artifacts/own_train/` 中的 `key.bin` 是二进制敏感内容（部分 trial key 以空格开头，例如 trial0）；用二进制读写，不要用会 `strip()` 空白或改变编码的编辑器/脚本重存。
- `tests/` 是行为契约；`docs/evidence/` 是只读原始证据；`data/raw/` 与特征缓存不进 Git。

## 5. 数学与实现的不变量（容易“顺手改坏”的地方）

以下内容是模型定义的一部分，不是可以按直觉修正的笔误：

1. **两次 `np.gradient`**：`X (28,28)` → `G (2,28,28)` → `T (3,2,28,28)`。第二次默认对三维数组所有轴求差，产生 6 个通道；`T[0,0] == T[0,1]`，内部 `T[1,1] == T[2,0]`。它不是标准 Hessian，不要“修正”成 Hessian。
2. **四轴 `irfftn`**：`Z = X*T` 形状 `(3,2,28,28)`；`np.fft.irfftn(Z)` 默认对全部 4 个轴变换，最后一轴默认输出长度 `2*(28-1)=54`，结果形状 `(3,2,28,54)`。不要自行加 `s=(28,28)` 或只对最后两轴变换。
3. **特征索引**：`Y.T` 形状 `(54,28,2,3)`，按 C 顺序 `n,r,beta,alpha` 展平；154 的 `[:, :3].flat[:57]` 取 `3×3×2×3 + 3 = 57` 个；147 的 `[:3,:3].flat` 取 54 个，恰等于 154 的前 54 个（测试逐元素检查）。
4. **权重**：`W` 形状是 `(10,N)`，不是 `(N,10)`；`W[c,j] = wrap_int64(b_j^(11+c))`。必须保持 `int64` 乘方与二进制补码回绕；`byte_weight_matrix(key)` 必须与原文 `np.array([*key]) ** np.c_[11:21]` 逐元素相等。例如 `@`（64）的整列为 0；空格 32 只有前两个幂非零。
5. **原始输入**：推理输入保持 0–255 的 `uint8` 灰度图，不做归一化、中心化或加偏置；`argmin` 对整体正缩放不变。`scores = F @ W.T`，预测 `argmin(scores, axis=1)`。
6. **字节集**：可训练 key 字节是 32–126 的可打印 ASCII，排除 `"` 和 `\`，共 93 个字符；当前两个发布 key 只使用其中一部分。不要改变空格处理。
7. **代码字节数**：规范三行写法中 `@` 与 `fft.irfftn` 紧邻，154/147 均为 3 行；X 展示文本中 `@` 后多一个换行只是排版，直接按显示文本复制会多 1 字符。若改动源码布局，必须仍保持总字节数与原语义并更新测试。
8. **130 输入形状**：Jelly 程序必须接收 28×28 嵌套列表；传入扁平 784 列表会触发广播并输出 `[0..9]`。130 的 `program_chars == 130`、码表字节 `== 130`、UTF-8 字节 `== 242`，三者不能混用。

更完整的推导、轴顺序与索引公式见 [docs/02-math.md](docs/02-math.md)；修改前至少读对应小节，修改后用测试和 `evaluate` 验证，而不是只凭肉眼检查。

## 6. 测试布局与故障排查

| 测试文件 | 锁定的契约 |
|---|---|
| `tests/test_data_and_features.py` | MNIST 形状/标签、两次 gradient 的结构、`irfftn` 四轴与 54 长度、闭式公式、57/54 特征索引及包含关系 |
| `tests/test_models.py` | 154/147 字节数与三行结构、权重表达式逐元素相等、int64 示例、93 字节码本、训练/测试计数、逐字执行发布片段一致 |
| `tests/test_jelly_and_metrics.py` | 130 字符/码表/UTF-8 字节数、不能作为 Python 编译、Jelly 抽样与 9666 全量缓存一致、端到端评测与自有 key 产物一致性 |
| `tests/test_training_smoke.py` | 码本、`prepare` 只写训练字段、C++ 搜索库编译与加载 |

遇到失败时按顺序排查：

1. 是否在错误环境运行（`uv` 未同步、缺少 extras、编译器不在 PATH）。
2. 是否缺少 `data/raw` 或特征缓存；先运行 `uv run python -m mnist_golf.data`，不要改测试跳过数据校验。
3. 是否 `numpy`/平台不是预期 64 位语义；先检查 `W.dtype`、与原文表达式是否逐元素相等。
4. Windows 训练库加载失败时检查 `blocks.py` 中编译器解析、DLL 目录与缓存路径；失败应先看 `ctypes.CDLL` 具体缺失 DLL 原因，不要删除错误处理蒙混过去。
5. Jelly 结果异常时先确认输入是嵌套 28×28、字符没有被规范化/转码改写，以及预测缓存对应同一份 130 字符串。

## 7. 编码、文档与提交约定

- **语言**：面向用户的解释、问答、提交说明用中文；代码标识符、模块名、测试名保持英文。技术名词首次出现可中英并列，但不要混用“字节/字符”“码表字节/UTF-8 字节”等口径。
- **Python**：保持 Python 3.13 兼容，文件顶部用 `from __future__ import annotations` 与类型标注；优先小范围改动，不重构无关模块；复用 `mnist_golf` 包内函数而不是复制数据加载/特征/权重逻辑到脚本中。
- **Markdown**：数学公式用 LaTeX（`$...$` / `$$...$$`），所有路径和代码用反引号；命令必须能在仓库根目录用 `uv run` 执行。文档中已有表格与数字若因代码改动而变化，要一起更新 README、01、02、03、04 中相关位置（用全仓库搜索旧数字），不要只改一处。
- **上游代码**：`src/mnist_golf/_jelly/` 与 `independent_search` 的 MIT 许可和来源说明必须保留；不要大规模重排上游文件，以免未来无法对照。
- **测试先行/验证**：行为变更应先在相应模块或测试中明确预期；修复后至少运行相关测试和全量 `uv run pytest`。如果改动只是文档，也应确认命令、数字与 `results/metrics.json`、测试一致。
- **Git 提交**：沿用当前历史风格，使用带范围的英文前缀 + 中文标题 + 多条中文正文要点（现状示例：`build:`、`feat(data):`、`feat(training):`、`test:`、`docs:`）。一个提交只做一个逻辑主题；提交前运行 `git diff --cached --stat` 检查不含忽略的缓存/虚拟环境/数据。不要改写已发布历史或强制推送。
- **不提交**：`.venv/`、`data/raw/`、`artifacts/features_mnist_*.npz`、`artifacts/train.npz`、`artifacts/own_train/current.npy`、临时编译产物；`artifacts/own_train/` 中已跟踪的 key、summary 与日志是训练证据，更新时按实际重新生成。
- **注意“当前结论”会过期**：如果改变了测试数量、结果数字、支持矩阵或目录职责，先更新本文件中的相关计数与指向，再提交；不要让 `AGENTS.md` 成为过期的 README 副本。

## 8. 推荐工作流（按顺序）

1. **定位分支与影响面**：确认任务是数据、特征/数学、推理、评测、训练、测试还是文档；只读取对应触发文档与此文件列出的相关模块。
2. **保护证据**：查看 `git status`，确认没有用户未提交改动；不触碰 `docs/evidence/` 原始证据、不要重存二进制 key。
3. **最小实现**：在职责归属的模块中改动；需要新实验时放在合适的模块/CLI 并有明确入口，训练只用训练集。
4. **重生成与对照**：需要时运行 `evaluate` / `visualize` / `baseline` / 对应训练实验；记录实际命令、耗时与输出。
5. **验证**：运行目标测试与全量 `uv run pytest`，再核对文档数字、字节数、图表与 `results/metrics.json`。
6. **提交**：暂存明确的文件列表，写详细中文提交说明（做了什么、为什么、如何验证、遗留限制），确认工作树干净后结束。
