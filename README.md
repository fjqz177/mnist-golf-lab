# MNIST Golf Lab：154 / 147 / 130 字节分类器复现

用 [`uv`](https://docs.astral.sh/uv/) 搭建环境，完整复现并核验机器之心文章 [《154字节就能做一个AI模型？仅三行代码，准确率高达95%》](https://mp.weixin.qq.com/s/bPr3ckCtJoHXJO38yUYjzw) 中的三个分类器，同时提供：

- **官方 MNIST 数据**（60,000 训练 / 10,000 测试，SHA-256 校验）的完整推理评测；
- **从零训练代码**：固定 57 特征架构，搜索 57 个可打印 ASCII 字节；
- **逐步数学推导**：`gradient` 两次、`irfftn`、特征切片、`int64` 溢出权重、`argmin` 决策、离散搜索；
- **问答文档**：解释所有反直觉细节与文章中的口径问题；
- **可审计证据与图表**：原始推文文本、测试预测缓存、权重热图、特征图、混淆矩阵。

## 先看结论

全部数字来自官方 MNIST 10,000 张测试图（训练集 60,000 张）：

| 模型 | 语言 / 体积口径 | 测试正确数 | 训练集准确率 | 测试集准确率 | 来源 |
|---|---|---:|---:|---:|---|
| 154 字节原始模型 | Python+NumPy，三行 ASCII | 9511 / 10000 | 94.5517% | **95.11%** | Cranmer 原帖权重，精确复现 |
| 147 字节挑战模型 | Python+NumPy，三行 ASCII | 9526 / 10000 | 94.4783% | **95.26%** | Solstice 原帖权重，精确复现 |
| 130 字节挑战模型 | **Jelly 码表** 130 字节（UTF-8 为 242 字节） | 9666 / 10000 | 未评测 | **96.66%** | Solstice 原帖程序，精确复现 |
| 本仓库自训 154 字节模型 | Python+NumPy，57 字节新 key | 9476 / 10000 | 94.4117% | **94.76%** | 独立离散搜索，从零训练 |

**必须知道的三件事：**

1. **154 / 147 的代码在 X 上显示为 4 行是排版换行**：把 `@` 与 `fft.irfftn` 接在同一行就是原帖所称的三行代码，字节数分别精确为 154 / 147。147 版不是只删了 3 个字符，它还改用前 54 个特征并删去 3 个 key 字节。
2. **130 字节版本不是 Python**：它是 Jelly 程序，按 Jelly 码表是 130 字节，按 UTF-8 文本是 242 字节；作者回复说它没有 import，使用去倾斜梯度投影特征与 `sin(c^m)` 生成权重（130B 版有 64 字节 key），与 154/147 的 `int64` 幂权重不是同一算法。因此它的 96.66% 很亮眼，但不能直接当成“Cranmer 方法在 130 字节下的结果”。
3. **原作者的 Astra + PySR 训练代码没有公开**：本仓库能精确复现原始权重的推理与指标，也提供独立可运行训练器（自训 key 达 94.76%），但不会把独立训练冒充成原作者的原始训练过程。130 版本的训练代码也没有公开，只能验证它发布的 Jelly 程序。

![测试准确率对比](results/figures/accuracy_summary.png)

## 环境与复现

环境要求：`uv`、Python 3.13（`.python-version` 已固定）；重新训练还需要 C++20 编译器（`g++`/`clang++`）。核心推理评测不依赖 GPU。

```bash
uv sync --all-extras
uv run python -m mnist_golf.data        # 下载并校验官方 IDX 文件；本地已有则只校验
uv run python -m mnist_golf.evaluate    # 生成 results/metrics.json（约几秒，使用已缓存 Jelly 预测）
uv run pytest                           # 自动化验证
uv run ruff format --check .            # 检查代码格式
uv run ruff check .                     # 基础 lint
```

`uv sync --all-extras` 会安装 `pysr`、`scikit-learn`（下限 `>=1.10`，代码使用 1.10 引入的 `LogisticRegression(alpha=...)`）等可选依赖；如果只做推理和测试，也可以 `uv sync --group dev`（基础依赖已包含 NumPy、SciPy、SymPy、Matplotlib、Pillow，dev 组固定 Ruff 版本）。锁文件为 `uv.lock`，Python 版本为 3.13。Ruff 只处理 Python 文件，本地重排格式用 `uv run ruff format .`；`docs/`、Markdown 与内置上游目录 `_jelly/`、`independent_search/` 已在 `pyproject.toml` 中排除，避免改写文档中的规范源码或上游代码。pytest 与 Ruff 的缓存写入已忽略的 `local/cache/`。`evaluate` 与 `visualize` 默认都要求已提交的 `results/own_train/key.bin` 存在，缺失会直接报错，不会静默省略 `own_trained_154`；`evaluate` 还会校验该 key 为 57 字节且只使用 93 字节可打印 ASCII 码表。

### 重新完整运行 130 字节 Jelly 程序（约 4 分钟）

```bash
uv run python -m mnist_golf.evaluate --jelly run --output results/metrics.json
```

默认 `--jelly auto` 会使用已经跑好的 `results/jelly_130_predictions.npy`；`--jelly run` 会用内置的 Jelly 解释器重新跑 10,000 张测试图。`--jelly auto` 使用缓存时会校验形状、整数 dtype 与 0–9 取值，并用当前 Jelly 程序抽检前 8 张测试图；不一致会报 `ValueError` 并提示重跑 `uv run python -m mnist_golf.evaluate --jelly run`。`--jelly run` 通过原子替换写回缓存。

### 从零训练新的 57 字节模型

```bash
uv run python -m mnist_golf.train --outdir local/runs/own_train --trials 4
```

- 训练耗时随系统负载变化：4 组实测 52–105 秒，8 组实测 106–156 秒（约 2–3 分钟）。
- Windows 用户需安装带 `g++` 的 MSYS2（本次使用 MSYS2 UCRT64，g++ 16.2.0）；`blocks.py` 已处理 MinGW DLL 加载，并在系统临时目录按 `blocks.cpp` 内容哈希缓存共享库（先写唯一临时文件再原子替换）；找不到 `g++`/`clang++` 会明确报错。
- 训练准备 `prepare.py` 只访问训练划分：优先从 combined 特征缓存 `local/cache/features_mnist_154.npz` 只读取 `f_train`/`y_train` 键，否则读取独立的仅训练缓存 `local/cache/features_mnist_154_train.npz`，必要时才调用 `load_train_mnist()` 只加载官方训练 IDX 文件；只提供训练划分文件也能完成训练准备。生成的 `train.npz` 只含 `x`、`y`，测试集不进入训练；模型按训练损失选择。
- `--trials` 必须为正整数（≥1），`--seed-offset` 必须为非负整数（≥0）；训练入口在导入 NumPy 前通过 `thread_env.py` 把未显式设置的 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` 默认为 `1`（已有显式设置不被覆盖）。
- 本地重训结果写到已忽略的 `local/runs/own_train/`：`key.bin`、`trial*.bin`、`training_summary.json`；已提交的 8 组证据保留在 `results/own_train/`，不会被覆盖。

本次 8 组选中的新 key：

```text
@uxtgEhE-YB-ra$-_ZPFiI9xvwqd4[p}z|RGEfw&yy/-3GOdgW{m!oj P
```

对应训练 56647/60000（94.4117%）、测试 9476/10000（94.76%）。

### 其他可复现实验

```bash
uv run python -m mnist_golf.baseline         # 57 维特征无约束线性上限：97.51%
uv run python -m mnist_golf.formula_screen   # 候选像素×导数公式筛选（训练集 3000/2000 划分）
uv run python -m mnist_golf.relaxation_demo   # 连续松弛 + 单字节坐标下降的教学基线（约 1 分钟）
uv run python -m mnist_golf.visualize        # 重新生成 results/figures/*.png
```

`visualize` 读取 Jelly 缓存时会做与 `evaluate --jelly auto` 相同的形状/取值校验与前 8 张抽样比对，并且要求 `results/own_train/key.bin` 存在（缺失报错，不会静默少画 `own_trained_154`）。

### 实时手写 demo

```bash
uv run python -m mnist_golf.demo
```

会打开单文件 Tkinter 手写板：在左侧用鼠标写 0–9，无需点击识别按钮；书写过程中后台线程约每 40ms 刷新一次 28×28 预览，同时显示原始 154 字节、147 字节 Python 模型与 130 字节 Jelly 模型的预测和 0–9 概率分布条，Esc 清空。输入会按 MNIST 风格自动居中缩放到 28×28，不需要读取 MNIST 数据。需要本地图形桌面环境。

概率条是展示用分布，不是原模型的校准概率：154/147 使用原始 `score`（越小越优）取负号，130 使用同一 Jelly 程序在 `argmax` 前的原始 10 维分数；三者都先按类别内标准化，再以 `T=0.3` 做 softmax。原始程序仍分别只输出 `argmin` / `argmax`，Jelly 的 130 字节文本未改动。

## 文档导航

| 文档 | 内容 |
|---|---|
| [原文与事实核验](docs/01-article-review.md) | 文章说了什么、逐项核对、精确代码、130 的 Jelly 口径、训练公开程度、未复现的背景条目 |
| [逐步数学推导](docs/02-math.md) | 从像素→两次 gradient→四轴 `irfftn`→57/54 特征→`int64` 溢出权重→分数/损失→离散搜索，完整公式与形状 |
| [问答](docs/03-qa.md) | 34 个高频问题：字节数为何差 1、为什么 54、为什么溢出、130 为什么不是 Python、能否用测试集等 |
| [训练复刻说明](docs/04-training.md) | 代码地图、一键训练、算法逐层说明、实际 8 组结果、候选公式筛选、许可与限制 |
| [原始推文证据](docs/evidence/tweets.md) | 8 条关键推文原文；配图在 `docs/evidence/` |

## 数学与可视化速览

![六个导数乘积通道与 57 维特征](results/figures/pipeline_154.png)

![10×57 int64 权重矩阵](results/figures/weights_154.png)

![测试混淆矩阵](results/figures/confusion_matrices.png)

## 项目结构

```text
mnist-golf-lab/
├── pyproject.toml / uv.lock / .python-version
├── src/mnist_golf/
│   ├── data.py                       下载 + SHA-256 + IDX 加载
│   ├── features.py                   57/54 维特征与缓存
│   ├── models.py                     154/147 字节程序、int64 权重、推理
│   ├── jelly.py                     130 字节 Jelly 程序运行器
│   ├── _jelly/                      Jelly 解释器（MIT 内置）
│   ├── independent_search/          独立 57 字节训练器（MIT 改编）
│   ├── paths.py                      所有默认路径的唯一来源：锚定仓库根，显式相对路径按当前目录解析
│   ├── storage.py                    原子写 NPZ/NPY（精确路径，不自动加后缀）
│   ├── cli.py                        CLI 正整数/非负整数参数校验
│   ├── thread_env.py                 训练入口在导入 NumPy 前设置 BLAS/OpenMP 默认单线程环境变量
│   ├── train.py                     训练入口
│   ├── baseline.py                  无约束线性基线
│   ├── formula_screen.py            候选公式筛选
│   ├── relaxation_demo.py           连续松弛教学基线
│   ├── demo.py                      实时三模型手写板（Tkinter）
│   ├── evaluate.py                  统一评测与 JSON
│   └── visualize.py                 图表生成
├── docs/                            推导、问答、原文核验；evidence/ 只放外部一手证据
├── results/                         规范结果与审计证据：metrics.json、预测缓存、图表、实验摘要
│   ├── figures/                     图表输出
│   ├── own_train/                   本次 8 组训练证据
│   └── logs/                        人工运行捕获的评测与训练日志
├── local/                           本机工作区（整个目录不提交）
│   ├── data/raw/                    本地 MNIST 原始文件（由 data 命令下载）
│   ├── cache/                       特征缓存（含仅训练缓存 features_mnist_154_train.npz）、训练输入 train.npz、pytest/ruff 缓存
│   └── runs/                        本地重训输出（默认 runs/own_train/）
├── tests/                           自动化核验
└── .venv/                           uv 环境（不提交）
```

### 哪些内容会进 Git

只有下面四个目录和根配置文件会进 Git，其余都是本机内容：

| 位置 | 进 Git | 放什么 |
|---|---|---|
| `src/`、`tests/`、`docs/`、`results/` | ✅ 提交 | 代码、测试、说明文档与外部一手证据、规范结果与审计证据 |
| 根目录配置文件（`pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore`、`README.md`、`AGENTS.md`） | ✅ 提交 | 环境、依赖、文档与仓库约定 |
| `local/` | ❌ 忽略 | 下载的 MNIST、特征缓存、训练中间文件、本地重训、pytest/ruff 缓存；删了可按命令重建 |
| `.venv/`、`__pycache__/` | ❌ 忽略 | 运行环境与字节码缓存 |

> **从旧布局升级的克隆：** 旧版的 `data/` 与 `artifacts/` 已不再是默认位置，也未被 `.gitignore` 忽略（例如 `data/raw/`、`artifacts/features_mnist_*.npz`、`artifacts/runs/`、`artifacts/own_train/current.npy`）。请一次性删除这些残留，或把需要保留的文件手动搬到 `local/` 对应位置（`local/data/raw/`、`local/cache/`、`local/runs/`）；数据、特征缓存与训练中间产物都可由对应命令按需重建。

用 `git ls-files` 可以列出所有已提交文件；用 `git status --ignored --short` 可以查看被忽略的本机内容。`results/` 由脚本生成但刻意提交：别人拿到仓库无需重跑即可看到核验过的结果；重跑 `evaluate` / `visualize` 后若数字或图表变化，Git 会显示为改动，需确认后再提交。`local/` 永远不提交。

产物职责：`results/` 放要提交的所有结果、图表与审计证据（训练证据在 `results/own_train/`，运行日志在 `results/logs/`）；`local/` 放全部本机生成物（下载数据、缓存、本地重训与工具缓存）；`docs/evidence/` 只保存外部一手证据。各命令的默认产物固定在仓库根目录下，显式传入的相对路径按当前工作目录解析。

## 口径与限制

- **原始模型**：使用原作者发布的权重/程序，在官方 MNIST 测试集上评测；154/147/130 数字与原文/原帖逐位一致。
- **自训模型**：固定 57 特征、57 字节可打印 ASCII 字符、11–20 次方与 `argmin` 规则，从零训练；不保证复制原始 key 或原作者的 Astra/PySR 发现过程。
- **130 模型**：其 Jelly 训练代码未公开，本仓库只精确复现公开程序的推理与 96.66%；Jelly 码表 130 字节与 UTF-8 242 字节、Python 的 154/147 字节不能混为一谈。
- **背景条目**：文中提到的 993 字节 (99.25%) 与 1957 字节 (99.41%) 分类器不属于本次核心复现范围，未复现。
- **依赖与系统**：核心数字在 Windows 64-bit、Python 3.13.17、NumPy 2.5.5 下验证；不同编译器/浮点顺序会改变离散训练轨迹，复现训练时请预期得到同量级但可能不同的 key。
- **体积口径**：154/147 字节包含三行源码与 key，不包含 Python/NumPy 解释器、数据集或操作系统内存；比较时请保持同一口径。

## 许可与致谢

- 原始 154 字节分类器：Miles Cranmer；原始 147/130 字节版本：@SolsticeEm73365（aiusecaneverything）。
- 离散搜索代码改编自 [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154)（MIT），其上游为 [ajanraj/mnist](https://github.com/ajanraj/mnist)（MIT）；许可证分别在 `src/mnist_golf/independent_search/LICENSE`。
- Jelly 解释器内置自 [DennisMitchell/jellylanguage](https://github.com/DennisMitchell/jellylanguage)（MIT），许可证在 `src/mnist_golf/_jelly/LICENSE.txt`。
- MNIST 数据来源：[CVDF / Google Cloud Storage](https://storage.googleapis.com/cvdf-datasets/mnist/)；SHA-256 见 `src/mnist_golf/data.py` 和 `results/metrics.json`。
