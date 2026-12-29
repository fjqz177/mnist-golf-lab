# 训练代码复刻：从零搜索 57 个可打印字节

## 1. 先划清“原作者的训练”和“独立复现的训练”

原始 154 字节帖子只说 “Found with Astra + PySR”，没有公布：

- Astra 的提示词、交互记录、生成的候选公式；
- PySR 的搜索配置、采样数据、适应度定义；
- 将公式化成 57 个特征切片的步骤；
- 搜索 57 个字节的完整算法、损失、种子和训练日志。

130 字节作者也只给了高层描述（MIMO 式建模、二次代理、大 K-best beam、AVX-512 C++ 并行回火），没有代码。

因此本仓库提供的是**可运行、可验证的独立训练复现**：

1. 固定原帖的 57 特征、可打印字节码本、11–20 次方和 `argmin` 规则；
2. 从 60,000 张训练图从零搜索一个新的 57 字节串；
3. 训练器遵循 MIT 许可，改编自公开独立复现 [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154)（其又改编自 [ajanraj/mnist](https://github.com/ajanraj/mnist)）；
4. 另外附有一个小型的“候选公式筛选”脚本，用来说明为什么 `gx*gyy` / `x*gxx` 这类“斜率 × 曲率”公式是合理的符号搜索方向。

这不等同于把 Cranmer 原来的权重搜回来，也不等同于复现 Astra 的完整符号搜索；文档和指标中把两者明确分开。

## 2. 训练相关文件

```text
src/mnist_golf/
├── paths.py                     所有默认路径的唯一来源（锚定仓库根）
├── storage.py                   原子写 NPZ/NPY（精确路径，不自动加后缀）
├── cli.py                       CLI 正整数/非负整数参数校验
├── thread_env.py                导入 NumPy 前设置线程环境变量（默认单线程）
├── independent_search/
│   ├── prepare.py               生成只含训练集的 train.npz
│   ├── blocks.py                教师模型、曲率、退火包装（Python）
│   ├── blocks.cpp               退火与块搜索（C++20）
│   ├── search.py                40 初始候选 → 保留 8 → 40 轮搜索
│   └── LICENSE                  MIT（ajanraj）
└── train.py                     一行命令训练入口
```

全仓库目录结构见 [README](../README.md#项目结构)；评测、可视化与辅助实验统一从 `mnist_golf.*` 模块运行。

## 3. 一键运行

### 3.1 环境

```bash
uv sync --all-extras
```

普通推理与测试使用基础依赖（NumPy、SciPy、SymPy、Matplotlib、Pillow；由 `uv.lock` 锁定）；训练另外需要本机 C++20 编译器：

- Linux / macOS：`g++` 或 `clang++`；
- Windows：`g++`（本次验证用 MSYS2 UCRT64 的 g++ 16.2.0）。

`blocks.py` 会：

1. 查找 `g++` 或 `clang++`；找不到时抛出明确的 `RuntimeError`，提示安装编译器并加入 `PATH`；
2. 按 `blocks.cpp` 内容 SHA-256 的前 16 位命名共享库，所有平台都编译到系统临时目录 `mnist_golf_154_engine/` 下的 `search-<hash>.dll`（Windows）或 `search-<hash>.so`（Linux/macOS），不写入源码树；
3. 编译时先写入该目录下唯一的临时文件，完成后用原子替换改名为最终文件，失败则清理临时文件；
4. 用 `ctypes.CDLL` 加载；
5. 在 Windows 上自动把 MinGW 的 DLL 目录加入搜索路径，并用 `winmode=0` 加载（这部分是针对原始 POSIX 实现做的移植修补）。

训练入口 `train.py`、`search.py` 与 `blocks.py` 在导入 NumPy 前导入 `thread_env`，把未显式设置的 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` 默认为 `1`；已有显式值不会被覆盖。下面 §3.3 显式设置环境变量的命令仍然可用，但不再是必需。

### 3.2 训练命令

默认输出到已忽略的 `local/runs/own_train/`，不会覆盖已提交的 8 组证据 `results/own_train/`。下面的命令显式写出该本地目录：

```bash
uv run python -m mnist_golf.train --outdir local/runs/own_train --trials 4
```

可选参数：

- `--trials 8`：正整数（≥1），跑 8 组独立随机种子；默认 4；
- `--seed-offset N`：非负整数（≥0），换一批种子（每组 seed 与 trial id 决定）；默认 0；
- `--train-npz PATH`：复用已生成的特征 NPZ（只含 `x`、`y`；`search.py` 加载时校验键、形状 `(N,57)`/`(N,)`、标签 0–9、特征有限值，以及可选 `split` 元数据若存在必须为 `"train"`）。

输出（以 `--outdir local/runs/own_train` 为例）：

```text
local/runs/own_train/
├── current.npy              每轮保留的候选索引矩阵（过程文件）
├── trial0.bin ... trialN.bin   每组最终 57 字节 key
├── key.bin                  按训练目标选出的 key
└── training_summary.json    选中 trial、损失、全部 key
```

已提交的 8 组证据在 `results/own_train/`，完整日志在 `results/logs/own_train_8trials.log`。
训练日志写到标准输出（重定向即可保存）。

### 3.3 本次实际运行的配置与结果

本次在 Windows 64-bit、Python 3.13.17、NumPy 2.5.5、SciPy 1.18.1、MSYS2 g++ 16.2.0 下运行。本次提交的 8 组证据保存在 `results/own_train/`；下面的可重跑命令把结果写到已忽略的本地目录，避免覆盖已跟踪证据。

Windows PowerShell：

```powershell
$env:OPENBLAS_NUM_THREADS=1; $env:OMP_NUM_THREADS=1
uv run python -m mnist_golf.train --outdir local/runs/own_train_8trials --trials 8
```

Linux / macOS：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m mnist_golf.train --outdir local/runs/own_train_8trials --trials 8
```

实测 8 组共约 106–156 秒（约 2–3 分钟，随系统负载和 shell 环境变化）。8 组的训练选择损失与 key（key 中含 `|` 等 Markdown 特殊字符，故用纯文本列出）：

```text
trial 0  loss=0.067053  key= ,,tN+ud*f5SraM/[vB95IffvzqExPpgyBSDjfwD^^ SzG-Rg)qR;ejzP
trial 1  loss=0.063732  key=@uxtgEhE-YB-ra$-_ZPFiI9xvwqd4[p}z|RGEfw&yy/-3GOdgW{m!oj P   <-- selected
trial 2  loss=0.064913  key=@1)JsVhE-BMWra$-_Zz`xIzxvhq;t[pgyBmG@fw;0uAT9G-Rg)qRHojzP
trial 3  loss=0.065500  key=@uxt]!h$WYyWra$/_ZK.a-kxSG?d3[p+eQRsEfwFyz/-36{qQtB];ojcP
trial 4  loss=0.065501  key=@hfJ]?hE}YMWra$3QZPMx-kxSzqdf[HqoqRGEfwN0h/-38-R.-%R;eMzP
trial 5  loss=0.066425  key=`fht7:hE}YjWra$F_Za?xIkxKordf[Hgor]GEfw&RM/-38O!.-%R;ojcP
trial 6  loss=0.065517  key=E%4t2+h$-YjWra$'_Z$F5I@xvhr7f6sko|SGEfwNJz/-3G}RsWB}Hoj`P
trial 7  loss=0.067108  key=`uft&DhEVY!Wra<%[KK*5Wkx#x%df[Hko|SDEfUN0h/-3GOR.b%q;ejbP
```

选中 key 的最终评测：

```text
训练集：56647 / 60000 = 94.4117%
测试集： 9476 / 10000 = 94.7600%
```

测试准确率高于训练集 0.35 个百分点，原因与原始 key 的同类现象一致（固定划分、困难样本比例、单次评测波动）；训练与选择均未使用测试集。完整日志在 `results/logs/own_train_8trials.log`，摘要 JSON 在 `results/own_train/training_summary.json`。

## 4. 搜索算法逐层说明

### 4.1 数据准备（`prepare.py`）

- 训练准备调用 `load_or_build_train_features(variant="154")`，只访问训练划分或训练数组：
  - 若 combined 缓存 `local/cache/features_mnist_154.npz` 存在且元数据匹配，只读取其中的 `f_train`（60000×57 特征）与 `y_train`（标签）两个键，不读取测试数组；
  - 否则若独立的仅训练缓存 `local/cache/features_mnist_154_train.npz` 存在且有效，直接读取；
  - 若以上缓存均不可用（缺失、元数据不匹配或数组非法），才调用 `load_train_mnist()` 只加载官方训练 IDX 文件（`train-images-idx3-ubyte.gz`、`train-labels-idx1-ubyte.gz`），提取 60,000 张训练图的特征并写入仅训练缓存。
- 特征缓存带 JSON `metadata`（`version=2`、`variant`、解析后的 `data_dir`、`split`），元数据缺失/不匹配或数组非法会自动重建；显式传入不同的 `data_dir` 会使用带路径哈希后缀的独立缓存文件；缓存写入为“临时文件 + 原子替换”。
- `prepare.py` 再通过 `storage.save_npz` 写出 `local/cache/train.npz`，其中只有 `x`（60000×57 特征）和 `y`（int64 标签），**不写测试集**；写入精确路径，不会被 NumPy 自动追加后缀。
- 因此在干净环境中只提供训练划分文件就能完成训练准备，训练过程不会打开测试文件；`search.py` 也只读取 `train.npz`。

### 4.2 连续教师（`blocks.py: Dataset`）

1. `Dataset.__init__` 先对每张图的特征做 L2 归一化 `normalization(F)`；
2. `fit_teacher(X, Y, reg=0.083)`：
   - 用 `gram = X.T @ X` 和 `gram + reg*I` 的 Cholesky 分解得到白化矩阵；
   - 用 SciPy `minimize(method="L-BFGS-B", maxiter=55)` 拟合带 L2 正则的多分类逻辑回归；
   - 返回连续教师权重 `teacher`；
3. 在教师 logits 上用温度 `TEMP=1.47` 的 softmax 计算样本概率；
4. 按 softmax Hessian 公式组装二阶矩阵 `Z`，把 57×10 的权重维度加上一个类别偏置维度，得到 580×580 对称矩阵；
5. 用 Schur 补消去最后的全局类别偏置块，分出 `G`（特征相关曲率）和 `H`（全局类别偏移曲率）。

`normalization`、`TEMP`、`reg` 都是参考实现的选择，不是从文章得到的；它们不影响“固定特征 + 字节 codebook”这个问题的定义。

### 4.3 初始候选（`search.py: init`）

对每个 trial：

- 初始化 40 个候选，用 8 线程并行；
- 每 3 个候选轮换一组退火参数 `(T, end, step)`；
- 用 `np.random.default_rng` 的固定种子（`19557 + i + trial*10000`）初始权重扰动；
- `anneal()` 先在二次代理上做 2400 步模拟退火，产生 3 个候选，再合并；
- 用 `smooth_loss` 取前 8 个进入主循环。

### 4.4 主循环 40 轮（`search.py: refine`）

每轮对 8 个候选并行：

1. 以 `prog=i/40` 控制退火温度逐步降低；
2. `adapt()` 每次随机选择：
   - 幂次/损失权重（1、2、4）；
   - 邻域尺度 `k`、`k2`；
   - 6,144–12,288 张训练图的随机子采样；
   - 退火初温/末温、块大小 `maxsize` 21–45、扫描次数 sweeps 10–29；
3. C++ `block()` 从当前 57 字节出发，在真实训练子采样上计算 logits 和真实 softmax 损失，通过成块替换字节并做退火，保存 8 个检查点；
4. Python 把原候选与 8 个检查点合并，选真实训练损失最小的一个；
5. 每 10 轮保留前 6 + 复制前 2，形成下一轮 8 个候选；
6. 40 轮后返回该组最优字节串和训练损失。

### 4.5 组间选择

跑完 `--trials` 组后，按训练集上的 `op.loss`（间隔损失）取最小者，**不使用测试集**。它和“原作者的训练算法”不同，但共享同一组离散约束，因此能作为“从零训练能否达到原始量级”的证据。

## 5. 候选公式筛选（`formula_screen.py`）

这不是 PySR/Astra，而是可快速核验的固定公式对照实验。

### 5.1 实验设置

- 通过 `load_train_mnist()` 只读取训练划分，并取前 5,000 张图使用：前 3,000 张拟合，后 2,000 张验证；
- 对每张图计算点式导数：

$$
g_x,g_y,g_{xx},g_{xy},g_{yy}
$$

- 对每个候选公式得到的 28×28 图，用 25 个低频余弦基函数

$$
B_{u,v}(r,c)=\cos\!\left(\frac{\pi u(r+1/2)}{28}\right)\cos\!\left(\frac{\pi v(c+1/2)}{28}\right),
\qquad u,v\in\{0,\ldots,4\}
$$

做投影，得到 25 维特征；
- 用训练部分拟合 `StandardScaler + LogisticRegression(alpha=1.0)`，报告验证集准确率；
- 测试集完全不参与。

### 5.2 本次结果

```text
 90.90%  gx*gyy
 90.30%  x*gxx
 88.65%  gx*gxy
 88.25%  x+gxx
 88.20%  x
 88.15%  x+gx
 87.40%  x*(gxx+gyy)
 87.35%  gxx
 87.25%  gx
 ...
```

结果支持两点：

1. “像素/一阶导数 × 二阶导数”明显比单用像素或单用导数更有判别力；
2. 简单的乘积 `gx*gyy` 与 `x*gxx` 排在前二，和原帖最终采用的“`X*d(d(X))` 经投影”属于同一思想。

这也与公开独立仓库 `arkeshbora1-hue/mnist-154-bytes` 的 PySR 小实验一致（其 README 报告在 600 张图上 `gx*gyy` 和 `x*gxx` 表现最好）。但我们的 25 维余弦筛选不等于原作者的 57 维四轴 `irfftn` 特征，也不是 PySR 演化搜索，只作为可理解、可复跑的辅助证据。

运行：

```bash
uv run python -m mnist_golf.formula_screen
cat results/formula_screening.json
```

**与 PySR 的关系。** `pyproject.toml` 的可选 `search` 组保留了 `pysr` 依赖；`uv sync --all-extras` 会安装它，但本仓库不把 PySR/Julia 作为默认验证步骤，也没有把任何 PySR 结果计入指标。上面的 `formula_screen.py` 是可独立运行的固定公式对照实验，用来解释符号搜索可能朝哪个方向走，而不是 PySR 的替代品。

### 5.3 连续松弛教学基线（`relaxation_demo.py`）

如果只允许“把字符看成概率、对期望权重做 Adam”，会发生什么？这个脚本给出一个可复跑的答案：

1. 每个字节位置 $j$ 维护 93 个字符的 logits $L_{j,a}$ 与温度 $\tau$；
2. 用 $P_{j,a}=\operatorname{softmax}(L_{j,a}/\tau)$ 计算期望权重
   $\bar W_{c,j}=\sum_a P_{j,a}C_{a,c}$ 与交叉熵损失；
3. 用数值稳定的温度调度做 Adam（5 个阶段，共 700 步，全 60,000 训练图）；
4. 取 $\arg\max_a P_{j,a}$ 得到离散 byte；
5. 再在训练子集（前 20,000 张）上做单字节坐标下降：固定其余 56 个字节，尝试该位置的全部 93 个字符，选训练交叉熵最小的一个；4 轮后不再变化；
6. 测试集只在最后评测一次。

本次运行结果：

| 阶段 | 训练准确率 | 测试准确率 |
|---|---:|---:|
| 连续混合权重（softmax 期望） | 87.78% | 不参与选择 |
| 直接取整为 57 个离散字节 | 67.75% | 不参与选择 |
| 单字节坐标下降 4 轮后 | 83.96% | **85.52%** |

这份结果说明朴素松弛在“一个字节同时决定 10 个权重”的耦合下离散化损失很大，也解释了为什么主训练器要加入二次代理、多个候选和块移动。输出在 `results/relaxation_demo.json`，运行：

```bash
uv run python -m mnist_golf.relaxation_demo
```

实际耗时只打印到标准输出，不写入结果 JSON；因此模型与 key 不变时，重复运行不会仅因计时不同而改动受跟踪的结果文件。

## 6. 无约束线性上限（`baseline.py`）

为了区分“特征不够好”和“字节约束太强”，我们训练一个同特征但权重自由的逻辑回归：

```bash
uv run python -m mnist_golf.baseline
```

结果：训练 58548/60000，测试 **9751/10000 = 97.51%**（57 维，`StandardScaler` + `alpha=0.1`）。

这说明 57 维特征本身足以达到约 97.5%；原始字节权重 95.11%、本仓库自训字节权重 94.76% 的差距，主要来自 57 字节 codebook 的离散约束和非凸搜索。

## 7. 复现训练的注意事项

1. **不要把测试集放进训练 NPZ**：`prepare.py` 通过只读训练接口生成仅训练 NPZ；`search.py` 只读该 NPZ，并校验 `x`/`y` 键、形状 `(N,57)`/`(N,)`、标签 0–9、特征有限，以及可选 `split` 元数据若存在必须为 `"train"`。
2. **编译器/浮点环境会改变轨迹**：`-march=native -O3 -ffast-math`、`shuffle` 实现、线程调度都会影响离散搜索。要复现“某一条”轨迹需固定编译器、线程数和种子；不同机器应期待同量级、不同 key。
3. **共享库缓存与编译器查找**：本仓库已在 `blocks.py` 处理 Windows 的 MSYS2 DLL 搜索路径与 `winmode=0`；所有平台都把共享库编译到系统临时目录 `mnist_golf_154_engine/`，按 `blocks.cpp` 内容 SHA-256 前 16 位命名为 `search-<hash>.dll/.so`，先写唯一临时文件再原子替换；找不到 `g++`/`clang++` 时会抛明确 `RuntimeError`。
4. **训练器选择的是训练目标，不是测试准确率**：如果拿测试分数反复挑 trial，就会引入测试集选择偏差；我们没有这样做。
5. **原始 154 字节 key 随时可复现**：即使重新训练不能精确复刻原作者搜索，用原帖 57 字节字符串仍可精确得到 95.11%，也可复现 147 的 95.26%；自训 94.76% 是额外的“训练代码可运行”证据，不冒充原权重。

## 8. 许可与致谢

- `src/mnist_golf/independent_search/` 的 `blocks.py`、`blocks.cpp` 及算法结构改编自 [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154)（MIT），其原始版本来自由 [ajanraj/mnist](https://github.com/ajanraj/mnist) 的 MIT 训练器；许可证保留在该目录下。
- 我们对参考实现做了：Windows/MinGW 共享库加载、按 `blocks.cpp` 源码哈希命名与原子替换的跨平台临时目录缓存、包内模块化、`--trials/--seed-offset/--outdir` 参数、结构化训练摘要、只读写训练 NPZ 的入口整合。
- 130 字节 Jelly 运行器内置 [DennisMitchell/jellylanguage](https://github.com/DennisMitchell/jellylanguage)（MIT），许可证在 `src/mnist_golf/_jelly/LICENSE.txt`。
- 原始分类器与 130 字节程序版权归各自作者；本仓库用于复现、核验与教学。
