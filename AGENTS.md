# AGENTS.md：在本仓库工作的 Agent 指南

本仓库是机器之心文章《154字节就能做一个AI模型？仅三行代码，准确率高达95%》的**可复现实验台、核验仓库与数学教学材料**，不是通用 MNIST 训练框架。开始工作前先读本页；涉及具体分支时，只加载下表对应文档。

## 1. 按任务查阅文档

| 触发条件 | 必读文档 |
|---|---|
| 第一次接触仓库；需要结果总表、入口命令、目录结构或产物约定 | [README.md](README.md) |
| 修改或解释特征、张量形状、索引切片、FFT、权重溢出、损失或数学推导 | [docs/02-math.md](docs/02-math.md) |
| 回答“为什么”、是否用了测试集、130 与 154/147 的算法差异、精度解释，或新增问答 | [docs/03-qa.md](docs/03-qa.md) |
| 修改/运行训练器，处理 C++ 编译器、PySR/Julia、重训 key，或修改辅助实验 | [docs/04-training.md](docs/04-training.md) |
| 修改或核对文章结论、字节数、原帖文字、作者规则、训练公开程度 | [docs/01-article-review.md](docs/01-article-review.md) 与 [docs/evidence/tweets.md](docs/evidence/tweets.md) |

文档之间需要引用细节时用链接，不复制整张表或整段推导。结果数字以 [README.md](README.md) 的结果总表和 [results/metrics.json](results/metrics.json) 为准；数学公式以 `docs/02-math.md` 为准。新增或改变这些事实时，只改权威位置并同步直接依赖它的地方。

## 2. 长期有效的口径与红线

四个模型名称固定：`cranmer_154`、`challenger_147`、`jelly_130`、`own_trained_154`。改动不得混淆它们的语言、体积口径和来源：

- **154/147 与 130 不是同一算法**：154/147 是两次 `gradient`、`irfftn`、57/54 特征、`int64` 幂权重；130 是 Jelly 程序，使用去倾斜梯度投影特征与 `sin(c^m)` 权重。不能写“130 只是 154 的压缩版”。
- **字节口径不可混用**：154/147 是规范三行 ASCII 源码字节数；130 是 130 个 Jelly 码表字节 / 130 字符，UTF-8 文本为 242 字节。
- **原作者训练过程未公开**：Astra + PySR 与 130 的搜索代码均未公开。本仓库训练器只固定架构并独立搜索 57 字节，不能宣称复刻原始训练或搜回原始 key。
- **147 并非严格更优架构**：它少 3 个特征和 3 个 key 字节，测试高 0.15 个百分点，小于 1 个标准误；不要断言“删特征一定更好”。
- **993 字节（99.25%）和 1957 字节（99.41%）未复现**：它们只是文章背景条目，不能写进本仓库结果。
- **`docs/evidence/` 是只读外部一手证据**：推文原文、截图与原始 JSON 不得为了措辞改写。本仓库自己的运行日志在 `results/logs/`，规范结果与审计证据都在 `results/`。

## 3. 实现归属与不可破坏的契约

- 所有默认输入/输出路径只在 `src/mnist_golf/paths.py` 定义（提交产物在 `results/`，本机产物在 `local/`）；新增默认路径先在此命名，命令不要自行硬编码默认位置。
- 特征公式与切片形状只在 `src/mnist_golf/features.py` 修改；权重生成与推理契约只在 `src/mnist_golf/models.py` 维护；130 文本、码表解码与输入约定只在 `src/mnist_golf/jelly.py` 维护。不要在脚本里复制“近似版本”。
- `src/mnist_golf/_jelly/` 是上游 MIT 代码，`src/mnist_golf/independent_search/` 是保留 MIT 许可的改编代码；保持来源说明和许可证，除兼容/安全问题外不重排上游代码。
- 训练入口只能读取训练集，模型与 trial 选择只能依据训练目标；测试集只用于最终报告。训练准备只用只读训练接口 `load_train_mnist` / `load_or_build_train_features`（combined 缓存只读 `f_train`/`y_train` 键），`search.py` 只读 `local/cache/train.npz`（仅 `x`、`y`）；不要在训练路径调用会加载测试划分的 `load_mnist`。
- `evaluate` 默认要求已提交的 `results/own_train/key.bin` 存在，并校验其为 57 字节且全部落在 93 字节可打印 ASCII 码表内；`--jelly auto` 会校验缓存形状/整数 dtype/0–9 取值并用当前程序抽检前 8 张测试图，不一致时提示重跑 `--jelly run`。
- `results/own_train/` 是已提交的 8 组训练证据；本地重训默认写入已忽略的 `local/runs/own_train/`。其中的 `key.bin` 与 `trial*.bin` 是二进制 key，必须二进制读写，不能 `strip()` 或重新编码。
- 数学不变量看似反直觉但都是模型定义；修改前读 `docs/02-math.md` 对应小节：
  1. 两次默认 `np.gradient` 得到 `(3,2,28,28)`，不是标准 Hessian；
  2. `irfftn` 默认对全部四轴变换，最后一轴长度为 54；
  3. 154 取 `.T[:,:3].flat[:57]`，147 取 `.T[:3,:3].flat` 共 54 个，且是 154 的前 54 个；
  4. 权重形状为 `(10,N)`，使用 `int64` 幂与二进制补码回绕；
  5. 推理输入保持 0–255 `uint8`，不做归一化（公共入口对非 `uint8` 抛 `TypeError`）；分数为 `F @ W.T`，预测取 `argmin`；
  6. 可训练字节为 32–126 可打印 ASCII 去掉 `"` 与 `\`，共 93 个；
  7. `@` 与 `fft.irfftn` 必须紧邻；行数/字节数由测试锁定；
  8. Jelly 程序接收嵌套 28×28 列表，不能传扁平 784 列表；常量图像（全 0 或全同值）会抛 `ValueError`。

## 4. 环境与验证

- 一律用 `uv` 管理环境；不要手建 `venv` 或直接 `pip install`。改依赖时编辑 `pyproject.toml`，同步并提交 `uv.lock`。
- 代码格式与基础 lint 用 `uv run ruff format .`、`uv run ruff check .` 处理，提交前跑 `uv run ruff format --check .`。Ruff 配置在 `pyproject.toml`，已排除 `docs/`、Markdown 与内置上游目录 `_jelly/`、`independent_search/`；不要绕过排除去重排规范源码或上游代码。
- 最小验证环境为 `uv sync --group dev`；`baseline` / `formula_screen` 需要可选 `search` extras。数据由 `uv run python -m mnist_golf.data` 自动下载并校验 SHA-256；`local/`（下载数据、特征缓存、本地重训与 pytest/ruff 缓存）整体不提交。
- 修改后的完成标准：
  1. 相关测试与全量 `uv run pytest` 通过；通过删除或放宽断言来“修复”失败不算完成。
  2. 修改模型、特征、权重、指标或字节数后，重跑 `evaluate` / `visualize` 并同步文档与测试；不能只改 `results/metrics.json` 或只改文档。
  3. 修改训练器后至少跑通相关冒烟或完整路径，并记录实际验证范围与耗时；不得伪造未运行的训练结果。
  4. `git status` 无意外未跟踪文件；忽略物和生成缓存不进入提交。
  5. 提交说明用中文，写清改了什么、为什么、如何验证。
- 只有改动 130 原文/运行器、怀疑预测缓存失效或需要从头验证时才运行 `evaluate --jelly run`（约 4 分钟）；默认测试用缓存与抽样子集。`formula_screen` 是固定公式对照，不是 PySR/Astra 复现。

## 5. 文档、代码与提交约定

- 面向用户的解释、问答、文档和提交说明用中文；代码标识符、模块名、测试名保持英文。Markdown 中路径和代码用反引号，命令必须能在仓库根目录用 `uv run` 执行。
- Git 边界按顶层目录划分：`src/`、`tests/`、`docs/`、`results/` 与根配置进 Git；`local/` 是唯一本机工作区，整个目录被忽略。不要把已提交结果或证据放进 `local/`，也不要把本机数据、缓存或本地重训写进 `results/`。
- Python 保持 Python 3.13 兼容，文件顶部用 `from __future__ import annotations` 与类型标注；优先小范围改动，复用包内已有函数。
- 改动测试数量、结果数字、支持矩阵或目录职责时，同步更新 README、相关 docs 与本文件中的指向，避免文档过期。
- 提交沿用 `type(scope): 中文标题`，正文用多条中文要点说明改动、原因与验证；一个提交只做一个逻辑主题。提交前检查 `git diff --cached --stat`，不要改写已发布历史或强制推送。
