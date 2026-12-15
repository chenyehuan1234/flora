# Flora · 深度学习工作站

这是一个运行在自己电脑上的 PyTorch 工作站。浏览器负责配置、监控和查看结果；训练由独立 Python 进程执行。默认用内置 Digits 和 PetalNet，不需要注册账户或租 GPU。

## v0.3.0 更新

还是 Flora 原来的简洁界面。新增快速导航（Ctrl/⌘ + K）、真实排队位置、实验筛选和可刷新的比较链接、指标 CSV、可往返 CLI 的 YAML 配方。样本按固定分区查看；从错例进入后可浏览相邻样本；评估按精确权重保存，不会把旧评估套到新权重。临时掉线时继续读取同一个分析任务，不重复提交。每一轮的痛点和验证见 [十轮迭代记录](docs/ITERATIONS.md)。

## v0.2.0 更新

模型工坊直接显示内置模型与可搜索的库；训练页可就地换模型、预检输入，工作区草稿会在当前浏览器恢复。数据集支持保留官方划分，以及只从原训练集分出验证集。操作和 IMDb 示例见 [0.2.0 工作流](docs/WORKFLOW-020.md)。

## 界面语言

首次打开时，如果浏览器的首选语言是中文，Flora 会使用简体中文，否则使用英文。左侧导航底部的 **中文 / EN** 按钮可随时切换；窄屏时在右上角。选择会在当前浏览器保存，不会重置正在编辑的实验或更改 Python、YAML 配置字段、模型名、数据集名和原始日志。Linux 若无法显示汉字，请安装系统 CJK 字体，如 Noto Sans CJK SC。

已有 v0.1.0 时，可把新版本解压到新目录。先停止旧服务，再用新版环境通过 `python -m backend.launch --workspace 旧工作区目录 --open` 打开旧工作区；不需要重导数据。不要在同一个工作区同时运行两版服务。

## 先跑通一次

1. 把压缩包完整解压到本地可写目录，例如 `D:\Flora\dl-workstation`。推荐 64 位 **Python 3.12**；项目要求 Python ≥3.11。第一次安装要联网下载依赖，预留几 GB 空间。发布包自带前端、字体和 Monaco，不用安装 Node.js。
2. **Windows：**双击 `Flora.cmd`，第一次按 `Y` 安装 CPU 版。**Linux / macOS：**在项目目录运行 `sh Flora.sh`，第一次输入 `y`。安装只写项目里的 `.venv`，不改系统 Python。要使用 NVIDIA，请先看下方配置。工作站会打开 [本地页面](http://127.0.0.1:8765/)。
3. 点击 **New run → Start run**。默认 4 轮，在 Experiments 里能看到曲线、日志、验证样本和模型代码。想验证续训，可把 Epochs 改成 8，点 Pause，等状态变为 paused 后再 Resume。
4. 训练结束点击 **Open weights → Run prediction**，查看一张测试图片的预测、概率与 Grad-CAM。切到 **Evaluate → Evaluate all** 查看整个测试集和错例；切到 **Export** 可导出文件、校验数值、测不同批量的速度。
5. 下次继续用同一个启动器。关掉浏览器不会停止训练。正常停服前先在网页中暂停活跃任务并确认状态；再在服务窗口按 Ctrl+C。不要删除 `workspace`。

**重要：**这是单人、受信任的本地开发工具。自定义模型和数据钩子会以你的系统用户身份执行 Python。子进程可隔离崩溃，但**不是安全沙盒**。不要执行未审查的代码、加载陌生工作区或将端口代理到公网。不要把密钥写进源码、Run 名称、YAML 或日志。

## 手工启动与 GPU

以下都从项目根目录执行。安装脚本只创建项目自己的 `.venv`。如果 Windows 的 Python 启动器选错版本，直接指定：

```powershell
py -3.12 install_flora.py --profile cpu
.\.venv\Scripts\python.exe -m backend.launch --open
```

Linux / macOS：

```bash
python3.12 install_flora.py --profile cpu
.venv/bin/python -m backend.launch --open
```

已有 NVIDIA 显卡时，先在项目的 `.venv` 里按 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 安装匹配驱动的 **torch 和 torchvision**。例如用 PowerShell：

```powershell
py -3.12 -m venv .venv
# 在这里运行官方选择器给出的安装命令，使用 .\.venv\Scripts\python.exe -m pip 代替 pip。
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
py -3.12 install_flora.py --profile existing
.\Flora.cmd
```

- `--profile cpu` 在 Windows/Linux x64 使用已验收的 CPU 轮子；Apple Silicon 使用原生 PyTorch。`--profile existing` 要求项目环境中已有可导入的 torch/torchvision；`--profile pypi` 使用平台默认包。
- **Local → auto** 按 CUDA → Apple MPS → CPU 选择。fp16 训练需要 CUDA；bf16 需硬件支持；MPS 请使用全精度。torch.compile 依赖可用的编译工具链，首次启动较慢。
- 可用 `python -m backend.launch --port 8877 --workspace /path/to/workspace --open` 改端口和目录。下文的 `python`、`pip`、`modal`、`hf` 均指项目虚拟环境里的程序。Windows 可运行 `.venv\Scripts\activate.bat`（cmd），Linux/macOS 可运行 `source .venv/bin/activate`。
- 如果只看到接口而不是网页，确认 `frontend/dist/index.html` 存在。下载的是源码而非发布包时，先按下面的开发步骤构建前端。不要双击 HTML：它依赖同源的本地 API。
- 终端网络受限时，先解决 PyPI / PyTorch 下载源可达性，再重试同一脚本。CPU 轮子、模型和云服务 SDK 不是 ZIP 内置文件。安装完成后，内置数据、本地模型、图表和编辑器不依赖 CDN。

## 六个入口

| 入口 | 用法 |
|---|---|
| Datasets | Add data 选择本地或提供方。Map 展示原始样本特征投影，不是训练后的模型嵌入；Samples 抽样、Quality 核对分布和损坏行、Transforms 实时预览。 |
| Models | 选择内置模型或库，调整分类头、冻结和 LoRA，或编辑自己的 Model。Dry run 会在独立进程前向两条假数据并报告维度、参数量和估算。 |
| Train | 可直接填表或编辑 YAML，保存为 Presets。每次 Start run 都生成独立快照。任务串行；Sweep 提供 Grid、无放回 Random、按历史验证损失更新的 Optuna TPE。 |
| Experiments | 选择 2–4 个 Run 比较曲线、配置、源码和指标。进入单个 Run 后可选择指标、调 EMA、切换对数坐标、筛选和下载日志、选择验证轮次。点右上角调节按钮下载快照。 |
| Playground | 选 Last、Best 或导出权重。星标、备注和归档保存在本地。拖入图片，输入文本 / JSON 张量或抽测试集；运行全量评估、定位高损失和高置信错例。 |
| System | 查看 CPU 分核、内存、Swap、网络、磁盘和驱动提供的 GPU 指标。缺失传感器显示为空。只有身份和启动时间匹配的 Flora 活跃训练进程可以停止；其他显存进程只读。 |

左上角花标返回首页。左下角可在深色工作台和浅色纸面间切换。顶部后端选择器只影响下一次实验，不迁移已启动的任务。

### 导入数据的边界

- 本地文件按路径索引，不复制原始数据。可选分类子目录、CSV、JSONL、Parquet、COCO 或成对的 YOLO `images/` 与 `labels/`。表格默认字段名为 `label`、`text`、`image`，可在 Column mapping 中自定义，数值特征按列选择。图片相对路径不能越出所选目录。
- COCO / YOLO 的分类模式取第一项标注；分割模式把多边形光栅化。只有框时得到矩形近似掩码，不是精确轮廓。不是通用目标检测器，COCO RLE 不是本版本的原生输入。
- 每个导入来源内部按 seed 和比例重新划分 Train / Val / Test，保存固定索引。即使来源选择官方 train 或 test 分区，也**不等于官方基准的标准划分**。修改原始文件后需要重新导入；旧 Run 会拒绝静默读取变更后的数据。
- 内置 torchvision 下载支持 MNIST、FashionMNIST、KMNIST、CIFAR10、CIFAR100。可直接试 `examples/mnist.yaml` 和 `examples/text.yaml`。中断后点 Retry，校验通过的缓存会复用；断点能力取决于服务器和 SDK，服务器不支持范围请求时从头下载。
- Hugging Face 可使用公开集或预先完成 [本地身份验证](https://huggingface.co/docs/huggingface_hub/en/guides/cli) 的账户。Kaggle 需要 [Kaggle 官方客户端授权](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) 及目标数据权限。UI 不接收密钥；SDK 的认证只在本地进行。

### 只写模型

编辑器中使用 `class Model(nn.Module)`，构造器可声明 `input_shape`（不含批次）和 `num_classes`。`forward(x)` 返回分类 logits `[B,C]`，或与掩码等分辨率的分割 logits `[B,C,H,W]`。选择 custom loss 时增加 `compute_loss(logits, targets)`。可选方法 `generate_samples(x)` 返回 `[B,1|3,H,W]` 的 0–1 张量，用于验证画廊里的生成对照图。参考 `examples/petal_model.py` 和 `examples/mask_model.py`。

自定义数据可定义 `transform(x, y, index, training)` 或 `build_dataset(base, training)`。若修改形状，请同步设置 Input shape，保证模型预检和实际输入相符。切换数据集会清空旧的变换与钩子，建议先存 Preset。静态错误和形状错误见 Dry run 的 worker traceback。

- 内置 PetalNet / MeadowMLP / ByteBloom / IrisMask 分别覆盖图片、数值、字节级文本和语义分割。torchvision、timm 面向分类网络，Transformers 适配序列分类。LoRA 作用于可识别的骨干 Linear 和非分组卷积；自定义分类头请命名为 classifier、fc、head 等。
- FLOPs/MACs 统计 Conv/Linear 的理论主项；显存是与 batch 相关的估算，并非实测峰值。Grad-CAM 需要可求导的空间卷积层。置信度热图不是因果解释。
- ROC / PR 使用 2,048 桶的 micro 近似；混淆矩阵可下载 NPZ。为控制内存，类别数上限 4,096，超过 256 类不内嵌整张表。分割错例以最有把握的误判像素作提示。
- Best-K 按验证 loss 排序，Last 保存完整训练状态，包括模型、优化器、调度器、GradScaler、随机数、步数、进度和可选 EMA。暂停在当前优化步骤结束后生效；强停可能丢掉上一个检查点后的工作。星标和归档只改变管理信息，不阻止轮换，请提前下载重要资产。
- 导出先用真实测试输入对 batch 1 和 2 复载校验，失败不会发布文件。TorchScript / ONNX 使用追踪，适合输入结构已知的模型，只把 batch 设为动态；不保证任意数据相关控制流。Safetensors 是权重，仍需对应模型。Benchmark 测原生 PyTorch 预热后的同步前向，不含 I/O 和预处理，不等于导出引擎的速度。

## 脱离 Web 的 CLI

```bash
python -m engine init
python -m engine dry-run --config examples/digits.yaml
python -m engine train --config examples/digits.yaml
# 将下面的 RUN_ID 换成上一步输出的 Run: r...。在另一个终端可以执行 pause。
python -m engine status RUN_ID
python -m engine pause RUN_ID
python -m engine resume RUN_ID
python -m engine predict RUN_ID --sample 8
python -m engine evaluate RUN_ID
python -m engine export RUN_ID --format onnx
python -m engine benchmark RUN_ID --batches 1 8 32
```

`python -m engine --workspace PATH ...` 或环境变量 `FLORA_HOME` 让 CLI 与 UI 共享同一工作区。CLI 训练绕过 UI 的串行排队，不要同时提交争用同一设备的运行。`python -m engine import examples/mnist.yaml` 会下载公开数据，返回数据集 ID。CLI 可单独安装 `pip install -e .`；联网数据、模型库、云和 ONNX 额外需要对应的 `hub`、`remote`、`export` 可选依赖。

## 远程算力：先看传输范围，再决定是否执行

默认仅本机。**Review transfer 是本地估算，不上传也不启动实例。** 数据集所有已索引文件、标签、原路径、代码、钩子、配置及所需的续训状态都会进入远端任务。若共享目录或源文件含敏感内容，先检查是否有权转移。仅对自己信任和控制的目标执行。

- Modal：先按 [官方入门](https://modal.com/docs/guide/getting-started) 在本机配置 SDK。选择卡型、超时和可选报价。价格来自 [Modal 官方价目表](https://modal.com/pricing) 的参考快照，按选定单价 × 超时估算，并非账单或消费上限。A10G 选项请求 A10，A100 对应 40 GB，实际资源看 [官方 GPU 规格](https://modal.com/docs/guide/gpu)。每个任务使用临时 Volume 和消息队列，不常驻部署。
- SSH：目标是已装好同版本 Python 和训练依赖的 Linux/POSIX 主机，需支持 SFTP、可写工作目录和足够临时空间。指定主机、端口、用户和远端 Python 可执行文件（如 `/opt/venv/bin/python`）。预先按可信渠道核对服务器指纹并配置 known_hosts；未知密钥直接拒绝。默认使用 SSH agent 或本地密钥。`FLORA_KNOWN_HOSTS` 和 `FLORA_SSH_KEY` 只指定文件路径，绝不把密钥正文写入配置。不能用密码或任意 Shell 启动串。
- CLI 用 `python -m engine remote-plan --config FILE` 先检查。只有在确认目标和费用后才显式传入 `--allow-remote`。连接中断或取消未确认时，请到算力提供方确认任务已停、临时目录已清理，避免重复启动。远端断点需回传到本地后才能续训。
- 本次没有启动真实 Modal GPU、连接外部 SSH 机器或使用个人账户。已验证范围和待设备验收项见 [验收矩阵](docs/ACCEPTANCE.md)。

## 复现与开发

本地目录 `workspace/datasets/` 保存索引，`workspace/cache/` 保存缓存，`workspace/runs/<id>/` 保存运行快照、`engine-source.zip`、日志、`metrics.jsonl`、`ckpts/`、`qualitative/`、`exports/` 和评估，`workspace/db.sqlite` 存管理元数据。备份时停止服务并一并保留原始数据。源代码快照不包含第三方依赖，重跑历史任务还需参考 `environment.json`。软件版本、设备和非确定性算子都可能改变结果。

源码开发需要 Node.js 22.13+（验收用 Node 24）和 npm：

```bash
cd frontend
npm ci
npm run check
npm run build
cd ..
python install_flora.py --test
# 激活该 .venv 后：
python -m playwright install chromium
python -m pytest -q
python tools/contracts.py
cd frontend
npm run contracts
```

`SPEC.md` 为原始规范；`AGENTS.md` 记录约束与恢复步骤。`docs/openapi.json` 和 `frontend/src/contracts.ts` 同源。发布包自带 `SHA256SUMS.txt`，解压后可用 `python tools/check_package.py` 校验。只有本地 Git 检出的维护者才需要运行 `python tools/release.py OUT.zip`。发布不包含用户数据、密钥、虚拟环境或 node_modules。

### Windows 内置更新

v0.4.0 是首个带更新按钮的版本。已有 v0.3.x 须先**解压新版本到新目录，用原来的 Python 环境启动**；旧版没有更新入口。不要覆盖旧目录，不要运行 CPU 安装器。若不确定现有工作区的位置，打开旧版的实际启动参数核对后再指定。

```powershell
# 在新解压目录中，先激活原有 CUDA Python 环境。
python -c "import torch, torchvision, cryptography; print(torch.__version__, torch.cuda.is_available())"
python -m backend.launch --open --workspace "D:\你的 Flora 工作区"
```

若仅缺更新组件，在该环境执行 `python -m pip install "cryptography>=42,<100"` 即可；**不需要重装 PyTorch、torchvision 或 CUDA**。日常仍用同一入口和工作区路径。打开「系统 → 应用更新 → 检查更新」，显示新版本后，确认安装。安装时请先等训练/导入/评估任务结束。重启后刷新原页面；只连到固定公开仓库的正式 GitHub release，不需要令牌或登录。

更新包用独立固定公钥验签，程序安装到 `.flora-updates` 的独立版本目录，验证并成功启动后才切换。旧程序、原 Python 和工作区原样保留；更新器不会运行 pip 或迁移工作区。仅支持相同工作区格式的更新。若新版本无法启动，仍使用前一版；若需手动忽略更新，原目录用 `python -m backend.launch --original --open --workspace "D:\你的 Flora 工作区"`。请在可写位置解压；首次上 v0.4.0 建议备份实验目录。不运行其余电脑上的命令，历史训练实际设备不变。

[维护者发布流程与签名边界](docs/RELEASING.md)
