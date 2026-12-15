# Flora 验收矩阵

主规范见 [SPEC.md](../SPEC.md)。本表把真实运行、隔离模拟和仍需外部条件的项目分开，**本地通过不等于已在所有硬件或云账号上验收**。执行环境为 Linux x86_64，Python 3.12.16、PyTorch 2.9.1+cpu、torchvision 0.24.1+cpu、Node 24、Chromium 140。完整测试环境依赖列表见 [tested-linux-cpu.txt](tested-linux-cpu.txt)，仅作复现参考，不要直接覆盖其他平台的环境。

## 1 · 可在本机独立运行

| 规范验收点 | 结果和证据 | 对应测试 |
| --- | --- | --- |
| 引擎独立、受控 API | 训练命令可脱离 FastAPI；独立 Python 进程训练。控制进程导入时未加载 torch。受信 Host、Origin、写请求 token 和自定义代码确认均有反例。 | test_contracts、test_process、test_api |
| 数据与快照 | 内置离线 Digits 共 1,797 条。固定索引、种子、完整 YAML、模型、可选数据钩子、引擎代码 ZIP、SHA-256 及环境记录。篡改模型或钩子被拒。 | test_data、test_snapshot、test_training |
| 自定义模型 | 独立进程预检，卷积/线性层 MACs 与估算显存，逐层形状、分类头、报错回溯、LoRA 层统计。 | test_models、test_providers |
| 精度与优化 | 使用 CPU 真实执行 bf16、EMA、裁剪、非整除梯度累积、固定种子。另在 CPU 开启 torch.compile 跑过 1 轮 MeadowMLP。 | test_media、test_training；编译为单独烟雾测试 |
| 暂停、续训与磁盘轮换 | 对照不中断训练：模式含 dropout、随机翻转和 EMA；截断检查点后的模拟脏记录后，逐步比较 loss、lr、accuracy 和模型/EMA 权重，结果相同。固定损失场景在第 2 / 6 轮早停，只保留一份 Best 及 Last。 | test_training、test_process、test_api |
| 前端与实时链路 | 生产构建进入真实网页，编辑器、预检、启动、暂停、续训、刷新、日志和曲线全链路；服务端按完整记录重放，失效游标重新对齐。样例 5 轮 / 115 步，验证 174/180，loss 0.15468。 | test_browser、test_events |
| 04 Flora 视觉 | 默认深色、可切浅色，单一梅紫强调色，花瓣线面、六入口、40 px 状态栏，指标等宽，状态小圆点。桌面 1440px 与移动 390px 走查，无页面横向溢出。 | test_browser + 截图复查 |

## 2 · 数据、模型与权重

| 规范验收点 | 结果和证据 | 对应测试 |
| --- | --- | --- |
| 来源、版本与质检 | 本地目录和行偏移索引、ImageFolder、COCO/YOLO、CSV、JSONL、Parquet；缺失/损坏、类别、尺寸/长度、变更检测和划分锁定。Arrow 缓存按版本隔离，有单进程上限。 | test_local、test_data |
| 拉取与重试 | HTTP Range、服务器改回 200、摘要错误与 ZIP 越界拒绝。真实下载并导入 torchvision MNIST 的 train 分区 60,000 条，以及公开 HF rotten_tomatoes 的 train 分区 8,530 条。Kaggle 只走 SDK 替身。 | test_hub；可用 examples/mnist.yaml 和 examples/text.yaml 重做公开导入 |
| 实验规模检查 | MNIST 重新划分 48,000 / 6,000 / 6,000。CPU、MeadowMLP、batch 256、1 轮 188 步：验证 92.23%，loss 0.26254。不是官方测试集成绩。本验证环境限制共享文件描述符，检测并记录 workers=0 回退。 | 公开集手工复测；回退逻辑 test_training |
| 样本与增强 | 真实 t-SNE / PCA、样本网格、类别分布、改变尺寸后预览、文本/数值行、种子、分类增强、分割同步变换与自定义数据钩子。 | test_projection、test_local、test_data_ui |
| 架构库 | torchvision 与 timm ResNet18 实际前向，离线微型 Transformers BERT 复载，冻结骨干、LoRA 仅更新适配器和头；真实下载 torchvision SqueezeNet 1.1 预训练权重，输出 [2,10]，总参数 727,626，可训练 5,130。 | test_providers、test_models；SqueezeNet 为单独联网烟雾测试 |
| 权重与推理 | Last / Best / 导出的 Safetensors 均检查来源；星标、备注、下载；图片、文本、张量、固定/随机测试样本、置信度、推理用时与真实 Grad-CAM。 | test_inference、test_deploy、test_playground_ui |
| 测试集评估 | 全量 confusion、micro ROC / PR、最高 loss 与最自信错例，点击错例重跑。默认四轮实验选第 3 轮 Best，独立测试集 175/180（97.22%），5 个误判。与上方五轮验证实验不是同一结果。 | test_inference、test_playground_ui |

## 3 · 编排、云与监控

| 规范验收点 | 结果和证据 | 对应测试 |
| --- | --- | --- |
| YAML 与预设 | 表单改动反馈到 Monaco，非法 YAML/超参阻止提交，合法 YAML 更新表单，预设刷新后可恢复。 | test_editor_ui、test_api |
| 队列和搜索 | 单槽训练。Grid、Optuna 各真实跑完两次 CPU 训练，Random 固定 seed 无放回；搜索空间有上限。选择 2–4 项，浏览器实测 2 项叠图、切验证/对数坐标、显示学习率差异。 | test_sweeps、test_sweeps_ui |
| 图表与日志压力 | 合成 12,000 条指标、100,000 行日志，经 WebSocket 打开；虚拟化只挂载少于 100 行，ANSI、级别和关键词过滤、下载 SHA-256 一致。不是实测刷新帧率。 | test_editor_ui；npm run check |
| 传输与远程恢复 | 只打包已审核的引擎文件和所选数据索引；工作区额外文件、越界路径被排除。独立临时 peer 真实执行 CPU 暂停、再次打包、续训、回传和复载。 | test_remote、test_snapshot |
| Modal | 实际 SDK 完成功能声明；本地临时 Volume / Queue / App 替身执行真实 CPU 训练和结果回传。浏览器本地看报价、确认后才允许提交，换卡则确认失效。计费参考取自 [官方价格表](https://modal.com/pricing) 和 [GPU 规格](https://modal.com/docs/guide/gpu)，不是已发生费用。 | test_modal、test_compute_ui；**未启动云任务** |
| 系统与进程 | 真实读取 CPU、内存、Swap、磁盘空间、IOPS 和网络；模拟 NVML 传感器和进程，验证单位、缺失项与去重。拒绝不属本工作站的 PID 或创建时间不符的进程，实测终止专属测试子进程。 | test_hardware、test_owned、test_api、test_browser |

## 4 · 导出、远端与定性样本

| 规范验收点 | 结果和证据 | 对应测试 |
| --- | --- | --- |
| 三种导出 | LoRA 模型实际导出 ONNX、TorchScript、Safetensors，分别从磁盘重新加载；batch 1/2，atol 1e-5、rtol 1e-4。浏览器下载 ONNX 并对照 SHA-256；一次实测 Max Diff 1.43e-6。 | test_deploy、test_deploy_ui |
| 基准 | 原生 PyTorch 预热、同步前向，报告批量延迟中位数、p95、样本/秒。浏览器实测 batch 1/8/32。 | test_deploy、test_deploy_ui |
| SSH | 本机 127.0.0.1 临时密钥、真实 Paramiko SSH/SFTP、受限 POSIX peer；上传、训练、流式回传、取回 Last、清理；拒绝未知主机。**未连外部服务器**。 | test_ssh |
| 验证画廊 | YOLO 来源，真实进行两轮语义分割训练，输入、真值、预测掩码、生成对照图，逐像素 confusion；生成钩子保持 RNG，不干扰训练。 | test_media、test_playground_ui |

## 仍需目标环境

1. Windows 原生启动、macOS/MPS、NVIDIA GPU（包括 fp16 和物理 NVML）、多进程数据加载的硬件表现需在目标机验收。移动预览是 Chromium 窄视口，不等于真实 iOS。
2. Modal 真机的环境构建、GPU 调度、计费、取消、超时及网络中断，外部 SSH 实例实况，Kaggle 登录和受限数据权限，都需要持有人提供环境并明确批准。没有为测试上传个人数据、启用付费服务或创建外部部署。
3. 任意第三方模型、损失和数据钩子可能要求额外依赖。完整应用的标准任务为单标签分类和语义分割；生成展示钩子不是全套生成式模型训练框架。架构和导出限制见 [README](../README.md)。

## 发布包与回归

- 主回归：**94 项全部通过，0 跳过**（190.48 秒），含 9 个真实 Chromium 流程。5 条警告来自 Starlette TestClient 的 httpx 弃用提示及 PyTorch 的旧 ONNX 追踪接口。另独立复查一次浏览器推理，避免临时提示遮住验收截图。
- 前端：在另一份空目录解压后执行新鲜 npm ci、TypeScript、3 项单元测试、生产构建和 npm audit（本次 0 漏洞报告）。限定 Tailwind 扫描目录后，独立构建的 24 个静态文件逐个 SHA-256 与浏览器验收的版本一致。额外回归覆盖 Linux 非标准语言标签导致的白屏。
- 工程：98 个 Python 文件通过 Ruff 格式检查，静态规则检查通过。重新生成 OpenAPI 及 TypeScript 契约无差异。独立 CPU 虚拟环境执行 pip check 无冲突。
- 已解压的 Linux 包：从 Flora.sh 启动，空工作区生成 Digits，真实完成一轮训练、曲线显示、下载引擎源码 ZIP 和带 Grad-CAM 的预测。
- 从相同安装独立执行 CLI 示例：4 轮、92 步，Last 权重测试集 176 / 180（97.78%）。ONNX 复载与 PyTorch 最大输出差 2.86e-6。基准分别实测 batch 1、8 和 32。此例使用 Last 而不是上文的 Best，不能把不同权重、不同划分的结果混看。

## 重跑与证据

```bash
# 在项目根目录，使用装有所有 extras 和 Chromium 的项目虚拟环境
python -m pytest -q
ruff check engine backend examples tests tools install_flora.py
ruff format --check engine backend examples tests tools install_flora.py
cd frontend
npm ci
npm run check
npm run build
npm audit
```

如系统已有 Chromium，可用 `FLORA_CHROME` 指向可执行文件。设置 `FLORA_EVIDENCE` 为一个本地空文件夹可保留浏览器测试截图。测试使用临时工作区；正式工作区不参与。没有浏览器二进制或生产构建时，浏览器测试会跳过，须检查 pytest 汇总中是否存在 skipped。发布包安装后，POSIX 可在关闭现有服务的前提下执行 `python tools/check_package.py --smoke`，从落地的 `Flora.sh` 实测首次训练、曲线、源码归档下载和推理。

## v0.1.1 · 简体中文与英文

- 初次打开按浏览器首选语言决定，中文浏览器默认简体中文；其他语言默认英文。语言按钮即时更新工作台，刷新后沿用所选语言。切换时未提交的表单、当前日志标签与明暗主题不会重置。
- 中文 Chromium 验收从实际 UI 完成：导入含中文文件名的 CSV、错误路径显示中文、Digits 原始特征图与质检、模型预检、提交训练、实时曲线、查看原始日志、推理和 Grad-CAM、全量评估、系统资源。七个顶层页面均检查 390 px 窄视口无横向溢出。复跑：`python -m pytest -q tests/test_language_ui.py`。
- 升级兼容：旧版的引擎、后端、API 契约和 SPEC 与新版逐文件一致；实际复载了 v0.1.0 CPU 样例的 Digits 和 Last 权重，预测正确且 YAML 逐字节未改动。
- 界面展示值与后端标识分离，模型/数据集名、用户数据、Python 源码、配置字段及原始日志不翻译。已知应用错误有中文说明；外部库的原始错误、堆栈和编辑器内置命令可能仍为英文。
- 未增加真实 GPU、云账号或 Windows/macOS 的验收范围。无部署或上传。

## v0.2.0 · 三项工作流改进

- 模型：真实 Chromium 首屏展示内置模型及已选项；搜索 torchvision resnet18，文本数据展示不匹配提醒；在训练页就地切换两个内置模型，不修改原数据。
- 初次训练：中文从首页选数据；刷新后恢复填写的名称、轮次和模型；就地预检成功、实际运行一轮、在推理台评估。验证全部六个一级入口宽 390 px 时无横向溢出。保留原来中英文和深浅主题。测试：tests/test_workflow_v2.py。
- 固定划分：拒绝非法或缺失分组、重复行 ID、官方列被随机化、测试集为空、对已有验证集强行再切，以及修改后的分组被用于生成快照。旧数据版本摘要延续。测试：tests/test_fixed_split.py。
- 官方 IMDb：从原版归档生成 50,000 条；固定 22,500 训练、2,500 验证、25,000 测试。逐条核对测试集成员与顺序，未动其标签或成员；训练和验证交集为空。新字节 BiLSTM + 加性注意力模板通过预检，65,122 参数；本地 CPU、最大 96 个字节、batch 128、1 轮 176 步，验证准确率 58.60%，完整官方测试准确率 58.256%，测试 Loss 0.670934、ROC AUC 0.6181。只证明固定划分可以真实训练和评估，不是成绩优化，也不能和上一版不同分词器的多轮实验直接比较。
- 本版未改动旧版交付包或用户旧工作区，未租卡、未部署。升级和复跑入口见 [WORKFLOW-020.md](WORKFLOW-020.md)。
