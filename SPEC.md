深度学习一体化工作站 — 产品与架构规范 (SPEC.md)
1. 项目定位与核心哲学
构建一个本地优先、云端无缝扩展（Local-First, Cloud-Burst）的深度学习集成工作站。
 * 核心体验：将数据集管理、数据加载、训练循环、混合精度、日志图表、断点续训、硬件监控与权重推理全部封装。用户只需专注两件事：选好配置，或编写纯粹的 PyTorch nn.Module 架构代码，点击即可运行。
 * 可复现性优先：每一次训练（Run）自动快照代码、超参 YAML、随机种子与数据集版本，确保任何权重都能溯源。
 * 引擎与界面解耦：底层训练引擎必须是独立的 Python 包，可脱离 Web UI 通过 CLI 独立运行；前端只做编排、监控与交互。
2. 完整功能模块设计
模块一：数据集中心（Dataset Hub & Inspector）
 * 多源接入：
   * 内置拉取：集成 Hugging Face datasets、torchvision、Kaggle API，支持后台断点续传下载与进度条。
   * 本地导入：支持本地目录挂载（使用软链接/路径索引，避免重复拷贝占满硬盘），自动识别常见格式（ImageFolder、COCO/YOLO、CSV/Parquet、JSONL）。
 * 数据质检与预览（Inspector）：
   * 样本网格/表格抽样浏览（图像、文本、序列数据）。
   * 基础统计：类别分布直方图（检测类别不平衡）、缺失值/损坏文件扫描、图像分辨率或文本长度分布。
 * 预处理与增强流水线：
   * 提供常用预处理模板（Resize、Normalize、RandAugment、Tokenizer 等）及自定义 Dataset 钩子。
   * 实时增强预览：抽一张样本，实时查看经过 Transform 后的输出效果，防止写错增强逻辑。
   * 划分锁定：Train / Val / Test 比例切分与分层抽样，固定 Split 索引文件供多次实验公平对比。
模块二：模型工坊与代码沙盒（Model Studio）
 * 现成架构库：直接索引 timm、torchvision、transformers 生态模型，支持一键切换预训练权重、修改分类头、冻结骨干层（Freeze Backbone）或挂载 LoRA 适配器。
 * 自定义 PyTorch 架构（核心能力）：
   * 内置代码编辑器（Monaco Editor），提供极简脚手架：用户只需继承基类并实现 __init__ 与 forward（以及可选的 compute_loss）。
   * 一键静态/动态预检（Dry-Run Sanity Check）：开训前用指定 Input Shape 跑一次假数据前向传播，立刻反馈：
     * 维度不匹配报错定位；
     * 总参数量 / 可训练参数量（Params）；
     * 理论计算量（FLOPs / MACs）与单 Batch 显存预估；
     * 简洁的模块层级树（Layer Tree）与每层输出 Shape。
模块三：实验编排与超参调度（Experiment Composer）
 * 声明式配置：选择 [数据集] + [模型] + [Loss / Optimizer / Scheduler] + [训练策略]。
 * 工程加速开关：一键启用 AMP 混合精度（fp16/bf16）、梯度累积（Grad Accumulation）、梯度裁剪、torch.compile、EMA 权重平滑、确定性 Seed 锁定。
 * 配置即代码：界面表单与底层 config.yaml 双向实时同步；支持将配置存为可复用模板（Preset）。
 * 任务队列与超参扫描（Queue & Sweep）：
   * 支持将多个实验加入顺序队列（避免多任务同时启动导致显存溢出）；
   * 支持基础 Grid / Random / Optuna 超参搜索，自动批量生成子实验。
模块四：算力后端与训练引擎（Compute & Training Runner）
通过统一接口 BaseRunner 屏蔽底层算力差异：
 * 本地算力（LocalRunner）：自动探测 CUDA / Apple MPS / CPU。训练必须运行在独立子进程，防止 OOM 或段错误拖垮主控台。
 * 云端无服务器算力（ModalRunner）：
   * 选择 GPU 规格（T4 / L4 / A10G / A100 / H100）与超时时间；
   * 自动打包模型代码、同步数据集至 Modal Volume、流式拉回实时日志与指标；
   * 显示预估费用与闲置自动停机保护（Auto-Timeout）。
 * 远程 SSH 算力（SSHRunner，后期扩展）：对接实验室服务器或云算力实例，自动同步代码并拉回日志。
 * 全生命周期控制与断点续训：
   * 支持启动、优雅暂停（Graceful Pause，完成当前 Step 后落盘退出）、强制终止（Kill）；
   * 真·断点续训（Full-State Resume）：Checkpoint 完整保存 model、optimizer、scheduler、grad_scaler、epoch/step 及 RNG state（随机数状态），续训曲线无缝衔接；
   * 磁盘保护策略：仅保留 Best-K 与 Last 权重，自动清理过期 Checkpoint；支持 Early Stopping。
模块五：实验追踪与实时分析（Experiments & Telemetry）
 * 高性能实时图表：流式绘制 Train/Val Loss、Accuracy/mIoU/F1、Learning Rate、Grad Norm、吞吐量（samples/sec）。支持多实验曲线叠加对比、EMA 平滑滑块、对数坐标轴切换。
 * 实时日志终端：虚拟滚动（支持十万行不卡顿）、ANSI 颜色渲染、按级别过滤（INFO/WARN/ERROR）、关键字搜索与一键导出。
 * 定性结果记录（Qualitative Samples）：训练期间按 Epoch 记录验证集可视化样本（如预测对比图、分割 Mask 叠加、混淆矩阵、生成结果图）。
 * 实验对比（Run Diff）：勾选 2~4 个实验，同屏高亮展示超参差异 + 模型代码 Diff + 指标差异。
模块六：权重中心与推理演练场（Weights & Inference Playground）
 * 权重资产库：每个 .pt / .safetensors 文件自动关联所属实验、验证集指标、模型代码快照，支持加星标、备注与归档。
 * 交互式推理（Playground）：选定权重后，直接拖入图片/文本/张量或从测试集随机抽样，即时返回预测结果、置信度分布、单次推理耗时（ms）以及可解释性热力图（如 Grad-CAM）。
 * 批量评估与错题本（Batch Eval & Error Analysis）：一键在 Test 集跑全量评估，输出混淆矩阵、ROC/PR 曲线，并专门聚合 Loss 最高 / 预测最自信却出错的 Bad Cases 供复盘。
 * 导出与基准测试（Export & Benchmark）：一键导出 ONNX / TorchScript / Safetensors，自动做数值精度对齐校验（Max Diff），并实测不同 Batch Size 下的吞吐量与延迟。
模块七：设备性能与资源监控页（System & Hardware Telemetry）
 * GPU 深度遥测（基于 pynvml）：核心利用率（SM Util）、显存已用/总量/实时曲线、温度、功耗（当前 W / TDP 上限）、风扇转速、PCIe 吞吐。
 * 进程管理：列出当前占用 GPU 显存的所有进程（PID、命令、占用显存），支持一键 Kill 残留的僵尸训练进程。
 * 主机资源：CPU 分核负载、内存与 Swap 占用、网络上下行速率（下载数据集/同步云端时可见）、磁盘 IOPS 与关键目录（Datasets / Checkpoints）剩余空间预警。
 * 性能瓶颈自动诊断：根据硬件指标给出极简一行提示（例如：“GPU 利用率低于 30% 且 CPU/磁盘满载 — 建议调大 num_workers 或开启 pin_memory”）。
3. 技术架构规范（给 AI 的工程约束）
技术栈选型
| 层级 | 推荐选型 | 理由 |
|---|---|---|
| 后端 API | Python 3.11+ / FastAPI / WebSocket / Pydantic v2 | 与 PyTorch 原生同语言，异步流式推送日志与指标 |
| 数据存储 | SQLite (SQLModel / SQLAlchemy) + 本地文件系统 | 零配置单机运行，结构化元数据入库，大文件落盘 |
| 训练引擎 | 独立 Python 模块 (engine/) + PyTorch | 进程隔离，支持 CLI 直接调用，也方便打包发给 Modal |
| 前端框架 | React 19 + TypeScript + Vite | AI 代码生成质量最高、生态最稳 |
| 样式与组件 | Tailwind CSS + Radix UI / shadcn/ui (定制) | 高度可控，便于严格执行极简设计规范 |
| 图表与代码 | uPlot 或 ECharts (Canvas) + Monaco Editor | Canvas 渲染支持万级数据点实时刷新不掉帧 |
| 状态管理 | Zustand + TanStack Query | 清晰分离本地 UI 状态与服务端异步数据 |
强制目录结构
dl-workstation/
├── SPEC.md                    # 本规范文档
├── AGENTS.md                  # 给 AI 的编码纪律与当前进度备忘
├── engine/                    # 独立训练引擎（严禁依赖 FastAPI 或前端）
│   ├── core/                  # Trainer, Checkpointer, MetricsLogger, DryRun
│   ├── datasets/              # Dataset Registry, Inspector, Transforms
│   ├── models/                # BaseModel, timm/hf adapter, DynamicLoader
│   ├── runners/               # BaseRunner, LocalRunner, ModalRunner, SSHRunner
│   └── export/                # ONNX / Safetensors 导出与 Benchmark
├── backend/                   # FastAPI 控制面
│   ├── api/                   # REST 路由（按模块拆分，单文件 < 300 行）
│   ├── ws/                    # WebSocket 推送（日志流、指标流、硬件遥测）
│   ├── db/                    # SQLite 模型与迁移
│   └── services/              # 任务调度队列、进程管理、pynvml 采集
├── frontend/                  # React + TS 前端
│   ├── src/components/ui/     # 严格遵循 Design Tokens 的基础组件
│   ├── src/features/          # 按 6 大模块划分的页面与业务组件
│   └── src/styles/tokens.css  # 全局色彩、字体、间距变量
└── workspace/                 # 默认数据存储目录（gitignored）
    ├── datasets/
    ├── runs/<run_id>/         # config.yaml, model.py, metrics.jsonl, ckpts/
    └── db.sqlite

关键架构红线
 * 训练进程隔离：FastAPI 绝不直接 import torch 执行训练，必须通过 subprocess 启动 engine CLI 或提交至 Modal。
 * 指标落盘先行：训练进程将指标实时追加写入 runs/<run_id>/metrics.jsonl，后端通过文件监听/管道推送到前端 WebSocket，断网刷新页面也不会丢数据。
 * 契约先行：前后端交互的 JSON 结构必须在后端用 Pydantic 严格定义，并同步生成/维护前端 TypeScript Types。
4. 美术、UI/UX 与“反标签堆积”规范
视觉基调：精密工程仪器风（Precision Minimalist）
参考 Linear、Vercel、Raycast 的专业工具美学，拒绝廉价后台模板感。
 * 默认深色模式（Dark-First）：
   * 主画布背景：#0B0D10
   * 一级面板/卡片：#12151B
   * 悬浮/表头背景：#181C24
   * 全局分割线：1px solid #222732（靠 1px 细线与留白建立层级，禁用大面积投影、禁用花哨毛玻璃与霓虹渐变）。
 * 克制的色彩系统：
   * 90% 画面为中性灰阶；
   * 仅保留 1 个主强调色（如冷静蓝 #3B82F6 或松石绿 #10B981）用于主按钮与选中态；
   * 语义色仅用于状态圆点与图表曲线（运行中=蓝、完成=绿、警告=琥珀、报错=红）。
 * 排版与等宽数字：
   * UI 文字用无衬线字体（Inter / 系统默认）；
   * 所有数字（Loss、Epoch、显存、耗时、温度、百分比）强制使用等宽字体（JetBrains Mono）+ font-variant-numeric: tabular-nums，防止实时刷新时画面抖动。
“反标签堆积”铁律（AI 编写前端必须遵守）
 * 严禁胶囊标签泛滥（No Pill Spam）：
   * 错误示范：一行实验记录里堆满 [PyTorch] [CUDA] [AMP] [ResNet50] [bs=64] [Running] 五六个彩色圆角块。
   * 正确做法：直接用干净的表格列或等宽纯文本呈现（ResNet50 · bs=64 · bf16），用 · 和弱化文字色（#8B949E）区隔，不套边框、不加色底。
 * 状态只用“极简小圆点 + 文本”：
   * 用 ● Running、● Completed、● Failed 替代色块背景徽章；单屏内彩色实心元素不超过 3 处。
 * 卡片信息密度上限：
   * 列表项或概览卡片最多展示 3~4 个核心信息（名称、状态、核心指标、耗时）；次要超参与元数据一律收进右侧抽屉（Inspector Drawer）或详情 Tab，遵循渐进披露（Progressive Disclosure）。
 * 固定精简导航骨架：
   * 左侧固定窄导航栏（仅 6 个一级入口）：Datasets / Models / Train / Experiments / Playground / System。
   * 顶部极简全局状态条（高度 40px）：当前算力后端切换器 + 一行微型 GPU 负载条 + 运行中任务数。
5. AI 长期开发路线图与协作守则
分阶段里程碑（按顺序推进，每阶段必须可运行）
 * Phase 1：最小闭环（MVP）
   * 搭好前后端骨架 + 极简 UI Theme；
   * 实现 LocalRunner 子进程训练 + 自定义 nn.Module 编辑器 + 1 个内置数据集（如 CIFAR-10）；
   * 实现 WebSocket 实时日志、Loss/Acc 曲线、完整断点续训（Pause/Resume）及基础 GPU 监控页。
 * Phase 2：数据、模型与权重闭环
   * 完善 Dataset Hub（HF/本地软链接）与 Inspector 数据预览；
   * 接入 timm 模型库与 Dry-Run 预检（Shape/Params/FLOPs/显存）；
   * 上线 Weights Hub 与 Inference Playground（单样本推理 + 批量评估 + Bad Cases 列表）。
 * Phase 3：云端算力与实验工程化
   * 实现 ModalRunner（云端选卡、同步、流式日志、费用估算）；
   * 实现任务队列（Queue）、超参扫描（Sweep）、多实验曲线叠加与 Run Diff 对比器；
   * 完善 System 页的僵尸进程清理与瓶颈诊断提示。
 * Phase 4：导出部署与高阶扩展
   * 一键导出 ONNX / Safetensors 与延迟 Benchmark；
   * 增加 SSHRunner 对接远程 Linux GPU 服务器；
   * 支持定性预测媒体日志（Grad-CAM、混淆矩阵、生成图对比）。
给 AI 的长期开发防劣化守则（可写入 AGENTS.md）
 * 小步提交与文档同步：每完成一个子功能，更新 AGENTS.md 中的已完成清单与已知接口变更，严禁一次跨 3 个模块大改。
 * 文件行数控制：单个 Python/TSX 文件尽量不超过 400 行，超出必须拆分子模块或 Hook。
 * 先接口后实现：开发新模块时，先写 Pydantic Schema + 抽象基类 + 单元测试，再写具体实现与前端页面。
 * UI 审查红线：每次写完前端页面，自检是否存在多余的彩色 Badge/Tag、是否存在非等宽的跳动数字、是否破坏了中性灰阶的视觉克制。
