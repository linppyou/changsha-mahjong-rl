# Changsha Mahjong RL (`csmj`)

高性能 **长沙麻将（Changsha Mahjong）** 强化学习引擎、自博弈训练框架与 Web 人机/好友联机对战平台。

## 核心特性

- **零依赖 Rust 高速仿真内核 (`csmj_core`)**
  - 完整实现长沙麻将规则（108 张万/筒/条、258 做将、吃/碰/补张/开杠翻两张/海底捞月/海底炮/扎鸟与各类大小番型，详见 [docs/rules_spec.md](docs/rules_spec.md)）。
  - 内置多线程向量化环境 `PyVecEnv` 与高性能启发式 Bot，通过零拷贝 C-ABI `ctypes` 接口暴露给 Python（另附可选 `PyO3` 绑定 `csmj_py`）。
- **27-Token Transformer + CTDE Oracle Critic (`python/csmj_rl`)**
  - Actor 接收 92 通道 × 27 牌型空间张量，输出 88 维合法动作分布；Critic 在训练期接收 111 通道全局信息（Oracle Critic）显著降低多智能体方差。
- **完整三阶段训练与评测管线**
  - **在线行为克隆 (BC)**：`python/train_bc.py`，直接从 Rust 启发式 Bot 流式采样快速冷启动。
  - **自博弈强化学习 (CTDE-PPO / CTDE-ACH)**：`python/train_rl.py`，支持历史对手池、锚定对手防遗忘、以及 Actor-Critic Hedge (ACH) + EMA 均衡策略。
  - **无偏跨桌竞技场**：`python/arena.py`（2v2 对坐、1v3 入侵与标准误/z-score 显著性检验）及 `python/analyze_behavior.py`。
- **零额外依赖 Web 对战与好友联机桌 (`python/web_server.py`)**
  - 内置 SVG 牌面，支持 **1 人 vs 3 AI**、**多人好友联机房**（任意混排人类与多种 AI 席位）、**AI 参谋（Top-3 推荐动作 + 胜率/EV）** 与对局回放记录。

---

## 目录结构

```text
.
├── csmj_core/           # 零依赖 Rust 仿真内核、启发式 Bot、C-ABI FFI 与单元测试
├── csmj_py/             # 可选 PyO3 + NumPy Python 扩展绑定
├── python/
│   ├── csmj_core.py     # 零拷贝 ctypes 绑定（默认使用）
│   ├── csmj_rl/         # Transformer Actor-Critic 模型与评测工具
│   ├── train_bc.py      # 在线行为克隆（BC）预训练
│   ├── train_rl.py      # CTDE-PPO / CTDE-ACH 自博弈训练
│   ├── arena.py         # 跨桌对战评测（2v2 / 1v3 / vs Heuristic）
│   ├── analyze_behavior.py  # 策略行为统计分析
│   ├── web_server.py    # Web 人机对战与好友联机服务
│   └── static/          # 前端界面与 SVG 麻将牌素材
├── docs/
│   ├── rules_spec.md    # 仿真引擎权威规则与状态机规格说明
│   └── basic_rule.md    # 长沙麻将通用玩法指南
├── runs_summary/        # 各阶段训练指标 CSV 汇总
└── scripts/             # WSL2 环境初始化、同步与公网联机一键脚本
```

---

## 快速开始

### 1. 编译 Rust 核心引擎

需要安装 Rust 工具链（`cargo`）：

```bash
cd csmj_core
cargo test                 # 运行规则单元测试
cargo build --release      # 编译共享库 (libcsmj_core.so / csmj_core.dll)
cd ..
```

### 2. 安装 Python 依赖

建议使用 Python 3.10+ 虚拟环境（如需 GPU 训练请按需安装对应 CUDA 版本的 PyTorch）：

```bash
pip install -r requirements.txt
```

运行冒烟测试验证 Rust 引擎与 Python 绑定连通性：

```bash
PYTHONPATH=python python python/smoke_test.py
```

### 3. 训练模型

**阶段 1：行为克隆（BC）热启动**

```bash
PYTHONPATH=python python python/train_bc.py --save-dir runs/bc_v1
```

**阶段 2：CTDE-PPO / CTDE-ACH 自博弈训练**

```bash
# 使用 ACH（Actor-Critic Hedge）自博弈
PYTHONPATH=python python python/train_rl.py \
  --algo ach \
  --init-ckpt runs/bc_v1/best.pt \
  --save-dir runs/ach_v1
```

### 4. 评测对战

```bash
PYTHONPATH=python python python/arena.py \
  --ckpt-a runs/ach_v1/best.pt \
  --ckpt-b runs/bc_v1/best.pt
```

### 5. 轻量级部署 Web 对战桌（推荐：ONNX Runtime，无需安装 PyTorch / GPU）

如果只运行 Web 牌桌（云服务器或个人电脑），无需安装数 GB 的 PyTorch，仅需安装 `numpy` + `onnxruntime`（约 15 MB），并从 GitHub Release 拉取无损 FP32 ONNX 权重即可满血运行 **5M 旗舰雀神** 与全套 AI 对手：

```bash
# 1. 安装轻量推理依赖（无需 PyTorch / CUDA）
pip install -r requirements-server.txt

# 2. 从 GitHub Release 下载 ONNX 权重（flagship 仅下 5M 旗舰 ~39MB；all 下载全套 6 个 ~138MB）
python scripts/download_models.py --models all
# 国内网络可选加速镜像：
# python scripts/download_models.py --models all --mirror https://gh-proxy.com/

# 3. 启动牌桌（支持 --auto-download flagship/all 启动时自动拉取缺失模型）
PYTHONPATH=python python python/web_server.py --host 0.0.0.0 --port 8000 --backend onnx
```

> 若本地训练机已安装 PyTorch 且 `runs/` 下存在 `.pt` 权重，直接运行 `python python/web_server.py`（默认 `--backend auto`）会自动优先使用 GPU PyTorch 或回退至 `models/*.onnx`。  
> 如需自行从训练好的 `.pt` 重新导出无损 FP32 ONNX 供 Release 发布：
> ```bash
> PYTHONPATH=python python scripts/export_onnx.py --runs-dir runs --out-dir release_models --verify
> ```

浏览器打开 `http://localhost:8000/` 即可开始人机对战或创建好友联机房间。  
Windows + WSL2 用户也可直接运行 `.\scripts\start_public_table.ps1` 一键启动服务并通过 Cloudflare Quick Tunnel 生成公网邀请链接。

---

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
