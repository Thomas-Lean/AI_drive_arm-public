# AI_drive_arm

宇树 D1-T 机械臂的开源控制器、SDK 和模仿学习工具。用 PICO 手柄遥操作录示范，训练 ACT，让臂自己抓起 330 ml 瓶装水，再递给人。

**实机结果**：抓取 10 次成功 **9 次**；递交 9 次，递出 **7 次**。

<img src="docs/images/workspace.jpg" width="420" alt="工作区布置：D1-T 机械臂、腕部相机、侧面相机和置物架">

**目录**：[1 仓库结构](#1-仓库结构) · [2 硬件](#2-硬件) · [3 方案](#3-方案) · [4 快速开始](#4-快速开始) · [5 ACT 抓取](#5-act-抓取) · [6 递给人](#6-递给人) · [7 实验结果](#7-实验结果) · [8 常见问题](#8-常见问题) · [9 已知限制](#9-已知限制) · [10 安全](#10-安全) · [11 许可证](#11-许可证)

## 1. 仓库结构

| 目录 | 是什么 | 在哪运行 |
|---|---|---|
| [`arm_onboard/`](arm_onboard/controller/) | 臂上控制器（C++） | 臂载计算机 |
| [`sdk/`](sdk/) | 控臂的 Python 库 | 上位机 |
| [`tools/`](tools/) | 遥操作、录制、训练、推理、递交 | 上位机；训练用带 NVIDIA 显卡的电脑 |
| [`deploy/`](deploy/) | 安装和启动脚本 | 臂载计算机、上位机 |
| [`docs/`](docs/) | 相机安装、项目总结、舵机协议 | 只看 |
| [`tests/`](tests/) | 舵机和机械臂的测试脚本与数据 | 只看，或重跑脚本 |

<details open><summary><b>tools/ 每个文件</b></summary>

```
tools/act/                     训练、推理、递交
  README.md                    说明
  setup_env.sh                 装训练和推理环境
  train.sh                     训练入口
  train_run.py                 训练主体，train.sh 调用它
  run_policy.py                推理入口：读画面和关节角，让模型控臂
  policy_loop.py               推理主循环和安全闸
  wrist_camera.py              推理时打开腕部相机
  data_stats.py                统计示范的关节范围，给安全闸定阈值
  handover.py                  递交：等人接 → 松爪 → 后撤；没人接就放回
  hand_detector.py             侧面相机检测人，弹窗显示
  fit_bottle_box.py            标定瓶子在侧面画面里的位置
  test_*.py                    离线测试，不连臂

tools/recorder/                录示范
  README.md                    说明
  setup_env.sh                 装录制环境
  record.py                    录制入口
  recorder.py                  录制状态机，画面和关节角配对
  sources.py                   读相机和臂的数据
  buttons.py                   读手柄按键
  lerobot_writer.py            写成 LeRobot 数据集
  check_dataset.py             查条数、时长、关节曲线
  check_sync.py                查画面和关节角的时间差
  lock_status.py               查相机参数有没有锁住
  replay.py                    在臂上回放一条示范
  compare_replay.py            对比回放和原示范
  test_*.py                    离线测试

tools/pico_teleop/             PICO 手柄遥操作
  README.md                    说明
  仿真验收清单.md  实机验收清单.md
  pico_teleop.py               遥操作入口
  teleop_loop.py               每一帧：手柄位姿 → 关节目标
  goto.py                      A 键回准备位，B 键回折叠位
  griplock.py                  夹爪碰到东西就锁住
  haptics/                     手柄振动
  test_*.py                    离线测试

tools/pico_probe/              查手柄数据通不通，附 TeleRobot 部署说明
tools/arm_client/              维修工具：send.py 发命令，record.py 录状态，watch_j6.py 看夹爪温度
tools/arm_viz/                 3D 显示臂的姿态
```

</details>

<details><summary><b>sdk/ 每个文件</b></summary>

```
sdk/README.md                  用法和接口
sdk/实机验收清单.md            验收步骤
sdk/pyproject.toml             安装配置（pip install -e sdk）
sdk/LICENSE                    许可证
sdk/d1t_sdk/
  d1arm.py                     主类 D1Arm：关节、直线、夹爪、流式控制
  _kinematics.py               正解和逆解
  _trajectory.py               生成轨迹
  _joint_model.py              关节角换算、限位、夹爪标定
  _arm_model.py                读取臂参数
  _validate.py                 检查输入参数
  _common.py                   通信话题等公共定义
  __init__.py  __main__.py     库入口；命令行入口
  d1t_interfaces/              通信消息，自动生成
sdk/arm_model/                 臂参数 d1t.json 和 URDF
sdk/examples/                  例程
  01_read_state.py（读状态）  02_move_joints.py（关节运动）  03_gripper.py（夹爪）
  04_line_arc.py（直线和圆弧）  05_stream.py（流式控制）
sdk/tests/                     离线测试，run_all.py 一键全跑
```

</details>

<details><summary><b>arm_onboard/controller/ 每个文件</b></summary>

```
README.md                      编译、运行、故障码
CMakeLists.txt                 编译配置
src/main.cpp                   程序入口
src/config.hpp                 全部常量（频率、温度、超时）
src/loop/controller.*          主循环，每秒 20 次
src/loop/mailbox.*             命令信箱
src/safety/safety.*            看门狗、软急停、夹爪温度保护
src/bus/bus.*                  舵机总线收发调度
src/bus/frame.*                舵机指令编码和解码
src/bus/serial.hpp  src/bus/posix_serial.cpp                   串口
src/dds_io/dds_io.hpp  src/dds_io/dds_io_cyclone.cpp           和上位机通信
src/common/clock.hpp  src/common/types.hpp                     时钟；公共数据结构
src/sim/fake_serial.cpp  src/sim/fake_client.*                 仿真用的假舵机、假上位机
idl/                           通信消息定义和生成代码
tests/                         单元测试和仿真测试
```

</details>

<details><summary><b>deploy/、docs/、tests/</b></summary>

```
deploy/实机部署.md  deploy/虚拟部署.md  deploy/舵机升级.md    三份操作说明
deploy/arm_install.sh          臂上编译控制器
deploy/arm_start.sh            停原厂服务，启动本项目的控制器
deploy/arm_restore.sh          恢复原厂控制
deploy/d1t-arm-ctrl.service    开机自启配置（默认不装）
deploy/setup_host.sh           上位机装依赖
deploy/env.sh                  设置当前终端的环境，要用 source 运行
deploy/sim_start.sh            启动仿真控制器
deploy/teleop_up.sh            一条命令启动遥操作
deploy/servo_bridge.py         升级舵机固件时用

docs/相机安装.md               两路相机的安装角度
docs/项目总结.md               技术路径和三轮训练的结果
docs/FACTS.md                  实测数据和出处
docs/hardware/                 舵机协议笔记
docs/adr/  docs/analysis/  docs/ROADMAP.md   早期的设计和测试分析

tests/scripts/                 测试脚本，大多会让臂运动，运行前先读脚本开头
tests/cases/  tests/runs/      测试用例和原始数据
```

</details>

## 2. 硬件

| 部件 | 要求 |
|---|---|
| 机械臂 | 宇树 D1-T，6 轴 + 夹爪 |
| 舵机固件 | **必须是 V330**。出厂的 V311 不能用，升级见 [`deploy/舵机升级.md`](deploy/舵机升级.md) |
| 上位机 | Ubuntu 22.04，x86_64，用网线接臂 |
| 遥操作 | PICO 4 Ultra。没有 PICO 可以用主从臂代替，见 [`tools/recorder/README.md`](tools/recorder/README.md) |
| 相机 | RealSense D435i（腕部）+ USB 相机（侧面），角度见 [`docs/相机安装.md`](docs/相机安装.md) |
| 显卡 | 训练和推理都要 NVIDIA 显卡，见 [`tools/act/README.md`](tools/act/README.md) |

只用控制器和 SDK，不需要 PICO、相机和显卡。没有臂也能跑仿真。

## 3. 方案

```mermaid
flowchart TD
    A["PICO 手柄"] --> B["遥操作 tools/pico_teleop"]
    B --> C["SDK sdk/d1t_sdk"]
    C --> D["臂上控制器 arm_onboard/controller"]
    D --> E["舵机"]
    D -->|"关节角"| F["录制 tools/recorder"]
    G["腕部相机 + 侧面相机"] --> F
    F --> H["LeRobot 数据集"]
    H --> I["训练 tools/act/train.sh"]
    I --> J["推理 tools/act/run_policy.py"]
    J -->|"关节目标"| C
    J --> K["递交 tools/act/handover.py"]
```

臂上控制器管执行和安全，SDK 管运动规划，上层只调用 SDK。换上层不用改控制器。

| 选择 | 原因 |
|---|---|
| 重写臂上控制器 | 原厂反馈每秒约 9 次，录不了训练数据；现在每秒 20 次，七个轴同时读回 |
| 收到一帧状态才发一条命令 | 上位机和控制器各按自己的时钟会顿挫 |
| 用 ACT，不用深度相机定位 | 深度相机看不准透明架子和透明瓶的高度 |
| 递交时停在哪就在哪交 | 固定交接点容易让关节超限 |

用深度相机抓取的版本在 [`feat/vision-grasp`](https://github.com/Thomas-Lean/AI_drive_arm-public/tree/feat/vision-grasp) 分支，适合不透明的物体。

## 4. 快速开始

### 4.1 仿真（没有臂）

```bash
git clone https://github.com/Thomas-Lean/AI_drive_arm-public.git
cd AI_drive_arm-public
bash deploy/setup_host.sh          # 装依赖
source deploy/env.sh sim
bash deploy/sim_start.sh           # 启动仿真控制器，Ctrl-C 退出
```

另开一个终端：

```bash
cd AI_drive_arm-public
source deploy/env.sh sim
python3 sdk/examples/01_read_state.py     # 读到七个轴的状态就是通了
```

### 4.2 实机

先升级舵机固件，并读完 [`deploy/实机部署.md`](deploy/实机部署.md)。

```bash
# 上位机：把控制器拷到臂上
tar czf - --exclude=build arm_onboard/controller deploy | ssh ubuntu@192.168.123.100 'mkdir -p ~/d1t && tar xzmf - -C ~/d1t'
```

```bash
# 臂载计算机：编译并启动
cd ~/d1t
bash deploy/arm_install.sh
bash deploy/arm_start.sh <臂上网卡名> <上位机IP>
```

```bash
# 上位机：读状态
source deploy/env.sh real <接臂的网卡>
python3 sdk/examples/01_read_state.py
```

用完在臂上运行 `bash deploy/arm_restore.sh`，恢复原厂控制。

### 4.3 遥操作

```bash
bash deploy/teleop_up.sh sim --viz    # 仿真
bash deploy/teleop_up.sh real         # 真臂，先启动臂上控制器
bash deploy/teleop_up.sh stop         # 停止
```

手柄操作见 [`tools/pico_teleop/README.md`](tools/pico_teleop/README.md)。

## 5. ACT 抓取

模型每次看两路画面和七个关节角，直接输出关节目标。下面是 73 条示范里的画面。

**侧面相机**：每条示范取中间和结尾各一帧

![侧面相机的示范画面](docs/images/act_side.jpg)

**腕部相机**：每条示范的最后一帧，瓶子已经抓起并摆正

![腕部相机的示范画面](docs/images/act_wrist.jpg)

### 5.1 直接用训练好的模型

模型在 [Releases](https://github.com/Thomas-Lean/AI_drive_arm-public/releases/tag/v0.3.0)。它只认识上面这种桌面、架子和相机角度，换了布置要自己录示范再训练。

```bash
mkdir -p ~/runs
wget https://github.com/Thomas-Lean/AI_drive_arm-public/releases/download/v0.3.0/d1t-act-bottle.tar
tar xf d1t-act-bottle.tar -C ~/runs        # 得到 ~/runs/d1t-act-bottle
```

### 5.2 下载数据集

训练这个模型的 73 条示范也在 [Releases](https://github.com/Thomas-Lean/AI_drive_arm-public/releases/tag/v0.3.0)，323 MB，LeRobot 格式，可以直接拿来训练。

```bash
mkdir -p ~/datasets
wget https://github.com/Thomas-Lean/AI_drive_arm-public/releases/download/v0.3.0/d1t-bottle-73.tar
tar xf d1t-bottle-73.tar -C ~/datasets     # 得到 ~/datasets/d1t-bottle-73
```

### 5.3 自己训练

1. 按 [`docs/相机安装.md`](docs/相机安装.md) 装好两路相机，锁紧。
2. 按 [`tools/recorder/README.md`](tools/recorder/README.md) 录 50–70 条示范。
3. 检查数据，再训练。RTX 4090 约 2.6 小时：

   ```bash
   bash tools/act/setup_env.sh                                        # 装环境，一次
   source ~/.venvs/lerobot-0.7.0-cu130/bin/activate
   python tools/recorder/check_dataset.py ~/datasets/bottle
   bash tools/act/train.sh ~/datasets/bottle ~/runs/bottle
   ```

### 5.4 让臂自己抓

先停掉遥操作。臂会动，物理急停放在手边。

```bash
source ~/.venvs/lerobot-0.7.0-cu130/bin/activate
source deploy/env.sh real <接臂的网卡> '' sdk
python tools/act/run_policy.py ~/runs/d1t-act-bottle --real-ok --goto-ready \
  --temporal-ensemble 0.01 --hold-deg 4 --min-s 10 --side-name "<侧面相机名>"
```

参数说明见 [`tools/act/README.md`](tools/act/README.md)。

## 6. 递给人

抓起后臂停住。人伸手挡住瓶子 0.5 秒，夹爪松开并后撤；30 秒没人接，就把瓶子放回原处。

![递交时的检测画面：蓝框是人，青框是瓶子](docs/images/handover.jpg)

蓝框是检测到的人，青框是瓶子的位置。瓶子位置由关节角算出，不靠识别，所以换成易拉罐也能递。

安装和标定见 [`tools/act/README.md`](tools/act/README.md) 的「递交给人」，然后在 5.4 的命令后加 `--handover`。

## 7. 实验结果

| 轮次 | 示范 | 实机结果 | 问题 |
|---|---|---|---|
| 第一轮 | 48 条 | **10 次成功 9 次** | 1 次翻转方向判反 |
| 第二轮 | 72 条 | 10 次都能自己停下 | 翻转方向错，因为部分示范动作不一致 |
| 第三轮（公开的模型） | 73 条 | 12 次都自己停下并放回 | 架子偏移或转角时不稳 |

第三轮没有按「10 次成功几次」正式打分。

## 8. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 读不到舵机数据 | 舵机固件是 V311 | 升级到 V330 |
| 自己写的程序控臂时一阵阵顿挫 | 用 `sleep` 定时发命令 | 收到一帧状态再发，参考 `05_stream.py` |
| 每次动夹爪，臂都往下沉一点 | 把实测角当成了保持目标 | 用命令角 `cmd_deg` |
| 抓起后翻转方向错 | 画面里有人，或示范动作不一致 | 抓取时人不进画面；同一种摆法动作保持一致 |
| 抓不准 | 相机或架子挪过 | 恢复原位，或重录示范 |
| 递交时松爪不及时 | 侧面相机挪过，瓶子位置不准 | 用 `fit_bottle_box.py` 重新标定 |

**录示范的经验**

1. 动作一致比条数多更重要。
2. 录完以后相机不要动。
3. 想适应架子偏移，就多录偏移的示范，每种 6 条不够。

## 9. 已知限制

- 关节速度上限约 100°/s，再快会触发舵机保护。
- 末端会因重力下沉约 1 cm，不适合毫米级定位。
- 没有碰撞检查，也没有力控。
- J3、J4 夹着瓶子保持时偶尔会抖动，可能报错停下。托住臂，再调用 `reset()`。
- 夹爪持续夹紧约 3–7 分钟会升到 45 ℃，之后自动降低夹紧力。
- 圆弧运动 `move_c` 没有在实机上验收。

## 10. 安全

1. 动臂前确认不会碰到桌面、臂自身和人，物理急停放在手边。
2. 停臂：在发命令的终端按 Ctrl-C，约 0.3 秒停住。最快的是物理急停，按下后臂会断电下落。
3. `free_all()` 会让全部关节失力，先托住臂。
4. 软急停后要 `reset()` 才能再动。

本仓库不对实机使用后果负责。

## 11. 许可证

- 本仓库自写内容以 [MIT](LICENSE) 发布。
- `sdk/` 的运动学和轨迹部分移植自 d1arm_sdk，已获作者授权，见 [`sdk/LICENSE`](sdk/LICENSE)。
- `sdk/arm_model/d1_description/` 是厂商的 URDF 和模型，BSD 许可。
- 舵机说明书请从 [FashionStar 文档站](https://fashionstar.com.cn/wiki/) 获取，机械臂文档见 [宇树文档中心](https://support.unitree.com/home/zh/developer/D1Arm_services)。
