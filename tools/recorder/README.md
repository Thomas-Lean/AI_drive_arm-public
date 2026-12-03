# 示范录制器

遥操作机械臂时另开一个进程运行，同步录下两路相机画面和关节角，存成 LeRobot 0.7.0 数据集。录制器只读臂的状态，不发运动命令。

## 安装（上位机，一次）

先装 [uv](https://docs.astral.sh/uv/)，再运行：

```bash
bash deploy/setup_host.sh            # Cyclone DDS 0.10.2
bash tools/recorder/setup_env.sh     # Python 3.12 + LeRobot 0.7.0，环境在 ~/.venvs/lerobot-0.7.0
```

相机怎么装见 [`docs/相机安装.md`](../../docs/相机安装.md)。腕部画面由 TeleRobot 提供：把 `~/TeleRobot/config.yaml` 的 `camera.video_id` 设成 D435i 彩色节点，`image_shape` 设成 `[480, 848]`。

## 录制

```bash
bash deploy/teleop_up.sh real                                   # 终端 1：遥操作 + 腕部画面
```

```bash
source ~/.venvs/lerobot-0.7.0/bin/activate                      # 终端 2
source deploy/env.sh real <接臂的网卡> '' record
python tools/recorder/record.py --list-cameras                  # 看侧面相机的名字
python tools/recorder/record.py --root ~/datasets/bottle --side-name "<相机名>"
```

1. 回准备位，握住手柄握把，稳一两秒。
2. 按左手柄 X 开始，做完动作停住 2 秒，再按 X 结束。
3. 做错了按 Y 作废，重录这一条。

**没有 PICO**：可以用主从臂代替。主臂的关节角用 SDK 的 `stream_joints` 发给 D1-T，录制器加 `--keyboard`，空格开始和结束，`d` 作废。腕部画面仍由 TeleRobot 提供。

## 检查和回放

```bash
python tools/recorder/check_dataset.py ~/datasets/bottle        # 条数、时长、关节曲线
python tools/recorder/check_sync.py ~/datasets/bottle           # 画面和关节角的时间差
python tools/recorder/replay.py ~/datasets/bottle --episode 0 --real-ok --vel-scale 0.5   # 真臂半速回放
```

回放会让臂动，桌面布置要和录制时一样，物理急停放在手边。

## 录制建议

- 每种摆法录够次数，同一种摆法动作保持一致。
- 结尾停住至少 1.5 秒，模型才学得会停。
- 想让模型适应架子偏移和转角，就把这些摆法也录进去。

## 数据内容

| 列 | 内容 |
|---|---|
| `observation.images.wrist` / `.side` | 两路 848×480 画面 |
| `observation.state` | 7 维实测角（度） |
| `action` | 7 维命令角（度），与推理时的延迟对齐 |
