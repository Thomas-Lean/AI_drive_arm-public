# ACT 训练、推理和递交

用录制器录下的示范训练 ACT 模型，再让模型控制机械臂抓瓶子，最后把瓶子递给人。基于 LeRobot 0.7.0，ACT 用默认参数。

![侧面相机的示范画面](../../docs/images/act_side.jpg)

![腕部相机的示范画面](../../docs/images/act_wrist.jpg)

## 硬件

| 用途 | 要求 |
|---|---|
| 训练 | NVIDIA 显卡，显存 8 GB 以上。RTX 4090 训练 10 万步约 2.6 小时 |
| 推理 | 上位机带 NVIDIA 显卡。RTX 5060 Laptop 上单次推理约 16 ms |
| 相机 | 两路，安装见 [`docs/相机安装.md`](../../docs/相机安装.md) |

## 安装环境

训练机和上位机都运行同一个脚本（先装 [uv](https://docs.astral.sh/uv/)）：

```bash
bash tools/act/setup_env.sh          # Python 3.12 + CUDA 版 PyTorch + LeRobot 0.7.0
source ~/.venvs/lerobot-0.7.0-cu130/bin/activate
```

显卡驱动需要别的 CUDA 版本时，用 `TORCH_INDEX` 换 PyTorch 源，例如 `TORCH_INDEX=https://download.pytorch.org/whl/cu128`。上位机先运行 `bash deploy/setup_host.sh`，训练机不用。

## 训练

```bash
python tools/recorder/check_dataset.py ~/datasets/bottle                  # 先检查数据
bash tools/act/train.sh ~/datasets/bottle ~/runs/bottle --probe           # 试跑 200 步，估总时长
bash tools/act/train.sh ~/datasets/bottle ~/runs/bottle                   # 正式训练 10 万步
```

模型在 `~/runs/bottle/lerobot-train/checkpoints/last/pretrained_model/`，把这个目录拷到上位机。

## 推理

先停掉 TeleRobot 和遥操作，推理脚本自己打开两路相机。

```bash
source deploy/env.sh real <接臂的网卡> '' sdk
python tools/act/run_policy.py ~/runs/bottle --real-ok --goto-ready \
  --temporal-ensemble 0.01 --hold-deg 4 --min-s 10 --side-name "<侧面相机名>"
```

臂会动，物理急停放在手边，Ctrl-C 停止。

| 参数 | 作用 |
|---|---|
| `--temporal-ensemble 0.01` | 每拍推理并平均，动作更平滑 |
| `--hold-deg 4` | 2 秒内每个关节变化小于 4° 就算做完。停得太晚就调大 |
| `--min-s 10` | 前 10 秒不判断「做完」，避免中途误停 |
| `--max-s 45` | 最长运行时间 |

## 递交给人

臂夹着瓶子停住后，人伸手挡住瓶子 0.5 秒，夹爪松开并后撤。30 秒没人接，就把瓶子放回原处。

1. 装检测环境（一次）：

   ```bash
   uv venv ~/.venvs/yoloe --python 3.12
   uv pip install --python ~/.venvs/yoloe/bin/python ultralytics pillow "git+https://github.com/ultralytics/CLIP.git"
   mkdir -p ~/models && cd ~/models
   ~/.venvs/yoloe/bin/python -c "from ultralytics import YOLO; YOLO('yoloe-26s-seg.pt').set_classes(['person'])"
   ```

2. 标定瓶子在侧面相机里的位置（一次，相机挪过要重做）。弹出画面后，点瓶子的左上角和右下角：

   ```bash
   python tools/act/fit_bottle_box.py ~/datasets/bottle
   ```

3. 起检测服务，窗口会一直显示侧面画面和提示：

   ```bash
   ~/.venvs/yoloe/bin/python tools/act/hand_detector.py --imgsz 640 --show
   ```

4. 另开终端，在上面的推理命令后加 `--handover`。

`handover.handover_at_rest()` 不依赖 ACT，其他抓取程序让臂夹着瓶子停住后也可以直接调用。
