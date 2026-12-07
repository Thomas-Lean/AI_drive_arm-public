#!/usr/bin/env python3
"""松爪测试：夹住饮料，人往外拿或左右扭一下就松爪。只动夹爪，手臂不动。"""
import csv, glob, os, select, sys, time
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DELIVER = [0, -20, 20, 0, 20, 0]
OPEN_MM, GRIP_MM, EMPTY_MM = 70, 49, 52
START_MAX_C, WARN_C = 40, 43


class PullDetector:
    """update() 返回 None / "往外拿" / "左右扭"。err = 7 轴「实测角 - 命令角」，和停稳后的基线比。

    往外拿：瓶子被托住，J4 变轻往上弹；左右扭：J5 往任意一边偏。连续 HOLD_N 帧（0.15 秒）就算。"""
    J4_DEG, J5_DEG, HOLD_N = 0.25, 0.25, 3
    TOUCH_DEG, QUIET_N = 0.15, 10                 # 只用来算「碰到罐子」的时刻

    def __init__(self, base_err):
        self.base = np.asarray(base_err, float)
        self.out = self.left = self.right = self.quiet = 0
        self.n, self.touch_n = 0, None

    def update(self, err):
        self.n += 1
        d = np.asarray(err, float) - self.base
        if np.abs(d[3:6]).max() >= self.TOUCH_DEG:
            self.quiet = 0
            if self.touch_n is None:
                self.touch_n = self.n
        else:
            self.quiet += 1
            if self.quiet >= self.QUIET_N:
                self.touch_n = None
        self.out = self.out + 1 if d[4] <= -self.J4_DEG else 0
        self.left = self.left + 1 if d[5] >= self.J5_DEG else 0
        self.right = self.right + 1 if d[5] <= -self.J5_DEG else 0
        if self.out >= self.HOLD_N:
            return "往外拿"
        if max(self.left, self.right) >= self.HOLD_N:
            return "左右扭"
        return None

    def touch_s(self):
        """从碰到罐子到现在的秒数（一帧 0.05 秒）。"""
        return 0.0 if self.touch_n is None else (self.n - self.touch_n + 1) * 0.05


def sample(arm):
    arm.wait_frame(1.0)
    st = arm.state()
    return st, st["current_ma"], np.subtract(st["meas_deg"], st["cmd_deg"])


def baseline(arm, n=20):
    rows = [sample(arm)[1:] for _ in range(n)]
    return np.median([r[0] for r in rows], 0), np.median([r[1] for r in rows], 0)


def enter_pressed():
    r, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(r) and sys.stdin.readline() is not None


def open_now(arm):
    """马上张开。arm.gripper() 从命令角（比手指实际位置更闭合）起步，手指要等约 1.3 秒才动；
    这里第一帧就越过夹紧锁定角 3.5 度的解锁线，之后每帧 1 度（20 度/秒）。"""
    from d1t_sdk._joint_model import gripper_mm_to_deg
    st, end = arm.state(), gripper_mm_to_deg(OPEN_MM)
    cmd = st["cmd_deg"]
    j6 = max(cmd[6] + 4.0, st["meas_deg"][6] + 1.5)
    arm.stream_start()
    try:
        while True:
            arm.stream_joints(cmd[:6], j6_deg=min(j6, end))
            arm.wait_frame()
            if j6 >= end:
                break
            j6 += 1.0
    finally:
        arm.stream_stop()


def one_round(arm, ask=input, entered=enter_pressed, log_dir=None):
    st = sample(arm)[0]
    if np.abs(np.subtract(st["q_deg"], DELIVER)).max() > 5:
        print("手臂不在递交位，先运行 bash apps/vision_grasp/scripts/deliver.sh"); return False
    if st["gripper_mm"] < 65:
        ask("夹爪没张开。托住夹着的东西，按回车张开："); arm.gripper(OPEN_MM)
    shown = -99.0
    while (t := sample(arm)[0]["temp_c"][6]) > START_MAX_C:
        if time.monotonic() - shown > 15:
            shown = time.monotonic()
            print(f"夹爪 {t:.1f} 度，降到 {START_MAX_C} 度自动继续", flush=True)
    ask("把罐子竖着放进夹爪中间，手指别伸进去，按回车夹住：")
    arm.gripper(GRIP_MM); time.sleep(0.5)
    if sample(arm)[0]["gripper_mm"] < EMPTY_MM:
        print("没夹到，张开"); arm.gripper(OPEN_MM); return True
    ask("松开手，别碰罐子，按回车开始：")
    time.sleep(0.5)
    ma, err = baseline(arm)
    det, log, t0, warned, why = PullDetector(err), [], time.monotonic(), False, None
    print(">>> 请拿（往外拿，或者左右扭一下；按回车强制松爪）", flush=True)
    while why is None:
        st, cur, e = sample(arm)
        log.append([round(time.monotonic() - t0, 3), *cur, *np.round(e, 3)])
        why = det.update(e) or ("按回车" if entered() else None)
        if st["temp_c"][6] >= WARN_C and not warned:
            warned = True; print("夹爪热了，托住罐子按回车松爪", flush=True)
    open_now(arm)
    print(f"松爪：{why}，从碰到罐子到松爪 {det.touch_s():.2f} 秒", flush=True)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, time.strftime("%H%M%S-") + why + ".csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t"] + [f"ma{j}" for j in range(7)] + [f"err{j}" for j in range(7)])
            w.writerow(["base", *ma, *np.round(err, 3)]); w.writerows(log)
    return True


def replay():
    def load(f):
        R = list(csv.DictReader(open(f)))
        g = lambda k: np.array([[float(r[f"j{j}_{k}"]) for j in range(7)] for r in R])
        return g("current_ma"), g("meas_deg") - g("cmd_deg")
    for files, ref in ((sorted(glob.glob(os.path.join(DATA, "pull/*.csv")))[1:], "still"),
                       (sorted(glob.glob(os.path.join(DATA, "pull-twist/*.csv"))), "-01-")):
        D = {os.path.basename(f)[12:-4]: load(f) for f in files}
        key = ref.strip("-") if ref == "-01-" else ref
        B = [np.median(np.vstack([D[k][i] for k in D if key in k]), 0) for i in (0, 1)]
        for k, (I, E) in D.items():
            d = PullDetector(B[1]); hit = None
            for i in range(len(I)):
                hit = d.update(E[i])
                if hit: hit = f"{hit}，碰到后 {d.touch_s():.2f} 秒"; break
            print(k, "->", hit)
    for f in sorted(glob.glob(os.path.join(DATA, "release/*.csv"))):
        R = list(csv.reader(open(f)))[1:]
        d, hit = PullDetector([float(x) for x in R[0][8:]]), None
        for x in R[1:]:
            hit = d.update([float(v) for v in x[8:]])
            if hit: hit = f"{hit}，碰到后 {d.touch_s():.2f} 秒（原来 {(len(R) - 1 - d.n) * 0.05 + d.touch_s():.2f} 秒）"; break
        print(os.path.basename(f)[:-4], "->", hit)


def main():
    if "--replay" in sys.argv:
        return replay()
    from d1t_sdk import D1Arm
    arm = D1Arm()
    try:
        while one_round(arm, log_dir=os.path.join(DATA, "release")):
            if input("再测一次按回车，退出输 q：").strip().lower() == "q":
                break
    except KeyboardInterrupt:
        print("\n已退出。夹爪如果还夹着，托住罐子运行 bash apps/vision_grasp/scripts/deliver.sh 张开")
    finally:
        arm.close()


if __name__ == "__main__":
    main()
