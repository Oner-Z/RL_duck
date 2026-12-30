"""./record.sh 权重路径 [输出.mp4] [--seconds 秒数] 的录像入口。"""
from __future__ import annotations

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

from rollout import run_rollout


def main() -> None:
    """录制指定权重，打印视频与摘要的完整保存路径。"""
    parser = argparse.ArgumentParser(description="录制小鸭子策略视频（速度任务默认向前走）")
    parser.add_argument("checkpoint", type=Path, help="权重文件路径（model_*.pt）")
    parser.add_argument("output", nargs="?", type=Path, help="输出 .mp4 路径；默认在权重旁的 videos/ 中")
    parser.add_argument("--seconds", type=float, help="录像秒数，默认 8 秒（400 步）")
    parser.add_argument("--roller-assist", action="store_true", help="轮滑直行时开启航向辅助")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"权重文件不存在：{checkpoint}")
    if args.seconds is not None:
        if not math.isfinite(args.seconds) or args.seconds < 0.02:
            parser.error("--seconds 必须是至少 0.02 的有限数值")
        steps = round(args.seconds * 50)
    else:
        steps = int(os.environ.get("RL_DUCK_VIDEO_STEPS") or 400)
    if steps <= 0:
        parser.error("录像步数必须大于 0")
    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output = checkpoint.parent / "videos" / f"{checkpoint.stem}-{stamp}.mp4"
    output = output.expanduser().resolve()
    if output.suffix.lower() != ".mp4":
        parser.error("输出视频路径必须以 .mp4 结尾")
    print(f"加载权重：{checkpoint}", flush=True)
    print(f"录像 {steps / 50:g} 秒，保存到：{output}", flush=True)
    run_rollout(checkpoint, output.stem, num_envs=1, num_steps=steps,
                output_path=output, demo_forward=True, roller_assist=args.roller_assist)
    print(f"视频已保存：{output}")
    print(f"评测摘要：{output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
