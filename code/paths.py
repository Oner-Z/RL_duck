"""训练权重、评测结果和录像的路径设置。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def training_checkpoint_dir() -> Path | None:
    """解析训练入口的 --save-dir；指定目录直接存 model_*.pt，不再追加训练名。"""
    parser = argparse.ArgumentParser(description="训练小鸭子策略")
    parser.add_argument("--save-dir", type=Path, help="权重与日志保存目录（直接写入此目录）")
    args = parser.parse_args()
    return args.save_dir.expanduser().resolve() if args.save_dir is not None else None


def result_base() -> Path:
    """创建并返回结果目录。默认使用仓库下的 result/，可用 RL_DUCK_RESULT_ROOT 覆盖。"""
    override = os.environ.get("RL_DUCK_RESULT_ROOT")
    base = Path(override) if override else Path(__file__).resolve().parents[1] / "result"
    base.mkdir(parents=True, exist_ok=True)
    return base
