#!/usr/bin/env python3
"""
YOLOv12 + DINOv3 实例分割（Instance Segmentation）训练脚本

支持基于 YOLOv12-DINO3 分割配置文件（如 yolov12s-dino3-vitb16-dualp0p3-seg.yaml）
进行实例分割训练，默认加载 tools/w/yolov12s-seg.pt 实例分割预训练权重（兼容层迁移），
也支持加载已训练的 DINO 分割权重。

使用示例:
    # 在仓库根目录运行（使用默认配置训练 Line8_FPC 数据集）
    python tools/train_yolov12_dino_seg.py

    # 自定义超参数或权重
    python tools/train_yolov12_dino_seg.py --weights tools/w/yolov12s-seg.pt --epochs 150 --batch-size 8 --imgsz 640
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import torch
import yaml

# 确保无论从仓库根目录还是 tools/ 目录运行，都能优先导入当前仓库的 ultralytics 与 train_yolov12_dino
FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_yolov12_dino import TrainerWarningFilter, load_partial_yolo_weights
from ultralytics import YOLO
from ultralytics.utils import LOGGER


DEFAULT_DATA = str(ROOT / "tools/datasets/Line8_FPC/data.yaml")
DEFAULT_CFG = str(ROOT / "ultralytics/cfg/models/v12/yolov12s-dino3-vitb16-dualp0p3-seg.yaml")
DEFAULT_WEIGHTS = str(ROOT / "tools/w/yolov12s-seg.pt")


def resolve_repo_path(path_str: str) -> Path:
    """将相对路径优先按当前工作目录解析，若不存在则按仓库根目录解析。"""
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    repo_candidate = ROOT / p
    return repo_candidate if repo_candidate.exists() else p


def parse_arguments() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="YOLOv12 + DINOv3 Instance Segmentation Training Script")

    # 数据与模型配置
    parser.add_argument("--data", type=str, default=DEFAULT_DATA, help="数据集 YAML 路径")
    parser.add_argument("--cfg", type=str, default=DEFAULT_CFG, help="模型架构 YAML 路径")
    parser.add_argument(
        "--weights",
        type=str,
        default=DEFAULT_WEIGHTS,
        help="预训练权重路径（默认 tools/w/yolov12s-seg.pt；支持标准分割权重部分迁移或已训练 DINO 分割 .pt；传空字符串禁用）",
    )
    parser.add_argument(
        "--integration",
        type=str,
        default="dualp0p3",
        choices=["single", "dual", "dualp0p3", "triple"],
        help="DINO 集成方式（用于标准 YOLO 权重部分迁移定位）",
    )
    parser.add_argument("--yolo-size", type=str, default="s", choices=["n", "s", "m", "l", "x"], help="YOLOv12 尺寸")

    # 核心训练参数
    parser.add_argument("--epochs", type=int, default=150, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--device", type=str, default="0", help="训练设备，如 0、0,1 或 cpu")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader 工作进程数")
    parser.add_argument("--patience", type=int, default=50, help="早停耐心轮数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--cache", type=str, default="False", help="缓存方式: False, ram, disk")

    # 优化器与学习率
    parser.add_argument("--optimizer", type=str, default="AdamW", help="优化器: SGD, Adam, AdamW, auto")
    parser.add_argument("--lr0", type=float, default=0.001, help="初始学习率")
    parser.add_argument("--lrf", type=float, default=0.01, help="最终学习率比例 (lr0 * lrf)")
    parser.add_argument("--momentum", type=float, default=0.937, help="SGD 动量 / Adam beta1")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="权重衰减")
    parser.add_argument("--warmup-epochs", type=float, default=3.0, help="Warmup 轮数")
    parser.add_argument("--cos-lr", action="store_true", help="启用余弦退火学习率")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="是否启用混合精度 AMP")

    # 数据增强（默认针对工业 FPC 小样本做了适度控制）
    parser.add_argument("--mosaic", type=float, default=0.5, help="Mosaic 增强概率")
    parser.add_argument("--close-mosaic", type=int, default=15, help="最后 N 轮关闭 Mosaic")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup 增强概率")
    parser.add_argument("--copy-paste", type=float, default=0.1, help="Copy-Paste 实例增强概率")
    parser.add_argument("--degrees", type=float, default=5.0, help="随机旋转角度")
    parser.add_argument("--translate", type=float, default=0.1, help="随机平移比例")
    parser.add_argument("--scale", type=float, default=0.25, help="随机缩放比例")
    parser.add_argument("--fliplr", type=float, default=0.5, help="水平翻转概率")
    parser.add_argument("--flipud", type=float, default=0.0, help="垂直翻转概率")

    # 输出与评估
    parser.add_argument("--project", type=str, default="runs/segment", help="输出根目录")
    parser.add_argument("--name", type=str, default="line8_fpc_yolov12s_dino3_seg", help="实验名称")
    parser.add_argument("--exist-ok", action="store_true", help="允许覆盖同名实验目录")
    parser.add_argument("--resume", action="store_true", help="从中断的 checkpoint 恢复训练")
    parser.add_argument("--save-period", type=int, default=-1, help="每隔 N 轮保存一次 checkpoint（-1 关闭）")
    parser.add_argument("--eval-test", action="store_true", help="训练结束后在 test 集评估")

    return parser.parse_args()


def validate_paths(args: argparse.Namespace) -> None:
    """启动前校验数据集、模型配置与权重路径是否存在。"""
    args.data = str(resolve_repo_path(args.data))
    args.cfg = str(resolve_repo_path(args.cfg))
    if args.weights:
        args.weights = str(resolve_repo_path(args.weights))

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"数据集配置文件不存在: {data_path.resolve()}")

    cfg_path = Path(args.cfg)
    if not cfg_path.exists():
        raise FileNotFoundError(f"模型配置文件不存在: {cfg_path.resolve()}")

    if args.weights:
        weight_path = Path(args.weights)
        if not weight_path.exists():
            raise FileNotFoundError(f"指定的预训练权重文件不存在: {weight_path.resolve()}")


def load_compatible_weights(model: YOLO, weight_path: str, integration: str, yolo_size: str) -> None:
    """
    加载预训练权重到实例分割模型：
    - 若权重本身包含 DINO 层，按参数名与形状直接迁移兼容参数；
    - 否则调用 load_partial_yolo_weights 从标准 YOLOv12-seg 权重迁移主干、颈部与分割头兼容层。
    """
    if not weight_path:
        print("ℹ️  未指定预训练权重，将从随机初始化（DINOv3 内部加载预训练）开始训练。")
        return

    ckpt_model = YOLO(weight_path)
    ckpt_state = ckpt_model.model.state_dict()
    has_dino_in_ckpt = any("dino" in k.lower() for k in ckpt_state.keys())

    if has_dino_in_ckpt:
        target_state = model.model.state_dict()
        transferred = 0
        skipped = 0
        for k, v in target_state.items():
            if k in ckpt_state and ckpt_state[k].shape == v.shape:
                target_state[k] = ckpt_state[k].clone()
                transferred += 1
            else:
                skipped += 1
        model.model.load_state_dict(target_state, strict=True)
        print(f"✅ 已从 DINO 分割权重迁移 {transferred} 个张量（跳过 {skipped} 个不匹配张量）")
        del ckpt_model
    else:
        del ckpt_model
        load_partial_yolo_weights(model, weight_path, integration=integration, yolo_size=yolo_size)


def parse_cache_arg(cache_str: str):
    """解析 cache 参数为 bool 或字符串。"""
    lowered = cache_str.strip().lower()
    if lowered in ("false", "0", "no", ""):
        return False
    if lowered in ("true", "1", "yes"):
        return True
    return lowered


def resolve_data_yaml(data_path_str: str) -> str:
    """
    若数据集 YAML 中的 path 为相对路径（如 '.'），解析为相对于该 YAML 所在目录的绝对路径，
    避免 Ultralytics 按全局 datasets_dir 解析导致找不到数据集。
    """
    data_path = Path(data_path_str).resolve()
    with data_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_path = cfg.get("path")
    if raw_path is None or Path(str(raw_path)).is_absolute():
        return str(data_path)

    resolved_root = (data_path.parent / str(raw_path)).resolve()
    if not resolved_root.exists():
        return str(data_path)

    cfg["path"] = str(resolved_root)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
        yaml.safe_dump(cfg, tmp, allow_unicode=True, sort_keys=False)
        return tmp.name


def main() -> int:
    args = parse_arguments()
    validate_paths(args)

    # 过滤 DINO 冻结层导致的冗余梯度警告
    warning_filter = TrainerWarningFilter()
    LOGGER.addFilter(warning_filter)

    print("🚀 YOLOv12 + DINOv3 实例分割训练")
    print("=" * 60)
    print(f"   模型配置: {args.cfg}")
    print(f"   数据集:   {args.data}")
    print(f"   预训练:   {args.weights or 'None'}")
    print(f"   设备:     {args.device} (CUDA available={torch.cuda.is_available()})")
    print(f"   参数:     epochs={args.epochs}, batch={args.batch_size}, imgsz={args.imgsz}, lr0={args.lr0}")
    print("=" * 60)

    resolved_data = resolve_data_yaml(args.data)

    try:
        if args.resume and args.weights:
            model = YOLO(args.weights)
        else:
            model = YOLO(args.cfg)
            if args.weights:
                load_compatible_weights(model, args.weights, args.integration, args.yolo_size)

        results = model.train(
            data=resolved_data,
            task="segment",
            epochs=args.epochs,
            batch=args.batch_size,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            patience=args.patience,
            seed=args.seed,
            cache=parse_cache_arg(args.cache),
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            cos_lr=args.cos_lr,
            amp=args.amp,
            mosaic=args.mosaic,
            close_mosaic=args.close_mosaic,
            mixup=args.mixup,
            copy_paste=args.copy_paste,
            degrees=args.degrees,
            translate=args.translate,
            scale=args.scale,
            fliplr=args.fliplr,
            flipud=args.flipud,
            project=args.project,
            name=args.name,
            exist_ok=args.exist_ok,
            resume=args.resume,
            save=True,
            save_period=args.save_period,
            pretrained=False,
            val=True,
            verbose=True,
        )

        if args.eval_test:
            best_pt = Path(results.save_dir) / "weights" / "best.pt"
            eval_target = best_pt if best_pt.exists() else model
            print(f"\n🧪 在 test 集上评估模型: {eval_target}")
            eval_model = YOLO(str(eval_target)) if isinstance(eval_target, Path) else eval_target
            eval_model.val(data=resolved_data, split="test", imgsz=args.imgsz, batch=args.batch_size, device=args.device)

        print(f"\n✅ 训练完成！结果保存在: {results.save_dir}")
        return 0
    except Exception as exc:
        logging.exception("实例分割训练失败: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
