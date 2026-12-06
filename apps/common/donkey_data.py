# -*- coding: utf-8 -*-
"""DonkeyCar 数据索引与 catalog 读取工具。"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path

from .datasets import CATALOG, DatasetError, read_meta


def parse_angle_from_filename(name: str) -> float:
    """
    解析 generated-road 文件名里的 angle。

    典型样例：0_-0.0889.jpg / 1042_0.0000.jpg。规则是取扩展名前最后一个下划线之后的浮点数。
    """
    stem = Path(name).stem
    if "_" not in stem:
        raise ValueError(f"文件名不含 '_' 无法解析 angle: {name}")
    angle_str = stem.split("_")[-1].strip()
    angle_str = angle_str.replace("−", "-").replace("–", "-").replace("—", "-")
    angle_str = angle_str.replace(",", ".")
    angle = float(angle_str)
    if not math.isfinite(angle):
        raise ValueError(f"angle must be finite: {name}")
    return angle


def image_rel_path(image_name: str) -> Path:
    rel = Path(str(image_name).replace("\\", "/"))
    if rel.parts and rel.parts[0] == "images" and ".." in rel.parts:
        raise ValueError("image path escapes the images directory")
    if not rel.parts or rel.parts[0] != "images":
        rel = Path("images") / rel.name
    return rel


def load_generated_road_images_index(
    data_dir: Path,
    fixed_throttle: float,
    angle_scale: float,
) -> list[tuple[Path, float, float]]:
    """返回 (图片相对 data_dir 的路径, angle, throttle) 列表（不依赖 catalog）。"""
    images_dir = Path(data_dir) / "images"
    if not images_dir.is_dir():
        raise SystemExit(f"images 目录不存在: {images_dir}")

    jpgs = sorted(images_dir.glob("*.jpg"), key=lambda p: p.name)
    if not jpgs:
        raise SystemExit(f"images 目录下未找到 .jpg: {images_dir}")

    rows: list[tuple[Path, float, float]] = []
    bad = 0
    for path in jpgs:
        try:
            angle = parse_angle_from_filename(path.name) * float(angle_scale)
            if not math.isfinite(angle) or not math.isfinite(float(fixed_throttle)):
                raise ValueError("labels must be finite")
            rows.append((Path("images") / path.name, float(angle), float(fixed_throttle)))
        except Exception:
            bad += 1
            continue

    if bad:
        print(f"[data] 跳过无法解析 angle 的图片数: {bad} / {len(jpgs)}")
    return rows


def read_donkey_catalog(
    data_dir: Path, catalog_path: Path, fixed_throttle: float, angle_scale: float, *,
    force_fixed_throttle: bool = False, strict: bool = False,
) -> Iterator[tuple[dict, tuple[Path, float, float]]]:
    """Read each usable image and its labels together with the originating record."""
    bad = missing = 0
    seen = set()
    images_root = (data_dir / "images").resolve() if strict else None
    with catalog_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or not record.get("cam/image_array"):
                    raise ValueError("缺少 cam/image_array")
                rel = image_rel_path(record["cam/image_array"])
                image = data_dir / rel
                if not image.is_file():
                    raise FileNotFoundError(rel)
                if strict:
                    resolved = image.resolve()
                    if not resolved.is_relative_to(images_root) or resolved in seen:
                        raise ValueError("图片重复或离开了 images 目录")
                    seen.add(resolved)
                angle_value = record.get("user/angle")
                angle = (parse_angle_from_filename(rel.name) if angle_value is None else float(angle_value)) * float(angle_scale)
                throttle_value = record.get("user/throttle")
                throttle = float(fixed_throttle if force_fixed_throttle or throttle_value is None else throttle_value)
                if not math.isfinite(angle) or not math.isfinite(throttle):
                    raise ValueError("标签必须是有限数值")
            except (OSError, TypeError, ValueError, OverflowError) as exc:
                if strict:
                    raise DatasetError(f"catalog {catalog_path} 第 {line_number} 行无效：{exc}") from exc
                if isinstance(exc, FileNotFoundError):
                    missing += 1
                else:
                    bad += 1
                continue
            yield record, (rel, angle, throttle)
    if missing:
        print(f"[data] catalog 中缺失图片数: {missing}")
    if bad:
        print(f"[data] catalog 中跳过无效记录数: {bad}")


def _check_collection_finished(data_dir: Path) -> None:
    if read_meta(data_dir).get("status") == "collecting":
        raise DatasetError("数据集正在采集，请等待完成或先用 --resume 恢复采集")


def load_donkey_index(
    data_dir: Path,
    fixed_throttle: float,
    angle_scale: float,
    catalog_name: str | None = CATALOG,
    force_fixed_throttle: bool = False,
) -> list[tuple[Path, float, float]]:
    """返回 (图片相对 data_dir 的路径, angle, throttle)，优先读 catalog，失败则解析文件名。"""
    data_dir = Path(data_dir)

    _check_collection_finished(data_dir)
    if catalog_name:
        catalog_path = data_dir / catalog_name
        if catalog_path.is_file():
            rows = [row for _, row in read_donkey_catalog(data_dir, catalog_path, fixed_throttle, angle_scale,
                                                         force_fixed_throttle=force_fixed_throttle)]
            if rows:
                print(f"[data] source=catalog:{catalog_name} samples={len(rows)}")
                return rows
            print(f"[data] catalog 无可用样本，回退到 images 文件名解析: {catalog_path}")

    rows = load_generated_road_images_index(data_dir, fixed_throttle, angle_scale)
    print(f"[data] source=images samples={len(rows)}")
    return rows


def load_speed_index(data_dir: Path, catalog_name: str, angle_scale: float = 1.):
    """Rows contain image, steering label, normalized expert target, and *observed* speed in mph."""
    from .image_preprocess import SPEED_SCALE_MPH

    directory = Path(data_dir)
    _check_collection_finished(directory)
    if not catalog_name or not (directory / catalog_name).is_file():
        raise DatasetError("变速训练需要含实测车速与专家目标速度的采集 catalog")
    rows = []
    for record, (rel, angle, _) in read_donkey_catalog(directory, directory / catalog_name, 0., angle_scale, strict=True):
        speed, target = record.get("sim/speed"), record.get("collect/target_speed_mph")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (speed, target)) or target <= 0:
            raise DatasetError(f"{rel} 缺少有效的实测车速或专家目标速度，请使用 --speed-range 采集的数据")
        rows.append((rel, angle, target / SPEED_SCALE_MPH, float(speed)))
    return rows
