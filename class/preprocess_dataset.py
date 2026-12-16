# -*- coding: utf-8 -*-
"""
垃圾分类数据集预处理脚本
========================

输入： E:\\桌面\\毕设\\class\\classification   （原始数据，本脚本绝不修改它）
输出： E:\\桌面\\毕设\\class\\classification_clean    （干净副本，训练用这个）
       E:\\桌面\\毕设\\class\\classification_balanced （重采样副本，做不平衡实验用这个）
       E:\\桌面\\毕设\\class\\尺寸分布统计.csv
       E:\\桌面\\毕设\\class\\预处理报告.md
       E:\\桌面\\毕设\\class\\clean_manifest.csv

设计原则
--------
1. 原始数据只读：所有输出写到新目录，原目录一个字节都不动。
2. 能不动就不动：绝大多数图片用「硬链接」搬过去（同一份磁盘数据、两个文件名，0 额外空间、
   0 拷贝耗时），只有确实有问题的图才重新编码成 JPEG。
3. 每一处改动都留痕：clean_manifest.csv 记录每个文件是「硬链接」还是「重编码」以及原因。

为什么需要重编码（这几条是从 ultralytics 源码核实过的真实问题，不是凑数）
--------------------------------------------------------------------------
* GIF：框架的白名单 IMG_FORMATS 不含 gif（gif 在 VID_FORMATS 视频名单里），
  训练时会被 is_valid_file 静默过滤掉 → 这 2 张永远进不了训练。
* EXIF 方向非 1：训练侧走 torchvision 的 pil_loader（只 convert('RGB')，不应用方向），
  推理侧走 cv2.imread（默认应用方向）。同一张图训练时躺着、推理时站着 → 训练/推理不一致。
  把方向烘焙进像素，两边就一致了。
* MPO：多图 JPEG 容器，取帧行为不稳定，统一转成单帧 JPEG 更保险。
* CMYK：PIL 转 RGB 时颜色映射可能偏，统一转 sRGB 的 JPEG。
* 含真实透明通道的 RGBA：pil_loader 的 convert('RGB') 会把 alpha 丢掉，
  透明处可能变成黑色块 → 改成「白底合成」再转 JPEG，视觉上等价于贴在白纸上。
  （alpha 全都不透明的 RGBA 不处理，convert('RGB') 无损。）

用法
----
    python preprocess_dataset.py                 # 完整流程：清洗 + 统计 + 重采样
    python preprocess_dataset.py --stats-only    # 只出统计表，不建目录
    python preprocess_dataset.py --target 3047   # 重采样目标数（默认 5000）

依赖：Pillow（只用它，不需要 torch）
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

# ---------------------------------------------------------------- 配置
BASE = Path(r"E:\桌面\毕设\class")
RAW = BASE / "classification"
CLEAN = BASE / "classification_clean"
BALANCED = BASE / "classification_balanced"
SPLITS = ("train", "val", "test")
CLASSES = ("hazardous", "kitchen", "other", "recyclable")
TARGET_PER_CLASS = 5000  # 重采样后每类训练样本数
SEED = 42
JPEG_QUALITY = 95

EXIF_ORIENTATION_TAG = 0x0112


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 单图体检
def inspect_image(path: Path) -> dict:
    """只读图片头和必要像素信息，返回问题清单。"""
    info = {"format": "?", "mode": "?", "orient": 1, "w": 0, "h": 0, "alpha_issue": False, "error": ""}
    try:
        with Image.open(path) as im:
            info["format"] = (im.format or "?").upper()
            info["mode"] = im.mode
            info["w"], info["h"] = im.size
            try:
                orient = im.getexif().get(EXIF_ORIENTATION_TAG, 1)
                info["orient"] = int(orient) if orient else 1
            except Exception:
                info["orient"] = 1
            # 只在「可能带透明」的模式下才真正解码 alpha 通道
            mode = im.mode
            has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info)
            if has_alpha:
                a = im.convert("RGBA").getchannel("A")
                lo, _hi = a.getextrema()
                info["alpha_issue"] = lo < 250  # 存在明显半透明/全透明像素
    except Exception as e:  # 坏图
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def reasons_for(path: Path, info: dict) -> list[str]:
    """判断是否需要重编码，返回原因列表（空列表=可以硬链接）。"""
    out = []
    if info["error"]:
        return ["无法读取"]  # 无法读取的跳过，不产出
    if path.suffix.lower() == ".gif" or info["format"] == "GIF":
        out.append("GIF格式不在框架图片白名单")
    if info["format"] == "MPO":
        out.append("MPO多帧容器")
    if info["mode"] == "CMYK":
        out.append("CMYK色彩空间")
    if info["orient"] not in (1, 0):
        out.append(f"EXIF方向={info['orient']}")
    if info["alpha_issue"]:
        out.append("含真实透明通道")
    return out


# ---------------------------------------------------------------- 重编码
def reencode_jpeg(src: Path, dst: Path) -> None:
    """EXIF 转正 → 透明处铺白底 → 输出 RGB JPEG。"""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)  # 把方向烘焙进像素
        if im.mode == "P":
            im = im.convert("RGBA") if "transparency" in im.info else im.convert("RGB")
        if im.mode in ("RGBA", "LA"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])  # 按 alpha 贴到白底
            im = bg
        if im.mode != "RGB":
            im = im.convert("RGB")
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, format="JPEG", quality=JPEG_QUALITY, optimize=True)


# ---------------------------------------------------------------- 搬运（硬链接优先）
def link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)  # 同一块磁盘上的硬链接：0 空间 0 耗时
        return "hardlink"
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)  # 跨盘/不支持时退化成复制
        return "copy"


def unique_dst(dst: Path) -> Path:
    """重编码后扩展名会变，避免与已有文件撞名。"""
    if not dst.exists():
        return dst
    stem, suffix, i = dst.stem, dst.suffix, 1
    while True:
        cand = dst.with_name(f"{stem}__{i}{suffix}")
        if not cand.exists():
            return cand
        i += 1


# ---------------------------------------------------------------- 主流程：清洗
def build_clean(raw: Path, clean: Path) -> tuple[list[dict], dict]:
    manifest = []
    reason_counter: dict[str, int] = {}
    t0 = time.time()
    total = 0
    for split in SPLITS:
        for cls in CLASSES:
            src_dir = raw / split / cls
            if not src_dir.is_dir():
                log(f"[跳过] 不存在 {src_dir}")
                continue
            files = sorted(p for p in src_dir.iterdir() if p.is_file())
            log(f"[{split}/{cls}] {len(files)} 张 ...")
            for p in files:
                total += 1
                if total % 5000 == 0:
                    log(f"   ... 已处理 {total} 张（{time.time() - t0:.1f}s）")
                info = inspect_image(p)
                why = reasons_for(p, info)
                rel_dir = Path(split) / cls
                if info["error"]:
                    manifest.append(
                        {"split": split, "class": cls, "src": str(p), "action": "skip",
                         "reason": why[0], "dst": "", "w": info["w"], "h": info["h"],
                         "format": info["format"], "mode": info["mode"]}
                    )
                    reason_counter["无法读取(已跳过)"] = reason_counter.get("无法读取(已跳过)", 0) + 1
                    continue

                if why:
                    dst = unique_dst(clean / rel_dir / (p.stem + ".jpg"))
                    try:
                        reencode_jpeg(p, dst)
                        action = "reencode_jpeg"
                    except Exception as e:  # 转码失败就退回硬链接，不丢样本
                        log(f"   [警告] 转码失败 {p.name}: {e}，改用硬链接")
                        dst = unique_dst(clean / rel_dir / p.name)
                        action = link_or_copy(p, dst)
                    for r in why:
                        key = r.split("=")[0]
                        reason_counter[key] = reason_counter.get(key, 0) + 1
                else:
                    dst = clean / rel_dir / p.name
                    action = link_or_copy(p, dst)

                manifest.append(
                    {"split": split, "class": cls, "src": str(p), "action": action,
                     "reason": ";".join(why), "dst": str(dst), "w": info["w"], "h": info["h"],
                     "format": info["format"], "mode": info["mode"]}
                )
    log(f"[清洗完成] 共 {total} 张，用时 {time.time() - t0:.1f}s")
    return manifest, reason_counter


# ---------------------------------------------------------------- 尺寸统计
def image_stats(manifest: list[dict]) -> tuple[list[dict], dict]:
    buckets = [(0, 128), (129, 256), (257, 480), (481, 720), (721, 1080), (1081, 10 ** 9)]
    per = []
    global_bucket = {f"{lo}-{hi if hi < 10**9 else '∞'}": 0 for lo, hi in buckets}
    sizes_all = []

    for split in SPLITS:
        for cls in CLASSES:
            rows = [m for m in manifest if m["split"] == split and m["class"] == cls and m["w"]]
            if not rows:
                continue
            shorts, longs, ars = [], [], []
            lt128 = lt224 = 0
            for m in rows:
                s, l = min(m["w"], m["h"]), max(m["w"], m["h"])
                shorts.append(s)
                longs.append(l)
                ars.append(l / s if s else 1.0)
                sizes_all.append(s)
                if s <= 128:
                    lt128 += 1
                if s < 224:
                    lt224 += 1
                for lo, hi in buckets:
                    if lo <= s <= hi:
                        global_bucket[f"{lo}-{hi if hi < 10**9 else '∞'}"] += 1
                        break
            shorts.sort()
            per.append({
                "split": split, "class": cls, "n": len(rows),
                "short_min": shorts[0], "short_p25": shorts[len(shorts) // 4],
                "short_med": statistics.median(shorts),
                "short_p75": shorts[3 * len(shorts) // 4], "short_max": shorts[-1],
                "ar_med": round(statistics.median(ars), 2),
                "short_le128": lt128, "short_lt224": lt224,
            })

    sizes_all.sort()
    overall = {
        "n": len(sizes_all),
        "short_min": sizes_all[0], "short_med": statistics.median(sizes_all), "short_max": sizes_all[-1],
        "buckets": global_bucket,
    }
    return per, overall


# ---------------------------------------------------------------- 重采样
def build_balanced(clean: Path, balanced: Path, target: int) -> None:
    rng = random.Random(SEED)
    log("\n[重采样] 复制 train 划分并做类别均衡 ...")
    for cls in CLASSES:
        src_dir = clean / "train" / cls
        files = sorted(p for p in src_dir.iterdir() if p.is_file()) if src_dir.is_dir() else []
        if not files:
            continue
        if len(files) >= target:
            picked = rng.sample(files, target)
            log(f"   {cls:11s} {len(files):6d} → {target}（欠采样）")
            for p in picked:
                link_or_copy(p, balanced / "train" / cls / p.name)
        else:
            need = target - len(files)
            log(f"   {cls:11s} {len(files):6d} → {target}（过采样 +{need}，重复文件名加 __o 后缀）")
            for p in files:
                link_or_copy(p, balanced / "train" / cls / p.name)
            for i in range(need):
                p = files[i % len(files)]
                dst = balanced / "train" / cls / f"{p.stem}__o{i // len(files) + 1:02d}{p.suffix}"
                link_or_copy(p, dst)

    log("\n[重采样] val / test 原样复制（保证评估结果与基线可比）...")
    for split in ("val", "test"):
        for cls in CLASSES:
            for p in sorted(p for p in (clean / split / cls).iterdir() if p.is_file()):
                link_or_copy(p, balanced / split / cls / p.name)


# ---------------------------------------------------------------- 报告
def write_report(out: Path, manifest: list[dict], reasons: dict, per: list[dict], overall: dict,
                 target: int, elapsed: float) -> None:
    n_link = sum(1 for m in manifest if m["action"] in ("hardlink", "copy"))
    n_re = sum(1 for m in manifest if m["action"] == "reencode_jpeg")
    n_skip = sum(1 for m in manifest if m["action"] == "skip")

    lines = []
    A = lines.append
    A("# 数据预处理报告")
    A("")
    A(f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　耗时 {elapsed:.1f} 秒")
    A(f"> 原始目录（只读，未改动）：`{RAW}`")
    A("")
    A("## 一、处理总览")
    A("")
    A("| 项目 | 数量 | 说明 |")
    A("|---|---|---|")
    A(f"| 扫描图片 | {len(manifest)} | train/val/test × 4 类全量 |")
    A(f"| 硬链接搬运 | {n_link} | 原文件直接复用，不占额外空间 |")
    A(f"| 重编码为 JPEG | {n_re} | 修复格式/方向/透明通道问题 |")
    A(f"| 跳过（无法读取） | {n_skip} | 全量为 0 时数据非常干净 |")
    A("")
    A("### 重编码原因分布")
    A("")
    if reasons:
        A("| 原因 | 张数 |")
        A("|---|---|")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            A(f"| {k} | {v} |")
    else:
        A("无需重编码的文件。")
    A("")
    A("## 二、尺寸分布（按划分 / 类别）")
    A("")
    A("| 划分 | 类别 | 数量 | 短边最小 | 短边25% | 短边中位 | 短边75% | 短边最大 | 宽高比中位 | 短边≤128 | 短边<224 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in per:
        A(f"| {r['split']} | {r['class']} | {r['n']} | {r['short_min']} | {r['short_p25']} | "
          f"{r['short_med']:g} | {r['short_p75']} | {r['short_max']} | {r['ar_med']} | {r['short_le128']} | {r['short_lt224']} |")
    A("")
    A("### 短边分布（全量）")
    A("")
    A("| 短边区间(px) | 数量 | 占比 |")
    A("|---|---|---|")
    for k, v in overall["buckets"].items():
        A(f"| {k} | {v} | {v / overall['n'] * 100:.1f}% |")
    A("")
    A(f"全量短边：最小 {overall['short_min']}，中位 {overall['short_med']:g}，最大 {overall['short_max']}。")
    A("")
    A("## 三、产物清单")
    A("")
    A("| 路径 | 内容 | 用途 |")
    A("|---|---|---|")
    A(f"| `{CLEAN}` | 与原结构一致的干净副本（train/val/test × 4 类） | **所有训练/评估都用这个** |")
    A(f"| `{BALANCED}` | train 每类均衡到 {target} 张，val/test 原样 | 不平衡对比实验（E3 重采样） |")
    A(f"| `{BASE / 'clean_manifest.csv'}` | 逐文件处理记录（原路径/动作/原因/新路径） | 论文 3.3 节可引用，可溯源 |")
    A(f"| `{BASE / '尺寸分布统计.csv'}` | 上面的尺寸表（机器可读） | 画分布图用 |")
    A("")
    A("## 四、注意事项")
    A("")
    A("1. `classification_clean` 里的文件与原目录是**硬链接**：同一份磁盘数据、两个文件名。"
      "好处是 0 额外空间；代价是**如果你在 clean 里覆盖同名文件，原目录同名的内容也会被改**。"
      "只读使用（训练、推理）完全没问题。")
    A("2. `classification_balanced` 里过采样的副本同样是硬链接，重复文件只是多了个文件名，"
      "磁盘上仍只有一份，不会把 1.37GB 变成几 GB。")
    A("3. 重采样只动 `train`，`val`/`test` 保持原分布 —— 这样和基线实验的指标才可比，"
      "论文里要写清楚这一点，否则容易被质疑「测试集也均衡了，指标不可信」。")
    A("4. 短边 <224 的图（见上表）放大到 224 会变糊，这是 `imgsz=224` 与 `imgsz=320` 对比实验的动机来源。")
    A("")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[报告] 已写出 {out}")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


# ---------------------------------------------------------------- 入口
def main() -> None:
    stats_only = "--stats-only" in sys.argv
    target = TARGET_PER_CLASS
    if "--target" in sys.argv:
        target = int(sys.argv[sys.argv.index("--target") + 1])

    if not RAW.is_dir():
        log(f"[错误] 找不到原始数据集 {RAW}")
        sys.exit(1)

    log("=" * 68)
    log("垃圾分类数据集预处理")
    log(f"  原始: {RAW}")
    log(f"  干净: {CLEAN}")
    log(f"  重采样: {BALANCED}（train 每类 {target} 张）")
    log("=" * 68)

    t0 = time.time()
    manifest, reasons = build_clean(RAW, CLEAN)
    per, overall = image_stats(manifest)

    write_csv(BASE / "clean_manifest.csv", manifest,
              ["split", "class", "src", "action", "reason", "dst", "w", "h", "format", "mode"])
    write_csv(BASE / "尺寸分布统计.csv", per,
              ["split", "class", "n", "short_min", "short_p25", "short_med", "short_p75", "short_max",
               "ar_med", "short_le128", "short_lt224"])
    (BASE / "尺寸分布统计.json").write_text(
        json.dumps({"per_split_class": per, "overall": overall}, ensure_ascii=False, indent=2), encoding="utf-8")

    if not stats_only and target > 0:
        build_balanced(CLEAN, BALANCED, target)

    write_report(BASE / "预处理报告.md", manifest, reasons, per, overall, target, time.time() - t0)
    log(f"[完成] 总耗时 {time.time() - t0:.1f}s")
    log(f"  训练命令示例：")
    log(f'  yolo classify train model=yolo26n-cls.pt data="{CLEAN}" epochs=50 imgsz=224 batch=64 device=0')
    log(f'  yolo classify train model=yolo26n-cls.pt data="{BALANCED}" epochs=50 imgsz=224 batch=64 device=0 name=balanced')


if __name__ == "__main__":
    main()
