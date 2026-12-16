# -*- coding: utf-8 -*-
"""
分类模型逐类评估脚本
====================

ultralytics 的 `yolo classify val` 只打印整体 top1 / top5，
但本毕设的核心指标是 **每类召回率 + macro-F1 + 混淆矩阵**（因为四类严重不平衡，
整体 accuracy 会被 73.8% 的可回收物"稀释"）。本脚本补齐这部分。

用法（在仓库目录下，用项目 venv 的 python）：
    python eval_per_class.py --model runs\\smoke_3ep\\weights\\best.pt --split test --imgsz 224
    python eval_per_class.py --model runs\\classify\\train\\weights\\best.pt --split val --name baseline

输出：
    控制台打印每类指标表 + 混淆矩阵
    同时写出 eval_<name>_<split>.csv 与 eval_<name>_<split>.md 到本脚本所在目录

依赖：torch、torchvision、ultralytics（均已装在项目 venv 中）
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from ultralytics import YOLO
from ultralytics.data.augment import classify_transforms

HERE = Path(__file__).resolve().parent


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, nc: int) -> np.ndarray:
    cm = np.zeros((nc, nc), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_metrics(cm: np.ndarray, names: list[str]) -> tuple[list[dict], dict]:
    rows = []
    nc = cm.shape[0]
    f1s = []
    for i in range(nc):
        tp = cm[i, i]
        n_true = cm[i, :].sum()          # 该类真实样本数
        n_pred = cm[:, i].sum()          # 被判成该类的样本数
        recall = tp / n_true if n_true else 0.0          # 召回：该类有多少被正确找出
        precision = tp / n_pred if n_pred else 0.0       # 精确率：判成该类的有多少是真的
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1s.append(f1)
        rows.append({
            "class": names[i], "n": int(n_true), "recall": recall,
            "precision": precision, "f1": f1, "correct": int(tp),
            "missed": int(n_true - tp), "false_alarm": int(n_pred - tp),
        })
    acc = np.trace(cm) / cm.sum()
    overall = {"accuracy": float(acc), "macro_f1": float(np.mean(f1s)),
               "n": int(cm.sum())}
    return rows, overall


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="权重路径，如 runs/smoke_3ep/weights/best.pt")
    ap.add_argument("--data", default=r"E:\桌面\毕设\class\classification_clean", help="数据集根目录")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="exp", help="输出文件名前缀")
    args = ap.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    yolo = YOLO(args.model)
    model = yolo.model.to(device).eval()
    names = [str(v) for k, v in sorted(yolo.names.items())] if isinstance(yolo.names, dict) else list(yolo.names)

    root = Path(args.data) / args.split
    ds = ImageFolder(root=root, transform=classify_transforms(size=args.imgsz))
    # ImageFolder 自带类名（按文件夹名排序），与训练时一致
    names = list(ds.classes)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)

    print(f"模型 {args.model}\n数据 {root}\n类别 {names}\n样本 {len(ds)}", flush=True)

    y_true, y_pred = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (imgs, labels) in enumerate(loader):
            logits = model(imgs.to(device))
            if isinstance(logits, (tuple, list)):  # 分类头在部分模式下返回 (logits, features)
                logits = logits[0]
            y_pred.append(logits.argmax(1).cpu().numpy())
            y_true.append(labels.numpy())
            if (i + 1) % 20 == 0:
                print(f"  {min((i + 1) * args.batch, len(ds))}/{len(ds)}", flush=True)
    el = time.time() - t0
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    cm = confusion_matrix(y_true, y_pred, len(names))
    rows, overall = per_class_metrics(cm, names)

    print(f"\n推理完成 {len(ds)} 张，用时 {el:.1f}s（{len(ds) / el:.0f} 张/秒）")
    print(f"\n整体：accuracy={overall['accuracy']:.4f}  macro-F1={overall['macro_f1']:.4f}")
    print(f"{'类别':<14}{'样本':>7}{'召回':>9}{'精确率':>9}{'F1':>8}{'漏检':>8}{'误报':>8}")
    for r in rows:
        print(f"{r['class']:<14}{r['n']:>7}{r['recall']:>9.3f}{r['precision']:>9.3f}"
              f"{r['f1']:>8.3f}{r['missed']:>8}{r['false_alarm']:>8}")

    print("\n混淆矩阵（行=真实，列=预测）")
    print("".ljust(14) + "".join(f"{n:>12}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:<14}" + "".join(f"{cm[i, j]:>12}" for j in range(len(names))))

    # 落盘
    tag = f"eval_{args.name}_{args.split}"
    with (HERE / f"{tag}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "n", "recall", "precision", "f1", "correct", "missed", "false_alarm"])
        for r in rows:
            w.writerow([r["class"], r["n"], f"{r['recall']:.4f}", f"{r['precision']:.4f}",
                        f"{r['f1']:.4f}", r["correct"], r["missed"], r["false_alarm"]])
        w.writerow(["ALL", overall["n"], f"{overall['accuracy']:.4f}", "", f"{overall['macro_f1']:.4f}", "", "", ""])

    md = [
        f"# 逐类评估：{args.model}", "",
        f"- 数据：`{root}`（{len(ds)} 张）",
        f"- 整体 accuracy = **{overall['accuracy']:.4f}**，macro-F1 = **{overall['macro_f1']:.4f}**",
        f"- 推理速度：{len(ds) / el:.0f} 张/秒（{el:.1f}s / {len(ds)} 张）", "",
        "| 类别 | 样本 | 召回率 | 精确率 | F1 | 漏检 | 误报 |", "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(f"| {r['class']} | {r['n']} | {r['recall']:.3f} | {r['precision']:.3f} | "
                  f"{r['f1']:.3f} | {r['missed']} | {r['false_alarm']} |")
    md += ["", "**混淆矩阵（行=真实，列=预测）**", "",
           "| 真实＼预测 | " + " | ".join(names) + " |",
           "|---|" + "---|" * len(names)]
    for i, n in enumerate(names):
        md.append(f"| **{n}** | " + " | ".join(str(cm[i, j]) for j in range(len(names))) + " |")
    (HERE / f"{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n已写出 {HERE / (tag + '.csv')} 与 {HERE / (tag + '.md')}")


if __name__ == "__main__":
    main()
