# -*- coding: utf-8 -*-
"""
生活垃圾分类识别系统 · PyQt5 桌面演示程序

用法（在项目 venv 里运行）：
    .\.venv\Scripts\python.exe E:\桌面\毕设\demo\app.py

功能：
    1. 单张识别：拖拽/选择图片，点「开始识别」才跑模型 → 四类概率、置信度、投放指引、识别框
    2. 批量识别：选文件夹逐张推理，有类别子目录时自动算准确率，结果可导出 CSV
    3. 置信度阈值：全局可调并持久化，低于阈值标「待复核」（对应方案里的"拒识"设计）
    4. 实验数据与 E1/E2 对比：test 集逐类评估、混淆矩阵、训练曲线，以及加权与否的差异与原因
    5. 顶部下拉框切换实验权重；单张、批量两页与实验数据页一起换模型

模型：默认加载 runs\\baseline\\weights\\best.pt（E1 基线），顶部下拉框可切换到
      runs\\cls_pw1\\weights\\best.pt（E2 类别加权）等其他实验权重，切换后
      单张 / 批量两页同时换用新模型，"实验数据"页的指标、混淆矩阵与曲线也跟着换。
"""

import csv
import json
import os
import sys
import time

import numpy as np

# ⚠ 顺序很重要：必须先把 torch 导进来，再导入 PyQt5。
# 反过来（先 PyQt5 后 torch）会报：
#   OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败。Error loading ...\torch\lib\c10.dll
# 原因是 Qt5 与 torch 的 CUDA/cuDNN 依赖会抢同一批 DLL，先加载 Qt 会破坏 torch 的延迟加载。
try:
    import torch  # noqa: F401  （不要删除，也不要下移到 PyQt5 之后）
    import cv2    # noqa: F401  图片读取；同样必须在 PyQt5 之前
except Exception as _exc:  # noqa: BLE001
    _TORCH_ERROR = str(_exc)
else:
    _TORCH_ERROR = None

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QRectF, QPointF, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QBrush
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizePolicy, QTabWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView, QMessageBox,
    QSpinBox, QScrollArea,
)

# ---------------- 路径与常量 ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(BASE_DIR)                      # E:\桌面\毕设
RUNS_DIR = os.path.join(PROJ_DIR, "ultralytics-main", "runs")
CKPT = os.path.join(RUNS_DIR, "baseline", "weights", "best.pt")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
DEFAULT_CONF_THR = 0.60


def load_settings():
    """读取界面设置（置信度阈值等），文件不存在或损坏时返回空字典。"""
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def save_settings(data):
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass

CLASS_META = {
    "hazardous": dict(
        cn="有害垃圾", color="#D93025",
        tip="电池、灯管、过期药品、油漆桶等危险废弃物。\n"
            "请单独投放至有害垃圾收集容器，切勿混入其他垃圾，避免污染土壤与水源。"),
    "kitchen": dict(
        cn="厨余垃圾", color="#E08A2B",
        tip="剩菜剩饭、果皮菜叶、蛋壳鱼刺等易腐垃圾。\n"
            "建议沥干水分、去除塑料袋等包装后，投放至厨余垃圾（湿垃圾）容器。"),
    "other": dict(
        cn="其他垃圾", color="#6B7280",
        tip="餐巾纸、陶瓷碎片、一次性餐具、烟头等难以回收的垃圾。\n"
            "请投放至其他垃圾（干垃圾）容器。"),
    "recyclable": dict(
        cn="可回收物", color="#1A73E8",
        tip="纸张、塑料瓶、玻璃、金属、织物等。\n"
            "请清空内容物、压扁或折叠后，投放至可回收物容器。"),
}
CLASS_ORDER = ["hazardous", "kitchen", "other", "recyclable"]

# 实验目录名 → 下拉框里的中文说明；未登记的目录直接用目录名
MODEL_LABELS = {
    "baseline": "E1 基线（50 轮，无类别加权）",
    "cls_pw1": "E2 类别加权（50 轮，cls_pw=1.0）",
}


def list_models():
    """扫描 runs 下所有带 best.pt 的实验目录，返回 [(目录名, 显示名, 权重路径)]。"""
    out = []
    if not os.path.isdir(RUNS_DIR):
        return out
    for name in sorted(os.listdir(RUNS_DIR)):
        if name.startswith("smoke"):        # 冒烟轮次不进下拉框
            continue
        w = os.path.join(RUNS_DIR, name, "weights", "best.pt")
        if os.path.exists(w):
            out.append((name, MODEL_LABELS.get(name, name), w))
    return out


def compute_report(csv_path):
    """读取逐类评估 CSV，返回整体指标与逐行数据（不做任何界面相关操作，方便离线自测）。"""
    if not os.path.exists(csv_path):
        return None
    rows = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("class") in CLASS_ORDER:  # 跳过文件末尾的 ALL 汇总行
                rows.append(r)
    if not rows:
        return None
    total_n = sum(int(r["n"]) for r in rows)
    total_c = sum(int(r["correct"]) for r in rows)
    acc = total_c / total_n if total_n else 0.0
    f1s = [float(r["f1"]) for r in rows]
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    worst = min(rows, key=lambda r: float(r["recall"]))
    return {"rows": rows, "n": total_n, "acc": acc, "macro_f1": macro_f1, "worst": worst}


def rank_probs(probs, names):
    """按概率从高到低排序，返回 [(类别key, 概率), ...]。"""
    mapping = {i: names[i] for i in names}
    pairs = [(mapping[i], float(probs[i])) for i in range(len(probs))]
    return sorted(pairs, key=lambda x: -x[1])


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def list_images(folder, limit=None, seed=0):
    """收集文件夹下所有图片；limit 生效时抽样。

    若文件夹下有类别子目录（hazardous/kitchen/other/recyclable），按类别**分层抽样**，
    否则纯随机抽样。原因：test 集里 recyclable 占 73.8%，纯随机抽 40 张可能一张有害垃圾都抽不到，
    演示时看不出各类表现。
    """
    import random
    files = []
    for root, _dirs, names in os.walk(folder):
        for name in names:
            if os.path.splitext(name)[1].lower() in IMG_EXTS:
                files.append(os.path.join(root, name))
    files.sort()
    if not limit or len(files) <= limit:
        return files

    rng = random.Random(seed)
    by_cls = {}
    for f in files:
        by_cls.setdefault(guess_truth(f, folder), []).append(f)
    real_cls = [k for k in by_cls if k]
    if len(real_cls) >= 2:
        per = max(1, limit // len(real_cls))
        picked = []
        for k, lst in by_cls.items():
            if k is None:
                continue
            picked.extend(lst if len(lst) <= per else rng.sample(lst, per))
        return sorted(picked)[:limit]
    return sorted(rng.sample(files, limit))


def guess_truth(path, folder):
    """若图片位于类别子目录中（如 test/hazardous/xx.jpg），用子目录名当真值。"""
    rel = os.path.relpath(os.path.dirname(path), folder)
    top = rel.split(os.sep)[0]
    return top if top in CLASS_ORDER else None


def scan_folder(model, folder, limit=None, on_row=None, should_stop=None):
    """批量推理，返回汇总字典。on_row 回调可实时吐每张结果（供界面更新表格）。"""
    files = list_images(folder, limit=limit)
    total = len(files)
    correct = 0
    with_truth = 0
    dist = {k: 0 for k in CLASS_ORDER}
    elapsed = 0.0
    for i, path in enumerate(files, 1):
        if should_stop and should_stop():
            break
        t0 = time.perf_counter()
        r = model.predict(path, imgsz=224, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        elapsed += ms
        probs = [float(x) for x in r.probs.data.cpu().numpy()]
        ranked = rank_probs(probs, model.names)
        pred_key, pred_p = ranked[0]
        truth = guess_truth(path, folder)
        hit = None if truth is None else (pred_key == truth)
        if truth is not None:
            with_truth += 1
            correct += 1 if hit else 0
        dist[pred_key] += 1
        if on_row:
            on_row({
                "idx": i, "total": total,
                "name": os.path.relpath(path, folder),
                "pred": pred_key, "conf": pred_p,
                "truth": truth, "hit": hit,
                "second": ranked[1][0], "second_p": ranked[1][1],
                "ms": ms,
            })
    acc = (correct / with_truth) if with_truth else None
    return {"total": total, "with_truth": with_truth, "correct": correct,
            "acc": acc, "dist": dist,
            "avg_ms": (elapsed / max(1, total))}


def write_batch_csv(path, rows, model_label="", ckpt_rel="", thr=0.60, folder=""):
    """把批量结果写成 CSV，返回写入行数（UTF-8 BOM，Excel 直接打开不乱码）。"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["模型", model_label, "权重", ckpt_rel])
        w.writerow(["置信度阈值", f"{thr:.2f}", "导出时间", time.strftime("%Y-%m-%d %H:%M:%S")])
        w.writerow(["文件夹", folder])
        w.writerow([])
        w.writerow(["序号", "文件", "预测类别", "预测英文", "置信度",
                    "低置信", "真值", "是否正确", "次优类别", "次优置信度", "耗时ms"])
        for r in rows:
            w.writerow([
                r["idx"], r["name"], CLASS_META[r["pred"]]["cn"], r["pred"],
                f"{r['conf']:.4f}", "是" if r["conf"] < thr else "否",
                CLASS_META[r["truth"]]["cn"] if r["truth"] else "",
                "" if r["hit"] is None else ("正确" if r["hit"] else "错误"),
                CLASS_META[r["second"]]["cn"], f"{r['second_p']:.4f}",
                f"{r['ms']:.1f}",
            ])
    return len(rows)


def imread_bgr(path):
    """读图，兼容中文路径（cv2.imread 在 Windows 上读不了非 ASCII 路径）。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None


def _center_box(h, w, ratio=0.62):
    bw, bh = int(w * ratio), int(h * ratio)
    return ((w - bw) // 2, (h - bh) // 2, (w - bw) // 2 + bw, (h - bh) // 2 + bh)


def detect_box(img, min_area=0.06, pad=0.04, max_cov=0.42, min_cov=0.10):
    """估计目标区域，返回原图坐标 (x1, y1, x2, y2)。

    分类任务没有标注框，这里用"边框颜色当背景 + 前后景差分"近似：
    取最大连通前景块的外接矩形；估计不出来（纯色图、前景太小、背景杂乱）时
    退回画面中央 62% 的框，保证界面上始终有一个稳定的可视区域。
    """
    if img is None or getattr(img, "size", 0) == 0:
        return None
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return None
    long_side = max(h, w)
    small = img if long_side <= 480 else cv2.resize(
        img, (max(1, int(w * 480.0 / long_side)), max(1, int(h * 480.0 / long_side))))
    sh, sw = small.shape[:2]

    b = max(3, int(0.02 * min(sh, sw)))
    border = np.concatenate([
        small[:b].reshape(-1, 3), small[sh - b:].reshape(-1, 3),
        small[:, :b].reshape(-1, 3), small[:, sw - b:].reshape(-1, 3)])
    bg = np.median(border.astype(np.float32), axis=0)

    dist = np.abs(small.astype(np.float32) - bg).sum(axis=2)
    dist = cv2.GaussianBlur(dist, (5, 5), 0)
    hi = float(dist.max())
    if hi < 30:                      # 整幅接近纯色，差分没有信息
        return _center_box(h, w)

    mask = (dist > max(0.20 * hi, 40)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not cnts:
        return _center_box(h, w)

    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area * sh * sw:
        return _center_box(h, w)

    x, y, bw, bh = cv2.boundingRect(c)
    px, py = int(bw * pad), int(bh * pad)
    kx, ky = w / sw, h / sh
    return _fit_box(max(0, int((x - px) * kx)), max(0, int((y - py) * ky)),
                    min(w, int((x + bw + px) * kx)), min(h, int((y + bh + py) * ky)),
                    w, h, max_cov, min_cov)


def _fit_box(x1, y1, x2, y2, w, h, max_cov=0.42, min_cov=0.10):
    """把框限制在合理面积区间：铺满整幅图时按中心收缩，太小则放大到中心区。"""
    cw, ch = x2 - x1, y2 - y1
    if cw <= 0 or ch <= 0:
        return _center_box(h, w)
    cov = cw * ch / float(w * h)
    if max_cov < cov or cov < min_cov:
        target = max_cov if cov > max_cov else min(max_cov, max(min_cov, 0.40))
        s = (target / cov) ** 0.5
        nw, nh = min(w, int(cw * s)), min(h, int(ch * s))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x1 = max(0, min(w - nw, cx - nw // 2))
        y1 = max(0, min(h - nh, cy - nh // 2))
        return (x1, y1, x1 + nw, y1 + nh)
    return (x1, y1, x2, y2)


QSS = """
QWidget#Root { background: #F4F6F9; }
QFrame#Card, QFrame#SubCard {
    background: #FFFFFF; border: 1px solid #E5E9F0; border-radius: 12px;
}
QLabel#Title { font-size: 24px; font-weight: 700; color: #111827; }
QLabel#Subtitle { font-size: 12px; color: #6B7280; }
QLabel#Pill {
    background: #E8F5EC; color: #14763C; border: 1px solid #C6E9D2;
    border-radius: 11px; padding: 3px 10px; font-size: 12px;
}
QLabel#SectionTitle { font-size: 13px; font-weight: 600; color: #374151; }
QLabel#BigClass { font-size: 34px; font-weight: 700; }
QLabel#BigConf  { font-size: 30px; font-weight: 700; color: #111827; }
QLabel#SmallHint { font-size: 12px; color: #6B7280; }
QLabel#TipBox {
    background: #F8FAFC; border: 1px solid #E5E9F0; border-left: 3px solid #1A73E8;
    border-radius: 8px; padding: 10px 12px; font-size: 13px; color: #374151; line-height: 150%;
}
QLabel#WarnBox {
    background: #FFF4E5; border: 1px solid #FFD8A8; border-radius: 8px;
    padding: 9px 12px; font-size: 13px; color: #9A5B00;
}
QLabel#Preview {
    background: #EEF1F5; border: 1px dashed #CBD5E1; border-radius: 10px;
    color: #94A3B8; font-size: 13px;
}
QPushButton#Primary {
    background: #16A34A; color: white; border: none; border-radius: 8px;
    padding: 9px 18px; font-size: 13px; font-weight: 600;
}
QPushButton#Primary:hover { background: #12873D; }
QPushButton#Primary:disabled { background: #C9D3DE; }
QPushButton#Ghost {
    background: #FFFFFF; color: #374151; border: 1px solid #DCE3EC;
    border-radius: 8px; padding: 9px 16px; font-size: 13px;
}
QPushButton#Ghost:hover { background: #F3F6FA; }
QTabWidget::pane { border: none; }
QTabBar::tab {
    background: transparent; color: #6B7280; padding: 8px 18px;
    font-size: 14px; border-bottom: 2px solid transparent;
}
QTabBar::tab:selected { color: #16A34A; border-bottom: 2px solid #16A34A; font-weight: 600; }
QTableWidget {
    background: #FFFFFF; border: 1px solid #E5E9F0; border-radius: 8px;
    gridline-color: #EDF1F6; font-size: 13px;
}
QHeaderView::section {
    background: #F8FAFC; color: #374151; border: none;
    border-bottom: 1px solid #E5E9F0; padding: 7px; font-weight: 600; font-size: 12px;
}
QDoubleSpinBox {
    border: 1px solid #DCE3EC; border-radius: 6px; padding: 3px 6px;
    background: #FFFFFF; font-size: 12px;
}
QComboBox#ModelPicker {
    background: #FFFFFF; border: 1px solid #DCE3EC; border-radius: 8px;
    padding: 5px 10px; font-size: 12px; color: #374151; min-width: 210px;
}
QComboBox#ModelPicker::drop-down { border: none; width: 20px; }
QLabel#MetricValue { font-size: 26px; font-weight: 700; color: #111827; }
QLabel#MetricName { font-size: 12px; color: #6B7280; }
"""


# ---------------- 组件 ----------------
class ProbRow(QWidget):
    """一行概率条：类名 + 进度条 + 百分比"""

    def __init__(self, key, parent=None):
        super().__init__(parent)
        self.key = key
        self.value = 0.0
        self.active = False
        self.setMinimumHeight(30)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, v, active=False):
        self.value = max(0.0, min(1.0, float(v)))
        self.active = active
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        meta = CLASS_META[self.key]
        w, h = self.width(), self.height()

        # 左侧类名
        p.setPen(QPen(QColor("#374151" if self.active else "#6B7280")))
        f = QFont("Microsoft YaHei UI", 9)
        f.setBold(self.active)
        p.setFont(f)
        p.drawText(QRectF(0, 0, 74, h), Qt.AlignVCenter | Qt.AlignLeft, meta["cn"])

        # 进度条
        bar_x, bar_w = 78, max(60, w - 78 - 52)
        track = QRectF(bar_x, h / 2 - 5, bar_w, 10)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor("#EDF1F6")))
        p.drawRoundedRect(track, 5, 5)
        fill_w = bar_w * self.value
        if fill_w > 0.5:
            p.setBrush(QBrush(QColor(meta["color"])))
            p.drawRoundedRect(QRectF(bar_x, h / 2 - 5, fill_w, 10), 5, 5)

        # 右侧百分比
        p.setPen(QPen(QColor("#111827" if self.active else "#9CA3AF")))
        f2 = QFont("Consolas", 9)
        f2.setBold(self.active)
        p.setFont(f2)
        p.drawText(QRectF(w - 52, 0, 52, h), Qt.AlignVCenter | Qt.AlignRight,
                   f"{self.value * 100:.1f}%")


class PreviewLabel(QLabel):
    """图片预览，支持拖拽"""

    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Preview")
        self.setAlignment(Qt.AlignCenter)
        self.setText("把图片拖到这里\n或点击「选择图片」")
        self.setAcceptDrops(True)
        self.setMinimumHeight(320)
        self._pix = None
        self._box = None
        self._box_color = "#16A34A"
        self._box_label = None
        self._box_low = False

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            path = url.toLocalFile()
            if os.path.splitext(path)[1].lower() in (
                    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"):
                self.file_dropped.emit(path)
                e.acceptProposedAction()
                return

    def set_image(self, path):
        pix = QPixmap(path)
        if pix.isNull():
            self.setText("图片读取失败")
            return False
        self._pix = pix
        self._box = None            # 换了图片就清掉旧框，等新结果再画
        self._box_label = None
        self._box_low = False
        self._render()
        return True

    def set_box(self, box=None, color="#16A34A", label=None, low=False):
        """设置识别框（原图坐标）与角标文字，None 表示不画框；low=True 画灰色虚线。"""
        self._box = box
        self._box_color = "#9CA3AF" if low else color
        self._box_label = label
        self._box_low = low
        self._render()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._render()

    def _render(self):
        if self._pix is None:
            return
        target = self.size()
        scaled = self._pix.scaled(target.width() - 16, target.height() - 16,
                                  Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if not self._box:
            self.setPixmap(scaled)
            return

        pm = QPixmap(scaled)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        kx = pm.width() / self._pix.width()
        ky = pm.height() / self._pix.height()
        x1, y1, x2, y2 = self._box
        r = QRectF(x1 * kx, y1 * ky, (x2 - x1) * kx, (y2 - y1) * ky)

        pen = QPen(QColor(self._box_color))
        pen.setWidth(3)
        if self._box_low:
            pen.setStyle(Qt.DashLine)      # 低置信：灰色虚线，和正常结果区分
            pen.setWidth(2)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r, 6, 6)

        # 四角加粗，视觉上更接近检测框
        seg = max(6.0, min(r.width(), r.height()) * 0.12)
        pen.setWidth(5)
        p.setPen(pen)
        for sx, dx in ((r.left(), 1), (r.right(), -1)):
            for sy, dy in ((r.top(), 1), (r.bottom(), -1)):
                p.drawLine(QPointF(sx, sy), QPointF(sx + dx * seg, sy))
                p.drawLine(QPointF(sx, sy), QPointF(sx, sy + dy * seg))

        if self._box_label:
            tw = min(max(72.0, 13.0 * len(self._box_label)), max(96.0, r.width()))
            chip = QRectF(r.left(), max(0.0, r.top() - 28.0), tw, 24.0)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor(self._box_color)))
            p.drawRoundedRect(chip, 5, 5)
            p.setPen(QPen(QColor("#FFFFFF")))
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(chip, Qt.AlignCenter, self._box_label)
        p.end()
        self.setPixmap(pm)


class ModelLoadThread(QThread):
    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, ckpt, parent=None):
        super().__init__(parent)
        self.ckpt = ckpt

    def run(self):
        try:
            from ultralytics import YOLO
            model = YOLO(self.ckpt)
            # 预热一次，避免首次点击明显卡顿
            model.predict(os.path.join(SAMPLES_DIR, sorted(os.listdir(SAMPLES_DIR))[0]),
                          imgsz=224, verbose=False)
            self.loaded.emit(model)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class PredictThread(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, model, path, parent=None):
        super().__init__(parent)
        self.model = model
        self.path = path

    def run(self):
        try:
            t0 = time.perf_counter()
            r = self.model.predict(self.path, imgsz=224, verbose=False)[0]
            probs = [float(x) for x in r.probs.data.cpu().numpy()]
            self.done.emit({
                "probs": probs,
                "names": dict(self.model.names),
                "ms": (time.perf_counter() - t0) * 1000,
            })
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class BatchThread(QThread):
    """批量识别：遍历文件夹，逐张推理，实时回吐结果行。"""

    row = pyqtSignal(object)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, model, folder, limit=None, parent=None):
        super().__init__(parent)
        self.model = model
        self.folder = folder
        self.limit = limit
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            summary = scan_folder(self.model, self.folder, self.limit,
                                  on_row=self.row.emit, should_stop=lambda: self._stop)
            self.finished_ok.emit(summary)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


# ---------------- 主窗口 ----------------
class MainWindow(QMainWindow):
    def __init__(self, snapshot_path=None):
        super().__init__()
        self.snapshot_path = snapshot_path
        self.model = None
        self.current_path = None
        self.worker = None
        self._models = list_models()                       # [(run名, 显示名, 权重路径)]
        self.run_name = self._models[0][0] if self._models else "baseline"
        self.ckpt = self._models[0][2] if self._models else CKPT
        self.settings = load_settings()
        self.conf_thr = float(self.settings.get("conf_thr", DEFAULT_CONF_THR))
        self._img_box = None          # 当前图片的识别框（原图坐标）
        self._last_pred = None        # (类别, 置信度)，改阈值时用来重画框
        self._batch_low = 0           # 本次批量里低于阈值的张数
        self._batch_rows = []         # 本次批量的逐张结果，供导出 CSV

        self.setWindowTitle("生活垃圾分类识别系统 · 毕业设计演示")
        self.resize(1180, 780)
        self.setStyleSheet(QSS)
        self._build_ui()
        self._load_model()

    # ---------- UI ----------
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(22, 18, 22, 14)
        outer.setSpacing(14)

        # 顶部标题
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        t = QLabel("生活垃圾分类识别系统")
        t.setObjectName("Title")
        s = QLabel("基于 YOLO26n-cls 的城市生活垃圾分类识别 · 桂林电子科技大学 本科毕业设计")
        s.setObjectName("Subtitle")
        titles.addWidget(t)
        titles.addWidget(s)
        header.addLayout(titles)
        header.addStretch(1)

        # 模型下拉框：切换实验权重，三个识别页与"实验数据"页同步换模型
        self.combo_model = QComboBox()
        self.combo_model.setObjectName("ModelPicker")
        self.combo_model.setToolTip("选择要加载的实验权重")
        for name, label, path in self._models:
            self.combo_model.addItem(label, (name, path))
        self.combo_model.setCurrentIndex(0)
        self.combo_model.currentIndexChanged.connect(self.on_model_selected)
        header.addWidget(self.combo_model, 0, Qt.AlignTop)

        # 全局置信度阈值：单张、批量两页共用
        self.spin_thr = QDoubleSpinBox()
        self.spin_thr.setRange(0.05, 0.95)
        self.spin_thr.setSingleStep(0.05)
        self.spin_thr.setDecimals(2)
        self.spin_thr.setValue(self.conf_thr)
        self.spin_thr.setFixedWidth(78)
        self.spin_thr.setToolTip("低于该值的识别结果视为低置信：画灰色虚线框并提示人工复核")
        self.spin_thr.valueChanged.connect(self.on_threshold_changed)
        header.addWidget(self._label("置信度阈值", "SmallHint"), 0, Qt.AlignVCenter)
        header.addWidget(self.spin_thr, 0, Qt.AlignVCenter)

        self.pill = QLabel("模型加载中…")
        self.pill.setObjectName("Pill")
        header.addWidget(self.pill, 0, Qt.AlignTop)
        outer.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_predict_tab(), "单张识别")
        self.tabs.addTab(self._build_batch_tab(), "批量识别")
        self.tabs.addTab(self._build_report_tab(), "实验数据")
        self.tabs.addTab(self._build_compare_tab(), "E1 / E2 对比")
        outer.addWidget(self.tabs, 1)

        # 状态栏
        self.status = QLabel("就绪")
        self.status.setObjectName("SmallHint")
        outer.addWidget(self.status)

    def _build_predict_tab(self):
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(14)

        # ----- 左：图片 -----
        left = QFrame()
        left.setObjectName("Card")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(16, 16, 16, 16)
        lv.setSpacing(10)

        self.preview = PreviewLabel()
        self.preview.file_dropped.connect(self.set_image)
        lv.addWidget(self.preview, 1)

        row = QHBoxLayout()
        self.btn_open = QPushButton("选择图片")
        self.btn_open.setObjectName("Primary")
        self.btn_open.clicked.connect(self.open_dialog)
        self.btn_open.setEnabled(False)
        row.addWidget(self.btn_open)

        self.btn_run = QPushButton("开始识别")
        self.btn_run.setObjectName("Primary")
        self.btn_run.setToolTip("选好图片后点击，才会真正跑推理")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.on_run_clicked)
        row.addWidget(self.btn_run)

        self.combo_sample = QComboBox()
        self.combo_sample.setObjectName("Ghost")
        self.combo_sample.addItem("示例图片…")
        if os.path.isdir(SAMPLES_DIR):
            for name in sorted(os.listdir(SAMPLES_DIR)):
                self.combo_sample.addItem(name)
        self.combo_sample.currentIndexChanged.connect(self.on_sample_selected)
        self.combo_sample.setStyleSheet(
            "QComboBox{background:#fff;border:1px solid #DCE3EC;border-radius:8px;padding:8px 10px;font-size:13px;}")
        row.addWidget(self.combo_sample, 1)
        lv.addLayout(row)
        lay.addWidget(left, 5)

        # ----- 右：结果 -----
        right = QFrame()
        right.setObjectName("Card")
        rv = QVBoxLayout(right)
        rv.setContentsMargins(18, 16, 18, 16)
        rv.setSpacing(12)

        verdict = QHBoxLayout()
        vleft = QVBoxLayout()
        vleft.setSpacing(2)
        vleft.addWidget(self._label("识别结果", "SmallHint"))
        self.lbl_class = QLabel("—")
        self.lbl_class.setObjectName("BigClass")
        self.lbl_en = QLabel("等待输入图片")
        self.lbl_en.setObjectName("SmallHint")
        vleft.addWidget(self.lbl_class)
        vleft.addWidget(self.lbl_en)
        verdict.addLayout(vleft)
        verdict.addStretch(1)
        vright = QVBoxLayout()
        vright.setSpacing(2)
        cap = self._label("置信度", "SmallHint")
        cap.setAlignment(Qt.AlignRight)
        self.lbl_conf = QLabel("—")
        self.lbl_conf.setObjectName("BigConf")
        self.lbl_conf.setAlignment(Qt.AlignRight)
        vright.addWidget(cap)
        vright.addWidget(self.lbl_conf)
        verdict.addLayout(vright)
        rv.addLayout(verdict)

        rv.addWidget(self._hline())
        rv.addWidget(self._label("四类概率分布", "SectionTitle"))
        self.rows = {}
        for key in CLASS_ORDER:
            row = ProbRow(key)
            self.rows[key] = row
            rv.addWidget(row)

        rv.addWidget(self._hline())
        self.warn = QLabel("")
        self.warn.setObjectName("WarnBox")
        self.warn.setWordWrap(True)
        self.warn.hide()
        rv.addWidget(self.warn)

        rv.addWidget(self._label("投放指引", "SectionTitle"))
        self.tip = QLabel("识别完成后，这里会显示该类别的投放方式。")
        self.tip.setObjectName("TipBox")
        self.tip.setWordWrap(True)
        self.tip.setMinimumHeight(96)
        self.tip.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        rv.addWidget(self.tip)
        rv.addStretch(1)

        lay.addWidget(right, 6)
        return page

    def _build_batch_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(12)

        bar = QFrame()
        bar.setObjectName("Card")
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(16, 12, 16, 12)
        bh.setSpacing(10)

        self.btn_folder = QPushButton("选择文件夹")
        self.btn_folder.setObjectName("Primary")
        self.btn_folder.clicked.connect(self.choose_folder)
        bh.addWidget(self.btn_folder)

        self.lbl_folder = QLabel("未选择文件夹（若含 hazardous/kitchen/other/recyclable 子目录，会自动统计准确率）")
        self.lbl_folder.setObjectName("SmallHint")
        bh.addWidget(self.lbl_folder, 1)

        bh.addWidget(self._label("最多处理", "SmallHint"))
        self.spin_limit = QSpinBox()
        self.spin_limit.setRange(1, 5000)
        self.spin_limit.setValue(200)
        self.spin_limit.setSingleStep(50)
        bh.addWidget(self.spin_limit)
        bh.addWidget(self._label("张", "SmallHint"))

        self.btn_batch = QPushButton("开始识别")
        self.btn_batch.setObjectName("Primary")
        self.btn_batch.setEnabled(False)
        self.btn_batch.clicked.connect(self.start_batch)
        bh.addWidget(self.btn_batch)

        self.btn_batch_stop = QPushButton("停止")
        self.btn_batch_stop.setObjectName("Ghost")
        self.btn_batch_stop.setEnabled(False)
        self.btn_batch_stop.clicked.connect(self.stop_batch)
        bh.addWidget(self.btn_batch_stop)

        self.btn_export = QPushButton("导出 CSV")
        self.btn_export.setObjectName("Ghost")
        self.btn_export.setEnabled(False)
        self.btn_export.setToolTip("把本次批量识别的逐张结果存成 CSV，可直接用 Excel 打开")
        self.btn_export.clicked.connect(self.export_batch_csv)
        bh.addWidget(self.btn_export)

        lay.addWidget(bar)

        note = QLabel(
            "说明：① 选好文件夹后点「开始识别」才会跑推理，可随时「停止」；"
            "② 文件夹下有 hazardous / kitchen / other / recyclable 子目录时，"
            "按子目录名当真值自动算准确率，直接指向 classification_clean\\test 即可复现论文数字；"
            "③ 「最多处理」默认 200 张，只用于现场快速演示，要全量就把上限调大；"
            "④ 置信度低于顶部阈值（默认 60%）的行会标「待复核」，建议人工抽检；"
            "⑤ 跑完点「导出 CSV」存逐张结果（UTF-8 BOM 编码，Excel 打开不乱码）。")
        note.setObjectName("SmallHint")
        note.setWordWrap(True)
        lay.addWidget(note)

        table_frame = QFrame()
        table_frame.setObjectName("Card")
        tv = QVBoxLayout(table_frame)
        tv.setContentsMargins(16, 14, 16, 14)
        tv.setSpacing(8)
        self.lbl_batch_progress = self._label("等待开始", "SectionTitle")
        tv.addWidget(self.lbl_batch_progress)

        self.batch_table = QTableWidget(0, 6)
        self.batch_table.setHorizontalHeaderLabels(
            ["文件", "预测类别", "置信度", "真值", "结果", "耗时"])
        self.batch_table.verticalHeader().setVisible(False)
        self.batch_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.batch_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        tv.addWidget(self.batch_table, 1)
        lay.addWidget(table_frame, 1)

        self.lbl_batch_summary = QLabel("汇总：选择文件夹后开始。")
        self.lbl_batch_summary.setObjectName("TipBox")
        self.lbl_batch_summary.setWordWrap(True)
        lay.addWidget(self.lbl_batch_summary)
        return page

    def _build_report_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(14)

        cards = QHBoxLayout()
        cards.setSpacing(14)
        self.metric_labels = {}
        for key, name in (("acc", "整体准确率 accuracy"), ("f1", "宏平均 F1 macro-F1"),
                          ("minrec", "最差类别召回")):
            card = QFrame()
            card.setObjectName("SubCard")
            v = QVBoxLayout(card)
            v.setContentsMargins(16, 14, 16, 14)
            v.setSpacing(4)
            val = QLabel("—")
            val.setObjectName("MetricValue")
            nm = self._label(name, "MetricName")
            v.addWidget(val)
            v.addWidget(nm)
            self.metric_labels[key] = val
            cards.addWidget(card, 1)
        lay.addLayout(cards)

        table_frame = QFrame()
        table_frame.setObjectName("Card")
        tv = QVBoxLayout(table_frame)
        tv.setContentsMargins(16, 14, 16, 14)
        tv.setSpacing(8)
        self.report_title = self._label("test 集逐类评估（5,135 张）", "SectionTitle")
        tv.addWidget(self.report_title)
        self.table = QTableWidget(4, 7)
        self.table.setHorizontalHeaderLabels(
            ["类别", "样本数", "召回率", "精确率", "F1", "漏检", "误报"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setFixedHeight(190)
        tv.addWidget(self.table)

        note = QLabel("对比基线：若全部判为「可回收物」，accuracy 可达 0.738，但 macro-F1 仅 0.212。\n"
                      "因此本系统以 macro-F1 与少类召回为主要评价指标，而不是只看整体准确率。")
        note.setObjectName("SmallHint")
        note.setWordWrap(True)
        tv.addWidget(note)
        lay.addWidget(table_frame)

        imgs = QHBoxLayout()
        imgs.setSpacing(14)
        self.report_pics = {}
        for key, title in (("cm", "归一化混淆矩阵（列=真实，行=预测）"), ("curve", "训练曲线（50 轮）")):
            box = QFrame()
            box.setObjectName("Card")
            bv = QVBoxLayout(box)
            bv.setContentsMargins(12, 12, 12, 12)
            bv.setSpacing(6)
            ttl = self._label(title, "SectionTitle")
            bv.addWidget(ttl)
            pic = QLabel()
            pic.setAlignment(Qt.AlignCenter)
            pic.setMinimumHeight(300)
            bv.addWidget(pic, 1)
            imgs.addWidget(box, 1)
            self.report_pics[key] = (pic, ttl)
        lay.addLayout(imgs)

        self._load_report(self.run_name)
        return page

    def _build_compare_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(12)

        head = QLabel(
            "E1 基线（无类别加权） vs E2 类别加权（cls_pw=1.0）\n"
            "两次训练用同一份 classification_clean、同样 50 轮与同一套超参，唯一变量是类别权重；"
            "下表均为 test 集 5,135 张的评估结果。")
        head.setObjectName("SmallHint")
        head.setWordWrap(True)
        lay.addWidget(head)

        table_frame = QFrame()
        table_frame.setObjectName("Card")
        tv = QVBoxLayout(table_frame)
        tv.setContentsMargins(16, 14, 16, 14)
        tv.setSpacing(8)
        tv.addWidget(self._label("逐项对比（差值为 E2 − E1）", "SectionTitle"))
        self.cmp_table = QTableWidget(0, 4)
        self.cmp_table.setHorizontalHeaderLabels(["指标", "E1 基线", "E2 加权", "差值"])
        self.cmp_table.verticalHeader().setVisible(False)
        self.cmp_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.cmp_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cmp_table.setFixedHeight(380)
        tv.addWidget(self.cmp_table)
        lay.addWidget(table_frame)

        reason_frame = QFrame()
        reason_frame.setObjectName("Card")
        rv = QVBoxLayout(reason_frame)
        rv.setContentsMargins(16, 14, 16, 14)
        rv.setSpacing(8)
        rv.addWidget(self._label("差异出在哪、为什么", "SectionTitle"))
        self.cmp_reason = QLabel("")
        self.cmp_reason.setObjectName("TipBox")
        self.cmp_reason.setWordWrap(True)
        self.cmp_reason.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.cmp_reason)
        scroll.setMinimumHeight(150)
        rv.addWidget(scroll, 1)
        lay.addWidget(reason_frame, 1)

        self._load_compare()
        return page

    def _load_compare(self):
        """读 E1 / E2 的逐类评估 CSV，算差值与原因，供对比页展示。"""
        c1 = compute_report(os.path.join(PROJ_DIR, "class", "eval_baseline_test.csv"))
        c2 = compute_report(os.path.join(PROJ_DIR, "class", "eval_cls_pw1_test.csv"))
        if c1 is None or c2 is None:
            self.cmp_table.setRowCount(1)
            item = QTableWidgetItem("缺少 eval_baseline_test.csv 或 eval_cls_pw1_test.csv")
            self.cmp_table.setItem(0, 0, item)
            self.cmp_reason.setText("评估文件缺失，无法对比。")
            return

        def by_cls(rep, key):
            return next(r for r in rep["rows"] if r["class"] == key)

        metrics = [("整体准确率", c1["acc"] * 100, c2["acc"] * 100, "%")]
        metrics.append(("macro-F1", c1["macro_f1"] * 100, c2["macro_f1"] * 100, "%"))
        for key in CLASS_ORDER:
            r1, r2 = by_cls(c1, key), by_cls(c2, key)
            cn = CLASS_META[key]["cn"]
            metrics.append((f"{cn} · 召回", float(r1["recall"]) * 100, float(r2["recall"]) * 100, "%"))
            metrics.append((f"{cn} · 精确率", float(r1["precision"]) * 100, float(r2["precision"]) * 100, "%"))
            metrics.append((f"{cn} · F1", float(r1["f1"]) * 100, float(r2["f1"]) * 100, "%"))

        self.cmp_table.setRowCount(len(metrics))
        for i, (name, v1, v2, unit) in enumerate(metrics):
            d = v2 - v1
            cells = [name, f"{v1:.2f}{unit}", f"{v2:.2f}{unit}", f"{d:+.2f} pt"]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter if j else Qt.AlignVCenter | Qt.AlignLeft)
                if j == 3:
                    item.setForeground(QColor("#16A34A" if d > 0 else ("#D93025" if d < 0 else "#6B7280")))
                if j == 0:
                    font = QFont("Microsoft YaHei UI", 9)
                    font.setBold(i < 2)
                    item.setFont(font)
                self.cmp_table.setItem(i, j, item)

        acc_d = (c2["acc"] - c1["acc"]) * 100
        f1_d = (c2["macro_f1"] - c1["macro_f1"]) * 100
        hz1, hz2 = by_cls(c1, "hazardous"), by_cls(c2, "hazardous")
        ot1, ot2 = by_cls(c1, "other"), by_cls(c2, "other")
        rc1, rc2 = by_cls(c1, "recyclable"), by_cls(c2, "recyclable")
        reason = (
            f"结论先说：E2 更差 —— 准确率 {acc_d:+.2f} pt、macro-F1 {f1_d:+.2f} pt，"
            f"负结果，不值得作为最终模型。\n\n"
            f"1. 类别加权只改变“错哪一类更贵”，不改变数据。训练集里 recyclable 占 73.8%，"
            f"给少类加权重后，模型把判决边界往大类方向推，宁可把可回收物判成小类，也不愿漏掉小类。\n\n"
            f"2. 少数类的收益很小：有害垃圾召回 {(float(hz2['recall'])-float(hz1['recall']))*100:+.2f} pt、"
            f"其他垃圾召回 {(float(ot2['recall'])-float(ot1['recall']))*100:+.2f} pt；"
            f"而大类被牺牲：可回收物召回 {(float(rc2['recall'])-float(rc1['recall']))*100:+.2f} pt。\n\n"
            f"3. 代价主要落在精确率上：其他垃圾精确率 {(float(ot1['precision'])*100):.1f}% → "
            f"{(float(ot2['precision'])*100):.1f}%，误报 {ot1['false_alarm']} → {ot2['false_alarm']} 张，"
            f"说明模型把大量可回收物“抢”进了其他垃圾，这些多出来的预测大多是错的。\n\n"
            f"4. 真正的病根没有被加权碰到：other → recyclable 的误判只从 62 张降到 57 张。"
            f"问题在于“其他垃圾 vs 可回收物”的语义边界本身模糊（纸巾 vs 纸盒、陶瓷 vs 玻璃、"
            f"塑料袋 vs 塑料瓶），而不是类别频率不平衡。\n\n"
            f"5. 所以 E3 的“重采样”本质还是改频率，预期同样不划算；后续应换判据："
            f"按类设不同阈值、把 other / recyclable 拆成二阶段细分，或引入拒识。")
        self.cmp_reason.setText(reason)

    @staticmethod
    def _label(text, obj):
        lb = QLabel(text)
        lb.setObjectName(obj)
        return lb

    @staticmethod
    def _hline():
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color:#EDF1F6;background:#EDF1F6;max-height:1px;border:none;")
        return line

    # ---------- 模型 ----------
    def _load_model(self, ckpt=None, run_name=None):
        self.ckpt = ckpt or self.ckpt
        self.run_name = run_name or self.run_name
        if not os.path.exists(self.ckpt):
            self.pill.setText("未找到模型")
            self.status.setText(f"缺少权重文件：{self.ckpt}")
            return
        if self.snapshot_path:  # 截图模式：同步加载
            try:
                from ultralytics import YOLO
                self.model = YOLO(self.ckpt)
                self.on_model_loaded(self.model)
            except Exception as exc:  # noqa: BLE001
                self.pill.setText("模型加载失败")
                self.status.setText(str(exc))
            return
        self.load_thread = ModelLoadThread(self.ckpt, self)
        self.load_thread.loaded.connect(self.on_model_loaded)
        self.load_thread.failed.connect(self.on_model_failed)
        self.load_thread.start()

    def on_model_selected(self, idx):
        """下拉框切换：加载新权重，识别页与实验数据页一起换。"""
        if idx < 0:
            return
        data = self.combo_model.itemData(idx)
        if not data:
            return
        run, ckpt = data
        if ckpt == self.ckpt and self.model is not None:
            return
        self.pill.setText("切换模型中…")
        self.status.setText(f"正在加载 {run} 的权重，请稍候…")
        for b in ("btn_open", "btn_batch", "btn_run"):
            if hasattr(self, b):
                getattr(self, b).setEnabled(False)
        self._load_model(ckpt, run)

    def on_model_loaded(self, model):
        self.model = model
        label = next((l for n, l, p in self._models if n == self.run_name), self.run_name)
        self.pill.setText(f"模型已就绪 · {label}")
        self.btn_open.setEnabled(True)
        if getattr(self, "current_path", None):
            self.btn_run.setEnabled(True)
        if hasattr(self, "btn_batch") and getattr(self, "batch_folder", None):
            self.btn_batch.setEnabled(True)
        rel = os.path.relpath(self.ckpt, PROJ_DIR)
        self.status.setText(f"权重：{rel}　|　设备：{'CUDA' if self._has_cuda() else 'CPU'}")
        if hasattr(self, "report_title"):
            self._load_report(self.run_name)
        if self.snapshot_path:
            self.set_image(self.snapshot_path)

    def on_model_failed(self, msg):
        self.pill.setText("模型加载失败")
        self.status.setText(msg[:120])
        QMessageBox.critical(self, "模型加载失败", msg)

    @staticmethod
    def _has_cuda():
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            return False

    # ---------- 交互 ----------
    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择待识别图片", SAMPLES_DIR,
            "图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)")
        if path:
            self.set_image(path)

    def on_sample_selected(self, idx):
        if idx <= 0:
            return
        path = os.path.join(SAMPLES_DIR, self.combo_sample.itemText(idx))
        self.combo_sample.setCurrentIndex(0)
        self.set_image(path)

    def set_image(self, path):
        if not self.preview.set_image(path):
            return
        self.current_path = path
        self._reset_result()
        self._img_box = detect_box(imread_bgr(path))   # 识别框：原图坐标，点击识别后才画
        if self.snapshot_path:
            self._predict_now(path)
            return
        self.status.setText(f"已选择：{os.path.basename(path)}　点击「开始识别」运行模型")
        self.btn_run.setEnabled(self.model is not None)

    def on_run_clicked(self):
        """只有点按钮才推理，避免选图即跑。"""
        if self.model is None or not self.current_path:
            return
        self.btn_run.setEnabled(False)
        self._reset_result()
        self.status.setText("正在识别…")
        if self.snapshot_path:
            self._predict_now(self.current_path)
            return
        self.worker = PredictThread(self.model, self.current_path, self)
        self.worker.done.connect(self.on_predicted)
        self.worker.failed.connect(self.on_predict_failed)
        self.worker.start()

    def _predict_now(self, path):
        st = time.perf_counter()
        r = self.model.predict(path, imgsz=224, verbose=False)[0]
        probs = [float(x) for x in r.probs.data.cpu().numpy()]
        self.on_predicted({"probs": probs, "names": dict(self.model.names),
                           "ms": (time.perf_counter() - st) * 1000})

    def _reset_result(self):
        self._last_pred = None
        self.lbl_class.setText("—")
        self.lbl_class.setStyleSheet("")
        self.lbl_en.setText("点击「开始识别」运行模型")
        self.lbl_conf.setText("—")
        for row in self.rows.values():
            row.set_value(0.0, False)
        self.warn.hide()
        self.tip.setText("识别完成后，这里会显示该类别的投放方式。")
        if hasattr(self, "preview"):
            self.preview.set_box(None)

    def on_predicted(self, data):
        ranked = rank_probs(data["probs"], data["names"])
        best_key, best_p = ranked[0]
        second_key = ranked[1][0]

        meta = CLASS_META[best_key]
        self.lbl_class.setText(meta["cn"])
        self.lbl_class.setStyleSheet(f"color:{meta['color']};")
        self.lbl_en.setText(f"{best_key}　·　推理 {data['ms']:.0f} ms")
        self.lbl_conf.setText(f"{best_p * 100:.1f}%")
        for key, prob in ranked:
            self.rows[key].set_value(prob, key == best_key)
        self.tip.setText(meta["tip"])
        low = best_p < self.conf_thr
        self._last_pred = (best_key, best_p)
        self.preview.set_box(getattr(self, "_img_box", None),
                             "#9CA3AF" if low else meta["color"],
                             f"{'待复核 · ' if low else ''}{meta['cn']} {best_p * 100:.0f}%",
                             low=low)
        self.btn_open.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.status.setText(f"已识别：{meta['cn']}（{best_p * 100:.1f}%）　|　{os.path.basename(self.current_path)}")
        self._refresh_verdict()

    def _refresh_verdict(self):
        if self.model is None or not self.rows["hazardous"].value and not self.rows["recyclable"].value:
            return
        vals = {k: r.value for k, r in self.rows.items()}
        if max(vals.values()) == 0:
            return
        best_key = max(vals, key=vals.get)
        best_p = vals[best_key]
        second_key = sorted(vals, key=lambda k: -vals[k])[1]
        gap = best_p - vals[second_key]

        msgs = []
        thr = self.conf_thr
        if best_p < thr:
            msgs.append(f"置信度 {best_p * 100:.1f}% 低于阈值 {thr * 100:.0f}%，"
                        f"建议人工复核后再投放。")
        if gap < 0.15:
            msgs.append(f"与「{CLASS_META[second_key]['cn']}」的差距仅 {gap * 100:.1f}%，"
                        f"这两类在实际场景中容易混淆。")
        if best_key == "recyclable" and vals["other"] > 0.20:
            msgs.append(f"注意：有 {vals['other'] * 100:.1f}% 概率属于「其他垃圾」，"
                        f"若物品为餐巾纸/陶瓷/一次性餐具，请改投其他垃圾。")
        if best_key == "hazardous" and vals["recyclable"] > 0.30:
            msgs.append(f"注意：有 {vals['recyclable'] * 100:.1f}% 概率被判为可回收物。"
                        f"电池、药品等仍应按有害垃圾处理，切勿投错。")

        if msgs:
            self.warn.setText("\n".join(msgs))
            self.warn.show()
        else:
            self.warn.hide()

    def on_predict_failed(self, msg):
        self.btn_open.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.status.setText("识别失败：" + msg[:80])

    # ---------- 批量识别 ----------
    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择待识别图片文件夹", SAMPLES_DIR)
        if not folder:
            return
        self.batch_folder = folder
        n = len(list_images(folder))
        self.lbl_folder.setText(f"{folder}　（共 {n} 张图片）")
        self.status.setText(f"已选择文件夹：{folder}（{n} 张）")
        if self.model is not None:
            self.btn_batch.setEnabled(True)

    def start_batch(self):
        if self.model is None or not getattr(self, "batch_folder", None):
            return
        self.batch_table.setRowCount(0)
        self._batch_low = 0
        self._batch_rows = []
        self.btn_export.setEnabled(False)
        self.btn_batch.setEnabled(False)
        self.btn_folder.setEnabled(False)
        self.btn_batch_stop.setEnabled(True)
        self.lbl_batch_progress.setText("正在识别…")
        self.lbl_batch_summary.setText("识别中，请稍候…")
        self.status.setText(f"批量识别：{self.batch_folder}")
        self.batch_thread = BatchThread(self.model, self.batch_folder,
                                        self.spin_limit.value(), self)
        self.batch_thread.row.connect(self.on_batch_row)
        self.batch_thread.finished_ok.connect(self.on_batch_done)
        self.batch_thread.failed.connect(self.on_batch_failed)
        self.batch_thread.start()

    def stop_batch(self):
        if getattr(self, "batch_thread", None):
            self.batch_thread.stop()
            self.btn_batch_stop.setEnabled(False)
            self.lbl_batch_progress.setText("正在停止…")

    def on_threshold_changed(self, v):
        """阈值改动后立即生效：存盘、按新阈值重画当前结果。"""
        self.conf_thr = round(float(v), 2)
        self.settings["conf_thr"] = self.conf_thr
        save_settings(self.settings)
        if self._last_pred:
            key, conf = self._last_pred
            meta = CLASS_META[key]
            low = conf < self.conf_thr
            self.preview.set_box(getattr(self, "_img_box", None),
                                 "#9CA3AF" if low else meta["color"],
                                 f"{'待复核 · ' if low else ''}{meta['cn']} {conf * 100:.0f}%",
                                 low=low)
        self._refresh_verdict()

    def on_batch_row(self, r):
        row = self.batch_table.rowCount()
        self.batch_table.insertRow(row)
        pred = CLASS_META[r["pred"]]
        truth = CLASS_META[r["truth"]]["cn"] if r["truth"] else "—"
        result = "—" if r["hit"] is None else ("✓ 正确" if r["hit"] else "✗ 错误")
        low = r["conf"] < self.conf_thr
        if low:
            self._batch_low += 1
        self._batch_rows.append(dict(r))
        texts = [r["name"], pred["cn"], f"{r['conf'] * 100:.1f}%" + (" 待复核" if low else ""),
                 truth, result, f"{r['ms']:.0f} ms"]
        for j, t in enumerate(texts):
            item = QTableWidgetItem(str(t))
            item.setTextAlignment(Qt.AlignCenter)
            if j == 1:
                item.setForeground(QColor(pred["color"]))
            if j == 2 and low:
                item.setForeground(QColor("#B45309"))   # 低置信：橙棕色，一眼能扫出来
            if j == 4 and r["hit"] is not None:
                item.setForeground(QColor("#16A34A" if r["hit"] else "#D93025"))
            self.batch_table.setItem(row, j, item)
        pct = (r["idx"] / max(1, r["total"])) * 100
        self.lbl_batch_progress.setText(
            f"进度 {pct:.0f}%　（{r['idx']}/{r['total']}）　当前：{os.path.basename(r['name'])}")
        self.batch_table.scrollToBottom()

    def on_batch_done(self, s):
        self.btn_batch.setEnabled(True)
        self.btn_folder.setEnabled(True)
        self.btn_batch_stop.setEnabled(False)
        self.lbl_batch_progress.setText(f"完成　共 {s['total']} 张")
        parts = [f"共识别 {s['total']} 张，平均 {s['avg_ms']:.0f} ms/张"
                 f"（约 {1000 / max(1.0, s['avg_ms']):.0f} 张/秒）"]
        if s["with_truth"]:
            parts.append(f"有真值 {s['with_truth']} 张，判对 {s['correct']} 张，"
                         f"准确率 {s['acc'] * 100:.2f}%")
        dist = "　".join(f"{CLASS_META[k]['cn']} {v}" for k, v in s["dist"].items() if v)
        parts.append(f"预测分布：{dist}")
        if self._batch_low:
            parts.append(f"其中 {self._batch_low} 张低于置信度阈值 "
                         f"{self.conf_thr * 100:.0f}%（表中标「待复核」），建议人工抽检。")
        self.lbl_batch_summary.setText("\n".join(parts))
        self.status.setText(f"批量完成：{s['total']} 张")
        self.btn_export.setEnabled(bool(self._batch_rows))

    def export_batch_csv(self):
        """把本次批量结果导成 CSV（UTF-8 BOM，Excel 直接双击不乱码）。"""
        if not self._batch_rows:
            QMessageBox.information(self, "没有可导出的数据", "请先跑一次批量识别。")
            return
        default = os.path.join(BASE_DIR, f"批量识别结果_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        path, _ = QFileDialog.getSaveFileName(self, "导出批量识别结果", default, "CSV 文件 (*.csv)")
        if not path:
            return
        label = next((l for n, l, p in self._models if n == self.run_name), self.run_name)
        try:
            n = write_batch_csv(path, self._batch_rows, label,
                                os.path.relpath(self.ckpt, PROJ_DIR),
                                self.conf_thr, getattr(self, "batch_folder", ""))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.status.setText(f"已导出 {n} 行：{path}")
        QMessageBox.information(self, "导出完成", f"已保存 {n} 行到：\n{path}")

    def on_batch_failed(self, msg):
        self.btn_batch.setEnabled(True)
        self.btn_folder.setEnabled(True)
        self.btn_batch_stop.setEnabled(False)
        self.lbl_batch_progress.setText("识别失败")
        QMessageBox.critical(self, "批量识别失败", msg)

    # ---------- 实验数据 ----------
    def _load_report(self, run_name=None):
        """按当前模型所属实验目录加载指标表、混淆矩阵与训练曲线。"""
        run = run_name or getattr(self, "run_name", None) or "baseline"
        label = next((l for n, l, p in self._models if n == run), run)
        self.report_title.setText(f"test 集逐类评估（5,135 张） · {label}")

        rep = compute_report(os.path.join(PROJ_DIR, "class", f"eval_{run}_test.csv"))
        if rep is None:
            for key in self.metric_labels:
                self.metric_labels[key].setText("—")
            self.table.clearContents()
        else:
            rows, acc, macro_f1, worst = rep["rows"], rep["acc"], rep["macro_f1"], rep["worst"]
            self.metric_labels["acc"].setText(f"{acc * 100:.2f}%")
            self.metric_labels["f1"].setText(f"{macro_f1 * 100:.2f}%")
            self.metric_labels["minrec"].setText(
                f"{float(worst['recall']) * 100:.1f}%  {CLASS_META[worst['class']]['cn']}")

            for i, r in enumerate(sorted(rows, key=lambda x: CLASS_ORDER.index(x["class"]))):
                key = r["class"]
                texts = [CLASS_META[key]["cn"], r["n"], f"{float(r['recall']) * 100:.1f}%",
                         f"{float(r['precision']) * 100:.1f}%", f"{float(r['f1']) * 100:.1f}%",
                         r["missed"], r["false_alarm"]]
                for j, t in enumerate(texts):
                    item = QTableWidgetItem(str(t))
                    item.setTextAlignment(Qt.AlignCenter)
                    if j == 0:
                        item.setForeground(QColor(CLASS_META[key]["color"]))
                        font = QFont("Microsoft YaHei UI", 9)
                        font.setBold(True)
                        item.setFont(font)
                    self.table.setItem(i, j, item)

        run_dir = os.path.join(RUNS_DIR, run)
        for key, fname in (("cm", "confusion_matrix_normalized.png"), ("curve", "results.png")):
            pic, ttl = self.report_pics[key]
            path = os.path.join(run_dir, fname)
            ttl.setText("归一化混淆矩阵（列=真实，行=预测）" if key == "cm"
                       else f"训练曲线 · {label}")
            if os.path.exists(path):
                pic.setText("")
                pic.setPixmap(QPixmap(path).scaledToWidth(470, Qt.SmoothTransformation))
            else:
                pic.setPixmap(QPixmap())
                pic.setText("图片缺失")


def main():
    snapshot_out = None
    snapshot_img = None
    if "--snapshot" in sys.argv:
        i = sys.argv.index("--snapshot")
        snapshot_img = sys.argv[i + 1]
        snapshot_out = sys.argv[i + 2]

    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 9))
    win = MainWindow(snapshot_path=snapshot_img)
    win.show()

    if snapshot_out:
        def _grab():
            win.tabs.setCurrentIndex(0)
            app.processEvents()
            win.grab().save(snapshot_out)
            app.quit()
        QTimer.singleShot(1200, _grab)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
