# 基于深度学习的城市生活垃圾分类识别系统

本科毕业设计（桂林电子科技大学 计算机工程学院）。用 YOLO26n-cls 在四分类生活垃圾数据上做迁移学习，对比「基线」与「类别加权」两组 50 轮实验，并把模型封装成 PyQt5 桌面演示程序。

## 主要结果

测试集 5 135 张，四类（有害垃圾 / 厨余垃圾 / 其他垃圾 / 可回收物）。

| 实验 | 设置 | 准确率 | 宏平均 F1 | 说明 |
| --- | --- | --- | --- | --- |
| E1 基线 | `cls_pw=1.0`（等价无加权） | **96.28%** | **92.66%** | 收敛良好，主要错误是「其他垃圾 → 可回收物」 |
| E2 类别加权 | `cls_pw` 按类别频率反比加权 | 93.89% | 89.07% | 少数类召回略升，精确率大幅下降，整体变差 |

E2 是负结果：加权只改变决策代价、不改变特征可分性，可回收物的错误被拆散到其他三个类，总体与宏平均 F1 双降。论文第 5 章给出了完整归因。

基线逐类表现（E1）：

| 类别 | 样本数 | 召回率 | 精确率 | F1 |
| --- | --- | --- | --- | --- |
| 有害垃圾 | 314 | 89.81% | 93.07% | 91.41% |
| 厨余垃圾 | 648 | 95.06% | 96.10% | 95.58% |
| 其他垃圾 | 380 | 80.79% | 91.64% | 85.87% |
| 可回收物 | 3 793 | 98.58% | 96.97% | 97.76% |

对照「全判为可回收物」的偷懒基线：准确率 73.8%、宏平均 F1 仅 0.212，说明准确率单指标会严重高估模型能力。

## 数据集

天池平台生活垃圾分类图像数据集，ImageFolder 结构，共 38 437 张（训练 24 039 / 验证 9 263 / 测试 5 135），类别比例约 12.1 : 1。类别索引按目录名字母序：0 hazardous、1 kitchen、2 other、3 recyclable。

数据核查结论：0 张损坏、0 组重复、0 组跨划分泄漏；747 张格式异常图像（RGBA 723、EXIF 方向 14、MPO 6、CMYK 2、GIF 2）需重编码，其中 723 张透明底电商图按 alpha 合成纯白背景。

原始图像与预处理后的图像目录体积约 1.37 GB，**未纳入本仓库**，需要自行从天池下载后按 `class/preprocess_dataset.py` 处理。

## 环境

- Python 3.11.5，PyTorch 2.14.1 + CUDA 12.6，Ultralytics 8.4.215
- PyQt5 5.15.11、OpenCV 5.0.0、Pillow 13.0.0
- 硬件：i7-12700H / 16 GB / RTX 3060 Laptop 6 GB
- 训练配置：输入 224×224、batch 64、50 轮、`workers=0`（Windows 下多进程加载会在验证阶段死锁）、AMP 开启

## 目录结构

```
README.md
毕业论文-城市生活垃圾分类识别系统.docx   论文正文
毕业论文-预览.pdf                       导出预览（便于快速查看排版）
开题报告-城市生活垃圾分类识别系统.docx
论文封面-已填题目.docx
demo/                                    PyQt5 演示程序
  app.py                                 单文件程序，四个页签
  README.md                              使用说明与已知问题
  启动演示.bat                            双击启动
  samples/                               12 张示例图（每类 3 张）
class/                                  实验脚本、核查报告与评估结果
  preprocess_dataset.py                  数据核查与清洗
  预处理报告.md
  尺寸分布统计.csv / .json
  clean_manifest.csv                     37 690 张图的清单
  eval_per_class.py                      逐类指标计算
  eval_baseline_test.csv / .md           E1 测试集逐类指标
  eval_cls_pw1_test.csv / .md            E2 测试集逐类指标
  run_experiments.ps1 等                 训练编排脚本（含断点续跑）
  实验记录.md                             全部实验数值与踩坑记录
  数据集评估与毕设方案.md                  选题与实验设计
weights/                                 两组对照实验的最优权重（各 3.06 MB）
  baseline_best.pt                       E1 基线，测试准确率 96.28%
  cls_pw1_best.pt                        E2 类别加权，测试准确率 93.89%
results/
  baseline/                              E1：args.yaml、results.csv、results.png、混淆矩阵
  cls_pw1/                               E2：同上
```

## 复现步骤

1. 从天池下载数据集，解压到 `class/classification`（train / val / test × 四类）。
2. 安装依赖：`pip install ultralytics pyqt5 opencv-python`（建议 Python 3.11 + CUDA 版 PyTorch）。
3. 数据核查与清洗：`python class/preprocess_dataset.py`，输出 `class/classification_clean`。
4. 训练基线：在 `ultralytics-main` 目录执行

   ```
   yolo classify train model=yolo26n-cls.pt data=<数据目录> epochs=50 imgsz=224 batch=64 workers=0 project=runs name=baseline
   ```

5. 类别加权对照：同上，追加 `cls_pw=<按类别频率反比设置的权重>`，`name=cls_pw1`。
6. 逐类评估：`python class/eval_per_class.py --weights runs/baseline/weights/best.pt`。
7. 运行演示程序：把 `weights/baseline_best.pt` 复制到 `ultralytics-main/runs/baseline/weights/best.pt`、`weights/cls_pw1_best.pt` 复制到 `ultralytics-main/runs/cls_pw1/weights/best.pt`，再双击 `demo/启动演示.bat`（程序扫描 `runs/*/weights/best.pt` 生成模型下拉框，所以目录名必须保持 `baseline`、`cls_pw1`）。

不训练也能直接验证：仓库已带两组权重，只做步骤 2、7 即可跑起演示程序，识别结果与论文第 7 章一致。

本仓库已附带两组实验的 `results.csv`、训练曲线与混淆矩阵（见 `results/`），可直接对照论文第 4、5 章的数值。

## 演示程序

四个页签：单张识别、批量识别（CSV 导出）、实验数据、E1/E2 对比。支持模型下拉切换、全局置信度阈值（0.05–0.95，持久化到 `settings.json`）、低置信度标记「待复核」。

注意两个必记的坑：`import torch` 必须在 `import PyQt5` 之前，否则报 `OSError WinError 1114 (c10.dll)`；`best.pt` 首次加载约 7–8 秒，必须放后台线程，否则窗口假死。

## 说明

- 本仓库不含数据集（原始与清洗后的图像共 1.37 GB），但**包含两组对照实验的最优权重** `weights/*.pt`，可直接跑演示程序复现论文中的识别效果。
- 训练框架为 Ultralytics（AGPL-3.0），本仓库仅调用其 API，未修改或再分发其源码。
- 论文中的插图（图 3-1、图 6-1）由脚本绘制，混淆矩阵与训练曲线来自 `runs/` 下的实际产物。