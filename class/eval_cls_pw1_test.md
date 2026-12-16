# 逐类评估：E:\桌面\毕设\ultralytics-main\runs\cls_pw1\weights\best.pt

- 数据：`E:\桌面\毕设\class\classification_clean\test`（5135 张）
- 整体 accuracy = **0.9389**，macro-F1 = **0.8907**
- 推理速度：54 张/秒（95.2s / 5135 张）

| 类别 | 样本 | 召回率 | 精确率 | F1 | 漏检 | 误报 |
|---|---|---|---|---|---|---|
| hazardous | 314 | 0.908 | 0.874 | 0.891 | 29 | 41 |
| kitchen | 648 | 0.952 | 0.898 | 0.924 | 31 | 70 |
| other | 380 | 0.813 | 0.761 | 0.786 | 71 | 97 |
| recyclable | 3793 | 0.952 | 0.971 | 0.962 | 183 | 106 |

**混淆矩阵（行=真实，列=预测）**

| 真实＼预测 | hazardous | kitchen | other | recyclable |
|---|---|---|---|---|
| **hazardous** | 285 | 1 | 3 | 25 |
| **kitchen** | 1 | 617 | 6 | 24 |
| **other** | 1 | 13 | 309 | 57 |
| **recyclable** | 39 | 56 | 88 | 3610 |
