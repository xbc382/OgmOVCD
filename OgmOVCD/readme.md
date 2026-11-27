# OgmOVCD 代码说明

基于 SAM 3 候选对象与跨时相对象匹配的**免训练**开放词汇遥感变化检测。
输入双时相影像与文本提示词，输出二值变化图（也支持 SECOND 语义变化图）。
匹配、候选优化、结构校验均为纯 numpy 实现；只有 SAM 3 推理需要 torch 与 GPU。

---

 环境

| 项目 | 要求 |
|---|---|
| Python | ≥ 3.9 |
| 依赖 | numpy、scipy、opencv-python、scikit-image、Pillow、matplotlib；SAM 3 推理另需 torch + CUDA |
| SAM 3 | 源码在 `sam3/`（官方代码，未改动）；权重路径用 `--sam3-ckpt` 指定 |

sam3官方代码未放入，使用官方sam3代码和权重即可

仍有部分代码在整理中，将在整理之后公布


