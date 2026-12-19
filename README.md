# 钱币定位系统

本科《计算机视觉》第一次编程作业。程序读取本地图像，提取边缘、拟合圆形钱币，并保存边缘、定位可视化及圆心和半径。坐标使用原图像素，原点在左上角，`x` 向右，`y` 向下。

**项目亮点**　自实现 Canny 与霍夫圆跑通了从边缘到定位的完整流程，边缘细化、圆心投票和半径峰值都能用中间图核对。在报告的 36 张巴西钱币实拍图上，自实现定位的 F1 为 0.905，OpenCV 对照为 0.820。[实验报告表 2](report/coin-localization-report.pdf)

## 成果与复现范围

[实验报告 PDF](report/coin-localization-report.pdf) · [报告源码](report/coin-localization-report.tex) · [OpenCV 示例坐标](outputs/detections.json)

![OpenCV 实拍示例的六阶段定位结果](outputs/coins.png/overview.png)

仓库保留三张示例图及定位总览。下方 OpenCV 命令可重新生成各阶段的原尺寸图片。完整实验所需的主实验清单、合成测试集和诊断记录未随仓库发布，详见[实验说明](report/README.md)。

## 快速运行

在项目根目录使用 Python 3.13 和 uv。仓库自带示例图，可直接运行。

```powershell
uv sync --locked --python 3.13

# 自实现 Canny 和霍夫圆，附 OpenCV 参考结果
uv run --locked python explainable_pipeline.py .\data\coins.png --output .\outputs\custom-demo

# OpenCV 参考路径，批量运行自带的三张示例图
uv run --locked python coin_detection.py .\data --output .\outputs\opencv-demo

# 验证空白图、合成圆和无效参数
uv run --locked python -m unittest discover -s tests -v
```

两条路径都支持 PNG、JPG、JPEG 和 WebP。自实现入口接收单张图，OpenCV 入口还支持非递归目录输入。建议显式传入图片或目录，省略 OpenCV 入口的输入会重新生成示例及合成真值。

## 查看输出

| 路径 | 边缘与定位图 | 圆参数 |
| --- | --- | --- |
| 自实现 | `02_canny_internals.png` 含最终边缘，`03_hough_and_profile.png` 含圆心投票和两种方法的定位叠加 | `trace.json` 的 `hough.custom_circles` 中有 `x`、`y`、`r` 和得票 |
| OpenCV | 每图目录中的原尺寸 `04_canny.png` 和 `06_localization.png`，以及六阶段 `overview.png` | `detections.json` 的 `images[].circles` 中有编号和 `x`、`y`、`r` |

## 实现与参数

- [自实现](explainable_pipeline.py) 的 `canny_from_smoothed` 用 Sobel 梯度计算 L2 幅值，做四方向非极大值抑制、双阈值，并用 8 连通分量保留连到强边缘的弱边缘。`hough_circle_trace` 接收这批边缘及梯度，沿梯度正反方向按半径逐层投票，筛选圆心峰，再用峰附近的半径投票估计半径。Sobel 和连通分量使用 OpenCV 基础算子。
- [OpenCV 参考](coin_detection.py) 的 `detect_circles` 将平滑灰度图分别传给 `cv2.Canny` 和 `cv2.HoughCircles`。前者生成展示用边缘图，后者在内部提取用于定位的边缘。
- [默认配置](config.toml) 使用 5×5 高斯核、`sigma=1.2`、Canny 阈值 50/120、半径范围 12–37 px、最小圆心间距 32 px。Canny 阈值会影响自实现定位和 OpenCV 的展示用边缘图。`dp`、`param1`、`param2` 用于 OpenCV 霍夫圆。自实现的相对投票阈值默认为 0.25，命令行默认最多输出 30 个圆，可用 `--max-circles` 调整。两条路径都支持 `--config`。

## 验证与报告

复跑报告中的实拍实验前，在项目根目录运行下面的命令。它会从固定版本的上游来源下载原图和标注，校验后写入 `data/real/`，共约 440 MB。快速运行使用包内示例图，可直接开始。 [数据准备与来源](data/README.md#下载实拍数据)

```powershell
uv run --locked python download_datasets.py
```

- 默认配置下，自实现对干净和含噪合成图各检出 5 个圆，10 个圆均与[真值](data/synthetic_truth.json)一对一匹配。圆心和半径匹配容差均为 5 px，实测最大圆心误差为 1.41 px，最大半径误差为 1 px。实拍示例检出 24 个圆，此处仅统计数量。
- 默认半径范围对应示例图的像素尺度。密集、遮挡、复杂纹理和倾斜拍摄可能产生误检或漏检。自实现应使用正的 Canny 低阈值，设为 0 会使零响应背景参与弱边缘连接。
- [实验报告 PDF](report/coin-localization-report.pdf) · [LaTeX 源码](report/coin-localization-report.tex) · [编译与实验复现](report/README.md) · [数据来源与授权](data/README.md) · [代码维护约定](AGENTS.md)
