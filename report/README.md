# 钱币定位实验报告

最终报告为四页 [coin-localization-report.pdf](coin-localization-report.pdf)，可编辑源文件为 [coin-localization-report.tex](coin-localization-report.tex)，插图存放在 [figures/](figures/)。

## 编译

使用带 CTeX 和 Fandol 字体的 TeX Live，工作目录切换到本目录。文献使用 LaTeX 内置的参考文献环境，无需 BibTeX、联网或重新运行实验。

~~~powershell
xelatex -halt-on-error -interaction=nonstopmode -file-line-error coin-localization-report.tex
xelatex -halt-on-error -interaction=nonstopmode -file-line-error coin-localization-report.tex
~~~

分发源码时保留本目录的相对结构。第三方数据版本及许可见 [data/README.md](../data/README.md)。

## 最新版实验

从仓库根目录先运行 `uv run --locked python download_datasets.py`，将实拍原图和标注下载到 `data/real/`。重跑对照实验还需要保留 [214 张图的主实验清单](../outputs/full-experiment/test_manifest.json) 和 `outputs/full-experiment/generated/test/` 下的 48 张合成测试图。 [数据下载说明](../data/README.md#下载实拍数据)

~~~powershell
uv run --locked python report/compare_methods.py
~~~

对照结果写入 `outputs/report-revision/benchmark/`。重新生成配图时，准备下节所列的原实验配置、诊断及算法快照，再运行 `uv run --locked python report/make_figures.py`。

- 表 1 读取 `canny_by_dataset.csv` 和 `canny_by_noise.csv`。独立提边统一使用 L2 梯度幅值和 50/120 阈值。只在保有完整目标轮廓的合成高斯噪声序列上评价轮廓精确率与覆盖率。
- 表 2 读取 `circles_by_reference.csv`。无圆标注实拍的 4 图组中位数由 `per_image.json` 中对应的逐图耗时计算。两法从同一平滑灰度图计时，自实现先执行自研 Canny，OpenCV 由 `HoughCircles` 内部提边。新跑的 428 组圆坐标和匹配计数均与原实验一致。
- 表 3 沿用原独立开发集扫描，数据见下节。图 1–3 沿用原实拍案例，图 4 为五类代表样本，图 5 沿用原合成诊断图。EuroCoinRecognition 缩略图裁自 `IMG_18.jpg`（左，单币）和 `IMG_26.jpg`（右，多币）。Eurocoin Vision 选 `gp2__3.jpeg`，Commons 选 `ukrainian-coin-pile.jpg`，合成图选 `noise_1_0.png`、`noise_1_3.png`。图像授权和出处见 [数据说明](../data/README.md)。

## 原实验与插图溯源

插图脚本读取 `outputs/full-experiment/` 中的实验配置、诊断及算法快照。算法快照对应 [e8eae0d](https://github.com/kaikailuo/Coin-Localization/tree/e8eae0d43324cb92879b6ac1ab929ede9a950b69)。

参数表可与 `parameter_per_image.csv`、`parameter_by_scene.csv` 和 `parameter_summary.csv` 对照。尺度分层查 `radius_diagnostics.csv`，补充验证查 `supplement_per_image.json` 和 `supplement_by_level.csv`。完整实验分析见 [原实验记录](../outputs/full-experiment/REPORT.md)。

图 1–3 使用巴西硬币实拍图 `85_1477854258.jpg` 的中间量。实拍原图来自 L. G. Moneda 的 [Brazilian Coins v2](https://www.kaggle.com/datasets/lgmoneda/br-coins)，归档路径为 `COCO_labelme_regression/regression/85_1477854258.jpg`。实拍图及其裁剪、灰度、边缘和定位派生图沿用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。

| 图 5 子图 | 实验案例目录（相对于 `outputs/full-experiment/cases/`） | 内容 |
| --- | --- | --- |
| (a)(b) | `low_contrast-failure/` | 弱对比 NMS、滞后连接结果 |
| (c)(d) | `crowded-failure/` | 相邻圆心峰、定位结果 |
| (e)(f) | `tilt-failure/` | 椭圆边缘、中心投票 |
| (g)(h) | `noise-failure/` | 高噪边缘、定位结果 |
