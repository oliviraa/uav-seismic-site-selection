# ECA GeoSeg 级联实验代码

本目录可作为 GitHub 仓库根目录。保留分割训练、推理、级联筛选、独立参考标签生成、实例评价和对比模型配置。**不含图像、人工标注、实际样本清单、DEM/土壤栅格、模型权重或运行结果。**

最终模型只使用 DR-HGBlock 和 EOSD-Module，编码器保留基线结构。三个配置依次为 `baseline`、`dr_hgblock`、`eca_geoseg`，均不使用 DFM-Block。

## 安装

建议使用 Python 3.11 或 3.12 的独立环境。

```bash
python -m pip install -r requirements.txt
```

分割部分另需匹配显卡的 PyTorch 及其依赖。配置文件记录原训练版本 PyTorch 2.8.0、torchvision 0.23.0。

```bash
python -m pip install -r requirements-segmentation.txt
python -m pip install ./third_party/pycocoeval-848057852
```

最后一条命令会编译原工程使用的 COCO 评价扩展，需要 C 编译器。依赖、运行步骤和各命令参数详见英文 [README](README.md)。

## 分割训练与测试

将外部 COCO 数据按 `templates/annotation_layout.txt` 的结构准备好，保留训练、验证和测试三个划分。

```bash
python tools/train.py --architecture eca_geoseg --data-root data/benchmark --output runs/eca_geoseg --device cuda:0
python tools/train.py --architecture eca_geoseg --data-root data/benchmark --checkpoint weights/eca_geoseg.pth --test-only --output runs/test --device cuda:0
```

训练过程使用 `val` 验证集，`--test-only` 使用 `test` 测试集。权重通过 `--checkpoint` 显式指定；不指定时按配置随机初始化，不附带预训练权重。

## 级联筛选与实例评价

`templates/candidates.csv` 只含空表头。实际 CSV 需要提供 `sample_id,region,filename,x_m,y_m,vegetation_cover_gt`，分别为候选编号、区域、图像相对路径、原实验局部米制坐标和人工植被覆盖率（0–1）。请使用原实验冻结清单，不要另造坐标或将算法估计值作为人工参考。

```bash
python -m cascade.experiment --config configs/cascade_400.json --manifest data/cascade/candidates.csv --image-root data/cascade/images --native-image-size --output runs/cascade
python tools/infer.py --architecture eca_geoseg_v57 --checkpoint weights/eca_geoseg_v57.pth --screening runs/cascade/candidates.json --image-root data/cascade/images --output runs/segmentation/predictions.json --ap-output runs/segmentation/ap_predictions.json --device cuda:0
python tools/evaluate_instances.py --predictions runs/segmentation/predictions.json --annotations data/cascade/instances.json --screening runs/cascade/candidates.json --output runs/segmentation/metrics.json --ap-predictions runs/segmentation/ap_predictions.json
```

配置使用 400 张图像，A/B 区分别为 229/171 张，尺寸为 1024 × 1024。参考标签在筛选前独立生成。程序同时比较完整计算和提前退出，统计筛选阶段调用次数及七种约束组合。

实例评价默认置信度阈值为 0.30、掩膜 NMS IoU 为 0.70、匹配 IoU 为 0.50。输出分别包含表 7 对应的参考阳性图像统计，以及计入误接收图像后的全部保留图像统计，不生成伪标签。

表 7 的 AP 使用置信度过滤和掩膜 NMS 前、按置信度排序的原始分辨率掩膜，每张图最多 100 个。按 A 区、B 区及合计分别对保留的参考阳性图像计算掩膜 AP50、AP75 和 AP（IoU 0.50 至 0.95，步长 0.05）。固定阈值指标继续读取常规预测文件。

复现新版 B 区时，使用更新后的外部候选清单。保留 25 个被替换候选的原坐标，更新关联的图像文件名和人工植被覆盖率，并提供对应的人工实例标注。A/B 区候选总数仍为 229/171。使用 `--native-image-size` 读取原图尺寸，候选位置与查询窗口保持原设定。重算表 7 使用 `eca_geoseg_v57` 及其对应的 DAttention–DIFF 权重。原 `eca_geoseg` 选项仍可配合其对应的权重使用。

## 对比模型与检查

`baselines/` 保留五个 MMDetection 模型的配置及 YOLOv8s/11s/26s 架构。分别在对应框架环境中运行 `tools/mmdet.py` 或 `tools/yolo.py`，完整示例见英文 README。YOLO26 使用的本地框架版本为 8.4.54，不能使用旧版 8.3.163 加载其新架构。

```bash
python tools/check_data_independence.py --benchmark-root data/benchmark/images --cascade-root data/cascade/images --manifest data/cascade/candidates.csv
python -m unittest discover -s tests -v
```

重合检查比较图像文件内容；空间独立性还需结合采集地点和航次记录。完整数值复现需要外部保存的原图、人工标注、候选清单及对应权重。程序不会写死论文中的准确率或保留图像数量。

代码整理范围、改动和已完成检查见 `docs/`。原第三方版权说明及许可证已保留。
