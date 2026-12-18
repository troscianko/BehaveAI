# crops_224 — 224 裁片分类数据集（A 档实验）

日期：2026-12-14　管线：`crop_dataset.py` + `proposal.py`（分支 `feature/224-crop-pipeline`）
计划：`docs/plans/2026-12-14-224-crop-pipeline-plan.md`　对照报告：`docs/2026-12-14-224-crop-vs-640-fullframe.md`

## 数据来源

- 项目配置：`projects/drone/BehaveAI_settings.ini`（motion 类 `drone,bird`；渲染参数以保存时 ini 为准）
- 帧素材：`annot_motion/images/{train,val}/*.jpg`（4K 假彩色运动图，标注时烘盘）
  + `projects/drone/input/*.mp4`（RGB 原帧，顺序 advance-decode 定位，无 seek 漂移）
- GT 标签：`annot_motion/labels/*/*.txt`，像素化后与提议做中心匹配（外扩 8px）继承类名

## 生成参数与命令

```bash
python3 proposal.py --selftest                      # ok
python3 crop_dataset.py --selftest                  # ok
python3 crop_dataset.py --ini projects/drone/BehaveAI_settings.ini
# 提议器：max(R,G,B) >= 60，9px 膨胀缝尾迹，连通域面积 >= 50（五档扫描定值，见计划"结果"）
# 划分：按视频连续 5 帧一段，每第 5 段整段进 val（≈20%，无相邻帧孪生泄漏）
# 裁片：中心 224×224，贴边 clamp 内移（不缩放不补边）
```

## 产出统计（manifest.csv 2529 行 = 落盘 5058 张 jpg / 双臂 ÷2 + 复核：0 异常）

| 类别 | train | val | 备注 |
|---|---|---|---|
| drone | 208 | 36 | val 帧 GT 36 个全部被提议命中 |
| bird | 10 | 1 | **样本不足**：val 帧 GT 6 个仅 1 个被提议命中 |
| background | 1857 | 417 | 未命中任何 GT 的提议；同 GT 碎片命中已丢弃不作 bg |

- 双臂：`rgb/`（原帧）与 `motion/`（假彩色）各 2529 张，规格统一 224×224
- 视频来源分布：`20261205104657766_500_0103` 2264 / `20261205104857766_500_0103` 190 /
  `20261214144559322_300_0103` 61 / `20261214151359325_500_0103` 14

## 训练与评测产物

- 训练视图（软链镜像，bg 按 3× 最大目标类下采样）：`_clsview/`，清单 `_clsview/{arm}_view_manifest.json`
  （视图计数 drone 208/36、bird 10/1、bg 624/417）
- 100-epoch 权重与指标：`runs/cls_rgb/`、`runs/cls_motion/`（`metrics.json`：top1 rgb=0.9846，motion=0.9802）
- 三方对照原始数字（全部可由 `eval_crops.py --ini ... ` 重算复现）：`eval_compare.json`
- 核验图（2x 最近邻放大，红叉=裁剪中心，val 裁片）：`review/sheet_rgb.jpg`、`review/sheet_motion.jpg`

## 已知边界

- bird 类无论裁片数还是提议命中数都不足，任何 bird 指标均不可用于结论；需补标 bird 的 motion 框后重建。
- 本目录在 `projects/` 下未随 git 追踪（体积原因），数字以 `manifest.csv` / `eval_compare.json` 为准。

**判读结论见对照报告 §六（2026-12-14 用户复核已确认）：裁片质量目检通过；drone 核心差认账；cls 模态裁决为假彩色 only，rgb 臂砍掉；bird 待补标。**
