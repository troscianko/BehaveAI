# 224 裁片分类路线 vs 640 全帧检测路线 — 对照报告（A 档）

日期：2026-12-14　分支：`feature/224-crop-pipeline`
数据与口径：`docs/2026-12-14-224-crop-vs-640-evidence/README.md`　原始数字：同目录 `eval_compare.json`
复现：`python3 eval_crops.py --ini projects/drone/BehaveAI_settings.ini`（单脚本重算本报告全部数字）

> **数据集已回收（2026-12-18）**：`projects/drone/crops_224`、`projects/drone/crops640_clsview` 连同
> cls 权重（`cls_motion`/`cls_rgb`）一并删除。注意别读错：**§六 第 3 条裁决的是"cls 只保留假彩色
> motion 臂、砍掉 rgb 臂"，cls 路线本身是 2026-12-18 由用户另行停用**，现行建议链路走
> 640 窗检测件（ini `motion_suggest_mode = crop640`）。上述结论引用的 README/eval_compare/manifest/
> 混淆矩阵/results.csv/contact sheet 已挪到 `docs/2026-12-14-224-crop-vs-640-evidence/`（1.5M，逐文件
> cmp 校验后删除源）。因此上面的 `eval_crops.py` 复现命令需先重跑 `crop_dataset.py` + `train_crops.py`
> 重建裁片与权重才可用，否则只能读归档数字。裁片图像本身可由 `crop_dataset.py --out
> projects/drone/crops_224` 重建，但重建结果会随渲染参数（`rgb_multipliers`/`tail_red_bonus`）与
> 取帧对齐修复而改变，不再是本报告当时的那批图。

## 一、实验设置对照

| 项 | 224 裁片路线 | 640 全帧基线 |
|---|---|---|
| 件规格 | yolo26n-cls（RGB 臂 / 假彩色臂各一） | model_primary_motion/train/weights/best.pt（YOLO26n detect，项目 ini primary_classifier=yolo26n.pt 首训热启链） |
| 输入 | BE 提议中心 224×224 裁片（4K 原生裁取，clamp 内移） | 4K 假彩色图 letterbox 到 640 |
| 训练集 | 视图计数 drone 208 / bird 10 / bg 624（3× 下采样）（`_clsview/*_view_manifest.json`） | annot_motion 现有 train 227 图 |
| 评测集 | val 裁片 454 张（drone 36 / bird 1 / bg 417），按连续 5 帧段整段划分 | **同一批 47 个 val 帧**上的 GT 框：drone 36 / bird 6 |
| 判定口径 | 裁片 top1 类正确 | GT 框存在 IoU≥0.5 且类名正确的检测（conf=0.25 单档） |
| 计时口径 | 未测墙钟（见 §四像素量对比，端到端时延两路线均**未实测**） | 同左 |

## 二、分类正确率（单位：裁片 / GT 框，勿跨表混读）

**表 2a：cls 双臂在各自 val 视图上的混淆（行=真值，列=预测 drone,bird,background）**
数据来源：`eval_compare.json` 的 `rgb.confusion_rows_truth` / `motion.confusion_rows_truth`；件=yolo26n-cls best.pt（`runs/cls_{arm}/weights/`），输入 224×224，imgsz=224，命令 `eval_crops.py` §A。

| 臂 | drone 36 | bird 1 | background 417 | top1 |
|---|---|---|---|---|
| rgb | 36→36 | 1→1 | 410（7 误判 drone） | 0.9846 |
| motion | 36→36 | 1→1 | 408（9 误判 drone） | 0.9802 |

bird 列 **不适用（样本不足：val 仅 1 张）**，1/1 不构成任何 bird 结论。

**表 2b：640 全帧基线在同一批 val 帧 GT 上的"检出+分对"**
数据来源：`eval_compare.json` 的 `baseline_640.per_gt_class`；件=model_primary_motion best.pt，输入 640（letterbox），conf=0.25，IoU 门 0.5，命令 `eval_crops.py` §C；素材=manifest 反推的 47 个 val 帧。

| 类 | GT 数 | 检出且分对 | 正确率 | 失误构成 |
|---|---|---|---|---|
| drone | 36 | 26 | 0.722 | 10 个全部 IoU=0（漏检），无"检出分错" |
| bird | 6 | 4 | 0.667 | 1 漏检 + 1 IoU=0.389 差一点（小样本，不可外推） |

## 三、端到端合并（提议器召回 × 分类正确率）

数据来源：提议召回 = manifest.csv 计数（val 帧 GT drone 36 全被提议命中；bird 6 仅 1 命中）对 `eval_compare.json`；**bird 行双臂均不适用（样本不足）**。

| 类 | 224 裁片路线端到端 | 640 全帧路线 | 差值口径说明 |
|---|---|---|---|
| drone | 36/36 提议 × 36/36 分类 = **36/36 (1.000)** | **26/36 (0.722)** | 裁片路线优势全部来自**提议器召回 vs 640 检测召回**，分类环节两边都近似满分 |
| bird | 1/6 提议 × 1/1 分类 = 1/6 (0.167) | 4/6 (0.667) | 双臂样本都 <10，**方向性都谈不上**；瓶颈在 BE 提议器对 bird 形态的覆盖 |
| background 误报 | rgb 7/417 (1.7%)；motion 9/417 (2.2%)（误判成 drone） | 同批 bg 提议中心落框 2/417 (0.48%)（640 给出目标框） | 单位同为"417 个背景提议"，但判据不同（cls 误判 vs 检测框覆盖中心），非严格同口径 |

## 四、rgb 输入 vs 假彩色输入的消融（用户指定）

数据来源：`eval_compare.json` 的 `ablation_matched_subset`；同一批 454 个 val 裁片（双臂齐全），rgb 臂读 RGB 裁片、motion 臂读对应假彩色裁片，各自 best.pt top1。

| 输入模态 | top1 | drone | bird | background |
|---|---|---|---|---|
| RGB 裁片 | 0.9846 | 36/36 | 1/1 | 410/417 |
| 假彩色裁片 | 0.9802 | 36/36 | 1/1 | 408/417 |

- 差距（bg→drone 误判 7 vs 9）在 n=417 上是 2 张的量级，**不构成模态优劣结论**；但至少说明：既然提议器已用运动信息选出候选区，**分类环节直接用 RGB 裁片即可，不需要假彩色**——省掉一路运动图裁片落盘/维护。
- 像素量参考（非计时）：提议 13.3±4.1 个/帧（thresh60/min50 扫描档）× 224² ≈ 0.67 MP/帧，vs 640 全帧 letterbox 0.41 MP/帧，≈1.6× 像素开销，换来了 drone 段 0.722→1.000 的召回。端到端时延未实测。

## 五、结论（判读留白）

1. 本实验数据支持的方向：**drone 类上"BE 提议 + 224 分类"消除了 640 全帧的小目标漏检**（36/36 vs 26/36），且 10 个失误全是漏检而非分错——与"640 下采样是主要瓶颈"的假设一致。
2. background 误报率裁片路线略高（1.7% vs 0.48%，口径见表三注），可用后级置信度门限/多帧确认压。
3. **bird 完全没答**：提议召回 1/6、样本 10+1，需补标 bird motion 框（建议 ≥100）重建后才有对照意义。
4. 运动模态在分类环节未显示出必要性，rgb 单臂可先行。

**以上 1–4 为数据转述，最终取舍判读见 §六（已确认）。contact sheet 原件现存
`docs/2026-12-14-224-crop-vs-640-evidence/review/sheet_rgb.jpg`、`sheet_motion.jpg`。**

## 六、用户复核判读（2026-12-14，已确认）

1. **裁片质量**：目检通过；sheet 第三行第一张（bird 类唯一 val 裁片）确认目标为 bird，标签成立。
2. **核心差认账**：drone 端到端 1.000（36/36）vs 640 全帧 0.722（26/36，10 失误全为漏检）
   ——接受"640 下采样小目标漏检是主要瓶颈，224 裁片路线有效"。
3. **模态裁决**：**cls 必须基于假彩色（motion）臂，砍掉 rgb 臂**。理由（用户领域判断）：
   假彩色图烘入了时间序列运动信息，目标过小在 RGB 上缺乏纹理可分性。
   **§四消融口径勘误（不删数字）**：该组 val 集难例（尤其 bird）近乎为零，双臂差距仅 2 张
   （bg 误判 7 vs 9），**不足以支撑"RGB 已够"**——本对比对模态取舍无效，以本条裁决为准。
4. **bird**：确认未答，待补标 motion 框后重建。
