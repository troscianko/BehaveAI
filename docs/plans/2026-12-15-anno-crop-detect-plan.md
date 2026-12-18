# 标注建议框改造（v2）：4K 热区裁片 640×640 喂 detect（crop 域重训为前提）

日期：2026-12-15　分支：`feature/anno-crop-detect`（v2 起分支同名重命名）
状态：待用户确认后实施　（v1"提议+224 cls 替换判定"路线作废，留档 git 历史）

## 用户定案的设计口径

```
模型与任务不变：YOLO26n detect，imgsz=640
唯一变化：输入从「4K 全帧 letterbox→640」改为「以热区为中心从 4K 原生裁 640×640」
前提：训练集/训练/评测全链路同步切到 crop 域（重训是前置，不是可选项）
后续流程不变：predict→坐标回映全帧→merge/dominant→Kalman 跟踪→建议框显示/采纳→GT 保存链
```

价值：目标像素 30px→30px（不再被 1/6 缩到 5px），小目标信息量 36×。
已知边界（如实声明）：本方案解决**分辨率瓶颈**，不解决**提议覆盖瓶颈**——
窗口由 BE 提议给出，val 实测提议召回 drone 36/36、bird 仅 1/6；
bird 类要等补标后重测，bird 建议框在补标前不可期待。

## 任务拆分

### T0 依赖：main 先并 A 档实验分支
proposal.py（提议器+夹具自测）与 crop 几何语义是主干缺件。
操作：main 上 `git merge --no-ff feature/224-crop-pipeline`，验证 `python3 proposal.py --selftest` ok，本分支吸收。
提交点：main 的 merge hash 记回本 plan。

### T1 crop 域训练集构建器 `build_detect_crops.py`（新文件）
- 输入：`annot_motion/images|labels` 全帧图 + GT + ini 类别表（复用 load_config/enumerate_frames 语义）
- 窗口规则：
  - 每个 GT 框中心生成一个 640×640 窗口（4K 原生，clamp 内移不缩放不补边，同 crop_topleft）；
  - 同帧多 GT 中心距 <640×overlap_thresh 时共窗（窗内可容纳多目标）；
  - 背景窗=未命中 GT 的热区提议，按 `bg_factor`（默认 1.0×目标窗数）下采样；
  - GT 重映射进窗坐标；**贴边截断规则**：映射后出窗面积 >`edge_cut_thresh`（默认 20%）的框丢弃该框
    （保留窗口其余框；整窗无框则整窗进背景集）——规则可配置，钉死在 manifest 里。
- train/val 划分：沿用 assign_runs（连续 5 帧段整段，1/5 段进 val），防孪生泄漏。
- 产出：`<project>/detect_crops_640/{images,labels}/{train,val}/` + `dataset.yaml` + `manifest.csv`
  （video/frame/win_xy/gt_id/mapped_xyxy/kept|dropped 逐行可对账）。
- 验证：`--selftest` 夹具（多 GT 含贴边/共窗/背景窗，断言对账恒等式：Σ原始GT = Σ保留 + Σ丢弃）；
  真实数据：保留框数+丢弃框数=全帧 GT 总数、全部映射框 ⊆ [0,640]、图片全为 640×640。
提交点：`feat(crops640): crop 域检测训练集构建器与对账自测`

### T2 crop 域训练入口 `train_detect_crops.py`（新文件，GUI 接入留后）
- ultralytics detect：基座 yolo26n.pt（冷启动——旧全帧权重分布外，不热启）、imgsz=640、
  cache='ram'、5ep 冒烟门（loss 降/无 NaN）→ 100ep 正式；
- 评测口径写死：conf=0.005 扫 mAP + 生产 conf 档 P/R 分开报（mAP低conf/P R生产阈值，两栏不许混）。
- 对照门（同集对拍，判读归用户）：旧 640 全帧模型 vs crop 域新模型，同一批 val 帧——
  旧模型仍走 resize 路径、新模型走 crop 路径，各自报 drone/bird 端到端（提议覆盖×检出×分对）。
验证：冒烟 metrics.json + 对照表脚本可重算。
提交点：`feat(crops640): crop 域训练与同集对照评测`

### T3 建议框纯核 `anno_suggest.py`（新文件，回调注入可单测）
- `crop_detect_suggestions(motion_bgr, detect_predict_cb, params) -> [box 全帧坐标]`：
  hot_proposals → 640 窗（clamp）→ 批量 predict（回调注入，单测 mock）→
  坐标回映（窗原点平移）→ **跨窗 NMS**（IoU 门，全帧坐标域）→ 输出。
- 跨窗 NMS 是新增几何入口，按既有教训（改几何要同步所有按 IoU 仲裁的入口）：
  建议框只进显示/采纳链，**不进 tracker 仲裁**（原 merge_source_detections 逻辑零改动）。
- `--selftest`：夹具含双窗重叠同目标（mock 两窗各出一框→NMS 后 1 框）、贴边半框、背景窗零框。
验证：`python3 anno_suggest.py --selftest` ok。
提交点：`feat(anno): 裁片detect 建议框纯核与跨窗NMS夹具`

### T4 接入 `auto_annotate_local()` + 配置
- ini 新键（[DEFAULT]）：`anno_suggest_mode`=`detect`(默认，保守)|`crop_detect`；
  `crop_detect_model_path`（默认 `model_crop_motion/train/weights/best.pt`）；
  `anno_hot_thresh`/`anno_min_area`（60/50，与训练窗生成同档——**训练/推理必须同参数**，写死进文档）；
  `suggest_nms_iou`（默认 0.5）；`primary_conf_thresh` 沿用。
- 权重缺失：WARN + 自动回退 `detect` 模式（perf 分支同款防静默模式）。
- orient/hierarchical 模式维持原 detect 路径，本档不动。
验证：py_compile + GUI 实开翻页不崩、Enter 落 GT 正常；val 3 帧建议框预览 jpg 到 /tmp（核验图，判读归用户）。
提交点：`feat(anno): auto_annotate 接入 crop_detect 建议模式`

### T5 交互延迟实测
- 200m 视频连续 100 帧：proposals / 裁片批 / NMS+回映 三段 p50/p95；
- 预算：单帧新增 ≤120ms（13 窗 ×640 detect 的 GPU 批推理预期 30–60ms）；超限预案：
  提议按面积取 top-K 窗 / 相邻帧窗口复用+轻移位（记结果不偷改设计）。
提交点：`perf(anno): crop_detect 建议框交互延迟实测`

### T6 收尾文档与判读门
- crops README 追加 crop 域数据集条目（来源/参数/统计/对账恒等式结果）；
- 用户实操判读三栏（漏/误/几何），**不自评放行**；GUI 训练链是否接入 maybe_retrain 由判读后另立计划。
提交点：`docs(anno): crop 域建议框使用说明与判读表`

## 风险与预案

- **bird 双重弱**（提议覆盖 1/6 + 样本 11）：本档 bird 指标全程标"不适用（样本不足）"，补标后进 T1/T2 重跑即可（构建器幂等）；
- 训练/推理窗口参数漂移：60/50 双端同键读取，文档钉死；
- 跨窗 NMS 误并/漏并：T3 夹具必含双窗同目标反例；
- 计算量 25× 全帧像素：交互档 top-K 预案保留，批处理链本档不动（classify_track 仍走全帧 detect，是否跟进 crop 域由用户判读后定）。

## 结果

### T0-T1（2026-12-15）
- T0：main 已并 feature/224-crop-pipeline（cb67d83），proposal/crop_dataset selftest ok。
- T1：建库完成，账全绿——1392 窗（目标 964 + 背景 428），**GT 对账 1032 = kept 1031 + dropped_edge 1**，
  labels 行数吻合、尺寸异常 0。kept：drone 530 / bird 501；val 占比 ≈17%。
  背景窗 428 为提议供给自然上限（未触 bg_factor 顶）。
- **勘误（保留原文）**：风险节"bird 双重弱（样本 11）"基于 2026-12-14 旧库；用户补标后现库 bird=502 框，
  该条款作废。val bird 窗级样本 80，per-class 外推仍按小样本口径处理。

### T2 训练（2026-12-15）
- 冷启动 yolo26n.pt（计划钉死，不用全帧权重 warm start）；smoke 5ep mAP50=0.8234 过门后进全量。
- 全量 100ep（`detect_crops_640/runs/crop_motion/metrics.json`）：**mAP50=0.8998 / mAP50-95=0.4401 / P=0.8300 / R=0.8937**。
- per-class（val，最优 F1 conf 档，`per_class.json`）：drone P=.926 R=.954 mAP50=.949（87 窗）；
  bird P=.733 R=.833 mAP50=.851（72 窗）——**bird 数据解除实证**（旧"样本不足"口径不再适用于 detect 臂）。

### T2b cls@640（分类对照臂）
- val top1=0.9381，权重实际落 `runs/classify/projects/drone/crops_224/runs/cls_motion640/`（相对 project 被加前缀）。
- ⚠ 与 224 实验的 0.9802 **不可直读**：val 背景占比 30% vs 92%，口径不同。

### T2c 三臂端到端对照（`eval_crop_vs_fullframe.py` → `detect_crops_640/eval_three_arm.json`）

数据来源：val 129 帧 / GT drone 87 bird 72；口径 = IoU≥0.5 且类对、conf=0.5（生产档）；
背景 FP 按 60/50 热区提议（1120 个）；fullframe640 臂 = `model_primary_motion`（602 图旧快照训练），
crop/cls 臂 = 833 帧新库 —— **训练数据不对称，幅度含数据量效应，方向可信、幅度存疑**。
用户裁决（2026-12-16）：**不加同数据全帧消融臂**，本表结论永久带"未消融"注记；后续引用 drone +26.4pp 时必须连带此注。

| 臂 | drone 检出且分对 | bird 检出且分对 | 背景 FP |
|---|---|---|---|
| fullframe640 | 58/87 = 0.667 | 44/72 = 0.611 | 0/1120 = 0 |
| crop_detect | 81/87 = **0.931** | 36/72 = 0.500 | 3/1120 = 0.0027 |
| cls640（提议 bbox±16 纯几何） | 32/87 = 0.368 | 4/72 = 0.056 | 5/1120 = 0.0045 |

- cls640 行低分主要反映**提议框定位差**（几何未过 IoU 闸），不代表分类能力，勿单列读解；
- **bird -11.1pp 回归待归因**，候选根因：① conf=0.5 生产档召回掉档（训练报的是最优 F1 档 R=.833，口径不同）；
  ② 训练窗 GT 中心锚定 vs 推理窗提议聚类锚定，弱提议时窗心偏移吃 IoU；③ 跨窗 NMS 误抑制。
  可用 20 帧小样本逐框分类（漏窗/低conf/差一点IoU），待用户指示；
- 判读归用户，本档不自评放行。

### T2d 背景污染发现 → v2 重建（2026-12-16）
- 用户目检 crops640_clsview/train/background 实锤"背景窗有 drone/bird"；程序化对账 v1：
  428 bg 窗 **68 扇含 GT**（64 扇≥20%、大量 1.00）。根因：bg 判定=提议中心命中制，窗覆盖不设防。
- 用户拍板 **A 方案 P=0**：bg 候选窗与任意 GT 交集>0 即除名 + 同原点去重（TDD `_selftest_purity` RED→GREEN，提交 b94eb3e）。
- v2 账：1364 窗（964+bg400），GT 恒等式不变，`qc_crops.py` LEAK 断言 0；v1 权重/账本/run 均归档不删。
- 归因（v1 权重，attribute_crop_arm.json，对账零容差通过）：bird 36 失误 = **漏窗 21**（小目标 p50=60px，
  提议供给缺口）+ **低置信 13**（IoU p50=0.71 / conf p50=0.32，污染背景典型症状）+ 杂项 2；drone 仅 6 失误。
- **上面 T2/T2c 的 crop 臂与 cls640 臂数字均属 v1（带污染）库**；v2 重训后三臂全量重跑重出（防混尺），
  判读表以重跑为准。

### T2e v2 净化库重训 + 重评（2026-12-16）

数据来源：crop 臂权重 `runs/crop_motion_pure`（v2 库 1364 窗，含 845 删除前训练）；val 129 帧同尺
（845 在 train，val GT 87/72 未动，与 T2c 可比）；`eval_three_arm.json`/`attribute_crop_arm.json` 已覆盖为 v2 版。

| 臂 | drone | bird | 背景 FP |
|---|---|---|---|
| fullframe640 | 58/87 = 0.667 | 44/72 = 0.611 | 0/1120 |
| crop_detect v2 | 81/87 = 0.931 | 39/72 = 0.542 | 3/1120 |
| cls640（v1 库参照，未重训，用户裁决） | 32/87 = 0.368 | 4/72 = 0.056 | 5/1120 |

bird 失误桶迁移（v1 -> v2，同判据）：正确 36->39；**low_conf 13->4**（污染压低置信坐实）；
no_det 1->5（部分低置信转为不报，仍是置信面）；iou_close 1->3；**window_miss 21->21 纹丝不动**
（提议供给缺口，与训练无关——T3 调 hot_thresh/窗数才是对症杠杆）。

bird 当前提议档（60/50）下的天花板 = (72-21)/72 ≈ 0.71；已到 0.542，剩 12 框为模型置信/定位面，
等复核 GUI 的 GT 修正批 + 终版重训再挤。**训练数据不对称注记沿 T2c（fullframe 臂 602 旧快照，未消融）。**
判读归用户。

### T3-T6
（进行中）
