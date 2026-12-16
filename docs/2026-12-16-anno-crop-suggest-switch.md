# Annotate 建议框：fullframe / crop640 双路径开关（2026-12-16）

计划：`docs/plans/2026-12-16-anno-crop-suggest-switch-plan.md`

## 变了什么 / 没变什么

- **默认没变**：`motion_suggest_mode = fullframe`，Annotate 仍用 `model_primary_motion` 整帧推理。
- 新增 crop640 路径：热区中心聚类成 **4K 原生 640 窗** → 逐窗推理 → 反映射回 4K + 跨窗按类 NMS。
- **只影响 Annotate 的 motion 一路**。static 路、merge/`dominant_source`、hierarchical、落盘逻辑一字未改。
- **批处理（`BehaveAI_classify_track.py:879`）与 Live（`BehaveAI_live.py:1190`）仍是全帧推理**，本次不动。

## 配置（`[DEFAULT]`）

```ini
motion_suggest_mode = fullframe                              ; fullframe | crop640
crop_suggest_model = runs/crop_motion_pure/weights/best.pt   ; 相对 project_dir
crop_suggest_conf = 0.25
```

`crop_suggest_conf` 独立于 `primary_conf_thresh`（两件分数分布不同，套全帧的 0.5 会压掉召回）。
**窗几何不开放配置**：win=640 / merge_dist=320 / hot_thresh=60 / min_area=50 / nms_iou=0.5
固定在 `anno_suggest.crop_detect_suggestions` 默认值里，与 `build_detect_crops` 建库口径逐字一致——
改了就会让推理见到训练没见过的窗几何。

## 四道失败即退出（不静默降级）

| 条件 | 消息 |
|---|---|
| 模式值非法 | `motion_suggest_mode='crop' 非法，只支持 fullframe / crop640` |
| `box_shape=oriented` + crop640 | `crop 件是 detect 件，出不了 head/tail` |
| 件缺失 / ultralytics 不可用 | `crop 建议件不存在: <path>` |
| 件类名/类序 ≠ `primary_motion_classes` | `crop 件类名 [...] != primary_motion_classes [...]，拒绝启动` |
| conf 越界 | `crop_suggest_conf=1.5 越界，须在 (0,1)` |

fullframe 模式下**完全不解析 crop 键**，所以 crop 键写错也不影响默认路径。

## 验证输出（真实执行）

```
$ python3 anno_suggest.py --selftest
ok
$ python3 build_detect_crops.py --selftest
ok
$ python3 qc_grid_review.py --selftest
ok
```

`anno_suggest` 新增 8 组用例 C1–C8（批量只调一次 / 顺序 / imgsz+conf 显式传入 / 类名类序闸 /
缺省 fullframe / crop640 解析 / 非法模式 / oriented 与 conf 越界）。RED 已实证：实现前 `NameError`。

### 真实代码路径 smoke（截到模型加载块，不起主 GUI；真 ini + 真权重）

```
默认 fullframe       ok=True   motion 建议框: fullframe（默认）
crop640              ok=True   motion 建议框: crop640  件=.../runs/crop_motion_pure/weights/best.pt  conf=0.25
非法模式             ok=False  ValueError: motion_suggest_mode='crop' 非法...
oriented+crop640     ok=False  ValueError: ...出不了 head/tail
件缺失               ok=False  crop 建议件不存在: .../runs/nope/best.pt
conf 越界            ok=False  ValueError: crop_suggest_conf=1.5 越界...
```

### 端到端：真调 `auto_annotate_local()`（同一帧，两模式）

帧 `bird_0105_2090.jpg`，该帧 GT 只有一个 bird：`(2844,1241)-(2890,1290)`。

```
fullframe  boxes=0
crop640    boxes=1   (2864, 1241, 2892, 1279, class_idx=2, conf=0.790)
```

crop 路检出的中心 (2878,1260) 落在 GT 框内 ⇒ **真阳性，且全帧路整帧漏检**。
`class_idx=2` 符合既有约定（`len(primary_static_classes)=1` + motion 内 bird 下标 1）。

## A/B 度量（新件，40 帧 held-out，无 CPU 争抢）

帧集取**当前** manifest 的 val 划分（133 帧中均匀取 40，GT 52 框）——即新件的 held-out。
命中判据与 `qc_missed_scan` 同口径：同类 + containment IoU ≥0.3 或 `MATCH_PAD=8` 中心命中。
输入直接用 `annot_motion/images` 的假彩色运动图。

| 臂 | conf | 窗/帧 | ms/帧 | 检出框 | GT 命中 / 52 | 召回 |
|---|---|---|---|---|---|---|
| fullframe | 0.5（现生产值） | 1 | 36.0 | 32 | 32 | 0.615 |
| fullframe | 0.25 | 1 | 5.2 | 42 | 42 | 0.808 |
| **crop640** | **0.25（新默认）** | 3.0 | **56.7** | 46 | **46** | **0.885** |
| crop640 | 0.5 | 3.0 | 55.1 | 43 | 43 | 0.827 |

- **同 conf 0.25**：0.808 → 0.885，**+4 框 / +7.7pp**，这次是路径本身的增益。
- 相对现生产配置（ff@0.5）：0.615 → 0.885，**+14 框 / +27pp**（含 conf 差异）。
- crop@0.5（0.827）仍高于 ff@0.25（0.808），即用更严的阈值也更好。
- **时延 56.7 ms/帧**（旧件那次测得 1466 ms 是 `hot_proposals` 未优化 + 重建抢 CPU 所致，
  见 `docs/2026-12-16-hot-proposals-speedup.md`）。交互式标注可用。
- **样本仅 40 帧 / 52 框，外推需谨慎**；判读归用户。

### 模型 A/B（同一 val 集，224 图 / 176 实例）

旧件（12-16 10:55，备份于 `runs/crop_motion_pure_backup_20261216/`）在**当前** val 集上重测，
与新件同集同 GT，才是可比口径。
（新件自报的 0.9086 与旧件历史 metrics.json 的 0.8679 **不可直接比**——rebuild 后划分变了，
support 87→96 / 72→80。）

| 指标 | 旧件 | 新件 | Δ |
|---|---|---|---|
| mAP50 | 0.8269 | **0.9086** | **+0.082** |
| mAP50-95 | 0.3951 | 0.4203 | +0.025 |
| Precision | 0.8320 | 0.8401 | +0.008 |
| Recall | 0.8031 | **0.8802** | **+0.077** |
| drone mAP50 | 0.8943 | 0.9327 | +0.038 |
| drone Recall | 0.9062 | 0.9479 | +0.042 |
| drone mAP50-95 | 0.4605 | 0.4484 | **−0.012** |
| bird mAP50 | 0.7595 | **0.8845** | **+0.125** |
| bird Recall | 0.7000 | **0.8125** | **+0.113** |

增益集中在 **bird**（正是这轮人工补框/改类最集中的类）；drone 紧 IoU 档略降 0.012，如实记。

### 端到端：真调 `auto_annotate_local()`（7 帧，新件）

| 帧 | GT 框 | fullframe 出框 | crop640 出框 |
|---|---|---|---|
| bird_0105_2073 | 1 | **0** | 1 |
| bird_0105_2107 | 1 | 1 | 1 |
| bird_0105_216 | 1 | 1 | 1 |
| bird_0105_266 | 4 | **3** | 2 |
| bird_0105_289 | 3 | 1 | 2 |
| bird_0105_237 | 2 | 1 | 2 |
| bird_0105_294 | 3 | 2 | 3 |
| 合计 | 15 | 9 | 12 |

**出框数不是命中数**（未逐框核对真伪）；`bird_0105_266` 上 crop 反而少 1 框，如实记。

### 未覆盖的验证面

Tk 交互/渲染层**一字未改**（开关只换"检出从哪来"，`boxes` 元组格式不变），
但**没有实开 GUI 手动走查**。建议用户自行开一次 crop640 模式确认观感。

## 顺带修掉的建库 bug（重建时炸出来的）

`build_detect_crops.py` 陈旧件清扫的判活键只有窗名、**没带 split**。
新增 24 帧让 `assign_runs` 段边界移动、**51 扇窗 train/val 归属翻转**，
旧副本因同名被判"活"而留下 ⇒ 同一扇窗同时进 train 和 val（泄漏），
触发建库自己的断言 `labels 行数 1177 != kept 1123`（1123 + 错 split 的 54 行）。

修法：判活键改 `(split, 窗名)`，抽出 `sweep_stale()` 并加回归用例 `_selftest_stale`
（造"同名但分区不同"的副本；旧实现只移 2 个文件、新的移 4 个，RED 已实证）。