# Annotate 建议框：全帧 / crop640 双路径开关 计划

日期：2026-12-16　产物：`anno_suggest.py` + `BehaveAI_annotation.py` + 项目 ini 增量
前置：窗库重建（进行中）→ 重训 `crop_motion_pure`。**本计划不动窗库、不动 GT、不动训练脚本。**

## 需求（用户拍板）

1. **默认不变**：Annotate 仍走全帧推理。
2. **加配置项**：Annotate 可切到 crop 640 路径——因为新模型是基于 640 图片训练的。

## 现状（实测，非推测）

| 环节 | 实际 | 位置 |
|---|---|---|
| 加载件 | `model_primary_motion/train/weights/best.pt`（全帧件，12-15 17:50） | `BehaveAI_annotation.py:340` |
| 推理输入 | `motion_image` = 整张 4K 假彩色（3840×2160，`scale_factor=1.0`） | `BehaveAI_annotation.py:2127` |
| 推理调用 | `model_motion.predict(motion_image, conf=primary_conf_thresh)`，无 imgsz 覆盖 | `BehaveAI_annotation.py:603` |
| 热区裁窗 | **不存在**：`hot_proposals` / `anno_suggest` 在标注工具里零 import | — |

两件 `imgsz` 都是 640，但全帧件把 3840 letterbox 到 640（缩放 0.1667）：
drone 中位 54×34 → 9.0×5.7 px，bird 93×29 → 15.5×4.8 px，最小 drone 11×8 → 1.8×1.3 px。
与 12-14 已确认结论一致（drone 端到端全帧 26/36，10 个失误全为漏检）。

现成可复用件：`anno_suggest.crop_detect_suggestions()`（热区聚类 → 640 窗 → 批量推理 →
反映射 + 跨窗按类 NMS），已有 selftest，目前只被 eval 脚本调用。

本项目 ini：`primary_motion_classes = drone,bird`、`primary_static_classes = 0`、
`secondary_motion_classes = 0`、`box_shape = boxes` ⇒ **只有 motion 一路活着，无 hierarchical、无 obb**。
crop 件类名 `{0: drone, 1: bird}` 与 ini 一致（重建前快照 `dataset.yaml` 核对）。

## 设计决策

| # | 决策 | 理由 |
|---|---|---|
| D1 | 开关只作用于 **motion 一路**；static 路不动 | static 件吃 RGB 全帧，与 crop 件输入域不同 |
| D2 | `box_shape = oriented` 时配 crop640 → **启动即报错退出** | crop 件是 detect 不是 obb，出不了 head/tail；不静默降级 |
| D3 | crop 件类名与 `primary_motion_classes` 不一致 → **启动即报错退出** | nc/类序漂移会把 drone 标成 bird，比不出框更坏 |
| D4 | 件缺失 / YOLO 不可用 → **启动即报错退出**（仅 crop640 模式） | 用户显式选了这条路，静默回退会让他以为在用新件 |
| D5 | 窗几何 **固定** win=640 / merge_dist=320 / hot_thresh=60 / min_area=50 / nms_iou=0.5，**不开成配置项** | 必须与 `build_detect_crops` 建库口径逐字一致，否则推理见到训练没见过的窗几何 |
| D6 | conf 独立成 `crop_suggest_conf`，默认 0.25，不复用 `primary_conf_thresh` | 两件的分数分布不同；全帧件 0.5 的经验值套到 crop 件会压掉召回 |
| D7 | 纯逻辑放 `anno_suggest.py`，GUI 脚本只做接线 | `BehaveAI_annotation.py` 顶层就读 ini / 建 GUI，**无法 import 做单测** |

## 配置项（`[DEFAULT]`，默认值即现状行为）

```ini
motion_suggest_mode = fullframe                              ; fullframe | crop640
crop_suggest_model = runs/crop_motion_pure/weights/best.pt   ; 相对 project_dir，沿用 resolve_project_path
crop_suggest_conf = 0.25
```

只加 3 个键。窗几何按 D5 固定在代码里，注释写明"改这些等于偏离训练口径"。

## 任务拆分

| # | 内容 | 确切路径 | 验证 | 提交点 |
|---|---|---|---|---|
| A1 | `make_ultralytics_cb(model, conf, names, imgsz=640)`：批量 predict → `[(cls_name, conf, x1,y1,x2,y2)]`；类名不符抛 ValueError。RED 用例 C1–C4 | `anno_suggest.py` | `python3 anno_suggest.py --selftest` | `feat(anno): crop 件批量推理适配器` |
| A2 | `resolve_suggest_mode(get, oriented)`：读 3 键 + 校验（缺省=fullframe、非法值报错、oriented+crop640 报错、conf∈(0,1)）。RED 用例 C5–C8 | `anno_suggest.py` | 同上 | `feat(anno): 建议框路径开关与校验` |
| A3 | 读配置 + 按模式加载 crop 件 + D2/D3/D4 失败即退出 | `BehaveAI_annotation.py`（配置块 ~187 后、模型块 ~344 后） | `python3 -c "import ast,sys; ast.parse(open('BehaveAI_annotation.py').read())"` + A5 探针 | `feat(anno): 按配置加载 crop 建议件` |
| A4 | `auto_annotate_local()` motion 分支按模式二选一；crop 路产出同样落 `source='motion'`，后续 merge/hierarchical/落盘**一字不改** | `BehaveAI_annotation.py:601-610` | 同上 + A5 | `feat(anno): motion 建议框走 crop640 路径` |
| A5 | 真实帧 A/B 探针（临时脚本，不进仓库）：窗数 / 每帧时延 / 检出数 / 与 GT 的命中数，两模式各跑同一批帧 | `/tmp/anno_ab_probe.py` | 探针输出贴进 `## 结果` | 无（度量） |
| A6 | ini 加 3 键（默认 fullframe）+ 说明文档 | `projects/drone/BehaveAI_settings.ini`、`docs/2026-12-16-anno-crop-suggest-switch.md` | 两模式各启一次 GUI 实测 | `docs(anno): crop640 建议框开关用法` |

## 用例清单（`anno_suggest.py --selftest`，末行 `ok`）

现有断言保留为基线（聚类共窗 / NMS 合框 / conf 滤除 / 空提议）。新增：

| C | 断言 | 修前 |
|---|---|---|
| C1 | cb 把 `cls idx → names[idx]`，坐标按窗像素原样返回，conf 保留 | RED（函数不存在） |
| C2 | cb 对 N 个窗**只调一次** predict（批量），返回顺序与输入窗顺序一致 | RED |
| C3 | cb 传 `imgsz=640` 与 `conf=crop_suggest_conf`（用假 model 记录 kwargs） | RED |
| C4 | `model.names` 与期望类名不一致 → ValueError；顺序不同也算不一致 | RED |
| C5 | 键全缺省 → `mode='fullframe'`，**不加载 crop 件** | RED |
| C6 | `motion_suggest_mode=crop640` → 解析出 model 路径与 conf | RED |
| C7 | 非法模式值 → 报错（不静默当 fullframe） | RED |
| C8 | `oriented=True` + crop640 → 报错；conf 越界 → 报错 | RED |

## 验证（收尾必须贴真实输出）

```bash
python3 anno_suggest.py --selftest          # 末行 ok
python3 qc_grid_review.py --selftest        # 确认没碰坏窗库侧
python3 build_detect_crops.py --selftest
```

A5 探针口径（**输入直接用 `annot_motion/images/*.jpg`——那就是 GUI 喂给模型的假彩色运动图**，
不必解视频）：同一批 val 帧，两臂各报

- 每帧窗数（聚类后）、每帧推理时延（含裁窗与 NMS）、检出框数；
- 与该帧 4K 全量 GT 的命中数（沿用 `crop_dataset.MATCH_PAD=8` 中心命中 + `box_geometry.iou` containment-max，与漏标扫描同口径）；
- **正对照**：全帧臂命中数为 0 即判链路断，报错退出（不许把"0 检出"当结论）。

GUI 实测：两模式各启一次，按自动标注键，确认 crop640 模式出框且 `source=motion`、
落盘 GT 行数与框数一致；**目检判读归用户**，我只报可数项。

## 风险 / 不做的事

- **算力**：窗数由热区聚类决定（12-14 实测提议 13.3±4.1 个/帧，聚类后合并），
  相对全帧 0.41 MP 是数倍开销。**时延由 A5 实测后再决定是否值得默认开启**——本计划不改默认。
- 不动 `_auto_annotate_local_oriented()`（D2 直接拒绝该组合）。
- 不动 merge/`dominant_source`/hierarchical/落盘逻辑：crop 路只替换"检出从哪来"。
- 不训模型、不改 `train_detect_crops.py`、不重建窗库。
- crop 件路径可配 ⇒ 重建后重训产出新 `best.pt`，**不需要再改代码**。

## 结果

A1–A4、A6 已实施，**未提交**。产物：`anno_suggest.py`（+2 函数 +8 用例）、
`BehaveAI_annotation.py`（接线 4 处）、项目 ini（+3 键）、
`docs/2026-12-16-anno-crop-suggest-switch.md`（用法 + 度量 + 判读留白）。

### 验证输出（真实执行）

```
$ python3 anno_suggest.py --selftest
ok
$ python3 build_detect_crops.py --selftest
ok
$ python3 qc_grid_review.py --selftest
ok
```

真实代码路径 smoke（截到模型加载块，真 ini + 真权重，6 例全符合预期）：
fullframe / crop640 均加载成功；非法模式、oriented+crop640、件缺失、conf 越界四例均按设计报错退出。

端到端真调 `auto_annotate_local()`，同一帧 `bird_0105_2090.jpg`（GT 仅 1 个 bird
`(2844,1241)-(2890,1290)`）：**fullframe boxes=0；crop640 boxes=1
`(2864,1241,2892,1279) conf=0.790`**，中心落在 GT 内 ⇒ 真阳性且全帧路漏检。

### A5 度量（新件，40 帧 held-out，当前 val 划分，无 CPU 争抢）

| 臂 | conf | 窗/帧 | ms/帧 | GT 命中/52 | 召回 |
|---|---|---|---|---|---|
| fullframe | 0.5（生产值） | 1 | 36.0 | 32 | 0.615 |
| fullframe | 0.25 | 1 | 5.2 | 42 | 0.808 |
| crop640 | 0.25（新默认） | 3.0 | **56.7** | **46** | **0.885** |
| crop640 | 0.5 | 3.0 | 55.1 | 43 | 0.827 |

同 conf 下 **+7.7pp**（这次是路径本身的增益）；相对生产配置 +27pp（含 conf 差异）。
时延 56.7 ms/帧——先前 1466 ms 是 `hot_proposals` 未优化 + 重建抢 CPU 所致，已修（73 秒建库）。
样本仅 40 帧 / 52 框，外推谨慎；判读归用户。

模型 A/B（旧件在**同一** val 集重测，224 图/176 实例）：
mAP50 0.8269→0.9086，R 0.8031→0.8802，bird mAP50 0.7595→**0.8845**，
drone mAP50-95 0.4605→0.4484（略降，如实记）。
**新件自报 0.9086 与旧件历史 0.8679 不可直接比**——rebuild 后 val 划分变了。

端到端真调 `auto_annotate_local()` 7 帧：GT 15 框，fullframe 出 9 框、crop640 出 12 框
（出框数非命中数；`bird_0105_266` 上 crop 反少 1 框）。

**未覆盖**：Tk 交互/渲染层一字未改，但没有实开 GUI 手动走查。

### 计划外但必须先修的既有 bug（重建时炸出来）

`build_detect_crops.py` 清扫判活键只按窗名、没带 split ⇒ 新增帧让 51 扇窗 train/val 翻转后，
旧副本留下造成**同窗同时进 train 和 val**，触发断言 `labels 1177 != kept 1123`（1123+54）。
已抽出 `sweep_stale()` 改键为 `(split, 窗名)` + 回归用例 `_selftest_stale`（RED 实证：旧键只移 2 个、新键移 4 个）。
详见 `docs/2026-12-16-anno-crop-suggest-switch.md` 末节。