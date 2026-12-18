# 漏标候选扫描（先 1 后 2 的第 1 步）计划

日期：2026-12-16　产物：`qc_missed_scan.py`　判读归用户，本工具不改 GT

## 目标

回答"640 窗里有可见目标但没 GT"的规模与位置：用 `crop_motion_pure` 跑全部 1364 窗，
把**与该帧 4K GT 完全对不上**的高置信检出列成候选，出 contact sheet 交用户判。
第 2 步（复核器加补框）等看完候选量级再决定。

## 关键设计：候选必须对 4K 全量 GT 比，不能只比窗内标签

窗内未标 ≠ 漏标。一个检出可能对应"4K 有 GT 但没落进这扇窗"（贴边丢弃 / 共窗聚类分到别窗）。
只比窗 txt 会把这类误报成漏标。故三桶分开：

| 桶 | 判据 | 含义 |
|---|---|---|
| `no_gt` | 与该帧**任何** 4K GT 都对不上 | **真漏标候选**（用户问的那类） |
| `gt_elsewhere` | 对上 4K GT，但该 GT 不在本窗 kept 集 | 建库/贴边问题，不是漏标（`qc_crops.py` 橙框已覆盖） |
| `cls_mismatch` | 几何对上但类不同 | 类错候选 |
| `ok` | 几何+类都对上且在本窗 | 正对照，证明链路出票 |

## 沿用既有语义（不自造匹配规则）

- 检出↔GT 匹配：`box_geometry.iou`（**containment-max**，小框在大框内返回 1.0）≥ `--iou`（默认 0.3），
  **或**检出中心落在 GT ± `crop_dataset.MATCH_PAD`(8px) 内——与建库 `match_proposals_to_gt` 同判据，
  用于压掉拖尾碎块误报。
- 跨窗去重：`anno_suggest.nms_global`（标准 IoU、按类、贪心按 conf），默认 0.5。
  同一 4K 目标被多扇重叠窗各检一次，只算一个候选。
- 窗/GT 索引：`qc_grid_review.gt_index` + `load_windows`（跨 split 按帧名查找，338 行 split 不一致已坐实）。
- 4K GT 解析：`crop_dataset.load_frame_gt`（与建库同一解析器，`gt_idx` 口径一致）。
- 对比度：`qc_grid_review.stretch`（gamma 0.5，raw 近乎全黑）。

## 硬规矩（来自项目记忆）

- **链路正证据**：`ok` 桶计数为 0 即判链路断（模型/坐标/类名映射错），直接报错退出，
  不许把"0 候选"当成"没有漏标"。
- IoU 负交集截断（`box_geometry.iou` 与 `nms_global` 均已 `max(0, …)`）。
- conf 矩阵：一次低 conf(0.15) 推理落 JSON，再在 0.25/0.35/0.50 三档上分别计数，不重跑推理。
- **判读归用户**：终端与文档只报可数项（候选数/桶分布/conf 档），措辞用"候选/未经用户复核"，
  不自报"漏标率 X%"。
- 出图落仓库相对路径 `projects/drone/detect_crops_640/review/`，交付前逐个校验存在。
- 字段先落 `missed_scan.json` 单一入口，`--render-only` 只重出图不重跑推理。

## 任务拆分

| # | 内容 | 验证 | 提交点 |
|---|---|---|---|
| S1 | 纯核：匹配/三桶/去重/conf 档 + RED 用例 T1–T8 | `python3 qc_missed_scan.py --selftest` | `feat(qc): 漏标候选扫描纯核` |
| S2 | 推理 + JSON/CSV 落盘 + 正对照门 | 真实数据跑通，`ok` 桶非零 | `feat(qc): 窗级推理与候选落盘` |
| S3 | contact sheet 渲染 + `--render-only` | 出图目检防截断/压字 | `feat(qc): 候选复核拼图` |
| S4 | 结果落档（计数矩阵 + 图路径 + 未经用户复核声明） | 图路径存在性校验 | `docs(qc): 漏标候选扫描结果` |

## 用例清单（`--selftest`，末行 `ok`）

T1 IoU 负交集截断｜T2 `no_gt` 桶｜T3 `gt_elsewhere` 桶｜T4 `cls_mismatch` 桶｜
T5 中心 pad 压拖尾碎块｜T6 conf 档过滤｜T7 窗→4K 反映射｜T8 跨窗去重（同类合并/异类不合并）｜
T9 正对照计数｜T10 sheet 渲染尺寸合法

## 结果

产物：`qc_missed_scan.py`（10 组 selftest 全绿）+ `docs/2026-12-16-missed-label-scan.md`（结果档）
+ 3 张复核拼图（`docs/images/2026-12-16-missed-scan/`，链接存在性已逐个校验）。**未提交**。

### 验证输出（真实执行）

```
$ python3 qc_missed_scan.py --selftest
ok

$ python3 qc_missed_scan.py
推理耗时 9.7s  缺图 0
桶分布（原始检出）: no_gt 28 / gt_elsewhere 81 / cls_mismatch 7 / ok 1101
conf 档（no_gt 去重/原始）: >=0.25 13/16 | >=0.35 11/11 | >=0.50 3/3
正对照 ok=1101
no_gt 去重 24 条，其中 1 条所在帧此前已人工判读过（PRIOR-FIX）
no_gt 候选窗 23 扇，拼图 3 张
```

### 设计被实测证明必要的一处

`gt_elsewhere` 去重 47 条里 **45 条**的 GT 确实被**别的窗**拥有（重叠窗重复检出），
只有 2 条是任何窗都没拥有。⇒ 若按最初直觉"只比窗内标签"，这 45 条会被误报成漏标，
候选量会从 24 虚增到 ~69。对 4K 全量 GT 比是必须的，不是锦上添花。

### 计划外补的一项

最高 conf 候选（0.758）正是 `jinan_203_845`——上一轮用户已判为鬼影并删框的帧。
加 `_prior_fix_bases()`：扫 `gt_fixlog/*/files/gt_*.txt` 与遗留裸备份，给候选打 `PRIOR-FIX`
（CSV 列 + caption 标记），避免用户重判已决事项。当前命中 1 条。

### 候选分布（仅供用户判读，非结论）

bird 20 / drone 4；train 20 / val 4；集中在 `bird_0104`(15) 与 `bird_0105`(5)，
与 README 记录的 v1 bg 污染最重的两个视频方向一致（不作因果断言）。
`cls_mismatch` 6 条中 4 条是模型判 drone 而 GT 为 bird，全在 `bird_0105`。

### 遗留

- 第 2 步（复核器加补框）按用户"先 1 后 2"**未实现**，等看完候选量级再定。
- 候选来自模型输出，模型漏检的目标不在候选里 ⇒ 24 是下界。
- 离 GT 较远的拖尾碎块仍可能进候选（中心 pad 只覆盖 ±8px），需人眼区分。