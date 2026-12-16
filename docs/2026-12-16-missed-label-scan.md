# 漏标候选扫描结果（2026-12-16）

工具：`qc_missed_scan.py`　计划：`docs/plans/2026-12-16-missed-label-scan-plan.md`

> **本文只报可数事实与图路径。所有候选未经用户复核，判读归用户。**
> 不构成"漏标率 X%"这类结论，也不作为任何放行依据。

## 口径（五要素）

| 项 | 取值 |
|---|---|
| 模型件 | `projects/drone/runs/crop_motion_pure/weights/best.pt`（5.4MB，类名 drone/bird 与 ini 一致，启动时校验） |
| 素材 | `detect_crops_640` 全部 **1364 扇窗**（964 目标 + 400 bg），清单钉在 `manifest.csv`，缺图 0 |
| 推理 | ultralytics 8.4.183 / torch 2.14.1+cu130 / RTX 3060，`imgsz=640`，`conf_min=0.15`，batch 32，**9.7s** |
| 匹配 | `box_geometry.iou`（containment-max）≥ 0.3 **或** 检出中心落在 GT ± 8px（`crop_dataset.MATCH_PAD`，与建库同判据） |
| 去重 | `anno_suggest.nms_global`，标准 IoU ≥ 0.5、按类、贪心按 conf |

比对对象是该帧 **4K 全量 GT**（跨 train/val 按帧名索引），不是窗内标签——否则会把
"4K 有 GT 但没落进这扇窗"误报成漏标。

## 桶分布

| 桶 | 原始检出 | 去重后 | 含义 |
|---|---|---|---|
| `ok` | **1101** | — | 正对照：几何+类都对上且在本窗。**非零即链路出票** |
| `no_gt` | 28 | **24** | 与任何 4K GT 都对不上 → **漏标候选** |
| `gt_elsewhere` | 81 | 47 | 对上 4K GT 但不在本窗 kept 集 → 不是漏标 |
| `cls_mismatch` | 7 | 6 | 几何对上但类不同 → 类错候选 |

`gt_elsewhere` 47 条拆解：**45 条**该 GT 确实被**别的窗**拥有（重叠窗对同一目标的重复检出），
**2 条**任何窗都没拥有（建库丢弃/未分配）。⇒ 若只比窗内标签，这 45 条会被误报成漏标。

## conf 档矩阵（no_gt）

| conf 门 | 去重后 | 原始 |
|---|---|---|
| ≥ 0.25 | 13 | 16 |
| ≥ 0.35 | 11 | 11 |
| ≥ 0.50 | 3 | 3 |

一次低 conf 推理落 `missed_scan.json`，三档计数由 JSON 重算，未重跑推理。

## no_gt 候选分布（24 条去重后）

- 按类：**bird 20 / drone 4**
- 按划分：train 20 / val 4
- 按视频：`bird_0104` **15**、`bird_0105` **5**、`20261201142256844_bird_0101` 2、`jinan_203` 1、`200m_drone+bird` 1

集中在 bird_0104/0105，与 README 记录的 v1 bg 污染最重的两个视频一致（仅方向一致，不作因果断言）。

conf ≥ 0.35 的 11 条：

| conf | 类 | 窗 | 4K 框 | 备注 |
|---|---|---|---|---|
| 0.758 | drone | jinan_203_845_2814_39 | (3063,347)-(3212,370) | **PRIOR-FIX**：该帧上一轮已人工判读并删框（鬼影），候选仍会出，别重判 |
| 0.558 | bird | bird_0104_133_2138_520 | (2142,733)-(2182,750) | |
| 0.522 | bird | bird_0104_142_175_1520 | (175,2134)-(270,2159) | |
| 0.482 | drone | bird_0105_235_1148_1520 | (1446,2090)-(1483,2119) | |
| 0.472 | bird | bird_0104_35_724_499 | (1327,872)-(1363,889) | |
| 0.458 | bird | 20261201142256844_bird_0101_2984_2538_1234 | (2841,1631)-(3036,1657) | |
| 0.443 | bird | bird_0105_270_1137_1442 | (1518,2030)-(1576,2058) | |
| 0.443 | bird | bird_0104_99_1802_672 | (1970,828)-(1999,846) | |
| 0.437 | bird | bird_0104_153_2296_491 | (2578,687)-(2620,705) | |
| 0.423 | drone | bird_0105_350_1631_1520 | (1631,2108)-(1645,2155) | |
| 0.407 | bird | 200m_drone+bird_1205_2324_1520 | (2637,2137)-(2651,2160) | 框贴 4K 下边界 |

`cls_mismatch` 6 条：4 条模型判 drone 而 GT 是 bird（全在 `bird_0105`），2 条反向。

## 复核拼图

每格 **原生 640**（未缩放），4×3；绿=drone GT、橙=bird GT、**红框+`?conf`=候选**；
caption = 窗名 + 候选数（+ `PRIOR-FIX`）。

- [missed_no_gt_p00.jpg](images/2026-12-16-missed-scan/missed_no_gt_p00.jpg)（候选按 conf 降序前 12 窗）
- [missed_no_gt_p01.jpg](images/2026-12-16-missed-scan/missed_no_gt_p01.jpg)（其余 11 窗）
- [missed_cls_p00.jpg](images/2026-12-16-missed-scan/missed_cls_p00.jpg)（类错候选 6 窗）

工作原件在 `projects/drone/detect_crops_640/review/`（该目录不进 git），
上面三份是复制到文档同级的副本，便于报告独立查看。
清单：`projects/drone/detect_crops_640/review/missed_candidates.csv`（含 4K 坐标，可回映射）。

## 已知局限

- 拖尾碎块：中心 pad 只压 GT ± 8px 内的碎块，离 GT 较远的拖尾检出仍可能进候选，需人眼区分。
- 候选来自模型输出，**模型漏检的目标不会出现在候选里**，故 24 是下界不是全量。
- `jinan_203_845` 那条是已决鬼影，说明候选集包含"此前人工否定过的目标"，PRIOR-FIX 只覆盖留有备份的帧。

## 下一步

第 2 步（给 `qc_grid_review.py` 加补框：窗上拖框 → 反映射 4K → 写 GT + 窗库 → 标记待重建）
**等用户看完候选量级再决定**，本轮未实现。

## 复现

```bash
python3 qc_missed_scan.py --selftest      # 10 组纯核用例，末行 ok
python3 qc_missed_scan.py                 # 全量扫描（约 10s 推理）
python3 qc_missed_scan.py --render-only   # 只重出图/重算计数，不重跑推理
```