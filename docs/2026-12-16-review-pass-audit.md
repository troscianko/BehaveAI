# 人工复核一轮后的标注变更对账（2026-12-16 14:10）

对象：`projects/drone/detect_crops_640`（v2 窗库）+ 真相源 `projects/drone/annot_motion/labels`。
工具：`qc_grid_review.py`（用户 12:55–14:00 自行复核一遍）。本文只报可数项与实测输出，
**框的语义判读归用户**，本文不评判某个框该不该存在。

## 1. 账本（`gt_fixlog/2026-12-16/verdicts.tsv`）

163 条，12:55:24 → 14:10:04（末 9 条是本次修复写入的）。

| 动作 | 笔数 | 对 GT 的影响 |
|---|---|---|
| `add` 拖拽补框（新建 GT 行） | 81 | +81 行 |
| `link` 链接已有 GT 进窗 | 39 | 0（不新建 GT 行） |
| `relabel` 改类 | 21 | 0（只改类别 token） |
| `delete` 删框 | 12 | −12 行 |
| `UNDO` 撤回 | 1 | +1 行（还原一次删除） |
| `repair-cls` / `repair-bg` 本次修复 | 2 / 7 | 0（只动派生侧） |

备份 147 份（GT 57 / 窗 txt 89 / manifest 1）。

## 2. 现状（实测）

- GT：**857 帧 / 1125 活框**（drone 579 / bird 546）。
- 窗库：1364 扇，manifest 1550 行 = kept 1153 + bg 396 + dropped_edge 1。
- **引用恒等式**：kept 1153 = 1101 个不同 GT 目标 + 51 个"被第二扇窗再引用一次" + 1 个 orphan。
  每目标被引用窗数分布 `{1: 1050, 2: 51}`。
- 覆盖缺口：GT 1125 − 已覆盖 1101 = **24 框**。无窗帧共 45 帧，逐帧查明分两类：
  - **24 帧是建库（10:41）之后新增的**（12-16 11:41–11:51）：视频 `0103` 21 帧 +
    `200m_drone+bird_964/965/966` 3 帧，每帧 1 框，**正好就是这 24 框**；4K 图全部存在。
  - **21 帧是建库前就有的空标帧**（12-14/12-15，0 框）：未被 bg 抽样选中故无窗，属正常，不是缺口。
  - 老帧里有 GT 却无窗引用的：**0 帧 / 0 框**。
  ⇒ 这 24 框不是漏标，是窗库没重建。
- 强制几何核对（绕过 mtime 门控，对全部 1153 框做 GT→窗反映射）：**1 处不符，即那个 orphan**。
- 重复 GT 对 0 / 越界框 0 / 尺寸异常 0。

### orphan（1 处，合法状态）

`jinan_203_845_2814_39.jpg` gt_idx=0：GT 行已被删（上一轮用户判为鬼影），窗库未重建。
工具画灰框标 `(orphan)` 并拒改，重建即消失。**不是新缺陷。**

## 3. 抓出并已修的三处工具缺陷

用户这一轮改动本身三处一致、几何未动；不符项全部由**工具**产生。

### 缺陷 A：`relabel` 没做多窗同步（2 处类不符）

`delete` 早前已改成"从所有引用窗一并移除"，`relabel` 漏了同一条规则：
只改操作窗的窗 txt + manifest，GT 改了，**同帧别扇窗留旧类**。

实测两例（链接 → 改类的组合触发）：

| 窗 | gt_idx | GT 类 | 窗 txt 类 | 触发序列 |
|---|---|---|---|---|
| `bird_0105_275_921_1520.jpg` | 1 | 0 drone | 1 bird | 13:32:16 link 进本窗 → 13:33:00 在 `1195_1432` 窗改 bird→drone |
| `bird_0105_277_959_1520.jpg` | 2 | 1 bird | 0 drone | 13:32:40 link 进本窗 → 13:32:47 在 `1230_1432` 窗改 drone→bird |

21 笔 relabel 中 **14 笔**动的是被多窗共享的 GT 行，只有这 2 笔恰好在此之前发生过 link，
所以暴露出来的是 2 处而不是 14 处。

修法：`relabel` 先收集同帧所有 `gt_uid == 该 GT 行` 的窗，逐窗改窗 txt 行首 token +
manifest `label` + 内存框，`paths`/`_snapshot` 覆盖全部涉及窗（一次 `u` 全还原）。

### 缺陷 B：往背景空窗补框后 `bg` 行不删（7 扇）

`_append_box` 只追加 kept 行，该窗原有的 `bg` 行留着 ⇒ 同一扇窗既是负样本又是正样本。
7 扇：`200m_drone+bird_1205_2324_1520`、`bird_0105_235_1148_1520`、`bird_0105_267_719_1520`、
`bird_0105_277_959_1520`、`bird_0105_350_1313_1520`、`bird_0105_351_1269_1520`、
`bird_0105_351_2993_1311`。多 bg 行 0 扇。

修法：`_append_box` 追加 kept 前先删该窗的 `bg` 行；`audit` 新增"bg 与 kept 共存 / 多 bg"判据。

### 缺陷 C：备份跨进程被覆盖（13 份 GT + manifest）

`_backup` 只用进程内 `self.backed` 去重，磁盘上同名备份**直接覆盖**。
用户 13:20 重启复核器后，13 个 GT 文件的"首改前原文"被中间态覆盖
（例 `bird_0105_278`：首改 13:34:51，备份 mtime 13:58:46），`manifest.csv` 同理
（备份 mtime 13:31:55 vs 首改 12:55:24）。

**这 13 份原始内容已不可从本工具恢复**（`projects/` 不进 git，无其它备份目录）。
账本逐笔记录了动作与坐标，必要时可据账本反推。修法：磁盘上已存在同名备份就不再写。

## 4. 数据修复（`--repair`）

以 **GT 为真相源**修派生侧，**从不动 GT**；默认只报方案，`--apply` 才落盘。
落盘前另存 `gt_fixlog/2026-12-16/pre_repair_1409/`（manifest + 2 扇窗 txt）。

- 2 处类不符 → 窗 txt + manifest 改成 GT 的类；
- 7 扇的多余 `bg` 行 → 删除。

修复后 GT 文件 mtime 全部早于 14:05（实测 0 个被改），确认 GT 未被触碰。

## 5. 验证输出（真实执行）

```
$ python3 qc_grid_review.py --selftest
ok
$ python3 qc_missed_scan.py --selftest
ok
$ python3 build_detect_crops.py --selftest
ok
$ python3 qc_grid_review.py --audit
{ "ok": true, "kept": 1153, "crop_lines": 1153, "orphans": 1, "stale": 0,
  "windows": 1364, "problems": [] }
$ python3 qc_grid_review.py --ini /tmp/qc_drive2/proj/... --drive --no-resume
drive ok  悬停/删除/撤回/改类/拖拽补框/翻页 全通过  页 0->1/91  改动 0
```

强制几何核对 / 覆盖恒等式（独立脚本，非 audit 门控）：

```
GT files modified after 14:05 : 0
load warns: 0
forced geometry check: 1153 boxes, 1 mismatches
   ('jinan_203_845_2814_39.jpg', 0, 'orphan')
bg+kept coexist : 0
multi-bg        : 0
rows total      : 1550  kept: 1153  bg: 396
GT 活框总数 1125   被窗库引用(去重) 1101   未覆盖 24
  其中 建库后新增帧 45 帧 / 24 框
       老帧但无窗引用 0 帧 / 0 框
每目标被引用窗数分布: {1: 1050, 2: 51}
```

（上表"45 帧"是**无窗帧**总数；按 mtime 细分后只有 24 帧是建库后新增，另 21 帧是建库前的空标帧，
详见第 2 节。45 帧的 4K 图全部存在，重建不会因缺图跳过。）

### 新增回归用例（selftest 30 → 35 组）

| T | 断言 | 旧实现 |
|---|---|---|
| T31 | 改类同步同帧所有引用窗；重载后 audit 仍绿；`u` 四处逐字节还原 | **FAIL**（别窗窗 txt 未同步） |
| T32 | 往 bg 窗 `add` 后该窗只剩 kept 行；`u` 后 bg 行回来 | **FAIL** |
| T33 | 往 bg 窗 `link` 后 bg 行消失且 GT 一字不动 | 同 B 根因 |
| T34 | `--repair` 默认只报方案不写盘；apply 后 audit 绿、GT 未动；`u` 还原 | 新增能力 |
| T35 | 重启进程后二次改动不覆盖首改前备份 | **FAIL** |

RED 已实证：把三处改动分别还原成旧行为后跑 selftest，各自在 T31 / T32 / T35 断言处 FAIL。

## 6. 重建已执行（2026-12-16 15:39，用户确认"0103 标完了，直接重建"）

`python3 build_detect_crops.py --ini projects/drone/BehaveAI_settings.ini`，**73 秒**
（提速详见 `docs/2026-12-16-hot-proposals-speedup.md`，原需 ~30 分钟）。

```
frames=857 images=1397 (target 998 + bg 399) | bg 纯度除名 842 / 同原点去重 358
GT 对账: 1125 = kept 1123 + dropped 2  | labels 行数吻合 | 尺寸异常 0
```

重建后验收：

```
$ python3 qc_grid_review.py --audit
{ "ok": true, "kept": 1123, "crop_lines": 1123, "orphans": 0, "stale": 0,
  "windows": 1397, "problems": [] }
load warns: 0
跨 split 同名重复: 0   split 与 manifest 不符: 0
GT 活框 1125  已覆盖 1123  未覆盖 2   无窗帧 22
kept 按 split: {'train': 947, 'val': 176}
```

- **那 1 个 orphan 已消失**（`jinan_203_845` 鬼影窗不再存在）；
- **先前未覆盖的 24 框已全部进窗**；剩余未覆盖 2 框即 `dropped_edge`（贴边规则丢弃，1125 = 1123 + 2）；
- 无窗帧从 45 降到 22，全是空标帧未被 bg 抽样选中，属正常。

### 重建暴露并修掉的建库 bug

第一次重建失败于自身断言 `labels 行数 1177 != kept 1123`。根因：陈旧件清扫的判活键
**只有窗名、没带 split**。新增 24 帧让 `assign_runs` 段边界移动、**51 扇窗 train/val 归属翻转**，
旧副本因同名被判"活"而留下 ⇒ 同一扇窗同时进 train 和 val（泄漏），1123 + 错 split 的 54 行 = 1177。
已改判活键为 `(split, 窗名)`，抽出 `sweep_stale()` + 回归用例 `_selftest_stale`
（RED 实证：旧键只移 2 个文件、新键移 4 个）。重建后跨 split 重复实测 **0**。

## 7. 待用户决定

- 本轮所有改动仍**未提交**（`qc_grid_review.py`、`qc_missed_scan.py`、`anno_suggest.py`、
  `proposal.py`、`BehaveAI_annotation.py`、`BehaveAI_classify_track.py`、`build_detect_crops.py`、docs）。