# 2026-12-18 运动伪彩尾端定向加亮 + 取帧对齐修复 + 窗库重建重训 plan

分支 `feature/motion-tail-gain-seek-fix`（从 `feature/anno-crop-detect` 切出）。
用户诉求五项：①尾端定向加亮改渲染代码 ②确认并修 seek 错位 ③按 `rgb_multipliers = 8,6,6`
刷 `annot_motion/images` ④重建 640 窗库 ⑤重训。

**本文档为计划门。未获认可不动代码，③④⑤ 属破坏性重建，另行确认。**

## 一、已确证事实（全部只读实测）

| 事实 | 证据 |
|---|---|
| 渲染链有**三份独立实现**，须同步改 | `motion_render.py:78-84`、`BehaveAI_annotation.py:2169-2175`、`Regenerate_annotations.py:210-216` |
| 训练域是 `6,6,6`，不是混合域 | 200m 同窗同帧 68 窗（早 30 + 晚 38）**68/68 最近邻 6,6,6**，MAD 0.29 / 0.98 |
| 当前 ini `10,6,8` 是纯域偏移 | 同 30 窗：红占优 20.4% → **61.9%**，R/B 1.18 → 1.88 |
| 全抬红增益损失帧龄分辨力 | 红饱和占比 4%→12%→17%→25%，可分辨级数 15→13→12→10 |
| 尾端定向加亮原型成立 | 蓝绿逐字节不变；白像素 49→49；改变像素 `d1` 最大 15，未改变像素 `d1` 最大 220 |
| **seek 错位确认（input 原件）** | drone100/200/300 各 4/9 采样点偏 −1，**最早 1881**，≤1509 正常 |
| 建库不做像素校验 | `build_detect_crops.py` 零处视频解码；`:343` imread 已存 jpg，`:385` 直接切片 |
| 目标窗原点与配色无关，背景窗有关 | 目标窗 GT 中心聚类 `:38-50`；背景窗热区 `:101-106` |
| v9 训练配方 | `yolo26n.pt` 冷启动，epochs 100，batch 16，imgsz 640，seed 0，hsv 用默认 h .015 / s .7 / v .4 |
| 现有规模 | 标注 2083 帧（train 1643 / val 440）；窗库 3466（train 2906 / val 560） |
| 基线自检 | `python3 motion_render.py --selftest` → `ok` |

## 二、阻塞项：③ 照现状跑是**空跑**

| # | 阻塞 | 证据 | 后果 |
|---|---|---|---|
| B1 | `clips/` **空目录**（0 项），而 Regenerate 按名字在 `clips_dir` 找视频 | `Regenerate_annotations.py:443-452`；ini `clips_dir` 指向 `projects/drone/clips`；`input/` 有 39 支 | 2083 帧全部 `Video not found` 跳过 |
| B2 | Regenerate **不处理视频别名** | 全文无 `video_alias` 引用；`:441` 用 `'_'.join(parts[:-1])` 当文件名 | **1126/2083 帧（54%）**前缀在 `input/` 无同名 mp4（如 `200m_drone+bird` 270 帧、`20261205104657766_500_0103` 235 帧） |
| B3 | 帧序按**文件名字符串**排序，非帧号数值 | `:434` `sorted(base_names)` | 顺序解码修复必须先改排序，否则 `_100` < `_1000` < `_20` |
| B4 | seek 偏 −1 未修就重渲染 | 上表 | ≥1881 帧会渲染出 N−1 的内容，配 N 的标签 |

GUI 之所以没暴露 B1/B2：它只把 `clips_dir` 当文件对话框起始目录（`:277`），视频由人手选。

## 三、决策点（2026-12-18 用户已裁决）

**D1 — 视频解析（B1+B2）→ 选 (a)**：ini `clips_dir` 改指 `input/`，Regenerate 接入既有
`video_alias` 模块做反查。无新目录、无拷贝，别名走权威实现。

**D2 — 既有错位标签 → 选 (a)**：先审计出受影响帧清单与数量，**只修渲染、GT 一个字节不动**，
清单交用户逐帧决定。背景：≥~1881 帧的标签几何对应 **N−1** 画面却存成 N；修好对齐后新渲染的
N 是真 N，旧标签反而错一帧。100m 目标位移 12.6px/帧，与匹配门同量级。

**D3 — `tail_red_bonus` → 取 12**：新增 ini 键，代码默认 `0`（关闭，保持现行为）。
实测 12 档：龄7 红 72→132，饱和像素不增（4%），蓝绿逐字节不变、白头保住。

## 四、任务拆分

### T1 RED：尾端加亮不变量用例
- 路径 `motion_render.py` `_selftest()`
- 加断言：`tail_red_bonus=12` 时 ①蓝绿与 `bonus=0` 逐字节相同 ②白像素数不变
  ③改变像素的 `d1` 最大值 ≤ 阈值 ④旧段红严格变亮。
- 验证 `python3 motion_render.py --selftest` → 旧实现因无该 kwarg **TypeError（RED）**
- 提交点 `test(motion): 尾端定向加亮不变量 RED`

### T2 GREEN：MotionRenderer 实现
- 路径 `motion_render.py`：`__init__` 增 `tail_red_bonus=0.0`；`_strip_job` 在 if/else 之后、
  `cv2.merge` 之前加
  `red = cv2.add(red, cv2.convertScaleAbs(cv2.subtract(d2, d1), alpha=self.tb_gain))`（`tb_gain` 非零时）；
  `_reference` 同步加参（它是逐位 oracle）。
- 验证 `python3 motion_render.py --selftest` → `ok`
- 提交点 `feat(motion): 红通道叠加 bonus*(d2-d1)，只提旧段`

### T3 三链一致
- 路径 `BehaveAI_annotation.py`（ini 读取 ~`:190`；渲染 `:2169-2175` 之后）、
  `Regenerate_annotations.py`（params ~`:70`；渲染 `:210-216` 之后）
- 新增用例：同一灰度序列 + 同参数，三链输出逐字节相同（当前**无此守卫**）。
- 验证 `python3 motion_render.py --selftest` → `ok`
- 提交点 `feat(motion): 三处渲染链同步 tail_red_bonus + 一致性守卫`

### T4 ini 默认值
- 路径 `projects/drone/BehaveAI_settings.ini`：`rgb_multipliers = 8,6,6`、新增 `tail_red_bonus = 12`
- 注意 ini 属未跟踪数据目录，**不入库**；改动在文档里记明。
- 验证 重启 Annotate 后由你走查一帧（我无法代判观感）
- 提交点 无（数据文件）

### T5 Regenerate 顺序取帧（修 B3+B4）
- 路径 `Regenerate_annotations.py`：`:434` 排序改 `(video_name, frame_num, split, base_dir)`；
  `generate_base_images` 的 `VideoCapture`+`set` 换成按 video 缓存的顺序推进解码
  （参照 in-repo 既有正确实现 `crop_dataset.py:253-276`：仅目标 < 指针时 `set(0)`）。
- RED 用例：真实视频 late 帧（≥1881），顺序窗末帧 md5 == 从 0 顺序解码的第 N 帧。
  旧 seek 路径得 N−1 → FAIL。做成 `--probe-video PATH`  opt-in，不进默认 selftest（慢）。
- 验证 `python3 motion_render.py --selftest` → `ok`；
  `python3 Regenerate_annotations.py --probe-video projects/drone/input/drone100_20261211105959016_0103.mp4` → `ok`
- 提交点 `fix(regen): 顺序推进取帧替 seek，修后段偏 −1`

### T6 视频解析（D1 选 a）
- 路径 `Regenerate_annotations.py:441-452` + ini `clips_dir` 改指 `input/`
- 接 `video_alias.parse_aliases` / `resolve_video_label` 做**反向**查（ini 是"文件名:GT前缀"，
  Regenerate 要的是 GT前缀→文件名）。现有 14 条别名。
- 实测覆盖：可解析 **2039/2083 帧（97.9%）**，无法解析从 1126 降到 **44**，
  且 44 帧全是 `jinan_203`(43) / `jinan_204`(1)——**源视频已删，不可恢复**，属已知缺口。
- RED 用例：`200m_drone+bird` 前缀解析到 `drone200_20261214142959321_0103.mp4`；
  34 个前缀中 32 个可解析，剩余 2 个必须**显式报出**而非静默跳过。
- 验证 `python3 video_alias.py --selftest` → `ok`；
  `python3 Regenerate_annotations.py --dry-run`（若无此开关则本任务一并加）
- 提交点 `fix(regen): 别名反查 + 视频目录解析，2039/2083 帧不再静默跳过`

### T7 既有标签错位审计（只读，产清单）
- 新增 `qc_frame_align.py`：对每个标注帧比"seek 窗末帧"与"顺序第 N 帧"，输出受影响帧清单
- **不写任何 GT**
- 验证 `python3 qc_frame_align.py --selftest` → `ok`；真实项目跑出清单
- 提交点 `feat(qc): 标注帧对齐审计，只读产清单`

### T8 GUI 顺序取帧（风险较高，单独一棒）
- 路径 `BehaveAI_annotation.py:2131-2136`
- 改持久 capture + 前进解码；后退跳转时 `set(0)` 重进。前向导航反而比现状省 19 帧重解码。
- 验证 selftest + **由你在 GUI 里走查**（我无法代判）
- 提交点 `fix(anno): 取窗改顺序推进，显示帧与标称帧对齐`

### T9 备份 + 重渲染（破坏性，需单独确认）
- 先 `annot_motion/images` 与 `annot_static/images` 全量备份到 `_backup_<ts>/`（纯拷贝，不动 GT）
- 再 `python3 Regenerate_annotations.py projects/drone/BehaveAI_settings.ini`
- 验证 2083 帧全部产出、无 `Video not found`；抽查同窗 MAD 与旧图差异符合预期
- 提交点 无（数据）

### T10 重建窗库 + 重训 + 对拍（破坏性，需单独确认）
- `python3 build_detect_crops.py --ini projects/drone/BehaveAI_settings.ini`（先 `--dry-run` 看账）
- 旧窗库先备份；`_stale/` 清扫会移动文件，需确认
- `python3 train_detect_crops.py --data projects/drone/detect_crops_640 --base weights/yolo26n.pt --epochs 100 --name crop_motion_pure_v10`
- 对拍 v9：同集同 GT，报 mAP50 / mAP50-95 / P / R / per-class；**权重不自动切换**，由你决定
- 验证 建库三条恒等式 + `uncovered_frames=0`；训练 `metrics.json` 落盘
- 提交点 `docs: v10 重训对拍（尾端加亮 + 对齐修复 + 8,6,6）`

## 六、T9 前置硬门（踩过一次，写成检查项）

**备份必须逐流核验后才能启动覆写。** 首次执行
`cp -a annot_motion/images annot_static/images detect_crops_640 dest/` 报了 exit 0，
但 `cp` 按 **basename** 落盘：两个源都叫 `images`，全部拷进同一个 `dest/images`，
后拷的 annot_static 覆盖了 annot_motion。结果备份 1.8G（应为 3.6G）、
张数看着完全正常（1643/440），**只有抽样 md5 对原目录才暴露**。

⇒ 重渲染前的核验清单，任一不过不得启动：
1. 备份体积 ≈ 源体积之和（`du -sh` 两侧对）
2. 每个源目录单独比张数（`images` 这种同 basename 的必须分开放）
3. **逐流抽一张算 md5 与源一致**——只比张数不够，本例张数是全的
4. `--dry-run` 先过一遍解析与排除，确认 work 条目数与预期相符

重做版用显式目标路径：`dest/annot_motion/images`、`dest/annot_static/images`、`dest/detect_crops_640`。

## 七、T9/T10 就绪状态

| 项 | 值 |
|---|---|
| v9 基线（旧 val） | mAP50 0.9228 / mAP50-95 0.4504 / P 0.8701 / R 0.8884 |
| v9 per-class | drone mAP50 0.9596 (support 143)、bird 0.8859 (269) |
| v9 权重 md5 | `0de9910d5ad5e8b738bf5eeade0e79a9` |
| 对拍口径 | v9@旧val（已有）、**v9@新val**（域偏移代价）、**v10@新val**（重训收益）；后两条同集才可比 |
| 坏流 | `bird_20260610145113980_0101`：53 帧经复验可解码且对齐 N，已重渲染，不排除 |
| 取帧 | `--align-audit`：805 帧取 N−1、1214 帧取 N |
| 坏流 | `bird_20260610145113980_0101` 53 帧已用 `--other-as-n` 按 N 重渲染（见上） |
| 预计墙钟 | 重渲染 ~50 分钟（memo 后）；建库数分钟；训练 v9 用时 33 分钟 |

**2026-12-18 追加的顺序约束（重要）**：审计测的是"旧 seek 路径会产出什么"，
不是"这张存图实际由什么产出"。若先修 GUI（T8），之后新标的帧本身就是真 N，
再套用"off-1 → 取 N−1"会反过来弄错。**故 T9/T10 必须排在 T8 之前**，
让全部既有标注都处于"修 GUI 之前"这一代；T8 完成时须记下时间戳，
供后续审计区分两代标注。

**关键事实更正**：GUI 显示并落盘的都是窗口末帧（`:1866` / `:1036`），
故 seek 偏 −1 时**图与标签都描述 N−1 画面、彼此一致**，只有文件名索引错一帧。
逐帧检测训练并未被 seek 缺陷污染。真正的风险是"修对齐 + GT 不动 + 重渲染"
三条同时成立 ⇒ 新图变真 N 而标签仍指 N−1，造出错配。

T1→T2→T3→T4（配色，已交付）
→ T5→T6（Regenerate 能跑通，已交付）
→ T7（审计清单）→ T7b（审计驱动取帧，已交付）
→ **确认后** T9→T10（重渲染 + 建库 + 重训）
→ 最后 T8（GUI，你走查）

## 结果

### 已完成（截至 2026-12-18，分支 `feature/motion-tail-gain-seek-fix`）

| 任务 | 提交 | 验证输出 |
|---|---|---|
| 计划 | `86b50dd` | — |
| T1 RED | `fbfd38d` | `TypeError: unexpected keyword argument 'tail_red_bonus'` |
| T2 实现 | `1e23dde` | `python3 motion_render.py --selftest` → `ok` |
| T3 三链共用 | `5287275` | `--selftest` → `ok`；`py_compile` 两文件 ok |
| T4 ini | 未跟踪不入库 | `mul [8,6,6] tail_red_bonus 12.0`；龄0–3 红 255/255/224/192 **一个数没动**，龄7 96→156；蓝绿逐字节不变；白像素 98→98；红饱和 98→98 |
| T5 RED 探针 | `fd55a8f` | drone100 **3/7 偏 −1**，最早 2005 |
| T5 顺序取帧 | `886013d` | drone100/200/300 各 **7/7 ok** |
| T6 解析 | `b89e6ae` | `--dry-run`：可解析 **4078/4166**，无法解析 88 帧全为 jinan_203/204（源视频已删） |
| T7 审计工具 | `a79deec` | `--selftest` → `ok`；drone100 **206 帧中 169 off-1（82%）**、37 ok |
| T7b 审计驱动取帧 | `941b9fc` | `--selftest` → `ok`（ok/off-1/缺帧/判定不明四例） |

ini 改动（未跟踪，已备份 `BehaveAI_settings.ini.bak.20261218-160941`）：
`rgb_multipliers = 8,6,6`（用户先前已改）、新增 `tail_red_bonus = 12`、
`clips_dir` 由空的 `clips/` 改指 `input/`。

### T8 GUI 方向键提速（2026-12-18 提前做，用户裁决取零风险方案）

**实测现状**：每按一次方向键约 2000ms。构成（drone200 input 原件，4K，
`setNumThreads(2)`，5 次中位数，不含推理与界面缩放）：
seek 426 + 读20帧 378 + 灰度/4K拷贝 386 + EMA差分 717 + 末尾配色 82。
配色只占 4%，因为它在逐帧循环之外只跑一次。

**否决顺序取帧提速的实测依据**：
- seek 偏移是**单次永久跳变**：≤~1500 为 0，≥~1520 恒 −1，非周期性，无精确锚点。
- 半帧时间戳补偿在 1520/2000/2959 正确但在 1500 变 **+1**；`FRAMES+1` 后段对前段 +1。
  **没有一个公式跨边界都成立。**
- 从 seek 锚点顺序前进：跨越 ~1536 后与"重新 seek"**永久差一帧**
  （1480–1560 连续 81 帧对拍，25 帧不一致且此后全不一致）。
- 完全不 seek（只 `set(0)`）正确但跳转昂贵：`read` 18.3ms/帧 → 第2000帧 **37s**；
  `grab` 7.5ms/帧 → **15s**。
- 真增量 EMA（携带真实历史）~140ms 但**改图像域**：最大差 160、48% 像素不同、
  **热像素集变 3864 个**，会改候选窗，须连同重训才能做。

**采纳方案①：已访问帧 LRU 缓存**（`anno_navcache.py` + `BehaveAI_annotation.py`）。
命中直接恢复 `motion_image`/`fr`/`raw_buf`，零解码零渲染 ⇒ 来回切帧瞬时。
**帧语义完全不变**（含既有 −1），故不动训练域、不产生两代标注，
T9/T10 与 T8 的先后顺序约束因此解除。
新键 `nav_cache_frames` 默认 4，设 0 关闭。
标签加载抽成 `_load_labels_or_suggest` 供两条路共用，返回值精确复刻原
`need_`/`last_anim_draw` 语义。

安全性已核：全文仅 1 处 `VideoCapture`（一进程一支视频），帧号作键不串味；
`padded_crop` 与 `load_labels_and_masks_for_item` 都只读入参，故按引用存数组安全；
只缓存背景图不缓存 boxes，标注编辑不污染缓存。

验证：`python3 anno_navcache.py --selftest` → `ok`；`py_compile` ok；
五个 selftest 全 `ok`。**GUI 实机走查未做，需用户确认**（新帧仍 ~2000ms，
只有回访才快；无已存标注的帧仍要叠推理）。

### T7 全量对齐审计结果（2039 帧 / 32 支，清单 `projects/drone/frame_align_audit.tsv`）

| 判定 | 帧数 | 占比 |
|---|---|---|
| ok | 1214 | 59.5% |
| off-1 | **805** | **39.5%** |
| other | 20 | 1.0% |

off-1 按 split：train 645 / val 160。

**错位是每支视频一个阈值，不是随机的。** 21 支同时有两种判定的视频里，
**21/21 全部满足"所有 ok 帧号 < 所有 off-1 帧号"，零例外**。阈值大多落在 1500–1650
（drone100 1430→1568、`20261205104657766_500_0103` 1558→1565、`bird_0104` 1582→1588），
与"帧号→时间戳换算舍入累积过半帧"的机制吻合。
⇒ 后续复审只需每支定位一个阈值，不必逐帧 seek 探测（前提：单调性在未采样帧上也成立，
当前证据只覆盖已标注帧）。

按 off-1 数排序的分支表见 TSV；要点：
- 100% 错位：`20261128170856609_bird_0104`(23)、`20261201142256844_bird_0101`(21)、
  `20261201142256844_bird_0102`(19)、`drone500_20261211112559019_0102`(62/63)
- 0% 错位：`20261205104857766_500_0103`(7)、`bird_20260902185704384_30304`(40)、
  `bird_20260902185704384_30306`(18)、`bird_20261206160457868_0102`(27)、
  `cloud_*`(8+10)、`drone350_*`(21)
- 覆盖最多的 `200m_drone+bird` 270 帧仅 14% 错位

### 新发现：`bird_20260610145113980_0101` 源视频损坏

HEVC 解码报错：`cu_qp_delta 124 outside valid range [-26,25]`、`Could not find ref with POC 23`、
`Error constructing the frame RPS`。容器声明 2989 帧，实际只能连续解出 **2894** 帧。
该支 53 个标注帧中 33 个 ok、**20 个 other**：seek 出的帧与顺序解码的 N…N−4 **全不匹配**。
两条路径各自均可复现（各测两次逐位相同），但互不相等。

**2026-12-18 晚复验（用户判断成立）**：53 个标注帧全部可正常解码（20/20 帧/窗）；
其静态图与顺序解码逐帧比对，**53/53 最佳匹配 N**（N vs N−1 优势中位数 0.25，无负值）。
`other` 来自坏流解码的像素级差异（MAD ~1.1，随时间漂移），**不是换帧**。
故新增 `--other-as-n <前缀>` 显式开关，对这些帧按 N 重渲染：32.5 秒完成 53 帧，
红通道均值 14.1→31.7，静态图仍对齐 N（MAD 1.07），GT 一个字节未动。
早先"整支排除"的处置随之撤销，该前缀重新进入 v10 数据集。

### jinan_203 / jinan_204 已从训练数据集移除（2026-12-18 用户裁决）

源视频已删、别名建不起来（`--dry-run` 报无法解析），这 44 帧既无法重渲染也无法参与对齐
修复，留在集里就是 44 帧停在旧渲染域且帧序不可核验的样本。审计表合计 **2039 帧 = 原 GT
2083 − 这 44 帧**，正好互为印证。

处置是**隔离而非真删**：264 个文件（`annot_motion`/`annot_static` 各 labels/masks/images ×
train/val，273MB、**43 个 GT 框**）用同盘 `os.replace` 移入
`projects/drone/_gt_removed_20261218-175951/`，目录结构原样保留并附 `MANIFEST.tsv` 逐条清单。
不敢走 `gio trash` 的原因：预渲染备份 `_pregen_bak_20261218-172245` 里**只有 images，没有
labels/masks**，这 43 框是全仓库唯一副本。

移动后核验：GT 真相源 2083 → **2039**（train 1601 / val 438），原目录零残留。
`detect_crops_640` 仍有 86 个 jinan 窗 + 86 行 manifest，属预期孤儿——T10 重跑建库时由
`build_detect_crops.py:403` 的 `sweep_stale` 自动移进 `detect_crops_640/_stale/<ts>/`，
不需手工清（手工清反而会让 manifest 与窗库先对不上）。

**副作用（重要）**：val 从 440 → **438** 帧（jinan 占 2 帧）。v9/v10 对拍必须统一用移除后的
新 val，不能拿旧 val 指标当基准。

### T9 首跑发现：顺序取窗是 O(帧号) 重解（2026-12-18）

T9 首跑（17:23 启动）速率只有 **2–3 帧/分（~20 s/帧）**，按此推算全量要 7 小时以上，
与"~50 分钟"估计差一个量级。根因在 T5 的顺序取窗：窗口 20 帧，而相邻标注帧间距仅 1–4，
`_collect_window` 在 `ptr > start_frame` 时 `set(0)` 重来 ⇒ **每个目标帧都从 0 解码到
目标帧**，总解码量随帧号线性涨（全量约 277 万次解码，实际只需约 6 万次）。

处置：停掉首跑（已写 271 帧，重跑时逐位等价覆盖），改为保留最近 span 帧的滚动缓存，
仅回跳到缓存外才 `set(0)`；帧内容不变。提交 `8ce8cad`：
- `--selftest` 新增 `_selftest_window`：80 帧合成视频、16 个重叠目标，逐位比对 + 解码量
  上限（旧实现 616 帧解码 → 断言 FAIL，新实现 46 帧）。
- `--probe-video drone100_..._0103` → **9/9 ok**（含 ≥1881 帧）。
- 18:41 重启实测：**100 帧 / 136 秒 ≈ 1.36 s/帧**，全量 1986 帧预计 **~45 分钟**。

单帧剖析（4K、drone100 第 1991–2001 帧、空闲机）发现剩余大头在渲染循环：20 帧每帧都
算 3 路 `absdiff` 并拷贝整幅 4K，但最终只用末帧差分；且 `save_empty_frames=true` 时同帧
motion/static 两条 work 项会重复灰框与写盘。优化（提交 `52b0b6a`）：
- 中间帧只推进 EMA 状态，差分只在末帧算；去掉逐帧整幅拷贝与调用方的多余 `.copy()`；
  `apply_grey_boxes/apply_blocking_boxes` 本身已内部拷贝，故不改变输入。
- 同帧第二条 work 项按 `(base_name, split)` 整项跳过。
- `_selftest_render`：独立参考实现逐位对拍（含 `tail_red_bonus`）。
- 实测单帧完整路径 **0.424 → 0.200 s**，motion 图 **10/10 逐字节一致**。

剩余理论下限是每支视频从 0 预热解码（31 支共 69,670 帧 × ~10.6 ms ≈ 12.3 分钟）+
渲染 1986×0.2 s ≈ 6.6 分钟，全量预计 **~19 分钟**（无法用 seek 跳过，seek 有 −1 缺陷）。

**T9 完成（19:03–19:23）**：motion / static 各 **1986** 张，日志 0 条异常（无 `Could not
generate` / `Video not found` / `Insufficient`），`Elapsed 1150.1 s`（19.2 分钟），与估算一致。
抽查 drone100 的 245、395、2932（off-1 → 目标 2931）：现场重渲染与磁盘图 md5 **完全一致**。

### T10 建库完成（2026-12-18 19:55）

- 备份：`_bk_detect_crops_640_20261218-193446`（437M = 437M，2906/560 张，抽样 md5 一致）。
- 建库：2039 帧 → **4267 窗**（target 2587 + bg 1680）；bg 纯度除名 12011、同原点去重 10115。
  GT 3050 = kept_unique **3027** + dropped **23**；kept 行 3220（多窗引用 193）；labels 行数吻合；尺寸异常 0。
- 对账 `qc_grid_review --audit`：`ok=true`、orphans 0、stale 0、**uncovered_frames 0 / uncovered_rows 0**。
- 旧窗由 `sweep_stale` 移入 `detect_crops_640/_stale/20261218-195512/`（1766 张，含 jinan 与 bird_0101 的旧窗；
  同盘移动可回滚，另有整库备份）。
- 磁盘张数：train 3562 / val 705。
- **v9 @ 新 val**（域偏移基线）：mAP50 **0.6954** / mAP50-95 **0.3023** / P 0.6855 / R 0.6908；
  drone mAP50 0.6182（support 216）、bird 0.7727（281）。对比 v9@旧val 0.9228 即改域代价。
- v10：`crop_motion_pure_v10`，yolo26n 冷启动、100 epochs、batch 16、imgsz 640、seed 0。

### T10 重训完成与对拍（2026-12-18 20:44）

| 指标 | v9 @ 旧val（560 窗） | v9 @ 新val（705 窗） | **v10 @ 新val** |
|---|---|---|---|
| mAP50 | 0.9228 | 0.6954 | **0.8725** |
| mAP50-95 | 0.4504 | 0.3023 | **0.4962** |
| Precision | 0.8701 | 0.6855 | **0.8373** |
| Recall | 0.8884 | 0.6908 | **0.8705** |
| drone mAP50（support） | 0.9596 (143) | 0.6182 (216) | **0.9014 (216)** |
| bird mAP50（support） | 0.8859 (269) | 0.7727 (281) | **0.8436 (281)** |

- **同集可比的是后两列**：重训收益 mAP50 +0.177 / mAP50-95 +0.194 / P +0.152 / R +0.180。
  v9@旧val 与 v10 不可直接比（val 集合与窗口数都变了）。
- v10 权重：`projects/drone/runs/crop_motion_pure_v10/weights/best.pt`，
  md5 `77a969ff67cc8e40a7324d869e7568f3`。**未切换**，等用户判读。
- v9 权重 md5 `0de9910d5ad5e8b738bf5eeade0e79a9`（未动）。

**落位（2026-12-18 20:47，用户裁决切到 v10）**：ini `crop_suggest_model` 指向稳定路径
`runs/crop_motion_pure/weights/best.pt`。切换时发现该文件实际是 **v8**（md5 `7ddaafc…`），
**v9 从未落位**。已备份 `best.pt/last.pt → *.bak.20261218-204703`，复制 v10 的 best/last，
md5 `77a969ff…` 一致；smoke 预测：`names={0: drone, 1: bird}`、1 det conf 0.867。
**需重启 Annotate 生效**（运行中的 GUI 进程仍持有旧模型）。

### 待办

- ~~坏视频 `bird_20260610145113980_0101` 的处置~~ → 复验后撤销排除，已用 `--other-as-n` 按 N 重渲染 53 帧
- ~~T9 重渲染~~ → 已完成：1986 帧，19.2 分钟，抽查 md5 一致
- ~~T10 建库~~ → 已完成：4267 窗，审计全绿
- v10 重训：已完成（v10@新val mAP50 0.8725 / mAP50-95 0.4962），权重未切换，待用户判读
- T8 GUI 实机走查（用户）
- GUI GOP 缓存 + YUV 直取灰度 → 交接文档
  `docs/plans/2026-12-18-gop-decode-cache-plan.md`（独立会话执行）
- v9/v10 对拍表、用户判读结论
- 隔离区 `_gt_removed_20261218-175951/` 的最终清理：**等 v10 指标确认后再 `gio trash`**——
  在那之前它是那 43 个 GT 框的唯一副本