# 2026-12-18 GOP 解码缓存 + YUV 直取灰度 交接/执行计划

**用途：交接给独立会话执行。本文自包含，接手前不需要翻聊天记录。**
基线分支 `feature/motion-tail-gain-seek-fix`（本文提交即基线）；仓库 `BehaveAI/`。
建议新 worktree 基于该分支切出，不占主仓；主树未跟踪的 `projects/`、`runs/`、`weights/` 一律不碰。

## 一、目标与非目标

**目标**
- G1：为 GUI（`BehaveAI_annotation.py`）与批量链（`Regenerate_annotations.py`）加 **GOP 级解码缓存**：
  缓存“上一 GOP + 当前 GOP”，GOP 内 ±N 导航零解码；跨 GOP 只解新增的一段。
- G2：**退役 `anno_navcache.py`**（用户裁决：GOP 缓存数据更全，nav cache 冗余）。
- G3：**视频输入时直取 Y 作为灰度**（用户裁决）。依据：`lum_weight = 0`，伪彩只由帧差构成，
  gray 的绝对值不进入输出，只经 `absdiff/EMA` 参与。
- G4：可选地，用 **PTS→帧号** 真索引替代 OpenCV 的 `POS_FRAMES` 记账，从而在“新标注代”上根治 seek 错位。

**非目标（本轮不要做）**
- 不改伪彩公式、不改 `rgb_multipliers / tail_red_bonus / expA / expB / frameThreshold` 语义。
- 不改 GT、不重标、不切换权重。
- 不重跑 T9 全量重渲染（已完成），除非你证明新路径会改变像素——那就先停下来问用户。

## 二、用户裁决（原话要点）

1. “nav cache 逻辑可以退役，因为 GOP 缓存的数据更多。”
2. “YUV 直取灰度我还是希望如果是视频输入的时候使用，因为 `lum_weight` 实际上是 0，
   伪彩色生成时其实是使用的帧差数据，不是直接使用的 gray 数据。”
3. 更早的裁决：seek 有 −1 缺陷，`Regenerate_annotations.py` 必须顺序解码保真；
   `bird_20260610145113980_0101` 最初整支排除，后经复验改为 `--other-as-n` 按 N 重渲染。
4. 2026-12-18 G1 口径裁决：接受“**31 支正常视频走 GOP 快路径 + bird_0101 整支顺序兜底**”。
   坏流 seek 路径在架构上无法复现顺序解码（见 §结果 T2），不要求其快路径逐位相等，
   只要求兜底路径在 53 个标注帧上两次独立解码一致。

## 三、可信现状基线（2026-12-18 实测，可直接引用）

### 3.1 视频/流参数（drone100 / drone500 / bird_0101 三支一致）
| 项 | 值 |
|---|---|
| 编码 | HEVC Main，`yuvj420p`（8bit **全范围**），元数据 bt709 |
| 帧率 | `600000/23977 ≈ 25.024`（bird 一支为 `500000/19981`） |
| GOP | 3000 帧 / 120 关键帧 = **25**（抽样 3/3；**不得硬编码**） |
| 起始 PTS | `0.646 s`（零帧不是 0） |
| PTS 间隔 | 多数 40ms，有 39/41ms 抖动 ⇒ 任何 fps 公式都会漂 |

### 3.2 取帧与索引（关键）
- `capture.set(CAP_PROP_POS_FRAMES, 2000)` 实际返回 **第 1999 帧**；2500→2499、2975→2974。
- 该帧 `cap.get(CAP_PROP_POS_MSEC) = 79.910`，恰好 = 真实 PTS 80.556 − 起始 0.646。
  ⇒ **`POS_FRAMES` 不可信，`POS_MSEC` 可信（毫秒量化）**。
- 从关键帧 2000 起解 25 帧 vs 顺序解码 1999–2023：**25/25 逐位一致**（该流闭 GOP 行为）。

### 3.3 YUV 直取灰度
- `CAP_PROP_CONVERT_RGB=0` 对 `yuvj420p` 会告警
  `Unknown/unsupported picture format: yuvj420p, will be treated as 8UC1`，
  返回 `(2160,3840)` 的 **Y 平面，色度被丢弃**。
- 同一 OpenCV 解码下，**Y 与 `cvtColor(BGR2GRAY)` 逐位相等**（MAD 0、max 0）。
- ffmpeg raw I420 的 Y 与 OpenCV 的 gray：MAD 1.05 / max 2（不同解码路径）。
- I420→BGR：`cvtColor(I420)` MAD 7.88（limited-range 假设）；自写全范围 BT.709 重建 MAD 0.63 / max 3、
  仅 4.6% 像素逐位相等 ⇒ **BGR 无法逐位重建**，静态图/缩放窗/show_mode 仍须走 OpenCV 正常解码。

### 3.4 当前配置与渲染公式
- `projects/drone/BehaveAI_settings.ini`：`lum_weight = 0.0`、`motion_threshold = 0`、
  `primary_static_classes = 0`（静态流关闭）、`rgb_multipliers = 8,6,6`、`tail_red_bonus = 12`。
- 运动图 = `mul × (tb/tr/tg)`（chromatic tail）+ 尾端红加亮；`gray` 只经 `absdiff/EMA` 进入。
- 窗口：`base_N=20`（由 `expB=0.85` 推到），`frame_skip=0`，窗口 = 连续 20 帧。

### 3.5 性能现状（同日实测）
| 指标 | 值 |
|---|---|
| T9 全量重渲染（1986 帧） | **1150.1 s（19.2 分钟）** |
| 单帧完整路径（4K，渲染+写盘+crops） | **0.424 → 0.200 s**（本轮优化后） |
| GUI 按键渲染链（模拟，含 seek+读 20 帧） | **1.72 → 0.86 s**（逐位一致的循环优化，尚未移植） |
| 暖解码（每视频从 0 到目标） | 31 支共 69,670 帧 ≈ **12.3 分钟** |
| nav cache | 只对回访帧生效，首次访问 ~1–2 s；每项约 550MB，默认 4 项 |

### 3.6 本轮已完成、不要重做
- T1–T5/T7b/T8/T9（`8ce8cad`、`52b0b6a`、`3cc0b3e`、`941b9fc` 等）与 T10 建库：
  - 窗库 `detect_crops_640`：**4267 窗**（train 3562 / val 705），`qc_grid_review --audit` 全绿（`uncovered_frames=0`）。
  - 备份：`_bk_detect_crops_640_20261218-193446`、旧窗 `_stale/20261218-195512/`、图备份 `_pregen_bak_20261218-172245`。
  - v9 @ 新 val：mAP50 0.6954 / mAP50-95 0.3023 / P 0.6855 / R 0.6908。
- v10 训练（`crop_motion_pure_v10`）：交接时可能刚结束，先看
  `projects/drone/train_v10.log` 与 `projects/drone/runs/crop_motion_pure_v10/metrics.json`；
  **权重不自动切换**。

## 四、链路地图（别重造）

| 环节 | 文件 / 入口 | 现状 |
|---|---|---|
| 批量取窗 | `Regenerate_annotations.py:126 _seq_cap` / `:153 _collect_window` | 滚动缓存（最近 span 帧），顺序推进；已修 O(帧号) |
| 批量渲染 | `Regenerate_annotations.py:252 generate_base_images` | 只算末帧差分；与 GUI 链逐位对拍由 `_selftest_render` 守 |
| 对齐 | `:509 align_target(..., other_as_n)` | `ok→N`、`off-1→N−1`、坏流白名单 `other→N` |
| 审计表 | `projects/drone/frame_align_audit.tsv` | 2039 帧：ok 1214 / off-1 805 / other 20 |
| GUI 渲染循环 | `BehaveAI_annotation.py:2130 _loop_body` | seek 到 `N−19`，读 20 帧；每帧 3 路 absdiff |
| GUI 缓存 | `BehaveAI_annotation.py:2149` 读 / `:2212` 写；`anno_navcache.py` | LRU 4 帧，只对回访生效（本轮要退役） |
| GUI 按键 | `BehaveAI_annotation.py:1849 key_step` | 只改 `frame_number`/`frame_updated`，30ms tick 渲染 |
| 建议框 | `anno_suggest.crop_detect_suggestions`（crop640） | 无标注帧叠加 ~57ms；与本任务无关 |
| 窗库审计 | `qc_grid_review.py --audit` | 三恒等式 + uncovered |

## 五、设计

### 5.1 新模块 `gop_decode.py`（建议）
1. `probe_video(path)`：ffprobe 导出
   - 关键帧位置（`-show_frames frame=key_frame`，按 **显示序** 的序号），
   - 全帧 PTS 列表（显示序），`start_pts`、`nb_frames`、是否检测到解码错误。
   - 结果可按 `(size, mtime)` 缓存为 JSON；不要写进 `projects/` 的 GT 目录。
2. `PtsIndex`：`index_from_msec(pos_msec + start_pts)` → 最近 PTS 的序号（毫秒量化足够，间隔 40ms）。
3. `GopFrameCache`：
   - `ensure_index(target)`：找 ≤ target 的关键帧 k，解码 `[k, next_k)`；
   - 保留 LRU=2 个 GOP（“上一 + 当前”），跨进新 GOP 时释放不再被窗口引用的旧 GOP；
   - 窗口装配按 **真索引** 取帧；视频头 `N<19`、EOF 截断按现有语义。
4. `collect_window(video, target, params, mode)`：
   - 首选 GOP 快路径；任何 PTS 查表失败/解码错误/坏流 → 回退现有
     `Regenerate_annotations._collect_window`（顺序）。
5. 逐位门：新路径输出的 20 帧必须与顺序路径 `array_equal`；不通过不得启用。

### 5.2 缓存内容与内存
- 方案 A（先落地）：缓存 **BGR**。2 GOP × 25 × 4K ≈ **1.24 GB**，替代现有 nav cache（~2.2 GB）后净值下降。
- 方案 B（Y 直取）：Y 缓存 2 GOP ≈ **415 MB**；当前帧的 BGR 需另解（见 5.4）。
  先做 A，B 作为开关增量；两者不得同时存在。

### 5.3 退役 nav cache
- `BehaveAI_annotation.py`：删除 `nav_cache.get/put` 两处调用与 `nav_cache_frames` 读取；
- `anno_navcache.py` 及其 `--selftest` 删除（或保留一个版本期并标注 deprecated，由用户定）；
- `_load_labels_or_suggest` 保留（两条路径共用）。

### 5.4 YUV 直取灰度（按用户要求）
- 约束：OpenCV raw 模式只给 Y、丢色度；BGR 无法逐位重建（见 3.3）。因此：
  - **解码 A（raw）**：`CONVERT_RGB=0`，只取 Y，喂给 `absdiff/EMA`；
  - **解码 B（BGR）**：正常模式，只为“当前帧”提供 `fr`（缩放窗 `padded_crop(fr)`、`show_mode=-1`、
    保存/标签尺寸）。B 可按需单帧解，或与 A 锁步；
  - 两路必须来自同一关键帧起点，保证帧对应。
- 前置校验（每支视频、抽样 ≥5 帧）：`Y == cvtColor(BGR2GRAY)` 逐位相等才启用；
  不相等（limited-range/10bit/不同矩阵）→ 自动回退 `cvtColor`。
- 新 ini 键 `yuv_direct_gray`（默认 `false`，验证后由用户决定置 `true`）。
- **不要**用 ffmpeg raw I420 管道的 Y 代替 OpenCV 的 Y（MAD 1.05/max 2，会改帧差域）。

### 5.5 帧号语义（阻塞项，必须先定）
GOP+PTS 给的是 **真索引**；但既有 off-1 帧的标签描述的是 **N−1 画面**（已复验）。
- Regenerate：新路径只需复现“顺序解码的第 N 帧”，配上 `align_target` 即与现有磁盘图逐位一致；
  **不要**在批量链里改成真索引渲染。
- GUI：三种策略择一，需用户拍板：
  a) 老帧套 `align_target` 映射，新帧也沿用（延续旧约定，不解决索引问题）；
  b) 设“换代时间戳”：之前用 audit 映射，之后用真 N（两代标注，需审计支持）；
  c) 只提速不改语义（按当前 seek 结果缓存，不采用真索引）。
  **未拍板前，GUI 不要合入真索引显示。**

## 六、任务拆分（每项带验证与提交点）

> 硬门：**在 §七 G1/G2 逐位门通过前，禁止往任何文档落性能结论**（只许写测量方法与原始数据）。

**T1 探测工具（只读）**
- 路径：新建 `gop_decode.py`（含 `--selftest`、`--probe-video PATH`）
- 做：关键帧/PTS 表、`POS_MSEC→索引` 查表、坏流标记
- 验证：`python3 gop_decode.py --selftest` → `ok`；
  `python3 gop_decode.py --probe-video projects/drone/input/drone100_20261211105959016_0103.mp4`
  → 复现“seek(2000)→1999、POS_MSEC 79.910、查表=1999”
- 提交点：`feat(gop): PTS→帧号探测与关键帧索引`

**T2 逐位对拍（只读）**
- 路径：`gop_decode.py --probe-video` 内加“关键帧起解 20 帧窗口 vs 顺序 `_collect_window`”逐帧 md5
- 范围：32 支（31 正常 + 坏流）各取 18 点（含 ≥1881 后段、GOP 边界 k−1/k/k+1）
- 验证：31 支全 `ok`；坏流按 §二.4 识别后验兜底自洽；正常视频任一 `other` 必须打印视频/帧号并停
- 提交点：`test(gop): 关键帧窗口与顺序解码逐位对拍`

**T3 Regenerate 快路径（灰度开关）**
- 路径：`Regenerate_annotations.py` 增加 `--gop-fast`（默认关），`_collect_window` 前置分支
- 验证：抽样帧 `md5(新)==md5(旧)`；`python3 Regenerate_annotations.py --selftest` → `ok`；
  对 3 支视频 `--only` 重渲染到临时输出后与磁盘图逐字节比对（**不覆盖正式目录**）
- 提交点：`perf(regen): GOP 快路径（默认关，逐位对拍后启用）`

**T4 GUI 缓存替换 + 退役 nav cache**
- 路径：`BehaveAI_annotation.py:2130-2214`；删除 `anno_navcache.py` 与 `nav_cache_frames`
- 验证：`python3 motion_render.py --selftest`、`python3 Regenerate_annotations.py --selftest` → `ok`；
  GUI 由用户在 Annotate 实机走查（±1、跨 GOP、滑条跳转、视频尾、缩放窗、保存）
- 提交点：`perf(anno): GOP 缓存替换 nav cache`

**T5 YUV 直取灰度（开关）**
- 路径：GUI/批量解码层；ini `yuv_direct_gray`
- 做：双路解码（Y + 当前帧 BGR），逐视频抽样校验 Y==gray
- 验证：校验脚本输出每支视频 `eq=true/false`；不等自动回退；GUI 抽样画面逐像素比对
- 提交点：`feat(decode): 视频输入 Y 直取灰度（默认关）`

**T6 文档与收尾**
- 路径：本文 `## 结果`、`memory/` 若存在；BehaveAI 无 CHANGELOG，按需补 docs
- 验证：贴真实命令输出；性能数据按 §七 G3 口径
- 提交点：`docs: GOP 缓存/Y 直取灰度 结果`

## 七、验收门

- **G1 逐位门**：31 支正常视频 × ≥9 点（实际每支 18 点）窗口 20 帧**全部逐位相等**；
  `bird_20260610145113980_0101` 解码器报 RPS/POC 错误、seek 路径无法复现顺序解码，
  按 §二.4 整支顺序兜底，并验证其 53 个标注帧两次独立顺序解码一致。
- **G2 域不变门**：T3 抽样重渲染产物与现有磁盘图 **md5 相等**；若不等，停并报告。
- **G3 性能门**（同机、同视频、p50 of ≥9 次）：
  - GUI 新帧首跳 ≤ 1.0 s（目标 0.5–0.7 s）；GOP 内 ±1 ≤ 0.5 s（目标 0.2–0.3 s）；
  - Regenerate 全量 ≤ 10 分钟（当前 19.2 分钟）；
  - 记录 p50/p90，不只看均值。
- **G4 一致性门**：`python3 qc_grid_review.py --ini projects/drone/BehaveAI_settings.ini --audit`
  仍 `ok=true / uncovered_frames=0`。
- **硬门**：G1/G2 未过，不落任何“提速 X 倍”的结论。

## 八、风险与未决

1. **GOP 不固定**：抽样 3/3 是 25，但必须逐视频探测；CRA/leading pictures 的流需额外验证。
2. **PTS 抖动/起始偏移**：必须查表，禁止 fps 公式；`POS_MSEC` 毫秒量化在本流足够。
3. **坏流** `bird_20260610145113980_0101`：PTS/解码异常，保留顺序兜底与 `--other-as-n`。
4. **两代语义**：§5.5 未拍板前 GUI 不合入真索引。
5. **Y 直取**：OpenCV raw 模式行为依赖版本/像素格式；逐视频校验，失败回退。
6. **内存**：BGR 双 GOP ≈ 1.24GB；与 nav cache 并存会到 ~3.4GB，务必先退役再上。
7. **GUI 主线程**：缓存命中后仍有 `original_frame.copy()` + 缩放/合成；实机走查确认不卡顿。

## 九、现场与恢复

- 运行中：`BehaveAI.py`（GUI，旧代码，改完需重启）；v10 训练可能刚结束（见 3.6）。
- 数据状态：GT 2039 帧（train 1601 / val 438），全部已重渲染为新域（8,6,6 + bonus 12，含 bird_0101）。
- 备份/隔离（**不要删除**）：
  - `projects/drone/_bk_detect_crops_640_20261218-193446/`
  - `projects/drone/detect_crops_640/_stale/20261218-195512/`
  - `projects/drone/_pregen_bak_20261218-172245/`（只有 images）
  - `projects/drone/_gt_removed_20261218-175951/`（jinan 44 帧，43 框唯一副本）
- 重要日志：`regen_v10.log`、`regen_bird0101.log`、`build_crops_v10.log`、`train_v10.log`。
- 环境：OpenCV 的 raw-Y 行为、ffprobe 可用性先自检；视频多在
  `/media/zhengw/thinkplus/...` 与 `/home/zhengw/videos/...` 软链下。

## 十、相关文档索引

- `docs/plans/2026-12-18-motion-tail-gain-seek-fix-plan.md`（T1–T10 全过程、审计与对拍口径）
- `motion_render.py`（`add_tail_bonus` 单一实现；`--selftest`）
- `anno_navcache.py`（待退役）
- `qc_frame_align.py`（对齐审计工具）
- `projects/drone/frame_align_audit.tsv`（2039 帧判定表）

## 结果

### T1 探测（提交 `443243b`）
- `python3 gop_decode.py --selftest` → `ok`。
- drone100：`packets=3000 kf=120 gop=25 suspect=False`；
  `set(POS_FRAMES, 2000)` 首帧 1999、`POS_MSEC=79910`、`PtsIndex=1999`；
  raw Y == `cvtColor(BGR2GRAY)`（MAD 0 / max 0）。
- 探测用 ffprobe **packet 层**（显示序 PTS + 关键帧，0.06 s/支）；`-show_frames` 需解码，33 s/支，二者结果一致。
- bird_0101 的 raw Y 与 BGR2GRAY **不完全相等**（MAD 0 / max 1）→ T5 必须逐视频校验并回退。

### T2 逐位对拍（2026-12-18）
- 32 支视频（审计表 32 个 GT 前缀）× 每支 18 点（GOP 边界 k−1/k/k+1、≥1881 后段、首尾）× 20 帧：
  **31 支全部逐位相等**。
- `bird_20260610145113980_0101`：顺序解码仅 2894 帧；从 524 起任何关键帧起解都与顺序解码
  全段不同（`Could not find ref with POC` / `Error constructing the frame RPS`），
  GOP 快路径不可用 → 整支顺序兜底；53 个标注帧两次独立顺序解码一致。
- 坏流识别不能用 `ffmpeg -v error -f null -`（实测 0 条）；须用 OpenCV 全解码抓 fd2 stderr
  （实测 192 条，`suspect=True`），与生产解码同源。
- target=2999（末 packet）两条路径均返回 19 帧，与既有 `_collect_window` 语义一致。
- 未通过 G1 前未记录任何耗时/提速数字。

### seek 语义修正（2026-12-18 深夜）
- 实测 `POS_MSEC` 在两类流上行为相反：drone500 关键帧 1525 用精确 PTS 会解出 1526
  （需 −1 ms）；bird_0101 关键帧 150 必须用精确 PTS（−1 ms 落到 149）。固定偏移不可用。
- 改为候选 `[PTS, PTS−1, PTS+1]` + 逐帧落点校验、PTS 存精确浮点；selftest 覆盖。
- 本地 9 支复验：8 `ok` + bird_0101 `fallback`。

### T3 `--gop-fast`（默认关，提交 `8b0276b`）
- `_collect_window` 前置 GOP 分支；OpenCV 全解码报 RPS/POC 错误的坏流整支禁用并回退。
- `python3 Regenerate_annotations.py --selftest` → 5 个用例全 `ok`（新增 GOP/回退等价用例）。
- A/B（临时目录，不覆盖正式产物）：本地 3 支视频 259 帧，motion+static **518/518 字节一致**。
- 与磁盘图 md5：motion 100% 一致；static 不全等。根因：**39 个 motion label 于 22:28 更新，
  晚于 19:22 的图片渲染**，而 static 灰块取自 motion label ⇒ 磁盘 static 是旧口径，
  与快路径无关（frame 65：label 框 234×22，磁盘灰块 159×23）。是否重渲染这批图待用户决定，
  **G2 的“对磁盘 md5”门因此未闭合**。
- 外部盘 `/media/zhengw/thinkplus` 于 23:14 后离线（23/32 视频不可访问），
  其余 23 支的 G1 复验待盘恢复后重跑。

---

## 附：新会话开场语（可直接粘贴）

> 读 `BehaveAI/docs/plans/2026-12-18-gop-decode-cache-plan.md`，从 T1 开始执行。
> 基线分支 `feature/motion-tail-gain-seek-fix`，建议新 worktree。硬门：§七 G1/G2 逐位门
> 未过之前不要落任何提速结论。先只做 T1/T2 的只读探测与对拍，结果贴命令原始输出。
