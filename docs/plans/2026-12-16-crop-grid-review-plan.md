# 窗库快速复核器（多宫格 + 悬停改框 + 双写 GT）计划

日期：2026-12-16　分支：master　产物：`qc_grid_review.py`

## 需求（用户原话）

1. 多宫格显示；2. 每格一帧 640×640；3. 框出目标 + 显示 class name；
4. 鼠标移到目标框上可操作：删除框 / 撤回 / 修改 class name；5. 修改后默认写回 GT；6. 无操作即默认正确。

## 用户拍板的三项决策

| 决策 | 选择 |
|---|---|
| 写回策略 | **GT + 窗库双写**：改 `annot_motion/labels`（真相源）+ 同步该窗 `labels/*.txt` + `manifest.csv` 行 |
| 复核范围 | **全部 1364 窗**（964 目标 + 400 bg 空窗），`--only target/bg` 可过滤 |
| 布局 | **5×3 原生 640 宫格 + 620 宽放大镜侧栏**（屏 3840×2160，无缩放） |

## 调查已坐实的四个事实（决定实现细节）

1. **338/1031 kept 行的 `manifest.split` ≠ GT 所在目录 split**——`assign_runs` 重排划分，
   窗按新 split 落盘而 GT 仍在原目录。回映射必须按帧名跨 `train/val` 建索引，否则 1/3 写不回。
2. **`gt_idx` 是 `load_frame_gt` 过滤后列表的下标**，不是文件行号（`len(parts)<5` 或 `cls>=nc` 的行被跳过）。
   必须复刻同一过滤规则求 `valid_lines[gt_idx]`。
3. **窗 txt 行序 == manifest 中该窗 kept 行序**（`build_detect_crops.py:227-253` 同一 `w['gts']` 顺序写出，
   且建库断言 `labels 行数 == kept`）。故窗内第 i 个 kept 框 ↔ 窗 txt 第 i 行，**位置映射**，不做几何猜匹配。
4. **图像极暗**：crop 均值 0.31、p99=6、max=255。raw 显示肉眼近乎全黑（上一版 `qc_review_gui.py` 被删的判读根因之一）。
   目检对比 raw / gamma0.45 / p99.9 线性 / p99.9+gamma0.7 后取 **gamma 0.5 为默认**，`c` 键三档循环。
   另：bird 框在 640 窗内仅 ~10×25 px，必须有放大镜（侧栏 2.5×）。
5. **已存在 1 扇孤儿窗** `jinan_203_845_2814_39.jpg`：GT 行被上一轮复核删掉、窗库未重建。
   孤儿框单独着色，删除只清窗库侧，改类拒绝（无 GT 行可改）。

## 设计

- **渲染单一通路**：`render_cell()` / `render_panel()` 是纯函数（numpy→BGR），Tk 只贴图，`--smoke` 用同一函数出 PNG。
  悬停只重绘受影响的 1~2 格（640² cv2 操作 ~ms 级），不做 canvas item 与 cv2 两套画框逻辑。
- **悬停即选中**：鼠标移到框上 → 该框高亮 + 侧栏放大镜对准它；移开后选中保持，
  所以侧栏按钮/右键菜单/热键都作用于"最后悬停的框"。
- **操作**：右键菜单（删除 / 改 drone / 改 bird / 撤回）+ 热键 `d` `1` `2` `u`；
  翻页 `Space/PageDown/→`、`PageUp/←`、`Home/End`；`c` 对比度；`q/Esc` 退出。
- **安全**：任一文件首次被改前，原文备份到 `projects/drone/gt_fixlog/<date>/files/`，
  名字加前缀（`gt_` / `crop_` / `manifest.csv`）避免覆盖上一轮遗留备份；每笔追加 `verdicts.tsv`；
  撤销栈按"动作"整体恢复三处文件 + 内存窗状态。
- **末框删除**：窗 txt 变空文件，manifest 该行转 bg 形式（`gt_idx=-1,label=background,status=bg`，坐标清空），
  保住 `kept 行数 == labels 行数` 恒等式，窗图不作废（成为负样本）。
- **进度**：`gt_fixlog/<date>/progress.json` 记页码与已改笔数，重启可续（无操作=正确，不记流水）。
- **对账**：`--audit` 重算三条恒等式（manifest kept == 窗 txt 总行数；每 kept 行能命中 GT 行且类名一致；
  每窗 txt 行数 == 该窗 kept 数），双写后必须全绿。

## 任务拆分

| # | 内容 | 路径 | 验证 | 提交点 |
|---|---|---|---|---|
| T1 | 索引/回映射核心 + RED 用例 T1-T3、T8 | `qc_grid_review.py` | `python3 qc_grid_review.py --selftest` | `feat(qc): 窗库复核器回映射核心` |
| T2 | 双写编辑 + 备份 + 撤销 + RED 用例 T4-T7 | 同上 | 同上 | `feat(qc): 双写 GT/窗库/manifest + 撤销` |
| T3 | 渲染纯函数 + 命中/分页 + RED 用例 T9-T12 | 同上 | 同上 | `feat(qc): 宫格渲染与放大镜纯核心` |
| T4 | Tk 宫格 UI（悬停/右键/热键/进度） | 同上 | `--smoke` 出图目检 | `feat(qc): 5×3 宫格复核 UI` |
| T5 | 真实数据临时副本上 relabel→undo 逐字节对拍 + `--audit` | 临时目录（不入库） | audit 三恒等式全绿 | 并入 T4 |
| T6 | 文档：本计划 `## 结果` + 数据集 README 用法节 | `docs/plans/`、`detect_crops_640/README.md` | 人工 | `docs(qc): 复核器用法与结果` |

## 用例清单（`--selftest`，末行 `ok`）

T1 跨 split 索引｜T2 `gt_idx`→行号（含无效行过滤）｜T3 窗 txt 位置映射｜T4 删除双写+备份｜
T5 改类双写（几何字节不变）｜T6 末框删除转 bg｜T7 撤销三处逐字节还原｜T8 孤儿窗删/改类行为｜
T9 stretch 值域与暗部提升｜T10 放大镜 clamp｜T11 分页与 `--only` 过滤｜T12 命中测试（框内/外/重叠取最小）

## 结果

产物：`qc_grid_review.py`（1250 行，含 17 组 selftest）。**未提交**，等用户决定。

### 验证输出（真实执行）

```
$ python3 qc_grid_review.py --selftest
ok

$ python3 qc_grid_review.py --audit
{ "ok": true, "kept": 1031, "crop_lines": 1031,
  "orphans": 1, "stale": 0, "windows": 1364, "problems": [] }

$ python3 qc_grid_review.py --smoke /tmp/grid_final.png
页 1/91  窗 1364  图 3760x1920  -> /tmp/grid_final.png
audit ok=True kept=1031 crop_lines=1031 orphans=1

$ python3 qc_grid_review.py --ini /tmp/qc_drive/proj/BehaveAI_settings.ini --drive --no-resume
drive ok  悬停/删除/撤回/改类/翻页 全通过  页 0->1/91  改动 0

$ python3 build_detect_crops.py --selftest
ok
```

`--drive` 用 Tk `event_generate` 驱动**真实回调**（不是绕过 UI 直调核心），在真实数据的临时副本
`/tmp/qc_drive/proj` 上跑：悬停选中 → `d` 删除（GT/窗 txt/manifest 三处都变）→ `u` 撤回（三处逐字节还原）
→ `2` 改类（GT 与窗 txt 首 token 变 1）→ `u` → `Next` 翻页。真项目 GT 全程零写入
（`gt_fixlog/2026-12-16/` 只多出 `progress.json`，无 `files/` 备份目录）。

### 真机目检（截图判读，非仅"能编译"）

- 5×3 原生 640 宫格 + 560 侧栏在 3840×2160 上完整放下，四个按钮不被切。
- gamma 0.5 默认档下目标与拖尾可判；raw 档几乎全黑（复现上一版被删的判读根因）。
- 悬停 bird 框（26×39px）→ 侧栏自适应 2.4× 放大，框内目标可辨。
- `--only bg` 400 窗 / 27 页、`--split val` 220 窗 / 15 页，过滤下 audit 仍自洽。

### 计划外但必须做的两项加固（调查中发现的真实风险）

1. **并行标注闸**：`BehaveAI_annotation.py`（PID 1490652）正在实时写 GT——同一会话内三次统计
   GT 帧数 833→842→843。若复核器按加载时的内存模型回写，会覆盖用户刚标的框。
   故每个模型记 `(mtime_ns, size)`，写前校验，陈旧即拒写并提示按 `r` 重载（T16）。
2. **建库后几何漂移闸**：GT 在建库之后被移动过时，`gt_idx` 仍有效、类名仍一致，但窗里画的框
   已不是那个 GT 框——照删照改会伤及无辜行。故对"GT 比 manifest 新"的帧读 4K 图头取尺寸
   （只读受影响的帧，避免 850 帧全读 3.8s），反映射比对 >0.6px 即标 `stale`（红框 + 拒写 + audit 计数，T17）。
   当前真实数据 `stale=0`、`orphans=1`（即已知的 `jinan_203_845`）。

### 已知边界

- 本工具**不加框**（按用户规格只做删除/改类/撤回）。`--only bg` 目检已见若干 bg 窗含未标亮目标，
  需回标注工具补标后重建窗库。
- 末框删除会把该窗 manifest 行转 bg 形式以保住恒等式；窗几何本身不重算，
  彻底一致仍需 `build_detect_crops.py` 重建。