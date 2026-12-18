# Settings GUI 暴露 crop640 建议框开关 计划

日期：2026-12-16　产物：`BehaveAI_settings_gui.py` 增量
前置：`motion_suggest_mode` / `crop_suggest_model` / `crop_suggest_conf` 已在 ini 与代码侧落地并验证。

## 需求

在 Settings GUI 里加上这三个键，用户在界面上就能切 fullframe / crop640，不用手改 ini。

## 现状实测（两个必须先处理的发现）

### 发现 1：GUI 保存会**删掉**它不认识的键

`BehaveAI_settings_gui.py:1202` 起 `new_default = {}` 从空字典重建，
`:1329` `self.cfg._defaults.clear()` 后 `update(new_default)` ⇒ **凡未进 new_default 的键一律消失**。

程序化核对（ini 51 个 DEFAULT 键 vs GUI 覆盖 47 个，已计入 `CLASS_GROUPS` 的 f-string 键）：

```
保存后会丢失的键: ['crop_suggest_conf', 'crop_suggest_model',
                   'motion_suggest_mode', 'video_label_aliases']
```

**正好是我这两轮新加的 4 个键。** 也就是说：用户只要在 Settings GUI 点一次保存，
crop640 开关和刚验证好的 6 条视频别名**全部被抹掉**（别名没了就回到 519 帧 GT 断链）。
这不是"顺手加控件"能绕过的，必须同批修。

### 发现 2：保存会丢注释

`:1333` `self.cfg.write(f)` 是 configparser 的写法，**不保留 `;` 注释**。
属既有行为（不是本次引入），但我在 ini 里写的窗几何理由、别名同源验证出处会在首次保存后消失。

## 设计

| # | 决策 | 理由 |
|---|---|---|
| D1 | `new_default = dict(self.cfg.defaults())` 起手，再用 GUI 值覆盖 | **根因修法**：未托管键一律保留，未来新增键也不会被抹。托管键全部被显式覆盖，行为不变 |
| D2 | 只加 3 个控件，`video_label_aliases` **不加控件**，靠 D1 保住 | 用户没要求编辑别名；加控件是范围扩张。D1 已保证不丢 |
| D3 | 保存前用 `anno_suggest.resolve_suggest_mode` 校验 | 复用已有语义，不另造一套校验；与 Annotate 启动闸同口径 |
| D4 | mode=fullframe 时把 model/conf 两个控件置灰 | 避免"改了 conf 怎么没生效"的困惑；纯显示态，不写盘 |
| D5 | 校验失败弹 messagebox 并**中止保存** | 与既有 `_validate_paths` 同模式 |
| D6 | **注释丢失不在本次范围** | 改保存写法会触及所有键的落盘语义，超出"加控件"。理由已在 docs 留档。要做另开一轮 |

## 控件（tab3 `Model type`，接在 row 10 之后）

| row | 标签 | 控件 | 变量 |
|---|---|---|---|
| 11 | Motion suggest mode | Combobox `['fullframe','crop640']` readonly | `motion_suggest_mode_var` |
| 12 | Crop suggest model | Entry width 60 | `crop_suggest_model_var` |
| 13 | Crop suggest conf | Spinbox 0.01–0.99 step 0.01 | `crop_suggest_conf_var` |

三者都接 `_set_dirty`；mode 变化时刷新 D4 的置灰态。

## 任务拆分

| # | 内容 | 确切路径 | 验证 | 提交点 |
|---|---|---|---|---|
| B1 | 纯核 `suggest_fields_from_ini(d)` / `suggest_fields_to_ini(mode, model, conf, oriented)` / `merge_defaults(existing, managed)`；RED 用例 S1–S6 | `BehaveAI_settings_gui.py` 顶部纯函数区 + `__main__` 里 `--selftest` 早分支 | `python3 BehaveAI_settings_gui.py --selftest` | `feat(settings): crop 建议框字段纯核与默认合并` |
| B2 | **D1 根因修**：`new_default` 改为从现有 defaults 起手 | `:1202` | S1/S2 用例 + B4 往返实测 | `fix(settings): 保存不再抹掉未托管的 ini 键` |
| B3 | tab3 三控件 + load_ini 填充 + new_default 写入 + D3 校验 + D4 置灰 | `:771` 后、`load_ini` ~`:900`、save ~`:1226` | 语法检查 + B4 | `feat(settings): GUI 切换 fullframe/crop640` |
| B4 | 真实 ini 副本往返实测：读→改 mode→保存→重读，断言 4 个键都在且别名逐字不变 | `/tmp/settings_roundtrip.py`（一次性） | 输出贴进 `## 结果` | 无（取证） |

## 用例清单（`--selftest`，末行 `ok`）

| S | 断言 | 修前 |
|---|---|---|
| S1 | `merge_defaults` 保留未托管键（`video_label_aliases` 逐字不变） | **FAIL**（现实现从空字典重建） |
| S2 | `merge_defaults` 中托管键以新值覆盖旧值 | 基线 |
| S3 | `suggest_fields_from_ini` 缺省 → fullframe + 默认件路径 + 0.25 | RED（函数不存在） |
| S4 | `suggest_fields_to_ini` crop640 → 三键齐全且值正确 | RED |
| S5 | 非法 mode / conf 越界 / crop640+oriented → ValueError（复用 anno_suggest 语义） | RED |
| S6 | fullframe 时不校验 crop 键（conf 写错也不影响默认路径） | RED |

## 验证

```bash
python3 BehaveAI_settings_gui.py --selftest
python3 anno_suggest.py --selftest
python3 video_alias.py --selftest
```

B4 往返实测（真实 ini 的**临时副本**，不动真配置）：
读 → 把 mode 改成 crop640 → 走真实保存路径 → 重读，断言
①三个 crop 键值正确 ②`video_label_aliases` 逐字未变 ③其余 47 个键值未变。
另跑一次"不改任何东西直接保存"，断言 51 个键值全等（注释丢失已知，单独记）。

## 不做的事

- 不改保存写法去保注释（D6）。
- 不给 `video_label_aliases` 加编辑控件（D2）。
- 不动 Annotate / 批处理侧代码，不动 GT / 窗库 / 模型。
- 不提交。

## 结果

B1–B4 全部完成，**未提交**。产物：`BehaveAI_settings_gui.py` 增量
（3 个纯核函数 + S1–S6 用例 + `--selftest` 早分支 + tab3 四行控件 + 加载/保存/校验/置灰 + D1 根因修）、
`docs/2026-12-16-settings-gui-crop-switch.md`。

### D1 数据丢失修：RED 已在真实保存路径上实证

把 `new_default = dict(self.cfg.defaults())` 还原成 `{}` 后走真实 `on_save`：

```
--- 不改任何东西直接保存
  键 51 -> 50   丢失 ['video_label_aliases']
```

修复后同一路径 51→51、零丢失。

### B4 往返实测（真实 ini 临时副本，真实 on_save）

```
不改任何东西直接保存 : 键 51->51  丢失[]  变更{}          => 51 键值全等
切成 crop640 后保存  : 键 51->51  丢失[]  只改 mode        => 别名与其余键逐字不变
非法 conf(1.5) 保存  : 键 51->51  变更{}  弹 showwarning   => 非法值未落盘
```

真实项目 ini 未被触碰（4 键仍在，mode 仍 fullframe）。

### 全套 selftest（真实执行）

```
BehaveAI_settings_gui / anno_suggest / video_alias / proposal /
build_detect_crops / qc_grid_review / qc_missed_scan / BehaveAI_classify_track
—— 全部 ok
```

### 与计划的偏差

- 校验守卫初版放在 `_validate_paths()` 前，但 `new_default` 构建更早，
  非法 conf 会先抛 ValueError 而非弹窗。**已前移到 `on_save` 最前**，B4 第三例转绿。
- tab3 多加一行说明文字（row 14），交代 crop640 语义与 box_shape 限制。
- D6 未做（注释丢失），已在文档"已知代价"节明写。