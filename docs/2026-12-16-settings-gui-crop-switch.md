# Settings GUI 暴露 crop640 开关 + 修保存抹键（2026-12-16）

计划：`docs/plans/2026-12-16-settings-gui-crop-switch-plan.md`

## 需求

在 Settings GUI 里加 `motion_suggest_mode` / `crop_suggest_model` / `crop_suggest_conf`，
界面上就能切 fullframe / crop640，不用手改 ini。

## 顺带修掉的既有数据丢失 bug（必须先修）

`on_save` 从 `new_default = {}` **空字典重建** DEFAULT，再 `_defaults.clear()` + `update()`
⇒ **凡未进 new_default 的键一律被抹掉**。

程序化核对（ini 51 键 vs GUI 覆盖 47，已计入 `CLASS_GROUPS` 的 f-string 键）：
保存会丢失 `crop_suggest_conf` / `crop_suggest_model` / `motion_suggest_mode` / `video_label_aliases`
——正好是前两轮新加的 4 个。别名被抹掉就回到 519 帧 GT 断链。

**修法（根因，一行）**：`new_default = dict(self.cfg.defaults())` 起手，再用 GUI 值覆盖。
未托管键一律保留，托管键全部显式覆盖、行为不变，以后新增键也不会被抹。

**RED 实证**（把该行还原成 `{}` 后走真实 `on_save`）：

```
--- 不改任何东西直接保存
  键 51 -> 50   丢失 ['video_label_aliases']
```

## 界面

tab3「Model type」row 11–14：

| row | 控件 |
|---|---|
| 11 | Motion suggest mode — Combobox `fullframe / crop640`（readonly） |
| 12 | Crop suggest model — Entry(60) |
| 13 | Crop suggest conf — Spinbox 0.01–0.99 step 0.01 |
| 14 | 说明文字：crop640 是热区聚类 4K 原生 640 窗逐窗推理，只支持 box_shape=boxes |

- **fullframe 时后两个控件置灰**（`_sync_suggest_state`），避免"改了 conf 怎么没生效"。
- 保存前用 `anno_suggest.resolve_suggest_mode` 校验（**与 Annotate 启动闸同一语义**，不另造一套），
  失败弹 messagebox 并中止保存。守卫放在 `on_save` **最前**——
  初版放在路径校验前，但 `new_default` 构建更早，非法值会先抛异常，已前移。
- `video_label_aliases` **不加控件**（用户没要求编辑），靠上面的根因修保住。

## 验证输出（真实执行）

### B4 往返实测（真实 ini 的临时副本，走真实 `on_save`）

```
--- 不改任何东西直接保存
  键 51 -> 51   丢失 []   变更 {}   弹窗 []
  => 51 键值全等 OK
--- 切成 crop640 后保存
  键 51 -> 51   丢失 []   变更 {'motion_suggest_mode': ('fullframe','crop640')}
  => 只改 mode，别名与其余键逐字不变 OK
--- 非法 conf 应被拒绝保存
  键 51 -> 51   丢失 []   变更 {}
  弹窗 [('showwarning', ('Invalid motion suggest settings', 'crop_suggest_conf=1.5 越界，须在 (0,1)'))]
  => 非法值未落盘 OK
```

真实项目 ini 未被实测触碰（4 个键仍在，`motion_suggest_mode = fullframe`）。

### 全套 selftest

```
BehaveAI_settings_gui      ok
anno_suggest               ok
video_alias                ok
proposal                   ok
build_detect_crops         ok
qc_grid_review             ok
qc_missed_scan             ok
BehaveAI_classify_track    ok
```

### 用例 S1–S6（`BehaveAI_settings_gui.py --selftest`）

未托管键逐字保留（**旧实现 KeyError，RED 实证**）｜托管键覆盖｜缺省 fullframe+默认路径+0.25｜
crop640 三键齐全｜非法 mode/conf 越界/空路径/oriented+crop640 拒绝｜fullframe 下不校验 crop 键。

## 已知代价（未在本次处理）

`self.cfg.write(f)` 是 configparser 写法，**不保留 `;` 注释**——既有行为，非本次引入。
ini 里的窗几何理由与别名同源验证出处会在首次 GUI 保存后消失（**值不受影响**，
理由已在 `docs/2026-12-16-anno-crop-suggest-switch.md` 与 `docs/2026-12-16-video-label-alias.md` 留档）。
改保存写法会触及所有键的落盘语义，超出本次范围，需另开一轮。

## 未做

- 不保留注释（见上）。
- 不给 `video_label_aliases` 加编辑控件。
- 不动 Annotate / 批处理侧代码，不动 GT / 窗库 / 模型。
- 未提交。