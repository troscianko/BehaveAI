# 修复：`move_to_expected` 靠 glob 猜产出目录，会删掉刚训好的权重（2026-12-16）

文件：`BehaveAI_classify_track.py`（单文件修复，计划门豁免）

## 用户反馈

问"GUI Train 按钮产出的 best.pt 会不会覆盖 crop 流水线的 best.pt"时顺带查出。
两条流水线产出目录不同（`model_primary_motion/train/` vs `runs/<name>/`），**不会互相覆盖**；
但查调用面时发现全帧那条自己的搬运逻辑会毁掉自己的产出。

## 根因

`move_to_expected(project_path, run_name="train", runs_root="runs")` 用
`glob('runs/detect/**/train')` → 退化到 `glob('runs/**/train')`，
取 **mtime 最新**的目录当"本次训练产出"，然后 **`shutil.rmtree(dst)` 再 `shutil.move(src, dst)`**。

三个事实叠起来必然出错：

1. `BehaveAI.py:execute_script` 用 `cwd=str(self.current_project)` 启动子进程 ⇒ cwd = `projects/drone`；
2. motion 训练传 `project='model_primary_motion'`（相对路径），ultralytics 直接写进
   `projects/drone/model_primary_motion/train`，**不会**在 `runs/` 下产生新候选；
3. 项目里躺着无关陈旧残留 `projects/drone/runs/detect/model_primary_static/train/`
   （12-14 18:54，259 MB yolov8m 静态件，`args.yaml` 里 `data: static_annotations.yaml`）。

⇒ 那个静态残留成为**唯一匹配**，被当成"本次产出"搬进 motion 目录，
**刚训好的 motion 权重先被 rmtree 删掉**。之后 Annotate/批处理把静态件当 motion 件加载，
下次重训还会从它热启动（`start_weights = final_backup/train/weights/best.pt`），越滚越错。

旧件可从 `model_primary_motion_backupN`（已有 5 个）找回，**新训的那份找不回**。

## 沙箱复现（修前，真实目录布局）

```
before: motion best = MOTION-FRESH
Moved YOLO training output: 'runs/detect/model_primary_static/train' -> 'model_primary_motion/train'
after : motion best = STATIC-259MB
static 残留还在吗: False
```

## 修复

搬运不再猜，改由调用方传入 ultralytics 本次真正的产出目录：

```python
def move_to_expected(project_path, save_dir, run_name="train")
# 两处调用改为：
move_to_expected(project_path, str(getattr(model.trainer, 'save_dir', '')))
```

- `save_dir` 为空/不存在 → 打印警告返回 None，**目标目录一字不动**（旧实现会照删）；
- `save_dir` 已等于目标 → 直接返回，不做任何文件操作；
- 只有确实拿到别处的产出目录时才 `rmtree(dst)` + `move`（此时 dst 是旧模型，训练前已 copytree 备份）。
- 删掉 glob 猜测与 `runs_root` 参数、以及依赖它的空祖先目录清理（纯修饰，且已无 `runs_root`）。

方案未与用户逐条确认，属"把猜改成问"的最小修复；用户指示"需要修改"。

## 用例

`python3 BehaveAI_classify_track.py --selftest`（新增 `--selftest` 早期分支 + `_selftest_move_to_expected`）

| M | 断言 | 旧实现 |
|---|---|---|
| M1/M3 | 产出已在期望位置 + 项目里有无关陈旧 `runs/**/train` 残留 → 权重不变、残留不被搬走 | **FAIL** |
| M2 | 产出确实在别处 → 搬过来替换旧目录，源目录消失，无关残留仍在 | **FAIL**（签名不同，glob 找不到） |
| M4 | `save_dir` 为 `''` / `None` / 不存在 → 返回 None 且目标一字不动 | **FAIL**（会 rmtree） |

修后同一沙箱场景：

```
before: motion best = MOTION-FRESH
返回: model_primary_motion/train
after : motion best = MOTION-FRESH
static 残留仍在: True
```

## 验证输出（真实执行）

```
$ python3 BehaveAI_classify_track.py --selftest
ok
$ python3 anno_suggest.py --selftest
ok
$ python3 build_detect_crops.py --selftest
ok
$ python3 qc_grid_review.py --selftest
ok
$ python3 qc_missed_scan.py --selftest
ok
```

## 未做的事

- **没有删除/移动那个 259 MB 静态残留**。修好后它不再有害；要清理请单独确认（属破坏性操作）。
- 没有跑完整 GUI Train 流程复现（只复现了函数在真实布局下的行为 + 修后对照）。
- 未提交。