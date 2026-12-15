# 标注建议框改造：BE 提议 + motion 臂 cls 判定（替换全帧 640 detect 出框）

日期：2026-12-15　分支：`feature/anno-proposal-cls`（自 main 切出）
状态：待用户确认后实施

## 背景与依据

- 现状：`auto_annotate_local()` 把 4K motion_image letterbox 到 640×352 喂 detect 模型，
  30px 目标→5px、8px→亚像素，建议框在无人机场景近乎不可用（实测 val drone 召回 0.722）。
- 已实测依据（docs/2026-12-14-224-crop-vs-640-fullframe.md §六，用户已判读确认）：
  BE 提议（60/50）对 val 帧 GT 命中 36/36，motion 臂 cls top1=0.9802。
- 本档=实验 A 档的 B 档集成第一子集：只改**标注器建议框来源**，不动训练/烘图/批处理 CSV 链。

## 目标形态

```
每帧 motion_image（已有，零新增渲染成本）
  → hot_proposals(60, 50)                     ~13 个/帧
  → 提议 bbox 外扩 suggest_box_pad 裁 224（clamp 内移，复用 crop_dataset.crop_topleft 语义）
  → cls_motion best.pt 批量判定（background→不出框；drone/bird→出框）
  → 建议框几何 = 提议连通域 bbox（9px 膨胀缝尾迹后的原始热像素包络，天然覆盖拖尾段）
```

非目标：不动 orient/hierarchical 模式（继续走原 detect 路径）；不做 640-crop-detect 二级检测（留作第二阶段）；不改烘图与训练数据。

## 任务拆分

### T0 依赖：把 A 档实验分支并入 main
`proposal.py`（提议器+selftest）与裁片几何函数是主干缺件。
操作：main 上 `git merge --no-ff feature/224-crop-pipeline`，验证 `python3 proposal.py --selftest` = ok，
再从新分支吸收。
提交点：main 上的 merge commit（本 plan 的 T0 完成后在本分支记录 merge hash）。

### T1 配置键与回退（`BehaveAI_annotation.py`）
- ini 新键（[DEFAULT]）：
  - `anno_suggest_mode`：`detect` | `proposal_cls`，默认 **`proposal_cls`**（行为变更，CHANGELOG 标注；`detect` 一键回退旧路径）
  - `anno_cls_model_path`：默认 `crops_224/runs/cls_motion/weights/best.pt`（相对工程目录，解析复用 resolve_project_path 语义）
  - `anno_cls_conf`：建议框最低置信度，默认 0.6
  - `anno_hot_thresh` / `anno_min_area`：默认 60 / 50（与已验证档一致）
  - `suggest_box_pad`：bbox 外扩 px，默认 8
- cls 权重缺失时：打印 `WARN: anno cls model not found ... falling back to detect mode`，自动降级 detect——沿用 perf 分支刚加的同款静默防坑模式。
验证：`python3 -m py_compile BehaveAI_annotation.py`；ini 缺键/有键两态启动日志人工确认。
提交点：`feat(anno): 建议框模式配置键与 cls 权重回退`

### T2 纯核 `anno_suggest.py`（新建，可单测）
- `proposal_suggestions(motion_bgr, cls_predict, params) -> [ {cls_name, conf, x1,y1,x2,y2} ]`：
  hot_proposals → 裁片中心（复用 crop_dataset.crop_topleft）→ cls 批量 → 类名映射（按模型 names 反查，不靠索引序）→ 外扩出框。
- `cls_predict` 以回调注入（单测用 mock，真机传 ultralytics 封装），纯函数无 GUI 依赖。
- `--selftest`：夹具=合成 motion 图（2 亮块 1 噪声块）+ mock 预测（drone 高置信 / bird 低置信 / background）
  断言：出框集合、类名、外扩几何、低置信滤除、噪声面积门滤除。**多元素防中位数假绿。**
验证：`python3 anno_suggest.py --selftest` = ok。
提交点：`feat(anno): 提议+cls 建议框纯核与夹具自测`

### T3 接入 `auto_annotate_local()`（`BehaveAI_annotation.py:578` 非 orient 分支）
- `anno_suggest_mode=='proposal_cls'` 且 motion 流启用时：替换原 `model_motion.predict(motion_image...)` 段，
  走 T2 纯核；static 分支（如启用）与 merge/dominant_source 逻辑保持原样；
- 建议框仍进 `boxes` 全局（显示/采纳/GT 互斥涂灰语义零改动——**只换出框来源，不碰保存链**）。
验证：真帧 headless 冒烟——对 val 3 帧跑纯核，输出带编号建议框预览 jpg 到 `/tmp/suggest_preview_*.jpg`
（核验图，判读归用户）；GUI 实开视频翻页确认不卡、不崩、Enter 落 GT 正常。
提交点：`feat(anno): auto_annotate 接入提议+cls 建议框（默认模式，可切回 detect）`

### T4 交互性能实测
- 在 200m_drone+bird.mp4 连续 100 帧记录：proposals / cls 批量 / 全链路 三段耗时（p50/p95）；
- 预算：新增 ≤80ms/帧（渲染已由 MotionRenderer 无关——annotation 侧仍走原链，本档不动它）。
- 超限预案：cls 攒 batch 线程化 / 提议器隔帧复用（记录进 plan 结果，不静默改设计）。
验证：数据写进本 plan 结果节 + `docs/2026-12-15-anno-suggest-latency.md` 一段表（带来源行）。
提交点：`perf(anno): 提议+cls 建议框交互延迟实测`

### T5 收尾：文档与判读门
- 使用说明补进 `crops_224/README.md`（cls 权重从实验产物变为运行时依赖，路径钉死）与 ini 注释。
- 交用户实操判读：建议框质量（漏/误/几何三栏），**不自评放行**。
提交点：`docs(anno): 建议框 B 档第一子集使用说明与判读表`

## 风险与预案

- **cls 权重是实验产物**（bird 样本 11 张）：bird 建议框必然弱，README 显式声明"bird 未训练达标，建议框以 drone 为主"；
- 建议框偏小/贴边截断：先 `suggest_box_pad` 缓解，不引入尾迹外推几何（那属于 detect 二级）；
- 翻页延迟：提议器对 4K 图约几 ms（待 T4 实测），cls 13 张 224 若 GPU 上 >30ms 则降为"仅对 >p50 面积提议出框"档位（配置化，不硬编码）。

## 结果

（实施后回填）
