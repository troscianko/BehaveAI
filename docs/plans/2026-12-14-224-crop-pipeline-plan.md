# 224 裁片分类管线（A 档：独立脚本，不动现有流水线）

日期：2026-12-14　分支：main（新增文件，零修改现有脚本）
状态：待用户确认后实施

## 目标

把"全帧 640 检测"的小目标召回瓶颈替换为推理范式验证：

```
BE 假彩色图(4K 原生，已烘在 annot_motion/images 里)
  → 热区连通域提议器（阈值 60 / 最小面积 50px（实测扫档定值，见结果））
  → 提议中心从 4K 裁 224×224（RGB 版 + 假彩色版，双实验臂）
  → yolo26n-cls 三分类：drone / bird / background
```

- 标签来源：**现有 motion GT 与提议做匹配自动继承**，无人工新标注；
  同 GT 多提议命中时非胜者丢弃（尾迹碎片不作 background，防自相矛盾样本）；匹不上的 GT = 提议器漏检率（本身就是关键统计）。
- 非目标：不做跟踪/ID（逐帧输出置信度）、不改 BehaveAI 现有标注/训练/批量脚本、
  不替换 primary——本阶段只回答"224 裁片路线是否优于 640 全帧"。

## 数据与口径

- 输入：`projects/drone/BehaveAI_settings.ini`（BE 渲染参数、类别表）
  + `annot_motion/labels|images/{train,val}` + `input/*.mp4`（RGB 帧解码源，软链需在位）
- 提议↔GT 匹配判据：提议中心落入 GT 框（外扩 8px）即匹配；多提议命中同 GT 时取面积大者，其余记 background
- 训练/验证划分：按**连续帧段（≥5 帧一组）整组分配**，沿用原 20% val 比例——
  规避逐帧划分下相邻帧孪生泄漏（A 档实验的 val 必须可比）
- 评测口径：mAP/acc 用低 conf（0.005 扫阈值），混淆矩阵；对照基线 = 现行
  `model_primary_motion/train/weights/best.pt` 在**同一批 val 帧**上的全帧检测召回。
  两臂件规格、素材、计时口径逐条写进 README（五要素）。

## 任务拆分

### T1 骨架 + 配置读取
新文件 `crop_dataset.py`（仓库根目录）。argparse：`--ini`（必填）、`--out`（默认
`projects/<proj>/crops_224`）、`--hot-thresh`（默认 30）、`--min-area`（默认 8）、`--limit-frames`。
读 ini 的类别表/路径/渲染参数（复用 `resolve_project_path` 语义）。
验证：`python3 crop_dataset.py --ini projects/drone/BehaveAI_settings.ini --dry-run`
打印帧清单与参数，不落文件。
提交点：commit `feat(crops): 224 裁片管线骨架与 ini 配置读取`

### T2 热区提议器
`proposal.py`：`hot_proposals(motion_bgr, thresh, min_area)`——对假彩色图按
"max(R,G,B) ≥ thresh" 二值化，`cv2.connectedComponentsWithStats` 出框，
重叠>0.5 合并（NMS by area）。
验证：`python3 proposal.py --selftest`（合成夹具：黑底画 3 个亮块+1 个 2px 噪声点，
断言 3 提议、噪声被面积门滤掉——夹具必须多元素防中位数假绿）；
再对 3 张真实 `annot_motion` 图输出带编号提议的预览 jpg 到 /tmp 供目检。
提交点：commit `feat(crops): 连通域热区提议器+selftest`

### T3 GT 装载 + 匹配 + 标签继承
`load_motion_gt()`；`match_proposals_to_gt()`（上述判据）；输出逐帧记录
`{video, frame, prop_xywh, crop_label|background, matched_gt?}`。
统计并打印：提议总数、命中率、**GT 漏匹数（提议器召回）**。
验证：新 selftest（夹具：1 GT + 2 提议 1 命中 1 落空 → 断言标签与 background 各 1）；
真实数据跑 20 帧，数字与 `annot_motion` 已知统计对账。
提交点：commit `feat(crops): 提议-GT 匹配与自动标号`

### T4 双版本 224 裁片
RGB 版：按 `video/frame` 用 `cv2.VideoCapture` 定位解码（同帧多提议只读一次，
按帧号升序缓存复用）；假彩色版：直接读对应 `annot_motion` jpg。
中心裁 224×224，边界 clamp（贴边时向框内平移，不缩放不补边），落盘
`<out>/{rgb,motion}/{drone,bird,background}/{train,val}/<video>_<frame>_<propidx>.jpg`。
验证：manifest.csv 行数 == 落盘文件数 == 提议数，抽查 10 张尺寸全为 224×224；
生成 contact sheet（每类×每版本 8 张，2x 最近邻放大，红叉=裁剪中心）到 `<out>/review/`。
提交点：commit `feat(crops): RGB/假彩色双版本 224 裁片与核验图`

### T5 训练与评测
`train_crops.py --out <crops_224> --arm rgb|motion|both`：ultralytics cls 标准目录协议，
`YOLO('yolo26n-cls.pt').train(imgsz=224, epochs=100, cache='ram')`，
评测输出混淆矩阵 + per-class acc（低 conf 口径写明）。
验证：rgb/motion 两臂各跑通 5 epochs smoke（loss 下降、无 NaN），再全量各 100 epochs
（单轮预计 <3 分钟，ram cache 沿用已验证收益）。
提交点：commit `feat(crops): 224 分类臂训练与混淆矩阵评测`

### T6 对照报告 + 交付物
`docs/2026-12-14-224-crop-vs-640-fullframe.md`：两臂 val 混淆/acc + 现行 640 全帧模型同集
召回对照，表格带来源行（件规格/素材/划分/计时）；`<out>/README.md`（数据来源、参数、
统计、核验图路径）+ manifest.csv。**判读结论留"待用户复核"栏位，不自评放行。**
验证：报告内所有数字可由脚本从原始 JSON/manifest 重算复现。
提交点：commit `docs(crops): 224 裁片路线对照评测报告`

## 风险与预案

- 提议器若漏 GT 严重（漏匹 >30%），先只调 `--hot-thresh`（10~50 扫三档）再谈改匹配判据；
- 假彩色版裁片的颜色先验弱于 RGB 属预期，两臂差异本身就是"运动形态信息量"的量化答案；
- background 类会吸收大量虚警，样本比失衡时按类下采样 background（写入 README 口径）。

## 结果

T1–T6 全部完成（分支 feature/224-crop-pipeline，5+1 提交）。关键数字（复现：`eval_crops.py`）：

- 提议器定值：thresh=60 / min_area=50（五档扫描：30/8 爆炸 232 个/帧；60/50 = 13.3±4.1 个/帧）。
- 数据集：manifest 2529 行；drone 208/36、bird 10/1、background 1857/417（连续 5 帧段整段划分 val）。
- 双臂 100ep：rgb top1=0.9846，motion top1=0.9802（drone 均 36/36；bg 误判 7 vs 9）。
- 640 基线同 47 帧：drone 26/36 (0.722，10 失误全为漏检)，bird 4/6（小样本）。
- 对照消融（用户指定，同一批 454 裁片）：rgb 0.9846 vs motion 0.9802 → 分类环节 RGB 已足够，假彩色无必要性证据。
- 未答项：bird（提议召回仅 1/6，需补标 bird motion 框重建）。
- 交付：crops_224/README.md、docs/2026-12-14-224-crop-vs-640-fullframe.md、eval_compare.json；判读栏留用户复核。
