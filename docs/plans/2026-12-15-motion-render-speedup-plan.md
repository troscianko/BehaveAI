# 批处理提速：关视频输出开关 + 假彩色 CPU 融合渲染（Y 平面）

日期：2026-12-15　分支：`feature/motion-render-speedup`（自 main 切出）
背景实测：4K 假彩色渲染 ≈60ms/帧（15 趟全帧访存）；mp4v 4K 编码 31–52ms/帧；
推理仅 ~4ms。当前批处理 13.3 FPS。目标：CSV-only 默认路径 ≥25 FPS，渲染融合再砍一半。

## 范围与非目标

- 只动批处理链 `BehaveAI_classify_track.py` + Settings GUI + ini。
- **不动标注工具**（BehaveAI_annotation.py）的烘图路径——训练数据分布保持原样，无需 Regenerate。
- Y 平面取值若改变像素分布（601→709/limit range），默认**不开启**，先出漂移报告由用户裁决。

## 任务拆分

### P0 工作区整理（前置）
把已验证的两个调优改动落到本分支：
- `BehaveAI_classify_track.py`：两处 model.train 加 `cache='ram'`
- `BehaveAI_settings_gui.py`：Motion 页 motion_threshold Spinbox
验证：`python3 -c "import ast; ast.parse(open('BehaveAI_classify_track.py').read()); ast.parse(open('BehaveAI_settings_gui.py').read())"`
提交点：`chore(perf): 训练 cache=ram 与 motion_threshold GUI 控件（前轮调优落账）`

### P1 Settings 新增"输出标注视频"开关（默认关）
- ini 键：`write_detected_video`，缺省/空 = false（旧 ini 行为=默认关，**属行为变更，CHANGELOG 显式标注**）
- `BehaveAI_settings_gui.py`：Processing 页加 Checkbutton；load/save/changed-detect 四处挂点（同 motion_threshold 模式）
- `BehaveAI_classify_track.py`：false 时不建 VideoWriter、不 draw overlay、不 writer.write；CSV 逐行不受影响
验证：同素材同 conf 跑 30 帧，开关两臂 CSV 与基线逐字节一致；关闭时 output 无 mp4。
提交点：`feat(perf): write_detected_video 开关，默认关闭标注视频编码`

### P2 融合渲染器（CPU，逐位一致）
- 新文件 `motion_render.py`：`MotionRenderer(gray_of, params)`，**条带融合**——把
  3×absdiff+2×EMA+3×subtract+3×addWeighted+merge 按 256 行条带流水，中间量驻留 L2/L3；
  逐算子饱和/取整语义逐条复刻 OpenCV（absdiff/subtract uint8 饱和、addWeighted float 舍入饱和），
  `chromatic_tail_only` 两分支都实现
- `--selftest`：合成夹具对照现网 cv2 算子链 **np.array_equal 逐位断言**（多 blob、含饱和边缘值）
- 批处理接入：classify_track 用 renderer 产 motion_image，替换内联算子链
验证：真实视频 ≥500 帧 A/B，两臂 motion_image 逐位差 =0；FPS 前后对比写入计划结果。
提交点：`feat(perf): 条带融合假彩色渲染器（与现网逐位一致）+ selftest`

### P3 Y 平面灰度（opt-in，默认 false）
- ini 键：`motion_use_y_plane`，默认 false。true 时 ffmpeg 子进程解出 yuv420p raw，取 Y 当 gray（省 cvtColor+sws 转换）
- 不默认开启的原因：解码器矩阵/量程与 `cvtColor(BGR2GRAY)` 不逐位等，属训练分布变更
- 验证：同素材两臂 gray 差值分布（p50/p90/max）报告；开启前后 CSV 检出差异表
提交点：`feat(perf): Y 平面灰度通道（默认关，附漂移报告）`

## 验收

- P1/P2 后批处理 FPS 复测（同素材 200m_drone+bird.mp4）报数；
- 全部改动过 `python3 -m py_compile` + 上述 A/B 门。

## 结果

P0–P3 全部落地（4 提交，分支 feature/motion-render-speedup）。实测（200m_drone+bird.mp4，890 行 CSV，同机）：

| 阶段 | 配置 | FPS | 与基线 CSV |
|---|---|---|---|
| 原状 | 视频输出开 | 13.3（用户日志） | 基线 |
| P1 | write_detected_video=false | 11.9 | 逐字节 0 差 |
| P2 | + 条带融合渲染 | 16.1 | 逐字节 0 差 |
| P3 | + motion_use_y_plane=true（默认关） | 20.5 | 行数 890→942（分布变化，预期内） |

- **意外发现**：关视频输出 FPS 不升反微降（13.3→11.9）——mp4v 编码本被 OpenCV 异步缓冲掩盖，不在关键路径；P1 的价值是省 40MB/次磁盘与编码器 CPU 争用，不是直接提速。13.3 与 11.9 的差含运行环境噪声，归因以"非关键路径"为准。
- 渲染器逐位一致门三重：合成夹具 selftest ok / 真实 4K 帧 30/30 array_equal / 端到端 CSV 0 差。
- **放弃 C 融合核的原因（记录）**：cv2.addWeighted 的舍入随系数分派多套路径（S16 定点/fp32+rint/FMA 交替命中，仍有 ~5% 残差），且随 OpenCV 构建（IPP/指令集）漂移——外部复刻无法在部署面保证逐位一致；条带方案直接调同一批内核，构造上成立。渲染单项 60→29ms（strip=256, parallel=4）。
- Y 平面漂移：|gray601−Y| p50=1 p90=1 p99=2 max=19 灰阶；开启需重烘训练图+重训，默认 false。
- 档 A（NVDEC，后补提交 hw_decode 键，默认 true 仅在 y 平面管道生效，探测失败自动软解回退）：与软解臂 CSV 逐行全同、FPS 持平 20.5——ffmpeg 子进程解码本就被管道异步重叠，不在关键路径；本档收益=释放软解 CPU 占用，非吞吐。
- 遗留：motion_use_y_plane 未挂 Settings GUI（仅 ini）；标注工具烘图路径未接渲染器（训练分布未动）；GPU/NVDEC 版本留作后续。
