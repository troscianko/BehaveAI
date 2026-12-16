# 建库提速：hot_proposals 从 1894 ms/帧 降到 ~32 ms/帧（2026-12-16）

文件：`proposal.py`（单文件，输出逐位不变）

## 用户反馈

"还没有 train 就花费了这么久，是哪些步骤耗时？"——重建跑了 25 分钟还没写盘。

## 实测拆解（不是推测）

6 帧真实 4K（3840×2160）：

| 步骤 | 每帧 | 857 帧外推 |
|---|---|---|
| `cv2.imread` 4K JPEG | 29 ms | 25 s |
| **`hot_proposals`** | **1894 ms** | **1623 s ≈ 27 分钟** |

即：**整个建库时间几乎全在一个函数里**，与流程步骤多少无关。

## 根因一：对每个连通域扫整张 4K

```python
for i in range(1, n):
    comp = (lab == i) & hot      # 830 万像素比较 + AND
    ys, xs = np.nonzero(comp)    # 再扫 830 万
```

耗时随连通域数**严格线性**：N=47→1111 ms、N=115→2560 ms、N=149→3063 ms（≈20 ms/域）。
而这些帧里 47–149 个域**只有 7–23 个过得了 `min_area=50`**——
绝大部分算力花在马上要丢弃的噪点上。

**修法**（两条，都不改输出）：
1. `connectedComponentsWithStats` 一次拿到每域 bbox/面积；
2. **膨胀只增不减** ⇒ 膨胀域面积 < `min_area` 的，原始热像素必然也不足，直接跳过，不做任何像素扫描；
3. 幸存候选只在其 **bbox ROI** 内取像素（域内像素必落在自身 bbox 内，故等价），再偏移回全帧坐标。

12 帧真实 4K 对拍：**逐字段零差异**（含浮点 `cx/cy`），2246 → 203 ms/帧，**11×**。

## 根因二：`ndarray.max(axis=2)` 是跨步 reduce

改完第一条后重新拆解，大头变成阈值那一步：

| 内部步骤 | 每帧 |
|---|---|
| **`im.max(axis=2) >= thresh`** | **166.6 ms** |
| `cv2.dilate` 9×9 | 4.7 ms |
| `connectedComponentsWithStats` | 14.3 ms |
| ROI 取像素循环 | 0.4 ms |

沿末轴的 reduce 访存不连续且单线程。等价写法实测（8 帧，逐像素一致）：

| 写法 | 每帧 |
|---|---|
| `im.max(axis=2)` | 165.4 ms |
| **`np.maximum(np.maximum(b,g),r)`** | **12.2 ms** |
| `cv2.split` + `cv2.max` | 22.8 ms |

取 `np.maximum` 链，**13.5×**，逐像素相同。

## 结果

```
$ time python3 build_detect_crops.py --ini projects/drone/BehaveAI_settings.ini
frames=857 images=1397 (target 998 + bg 399) | bg 纯度除名 842 / 同原点去重 358
GT 对账: 1125 = kept 1123 + dropped 2  | labels 行数吻合 | 尺寸异常 0
real  1m13.178s
```

**~30 分钟 → 73 秒。**

## 等价门（回归用例）

`python3 proposal.py --selftest` 新增：内联一份"逐域扫全帧"的**参考实现**，
在 9 组输入上断言 `hot_proposals(...) == reference(...)`（整字典相等，含浮点）：

- 原夹具（3 个团 + 碎片合并 + 噪点）× 两档阈值；
- **200 个 2×2 噪点 + 2 个真目标**的多域帧 × 两档阈值——专门压预筛路径；
- 5 组随机稀疏帧。

另在 12 帧真实 4K 上与参考实现对拍，零差异。

## 验证输出

```
proposal                 ok
anno_suggest             ok
build_detect_crops       ok
qc_missed_scan           ok
qc_grid_review           ok
BehaveAI_classify_track  ok
```

## 通用教训

- **"扫全图 × N 个候选"是隐形平方级**：单帧 830 万像素 × 149 个域 = 12 亿次访问。
  候选过滤要放在像素扫描**之前**，且过滤判据必须是"只增不减"的保守上界（这里是膨胀域面积）。
- **NumPy 沿末轴的 reduce 比逐平面 elementwise 慢一个量级**，
  而 `cv2` 的同类操作是多线程的。热点里遇到 `arr.max(axis=2)` 值得换写法。
- 优化必须配**等价门**：与旧实现逐字段对拍（含浮点），而不是"看着差不多"。
  浮点均值尤其危险——先偏移再求均值与先求均值再偏移，末位可能不同；
  本次实现刻意保持"绝对坐标序列顺序不变"来保证逐位相同。