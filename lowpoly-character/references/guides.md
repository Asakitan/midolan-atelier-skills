# 从旧图的返修，到另一组原画的实际检验

[先画再建模](editions.md) · [最初失败与联合版](field-results.md) · [控制点的必要条件](../../anime-character-drawing/references/editions.md#先验算控制点能否共存)

这里要检验的不是“能不能把标出来的点再对齐”，而是加上眼角和少量轮廓提示后，**没送进去的眼形、瞳色和颌线是否也变准**。用作开发的 N 组不能再次充当新图。取[另一组实测](../../anime-character-drawing/examples/series_guided.json)：同一人物、同一批较早分镜、双眼睁开、浅睫与有装饰的深角，H 为前段剩余符合画法的 8 幅；J 为另外 2 幅已见构图预览但未参与拟合的斜面。按画法与来源预选，不是从动漫总体随机抽样。事先固定名单、形状、算法、尺度与阈值；不因分数、缺测或标点错误补换镜头。只分发测量数据。

## 分开输入和验收

- 使用联合版 Aster 的同一网格。S 只读双十字与鼻晕，眼骨中性。G 从 S 出发，另用颏、可见的嘴和眼角、左右各一处实测皮肤点，解正交相机六量和共同视线两角。皮肤点取从各段上端沿弧长约 1/3 最近的一次点击。只用[控制包](../../anime-character-drawing/examples/guided_cards.py)登记，不用虹膜截线、中央眼高或其余颊线作损失。无相机缩放以外的形变。
- 令 D 为该幅原画实测双十字距。两法都按**同一套**四个中央上下缘点和剩余皮肤样本计分。排除距任一颊控制或共用颏点 ≤.09 D 的邻域；要求双侧有弧、余下共至少 4 个点。上下缘代理 RMS 与余弧 P95 各 ≤.050 D，四点齐全，已读色块横弦不能漏行。加严检查再要求全弧 P95、含控制的全部地标 RMS、双眼可读的色块横弦端点 RMS 也各 ≤.050 D。整弧重叠仍用半宽 .020 D。仅是本例沿用的画面压力线。
- 代理与实色分开。原画 `up` 是上睫内缘，`low` 是可见黑盘下缘。三维几何代理在各自预测虹膜中心沿相机侧倾的局部竖线与眼眶边相交。它不是原图暗色边缘的直接测量。另用[交付网格首命中](../examples/kite/match_edition.py)按**原画**十字连线左右取横弦；[附加核查](../examples/kite/fiducials.py)经过每个原画十字、垂直于观测弦再量实际瞳色上下界。高光不切断色盘，头发和眼睑都能截断。H07 的 L 眼缺乏完整横弦，不能称双眼横弦合格。

## 实测结果

H 组 S 按旧口径（三点之外的全部标志及整弧）为 **0/8**。换成两法共同保留的四点与余弧，S 得 1/8，G 得 3/8（H01、H27、H32）；G 加严后仅 H01、H32。J 单列，旧口径 S 0/2；成对口径 S 0/2、G 1/2（J13），加严后 G 0/2。这些是**给了指定引导后的留出**，不是原来三点预报的成功数。

| H 组中位数，单位 D | 四点 RMS | 余弧 P95 | 全部地标 RMS | 全弧 P95 | 横弦两端 RMS |
|---|---:|---:|---:|---:|---:|
| S | .023 | .114 | .059 | .121 | .026 |
| G | .031 | .059 | .044 | .068 | .035 |

G 的颌线更接近，眼部中位数反而稍差。H 共 178 个余弧采样、73 条可读横弦，J 为 45、17；两种登记均逐图报缺测。H01 的四点与余弧是 2.69、1.03 px，H32 是 1.53、1.20 px；H27 余弧 .044 D 但全弧 .056 D。J03 的外角、下颌仍偏，J13 的横弦 RMS .058 D。G 复核十图绑定顶点变化 0 U，角膜、眼球与非眼件相对预期动作最大偏差 < .00001 U；十个 Blender 与离线窗口的前景半透明度分界（α > 127/255）最小 IoU .9987 以上。跨渲染器一致不代表符合原画。

### 两个相反的修正结果

读回嘴部 UV 墨迹中点和颏尖，刚性距离为 .3883 个实体中性眼距。用各图初始倍率加 .21 的预定尺度上界，扣除读点半径后，H18 与 H21 至少有一端还要相差 .072 D、.061 D。这个下界约束**单点**，不是 RMS。它也只在既定尺度范围、静止嘴形和正交前提下成立。

- H18：把双眼弦转平，最初标作颏点的位置是 (−.795,.500) D，嘴在 (−.133,.516) D。图上低点更像侧颌转角；真正的正中点可能已被发束挡住。**保留初读为失败证据，不据此重塑脸型。** 同时拿掉口颏两个引导，同一分镜中央实色上、下界 RMS 7.43 → 1.93 px，但全弧 P95 .119 → .124 D。眼神改善，颌线仍失配。
- H21：口颏都清楚，原图间距 .644 D，当前投影上界 .470 D。拿掉两点后头部仰角加大，实色界从 .73 变成 1.68 px，全部地标 RMS 从 .087 变成 .117 D；不能因局部皮肤距离改善就换用这一镜位。两次试验只作敏感性分析。应先找可信的侧面与一致的画法，或经确认另建表情分支；不强拉下颌、放大局部、遮挡投机或改算盲测。

## 运行

沿用[联合版](editions.md)的变量。先看 `curves/`，再录眼骨。`guided_score.py` 发现未达加严项会写出明细并返回 1；这是示例有意保留的失败。异常退出、无表、缺行不能视作同一结果。

```powershell
$r = "$out/guided"
$g = "$r/rig"
$u = "$r/results"
python -B "$d/examples/guided_cards.py" $paper --out $r
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/gaze_keys.py" -- "$r/cards.json" --out $g
python -B "$k/guided_score.py" $paper $glb "$r/cards.json" "$g/Gaze.glb" --out $u
```

对照 `scores.csv` 和 `report.json`，按同一镜位检查曲线、白模、线稿、成片与 GLB。持有原图时给 `folio.py` 加 `--sources` 和本机对应表；否则绘制数值标记和轮廓。若要看 S，另将 `$glb` 和 `$u/baseline.json` 传给观察镜。

```powershell
& $b --factory-startup -b "$g/Gaze.blend" --python-exit-code 1 -P "$k/stages.py" -- "$u/registered.json" --out "$u/planes"
python -B "$k/folio.py" $u "$u/planes" --external "$u/observed.json" --drawings "$r/curves" --out "$u/proof"
node "$t/viewer.mjs" "$g/Gaze.glb" "$g/Gaze.html" --views "$u/registered.json"
python -B "$t/film.py" "$g/Gaze.html" "$u/registered.json" --out "$u/web"
```

最后再跑**单独**的口颏冲突诊断。检查 `span/cards.json` 和曲线后录两处止点。两张图沿用原来的余弧点号，原始控制仍留在对照中。

```powershell
$s = "$r/span"
python -B "$k/fiducials.py" $paper $glb $r --out $s
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/gaze_keys.py" -- "$s/cards.json" --out "$s/rig"
python -B "$k/fiducials.py" $paper $glb $r --measure $s --out "$s/results"
```

[成对读回](../examples/kite/guided_score.py) · [通用分取与距离判据](../../anime-character-drawing/scripts/charfit/guides.py) · [视轴与镜位求解](../../anime-character-drawing/scripts/charfit/posing.py)
