# 修过宽的旧脸：先保护眼型，再动外围

这是退回的 **Kite / Aster**（银白短发、金夹、琥珀星瞳），不属于[四份标准](standards.md)。要求是保留已喜欢的眼神、面长、发型配色和原画线条，收眼外至下颌，不再按固定百分比缩头。先做[原画宽高、眼距和眼外留白](../../anime-character-drawing/references/frontal.md)；单修三分之四角时改走[棱线隔离流程](ridges.md)。

## 几何约束

1. 保留联合版、斜颌试验和只收下颊的旧稿。**旧下颊修订**最大局部缩宽约 2.81%，眼高处仍宽，故退回。当时的 M/G/R 三份模型是风格约束，不能直接照抄其中任何一条裸颅线。取 H 为本角色眼高至颏，先归一化裸面，再以可见域另约束鬓发。
2. [`front_study.py`](../examples/kite/front_study.py)示范一次美术选择：裸半宽初值为 M/G/R 同站归一化的 .27/.58/.15 混合，颊下另向 M 连通露肤线过渡。鬓发开窗另用 f1/f2/M 可见域 .50/.25/.25。中间档的压力 1.045 是**目标位移的倍率**，不是把头缩成 104.5%。这些权重、保护站、头发层名及相机只属于本次取舍，不是回归得出的普遍参数。换角色先按眼眶扫掠与参考误差定保护区，独立拟合左右侧。
3. `warp` 保持 YZ 和中轴，按 Y 插值裸半宽、保护区和内收量。大体曲线按 `Δ(ΔX/ΔY)` 正则，受上下界和转折约束。固定眼角、眼窝回口、496 个睑墨控制点、口鼻中线、颏尖。眼窝**外围**允许有稀疏横移。先在未按 UV 拆点的编辑笼上求解，再按对应关系散布到导出顶点。不要直接用 GLB 的拆点编号寻址编辑笼。
4. [`support_shift`](../scripts/charbuild/support_shift.py)：原三角形的投影有向面积 `A(t)=½ΣXᵢ(t)(Yᵢ₊₁(t)−Yᵢ₋₁(t))`。线性变形键之间原面积为二次函数，求两端和区间内驻点的最小值 m；m≤0 先修原笼。给所有键同一个顶点位移 `dXᵢ` 后，面积增量是**时间的一次函数**。两端都满足 `½ΣdXᵢ(Yᵢ₊₁−Yᵢ₋₁)≥−(1−ρ)m`，即足以保证整段至少保留 ρm。仅对正向局部图、同一拆三角及线性插值有效。Aster 取 ρ=.105，逐个投影到可行半空间，非最优拟合；不收敛则放宽曲面或撤回候选，不动眼型。
5. [`front_field.py`](../examples/kite/front_field.py)以同一高度场带动鬓发、耳和内衬，考虑前后深度，不改眼、发冠和色彩。第一轮出现侧发碰脸，故按层释放相邻发束的位移并给自由端留深度。发现旧颈顶与眼球相交，另限定在埋入头内的颈顶，收短最高 10.809 U；不是平移整根脖子。每一层在原件上独立试算，**不叠加 A→B→C**。墨线随曲面更新；不单移描边。

## 从已有样例复现

从配对目录上级执行。沿用[原联合版](editions.md)与[斜颌实验](ridge-run.md)的变量，`$candidate` 为斜颌实验的 B，`$draft` 是当时的 13 镜画板，`$out` 是原 Aster（含 35 镜动作表）。下面的 A/B/C 是**新的正脸三档**。每处输出用新路径，不覆盖基准。

```powershell
$job = "$base/frontal"
$old = "$job/old"
python -B "$k/cheek_plan.py" "$candidate/plan.json" "$candidate/Kite.glb" --out "$job/low"
& $b --factory-startup -b --disable-autoexec "$candidate/Kite.blend" --python-exit-code 1 -P "$k/ridge_edit.py" -- "$job/low/plan.json" --out $old
python -B "$k/ridge_guard.py" "$candidate/plan.json" "$candidate/Kite.glb" "$old/plan.json" "$old/Kite.glb" --out "$old/isolation.json"
python -B "$k/front_study.py" $old "$d/examples/style-rulers.json" --out "$job/paper"
```

先看 `low/draft.png`：幅度只落在颊下。再看 `paper/diagram.png` 与 `observations.json`，比较裸面与发间宽度。若已经有本轮指定的旧修订及 `plan.json`，直接从 `front_study.py` 开始。`ridge_guard` 只验前一道单独的下颊实验，不适用于要同时动外围和鬓发的下一道。

```powershell
& $b --factory-startup -b --disable-autoexec "$old/Kite.blend" --python-exit-code 1 -P "$k/front_apply.py" -- "$job/paper" --out "$job/trials" --preview
```

[预览及另存](../examples/kite/front_apply.py)的 `--preview` 同时生成上版和三档各八张同尺图，不保存改动。看清眼尾与鬓发、颧下至下颌、颈顶与侧影，才在同一个旧文件上另存选中的一档。确认 `changes-B.json` 的部件和三角对角线。

```powershell
$pick = "$job/selected"
& $b --factory-startup -b --disable-autoexec "$old/Kite.blend" --python-exit-code 1 -P "$k/front_apply.py" -- "$job/paper" --out $pick --choose B
python -B "$k/front_guard.py" $old $pick --out "$pick/guard.json"
& $b --factory-startup -b --disable-autoexec "$pick/Kite.blend" --python-exit-code 1 -P "$k/contacts.py" -- "$pick/plan.json" --out "$pick/contacts.json"
python -B "$k/audit.py" "$pick/plan.json" "$pick/Kite.glb" --out "$pick/check" --labels
python -B "$t/delivery.py" "$pick/Kite.glb" --out "$pick/delivery.json" --require-uv --require-skin --require-morph --min-animations 1 --samples 17 --meters-per-unit .001
```

结构出现问题就停在本步。不要用预览稿代替真实 GLB。两个版本都需要同一版纸稿、13 镜白模/线稿/平涂和 35 镜动画相机，**不是同一个 `views.json`**。准备[离线环境](viewer.md)后：

```powershell
foreach ($dir in $old,$pick) {
    Copy-Item -LiteralPath "$draft/views.json" -Destination "$dir/views.json" -ErrorAction Stop
    & $b --factory-startup -b --disable-autoexec "$dir/Kite.blend" --python-exit-code 1 -P "$k/stages.py" -- "$dir/views.json" --out "$dir/planes"
    node "$t/viewer.mjs" "$dir/Kite.glb" "$dir/Kite.html" --views "$out/views.json"
    python -B "$t/film.py" "$dir/Kite.html" "$out/views.json" --out "$dir/web"
    python -B "$k/front_edges.py" "$dir/plan.json" "$dir/Kite.glb" --out "$dir/width.json"
    python -B "$k/front_pixels.py" "$dir/web/front.png" --out "$dir/pixels.json"
}
python -B "$k/ridgeplates.py" $old $pick --out "$job/gates"
python -B "$k/front_show.py" $old $pick "$job/trials" --out "$job/compare"
& $b --factory-startup -b --disable-autoexec "$pick/Kite.blend" --python-exit-code 1 -P "$k/stages.py" -- "$out/views.json" --out "$pick/native" --material-only
node "$t/viewer.mjs" "$pick/Kite.glb" "$pick/check/EyeGates.html" --views "$pick/check/eye-views.json"
python -B "$t/film.py" "$pick/check/EyeGates.html" "$pick/check/eye-views.json" --out "$pick/eye-views"
python -B "$k/proof.py" "$pick/plan.json" $pick --native "$pick/native" --out "$pick/evidence"
```

`compare/options.png` 对照三档，`before-after.png` 对照实际交付物，`supports.png` 叠加左右两侧轮廓。`--material-only` 从已保存工程另出原色帧；[`proof.py`](../examples/kite/proof.py)核实时间与相机后比较，不借用上一版截图。[实物几何守卫](../examples/kite/front_guard.py)的浮点限值为位置 .0002 U、无量纲 .000002、UV .0000002，来源是该版传输精度，不是形似阈值。

## 实际核查与否决条件

- `[旧 → B]`，裸面眼高宽 **2.5973 → 2.3103 H**，未加反壳的可见宽 **2.4001 → 2.1228 H**；弦面 D=70.500 U，眼至颏 H=57.293 U。与主像 13 个可见站位的宽度差 RMS **.2907 → .0846 H**。q=.4、.7 仍分别偏 +.153、+.142 H，不能将 B 称为完全重合。以同尺审美和眼角保护选档，不用主像再次证明“独立通过”。
- [`front_edges.py`](../examples/kite/front_edges.py)在含单面反壳的首命中行量实际外角到相邻墨线中点的净距，人物右侧 .15562 → .03715 D，左侧 .09799 → .02493 D。另用[`front_pixels.py`](../examples/kite/front_pixels.py)复测原生 920×1000 窗口，眼高处 379.43 → 335.50 px，q=.30 为 351.37 → 290.25 px，q=.50 为 287.58 → 253.80 px；暗芯间距 205.59 px、至颏高 160.12 px 不变。B 的一侧游离睫尖没有可作宽面检测的连续色带，保留缺测；另沿尖端向外逐像素，右/左有 6/4 个暖色样本再到鬓墨。这个调色板与检测框仅限本样例。
- 共 2,371 个脸部控制点发生横移，单点峰值 8.2234 U。三角连接、UV、贴图、动作、睑墨、开口和口鼻中线未更换，左右纯侧面裸支撑各 580 行，最大变化 0 px。颈顶至眼球最差余量从 −2.920 U 到 +4.038 U，扣除眼座余量后仍 +3.228 U。因是头颈相对运动，须先将眼球中心转换到颈的静止坐标，再求点到真实三角面的距离减球半径。
- 97 帧附件接合检查、193 个半帧时刻眼姿与颈顶距离、192 眼窗的双眼共 384 条记录无所列异常。冷开 Blender 与离线 GLB 的 35 个配对镜位无程序告警，最大单窗不透明内部平均通道差 2.89/255；稳定眉区没有错误归属，边界抗锯齿样本另记。小于 16 个有效核心像素的单项不按颜色打分。**不是任意动作、任意相机的安全证明。**
- 若新档睑角塞入鬓发、眼裂缩扁、外颊形成第二鼓点、下巴变尖、眉在发上、颈顶露出或侧面眼窝凸起，退回前一道。不要在失败档上叠加下一次全局缩放。
