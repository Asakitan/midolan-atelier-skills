# Kite｜从真实设定数表到可编辑全身

这是保留的**初次实测基线**。要做同一脸型的六幅校准、单独验证视线与虹膜、加第三个展臂姿势，使用[联合版](editions.md)与[姿态篇](reach.md)。两条路线共用下面的工具和初始求解，不共用输出目录。

案例借米多岚的五官和身体比例，用另一套发束、琥珀色星芒眼、飞行制服、手套和鞋重新设计。**不是原角色替换件，不复制原图纹理，不是自动整模服务。** 先看[实测结果](results.md)，包括没有拟合好的镜位。需要完整十指、裙袖和连续走跑动画时，另按[历史全身示范](kinetics.md)与[动作方法](motion.md)制作。

## 运行条件和顺序

在两个 Skill 并排的共同父目录执行。命令按段运行；上一步报错先定位，不用旧目录里的图顶替。普通 Python 装 NumPy、Pillow、SciPy、Numba；实跑为 Python 3.11、Pillow 12.3、Blender 5.1.2。Blender 只用其内部 Python、NumPy 和随附模块。每个输出目录应不存在。先给新目录名和可用的 Blender 路径。

```powershell
$d = "anime-character-drawing"
$m = "lowpoly-character"
$k = "$m/examples/kite"
$t = "$m/scripts/charbuild"
$b = "blender"
$base = "output/kite-measured"
$fit = "$base/fit"
$paper = "$base/paper"
$out = "$base/rig"
$obs = "$d/examples/atelier_measurements.json"
$solution = "$fit/solution.json"
$plan = "$paper/plan.json"
$glb = "$out/Kite.glb"
```

### 1　实测、分组、画纸稿

```powershell
python -B "$d/scripts/fit_portrait.py" $obs --out $fit
python -B "$d/scripts/score_portrait.py" $obs $solution --out "$base/scores" --band .020
python -B "$d/examples/kite_calibrated.py" $solution --out $paper --pen compass
```

`--pen compass` 复现第一版实测的金色短标；省略该项时采用更新的 `quill` 收笔、发梢和静止眉区。两种笔形都附着于真实眼睑，不能把不同版本的图当作同一批证据。联合版从前两条命令的输出分支，不需要先装配旧版。

[标点来源](../../anime-character-drawing/references/measurement.md)、[脸部求解](../../anime-character-drawing/references/inverse.md)、[全身段长与先验盒](../../anime-character-drawing/references/body-data.md)。查看 `observed.csv`、`sections.csv`、`scores.csv`、`body-fit.json`。再在 `$paper` 看 `board.png`、`draft.png`、`uniform/figure.png`。检查 `metrics.json` 的相机和形参可辨性，再看单眼及两角、额颊颏颈的正侧转折、骨架与肩袖掌间隙，最后看服装。`measured_candidate` 意为“已使用实测约束的候选”，不等于验收合格。设计参数与眼稿不一致时重画，别绕过版本比对。

### 2　装配、导出、实物检测

```powershell
& $b --factory-startup -b --python-exit-code 1 -P "$k/studio.py" -- $plan --out $out --render
python -B "$t/delivery.py" $glb --out "$out/delivery.json" --require-uv --require-skin --require-morph --min-animations 1 --samples 17 --meters-per-unit .001
python -B "$m/scripts/measure_seat.py" $glb "$paper/seat-config.json" --out "$out/seat"
python -B "$k/audit.py" $plan $glb --out "$out/check" --renders $out --labels
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/contacts.py" -- $plan --out "$out/check/contacts.json"
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/seams.py" -- --out "$out/seams.json"
python -B "$k/bodycheck.py" $plan $glb --out "$out/sections"
python -B "$k/eye_samples.py" $solution $plan $glb --out "$out/eye-samples.json"
```

- [studio.py](../examples/kite/studio.py) 只在新的后台空会话创建对象；使用 `.blend` 时明确打开刚才的输出。保留分件、控制笼、面材质和 UV。`maps` 存图页，工程内也打包；不是目标平台的打包图集。`Base,Head,Eye.L,Eye.R` 四根骨、各眼多段闭眼键，97 帧，24 fps。身体是校准样件，未装完整肢体骨。制作阶段优先保留编辑性，这里的面数不是游戏预算。
- [剖切](seat.md)读 `seat.json` 及两张 SVG。`check/sections.png` 横切按眼的鼻侧方向对齐，两眼可比；`check/angles.png`、`acting.png` 是查错索引，需复看原图。`check/audit.json` 给真实姿势、几何和正 Z 反例；`contacts.json` 查脸、发根、肩颈和眼部交叉；`seams.json` 查站姿衣片接入、内外层和掌足。应读各自限制，不只看退出码。
- `sections/rows.json` 是每层截面，`summary.json` 分列正面可见、三维实际、反面差异、先验与不同服装；不是单一合格率。`eye_samples.py` 对比未进入原拟合的[同图额外眼部切线](../../anime-character-drawing/examples/eye_samples.json)；它们后来用于诊断，不能再称全新留出。

### 3　原画、白模、线稿、成片同尺看

```powershell
$r = "$out/match"
python -B "$k/reproject.py" $solution $plan $glb --out $r
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/stages.py" -- "$r/registered.json" --out "$r/planes"
python -B "$k/folio.py" $r "$r/planes" --out "$r/proof"
```

- [reproject.py](../examples/kite/reproject.py) 从真实 GLB 的角膜边界拟圆再取正投影基线，从真实 UV 墨迹重取嘴线，读开口共享顶点、鼻根截面和下颌外缘。投影后先取正向面片的边界候选，再沿观测弧的弦法线逐站取最外支撑。不是对头发轮廓求凸包。轮廓发生回钩或有多个不连通外缘时需分段；`foreground` 另报向内探两格的遮挡，不把挡住的误差删掉。装配样例的口部取色范围、回认方法与面标签只适合自己的图页。
- [stages.py](../examples/kite/stages.py) 在内存中依次渲成片、原 UV 线稿、去发与饰片的漫反射白模，不保存诊断材质到原工程。`registered.json` 锁定相机、画幅、时间与长边跨度。头部比较移除姿势里的头转后再用目标镜位，身体使用统一正交窗。`report.json` 和 `scores.csv` 记录重投影误差和可见线带。两种发饰与制服不可用作同名五官标记。
- `folio.py` 默认画数值观测层，没有原画像素。**仅在本地**，如有使用权且原图、尺寸、原点和尺精确对应，可给 `--sources private/sources-private.json`，为各 view id 提供 `path, size, origin_px, px_per_reference_d`。正侧背整身另需 `paper-front, paper-side, paper-back, paper-return`，分别以同幅中线和行 444 作原点，B 为尺、每格 1 px；若没有这些图，`--only portrait side turn` 限到已有镜位。不要提交该文件、SVG 或带底图的板。
- 要对比先前[合成头肩像](kite.md)，在 `reproject.py` 后附 `--control 旧plan.json 旧Kite.glb`。另用旧工程、同一 `stages.py` 和 `$r/control.json` 渲到 `$r/baseline`，给 `folio.py` 加 `--control-plates "$r/baseline"`。`eye_samples.py` 也接受同一对照参数。旧例只比较共用部位，不能代替原画。

**追加真正未参与求解的观测。** 用同一解、同一模型，不再调用形状优化。额外镜位只用双十字与鼻晕登记相机；保留误差。下面最后一条是刻意在看到失败后重分组的分析，不会回写先前解。缺少一眼的 I05 不作数字测试。

```powershell
$more = "$d/examples/external_checks.json"
$x = "$out/external"
python -B "$d/scripts/score_portrait.py" $obs $solution --external $more --band .020 --out "$base/extra-score"
python -B "$k/reproject.py" $solution $plan $glb --external $more --out $x
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/stages.py" -- "$x/registered.json" --out "$x/planes"
python -B "$k/folio.py" $x "$x/planes" --external $more --out "$x/proof"
python -B "$d/examples/edition_study.py" $solution --out "$base/edition"
```

### 4　两张新姿势，不用站姿去冒充动作

```powershell
$p = "$out/posture"
$h = "$out/keys"
python -B "$k/posture.py" $solution $plan --out $p
```

先看 `poses.png`。绿色是注册条件，红紫为计算站位，非原图真实骨轴。确认双臂朝向、过腰次序、袖口搭接、脚印与裙摆，再把同点序的变形键装进**另一份**带标记的工程。

```powershell
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/snapshots.py" -- $plan $p --out $h
foreach ($i in "I00","I04") {
  python -B "$k/foldcheck.py" $plan "$h/$i.glb" $i --out "$h/$i-cut"
}
& $b --factory-startup -b "$h/Kite-poses.blend" --python-exit-code 1 -P "$k/stages.py" -- "$h/views.json" --out "$h/planes"
```

- [姿态控制](../../anime-character-drawing/examples/pose_marks.json)以颈根和脚底定一套尺。`Q头局部=Q躯干ᵀQ头镜位`；眼间距因画法而异时限制颈部偏移并记余差，不随镜头放大头骨。`posture.py` 只把控制字段交给[双臂](../examples/kite/fold_arms.py)和[下身](../examples/kite/fold_lower.py)。由两段长度、极向量、束口及袜窄代理解站位，保持掌指原型与鞋底；裙基上段固定，放量作用于下段。姿态深度、腕扭转和褶量不是原画实测。
- [snapshots.py](../examples/kite/snapshots.py) 为下垂的内发束加保长避领校正；按新法线和静止压力重建墨壳。`Kite-poses.blend` 的 F98、99 为阶跃展示，`I00.glb, I04.glb` 分别为**静态**求值导出，不含动画或骨骼。不要把这两帧之间的插值声称为已解决的动作。
- 每个 `*-cut` 内，`conditions.json` 是已经用于构图的量，`held.json` 是其他标志和首命中，`geometry.json` 另给实际网格包络。`*-seams.json` 分开写允许缝、交叉和覆盖。检查 I04 偏头的低发束、两袖和拇指；I00 看掌间隙、闭眼和腕内衬。换成别的动作必须重设碰撞对。

### 5　离线读回和实渲

按[离线环境](viewer.md)准备 Three.js、esbuild。捕捉需 Playwright 及本机 Chromium；只打开自己构建且可信的离线页面。

```powershell
node "$t/viewer.mjs" $glb "$out/Kite.html" --views "$out/views.json"
python -B "$t/film.py" "$out/Kite.html" "$out/views.json" --out "$out/web"
node "$t/viewer.mjs" $glb "$out/check/clearance.html" --views "$out/check/eye-views.json"
python -B "$t/film.py" "$out/check/clearance.html" "$out/check/eye-views.json" --out "$out/eye-views"
python -B "$k/proof.py" $plan $out --out "$out/evidence"
foreach ($i in "I00","I04") {
  python -B "$t/delivery.py" "$h/$i.glb" --out "$h/$i-delivery.json" --require-uv --meters-per-unit .001
  node "$t/viewer.mjs" "$h/$i.glb" "$h/$i.html" --views "$h/$i-web.json"
  python -B "$t/film.py" "$h/$i.html" "$h/$i-web.json" --out "$h/$i-web"
}
python -B "$k/poseproof.py" $h --out "$h/proof"
```

本地对照姿态原画时可给 `poseproof.py` 加 `--sources`，用 `I00,I04` 各自的颈根中心像点和 px/B。每个输出图都要看，检查动作窗口和切换后再关页面。真实画面检查在数值结果之后；任何镜位出现离面眉、虚眼珠、明显穿插、橡胶高光或体块错位均退回相应步骤。

## 换人物时保留什么

保留注册、残差、区间、测距、首命中、球帽、扫掠、两骨解、UV 与导出读回。`section`、`aperture_circle`、`lift_uv` 的接口各自有坐标与拓扑前提。**重画**身份轮廓与色阶，用自己的头部参数界、画上去的眼形、发根、颈椎高度、裁片和动作目标替换整个示例适配层。`examples/kite` 里的窗口行列、手脚拓扑、笔形、节点名、固定帧表与容差都不是通用配置。脚本入口和历史案例见[迁移索引](lessons.md)。
