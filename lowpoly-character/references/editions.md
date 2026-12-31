# 一套脸型、数个机位：纸稿到实际视线骨

[原始输入与边界](../../anime-character-drawing/references/measurement.md) · [数学与分组](../../anime-character-drawing/references/editions.md) · [读数、失败与限制](field-results.md) · [姿态与双手](reach.md)

这是**实际原画驱动的新角色**，不是米多岚模型，也不是一副自动适配所有设定的脸。单件优先看联合版；需要知道哪些数据互相冲突时再跑分组。先做[实测基础流程](measured.md)的环境准备和第 1 段，得到 `$solution`。在仓库根运行；`$d,$k,$m,$t,$b,$base` 沿用那里。所有输出给新路径，源图路径和带原图的板只留本地。

## 1　联合版：同一套形参

[combined_fit.py](../../anime-character-drawing/examples/combined_fit.py) 登记头像、四视正面、左向侧面、I04、I07 和 I00；反侧只是近镜像复核。初轮的三个留出在这里已经是训练材料。先做过初次拟合是为了保存旧预测，不能拿联合版解释初次盲测成功。

```powershell
$paper = "$base/aster-study"
$out = "$base/aster"
$plan = "$paper/plan.json"
$glb = "$out/Kite.glb"
$joint = "$paper/solution.json"
python -B "$d/examples/camera_study.py" $solution --out "$base/conditions.json"
python -B "$d/examples/combined_fit.py" $solution --out $paper
```

先看 `board.png` 的开口和会合线、`draft.png` 的颅面转折、`uniform/figure.png` 的体块。**尤其看 `curves/` 中去发后的颧颌，不能只看成片。** [解析笔稿](../../anime-character-drawing/examples/camera_curves.py)把邻接截面投影为窄带，保留局部转折。眼部隔离绘制；尚未检真实鼻梁、发片与眉毛。`gates.json` 存尺度、镜位、视线、开合，供后续对照，不从最终网格倒推画板。

检查 `recipe.json` 的每轮镜位、边界和形参。`hinge` 是闭合回折的支持范围，`support_trials` 为两张斜面的颊部试验，`pitch_solve` 只检投影虹膜弦的拟合，`settle` 为上睫读数对应的放松度。视觉退回项优先，特别是上颊过宽、眼白凸、下颌中间凹、眉笔随睑下移、发尾钩肩。

```powershell
& $b --factory-startup -b --python-exit-code 1 -P "$k/studio.py" -- $plan --out $out --render
python -B "$t/delivery.py" $glb --out "$out/delivery.json" --require-uv --require-skin --require-morph --min-animations 1 --samples 17 --meters-per-unit .001
python -B "$m/scripts/measure_seat.py" $glb "$paper/seat-config.json" --out "$out/seat"
python -B "$k/audit.py" $plan $glb --out "$out/check" --renders $out --labels
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/contacts.py" -- $plan --out "$out/contacts.json"
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/seams.py" -- --out "$out/seams.json"
python -B "$k/bodycheck.py" $plan $glb --out "$out/sections" --standing "$out/standing"
python -B "$k/eye_samples.py" $joint $plan $glb --out "$out/check-lids.json"
```

画板、工程、读回必须来自同一个版本。[离线观察镜](viewer.md)依照[基础流程](measured.md)第 5 段先做站姿 GLB、眼窗、`film.py` 和 `proof.py`。定格及其离线页按[姿态篇](reach.md)。切到 F1 睁眼、F49 放松、F52 和 F70 的复合视线，比较眼尾、虹膜上下端和眉笔；另看原有止点与闭眼。单个虹膜的上色轴可以有固定美术装配角，但眼骨不镜像视线。闭眼不靠隐藏眼球。

## 2　实物重投影

```powershell
$r = "$out/design"
python -B "$k/match_edition.py" $paper $glb --out $r
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/stages.py" -- "$r/registered.json" --out "$r/planes"
python -B "$k/folio.py" $r "$r/planes" --external "$r/observed.json" --drawings "$paper/curves" --out "$r/proof"
$f = "$out/standing"
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/stages.py" -- "$f/registered.json" --out "$f/planes"
python -B "$k/folio.py" $f "$f/planes" --out "$f/proof"
```

[match_edition.py](../examples/kite/match_edition.py)在 `registered.json` 固定原点、角度、长边跨度、时间。`report.json` 中的 `mesh` 是导出读回，`stages` 是解析预测。不同发型的双峰与不同衣领只留在 `design_only` 和解析项，不捏造物理点。`all_rms_D` 包括控制点，另列 `control_max_D`。`scores.csv` 的 `n_free` 在监督解中只是扣掉最初登记点的数目，**不是独立样本数**。手绘可见线与不含头发的几何外缘分别量，`foreground` 报真实发片遮挡。

[folio.py](../examples/kite/folio.py)可单独运行，也可加 `--sources 私有源表.json`：见[原始相机映射](measured.md)。禁止分栏拉伸、逐图对齐鼻口。实看顺序是底图 → 地标误差和可见弧 → 解析线 → 无发白模 → 实物墨线 → 赛璐璐。白模故意拿掉衣发饰件，不能据此判断轮廓归属。身体有单独的四幅站姿与定格手部检查。

## 3　先封存预测，再看新样本

```powershell
$release = "$d/examples/series_release.json"
python -B "$k/match_edition.py" $paper $glb --unseen $release --out "$out/release"
python -B "$k/match_edition.py" $paper $glb --unseen $release --condition --out "$out/five"
python -B "$d/scripts/contrast_views.py" $release --nose-drop .182766 .242766 --nose-z .349150 .479150 --chin-z -.12 .23 --nose-extra .053 --chin-extra .05 --out "$out/pairs.json"
```

- 主试验只用双十字和鼻晕；附加试验再用口心、颏点和水平眼动，去掉距颏 .09 个当幅尺内的弧，完整弧另存 `full_arcs`。真实数据缺口心的图单列 `unscored`，不拿手指代替嘴。两次是不同问题，分开报。
- **预期有退出 1 的诊断。** 先确认程序正常写出 `report.json` 与 `scores.csv`，核对缺行、未评分、数值和范围；有回溯或缺文件视为执行失败，不是超限结论。`contrast_views` 的输入假设来自本例侧图与读点，并非对另一幅图也成立。
- 对 `$out/release` 与 `$out/five` 分别令 `$r` 指向该目录，按第 2 段两条头部制板命令复核，这次 `--drawings "$r/curves"`。使用观测点表即可运行，不随附原作。看到结果之后不再称该图为新盲测。

## 4　失配时：在同一网格上重做镜位，不按帧捏脸

若眼神和头转混淆，进入[姿态再登记](../../anime-character-drawing/examples/pose_cards.py)。上下瞳色竖界当时尚未量。固定载体，取双十字、鼻晕、可见角、颏、可辨的嘴、每侧颊弧在弧长 20% 与 58% 附近的两个实测站，不用全弧。只解正交相机和共同视向八个量。触界、初值与去先验奇异值写入 `cards.json`。`--ink` 是另一份**事后**诊断，额外使用水平虹膜弦，和第一次的独立读数分开。两次均不把竖截线送入求解。

```powershell
$z = "$out/align"
python -B "$d/examples/pose_cards.py" $paper --out $z
# 先看 $z/curves 里的十张原画曲线与运动止点
$c = "$z/rig"
$u = "$z/seen"
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/gaze_keys.py" -- "$z/cards.json" --out $c
python -B "$t/delivery.py" "$c/Gaze.glb" --out "$c/delivery.json" --require-uv --require-skin --require-morph --min-animations 1 --samples 17 --meters-per-unit .001
python -B "$k/gaze_score.py" $paper $glb "$z/cards.json" "$c/Gaze.glb" --out $u
& $b --factory-startup -b "$c/Gaze.blend" --python-exit-code 1 -P "$k/stages.py" -- "$u/registered.json" --out "$u/planes"
python -B "$k/folio.py" $u "$u/planes" --external "$u/observed.json" --drawings "$z/curves" --out "$u/proof"
node "$t/viewer.mjs" "$c/Gaze.glb" "$c/Gaze.html" --views "$u/registered.json"
python -B "$t/film.py" "$c/Gaze.html" "$u/registered.json" --out "$u/web"
```

再运行时另设 `$z="$out/inkfit"`，只在 `pose_cards.py` 增加 `--ink`，其余步骤不变。新工程的 F107 至 F197 每隔 10 帧一个眼动命令；镜头在板上换向，头本身静止。不是 10 个新的角色。`gaze_score.py` 检查两次导出全部绑定顶点、三角索引、眼球与角膜绕心、非眼件保持原位。段首原位和已知转动不等于连续帧所有可能的碰撞都验证了。

要在新的原画上检查这些引导是否值得用，先读[同点成对复核](guides.md)。只比较未输入的同一组点，不把重新登记的控制也算作预测。

## 5　只在需比较同人不同画法时使用分组版

[series_fit.py](../../anime-character-drawing/examples/series_fit.py) 每次只把指定校准图送入该组形状损失，用独立的整套形参和中性姿态。不是按镜头切换脸。下例 D，`$solution` 仍是**最初**校准。先验画板后才建模。分组中没有联合版附加键。

```powershell
$study = "$base/D-study"
$item = "$base/D"
python -B "$d/examples/series_fit.py" $solution D --out $study
& $b --factory-startup -b --python-exit-code 1 -P "$k/studio.py" -- "$study/plan.json" --out $item --render
python -B "$k/match_edition.py" $study "$item/Kite.glb" --out "$item/design"
python -B "$k/match_edition.py" $study "$item/Kite.glb" --unseen "$d/examples/series_confirm.json" --out "$item/confirmation"
python -B "$k/match_edition.py" $study "$item/Kite.glb" --profile "$d/examples/lateral.json" --out "$item/profile"
```

C、R、E 分别换输出目录和组名；首次独立输入用 [series_reserve.json](../../anime-character-drawing/examples/series_reserve.json)，E 的另一次 E23 用 [series_confirm.json](../../anime-character-drawing/examples/series_confirm.json)。`--profile` 只适用于 D 的 S69。各组按第 1 段重测本身的工程和 GLB；第 2 段制板时省去 `--drawings`。要比较**相同镜位**的基础版，在分组计分命令加 `--control 基础plan.json 基础Kite.glb`，用基础版工程及 `control.json` 另渲一组传给 `folio.py --control-plates`。不要把不同眼动时间表当同一镜位对照。

**换角色。** `examples` 固定画法、表格、镜头编号和动作键。换掉自己的 `S(y,λ)`、开口、标志、镜位、笔形、遮挡面与控制器。可保留[登记与分组方法](../../anime-character-drawing/references/editions.md)、[多视图求解](../../anime-character-drawing/references/inverse.md)、[眼窝几何](seat.md)、[接触检查](surfaces.md)及[GLB 读取](delivery.md)。
