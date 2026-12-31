# 斜颌隔离试验 · 复现步骤

从[联合版 Aster](editions.md)运行到原工程、原 GLB 与 `design/observed.json` 可用。沿用 `$b`（Blender 路径）、`$paper`、`$out`、`$base`、`$k`、`$d`、`$t`。从配对 Skill 的上级目录执行；每次使用新输出目录。示例命令固定了这一个角色的映射，通用部分见[公式和适配边界](../../anime-character-drawing/references/ridges.md)。

## 画板和实际几何

```powershell
$run = "$base/rails"
$draft = "$run/plot"
$old = "$out/Kite.glb"
$baseline = "$paper/plan.json"
python -B "$k/ridge_plan.py" $paper $out --out $draft
```

先打开 `draft.png`，检查上方水平环的 F/J/C 相对位置、左下短带反例和右下转面。读 `rail-data.json` 的逐层宽度、带权及回摆。正面和侧面正确但斜面显宽时做这个试验；若起点正面已有错，先改[真实标定](../../anime-character-drawing/references/inverse.md)。下面每次都从**同一份未改动的 A** 读入。

```powershell
foreach ($variant in "J","B") {
    $dest = "$run/$variant"
    & $b --factory-startup -b --disable-autoexec "$out/Kite.blend" --python-exit-code 1 -P "$k/ridge_edit.py" -- "$draft/$variant.json" --out $dest
    if ($LASTEXITCODE) { throw "export" }
    python -B "$k/ridge_guard.py" $baseline $old "$dest/plan.json" "$dest/Kite.glb" --out "$dest/guards.json"
    if ($LASTEXITCODE) { throw "not isolated" }
    python -B "$k/facesweep.py" $baseline $old "$dest/plan.json" "$dest/Kite.glb" --out "$dest/sweep"
}
$candidate = "$run/B"
$edited = "$candidate/Kite.glb"
$newplan = "$candidate/plan.json"
& $b --factory-startup -b --disable-autoexec "$candidate/Kite.blend" --python-exit-code 1 -P "$k/contacts.py" -- $newplan --out "$candidate/contacts.json"
python -B "$k/audit.py" $newplan $edited --out "$candidate/check" --labels
python -B "$t/delivery.py" $edited --out "$candidate/delivery.json" --require-uv --require-skin --require-morph --min-animations 1 --samples 17 --meters-per-unit .001
```

[ridge_guard.py](../examples/kite/ridge_guard.py)比较实际绑定点、面朝向、三角对角线、材质和贴图、动作、眼眶、口鼻中线与外壳。`ok` 还不够，必须有实际移位，检查 `face.moved`、`peak_X_U`、`moving_socket_points` 和逐点记录。浮点对照采用 .0002 U 的位置限、.000002 的无量纲限、.0000002 的 UV 限，按本例米制导出误差而定。鼻颏、正侧轮廓、闭眼、接合或遮挡失守时先回退，不靠重配镜头通过。

## 两个工程的同镜位白模、墨线、成片

```powershell
$pair = @(
    @{ label="A"; dir=$out; plan=$baseline; glb=$old },
    @{ label="B"; dir=$candidate; plan=$newplan; glb=$edited }
)
foreach ($cut in $pair) {
    $folder = "$run/gates/" + $cut.label
    New-Item -ItemType Directory -Path $folder | Out-Null
    Copy-Item -LiteralPath "$draft/views.json" -Destination "$folder/views.json"
    & $b --factory-startup -b --disable-autoexec ($cut.dir+"/Kite.blend") --python-exit-code 1 -P "$k/stages.py" -- "$folder/views.json" --out "$folder/planes"
    python -B "$k/lid_widths.py" $cut.plan $cut.glb --out "$folder/eyes"
}
python -B "$k/ridgeplates.py" "$run/gates/A" "$run/gates/B" --out "$run/boards"
```

[ridgeplates.py](../examples/kite/ridgeplates.py)要求两组镜位和原生 PNG 元数据对应。右上红色是失去的覆盖，蓝绿是新增覆盖；右下按行量带符号的向外位移，单位 px。先看双向斜面、侧脸、抬头下颏与颈根的负形，再看全发后的读形。真实 GLB 核查可沿用[实物观察镜](viewer.md)，用 `$out/views.json`（原 Aster 的 35 个动作镜位）与 `$edited` 打包，不要把它当 13 个白模对照镜位。

### 连续扫角

一次输出 2 × 181 × 3 张原生图。已有相同门幅、同帧原渲染可复用，禁止插帧或压图。保留逐度数据，`--film` 可选，需 FFmpeg 和 libx264，产出 24 fps 无声对照。若两套眼睛行表不同，先找原因为何改颌连带改了眼睛；不要沿用合并的眼宽曲线。

```powershell
python -B "$k/ridge_turn.py" gates "$run/yaw.json"
foreach ($cut in $pair) {
    & $b --factory-startup -b --disable-autoexec ($cut.dir+"/Kite.blend") --python-exit-code 1 -P "$k/stages.py" -- "$run/yaw.json" --out ("$run/sweep-"+$cut.label)
}
python -B "$k/ridge_turn.py" compare $newplan "$run/yaw.json" "$run/sweep-A" "$run/sweep-B" "$run/gates/A/eyes/widths.json" "$run/gates/B/eyes/widths.json" --out "$run/turn" --film
```

## 原画 A/B

同一份已锁定镜位表输入两副几何。[ridge_score.py](../examples/kite/ridge_score.py)返回的是成对实测数据，不替代视觉签发。`design` 是设计输入，`release` 是旧 N 分镜的三点相机；二者都不重求。只看 J 时将 `$newplan,$edited` 换成 `$run/J` 内的文件并另设输出目录。

```powershell
python -B "$k/ridge_score.py" $paper $old $newplan $edited "$out/design/observed.json" --out "$run/calibration"
python -B "$k/ridge_score.py" $paper $old $newplan $edited "$out/release/observed.json" --out "$run/prior"
```

新 U 和 V 要在几何已封存后才开放。基准 A 只解一次镜位与眼动命令，`--rails` 不接收变形后的方案。`ridge_score.py` 对 H/J 和 U/V 的 `cards.json` 会从相应原始数字表复算分组、缺失项、实际控制位置及排除半径外的编号，防止把验收点混回求解；两模型必须共用这份卡片。它不重解相机，也不独立证明登记时的所有操作，须保留封存记录。[guided_cards.py](../../anime-character-drawing/examples/guided_cards.py)保留未登记项。核对 `curves` 的角度、压感与开口后再烘眼骨。若做已见的 H/J 回归，直接复用[引导试验](guides.md)原有 `cards.json`，不重复求解。

```powershell
$batch = "$run/uv"
python -B "$d/examples/guided_cards.py" $paper --rails --out $batch
foreach ($cut in $pair) {
    & $b --factory-startup -b --disable-autoexec ($cut.dir+"/Kite.blend") --python-exit-code 1 -P "$k/gaze_keys.py" -- "$batch/cards.json" --out ($batch+"/"+$cut.label)
}
$first = "$batch/A/Gaze.glb"
$second = "$batch/B/Gaze.glb"
python -B "$k/ridge_guard.py" $baseline $first $newplan $second --out "$batch/guards.json"
if ($LASTEXITCODE) { throw "gaze mismatch" }
$measured = "$run/paired"
python -B "$k/ridge_score.py" $paper $first $newplan $second "$batch/cards.json" --out $measured
foreach ($key in "A","B") {
    & $b --factory-startup -b --disable-autoexec "$batch/$key/Gaze.blend" --python-exit-code 1 -P "$k/stages.py" -- "$measured/$key/registered.json" --out "$measured/$key/planes"
}
$test = "$measured/B"
python -B "$k/folio.py" $test "$test/planes" --external "$test/observed.json" --drawings "$test/curves" --control-plates "$measured/A/planes" --out "$test/proof"
```

只在持有对应原画的本机给 `folio.py` 增加 `--sources 本机映射.json`。否则观测板仍按分发的点、弧和原始尺绘制。用 `paired.json`、`pair.csv` 与[真实结果、阈值和退回条件](ridges.md)对照。不要把不在画面内的位置补成真值，也不要把旧 B 分组、J 编号的原画与这里的几何版本混淆。
