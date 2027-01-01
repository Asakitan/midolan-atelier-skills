# 三份标准实物：读回、同尺看图、再迁移

先读[角色身份与三把尺](../../anime-character-drawing/references/rulers.md)。**不以最后修改时间、另一个人物的好评或试验成功代替版本确认。** M 取米多岚生产版 v016b，不取另一次历史复刻；G 对应不稳定发电机 YF–05，取现成蓝眼长双尾 `Gentian` 原定妆，未叠加收颊；R 对应日寄郁 Yuji，取已完成的 `Reen`。G、R 为项目设定派生的三维研究成品，并非把游戏分层立绘文件改个后缀。Aster 是[脸宽修正案例](front-fit.md)。三份标准保留原件，不给它们套试验修形。

- M 的眉发修订和眼、手、步态、衣发细节看[历史工序](atelier.md)、[笔形与真实遮挡](ink.md)。G 从项目正侧服装卡和头像辨认；R 的原头稿是母图放大，不是第二个独立来源，旋转和衣服以同版站姿卡为准。来源、角色、造型阶段、机位、置信半径和验证角色要在使用前登记。头像、立绘、角色工程及原图标注板只在有使用依据的本地环境使用。
- **只有技能文件**：可直接生成[三张可移植量尺板](../../anime-character-drawing/examples/rulers.py)，不是从网格倒推一张“独立原画”。G、R 的程序画板、纸稿参数、保留的失败测试及构造示例也可单独复算。**已有成品**：跳过重建，直接读下面第 2 节。不要为了量尺生成替代角色。

## 1　怎样从纸稿得到不同的模型

用两条实际路线说明适配。以下均从配对目录上级运行，需 `requirements.txt` 的普通 Python 环境，Blender 脚本使用其自带 Python，实测 Blender 5.1.2。输出指定新路径；已有同版 `plan.json` 与 GLB 时优先使用。画板不读取留出表。

```powershell
$d="anime-character-drawing"
$m="lowpoly-character"
$e="$m/examples"
$t="$m/scripts/charbuild"
$w="output/standing"
$g="$w/G"
$r="$w/R"
$b="blender"
python -B "$d/examples/gentian/plate.py" --as-drawn --out "$w/paper-G"
python -B "$d/examples/reen/plate.py" --out "$w/paper-R"
```

分别看 `face-paper.png`、`costume-paper.png`、`fit.json` 和 `plan.json`。G 的正/侧眼和地面共同配准后，还有互反的约 1.028 U 残差，保留它；R 将主稿的标志与站姿卡对齐，训练斜视估计约 −28.37°。[G 的纸稿适配器](../../anime-character-drawing/examples/gentian/setting.py)保留单独的 `--cheek-study` 分支和[旧对照](../examples/gentian/cheeks.py)，不作标准输入。[R 的适配器](../../anime-character-drawing/examples/reen/bound.py)保留球冠与色座之争。**只在需要复现实例且已看过画板时，才执行下两条**：

```powershell
& $b --factory-startup -b --disable-autoexec --python-exit-code 1 -P "$e/gentian/build.py" -- "$w/paper-G" --out $g --render
& $b --factory-startup -b --disable-autoexec --python-exit-code 1 -P "$e/reen/build.py" -- "$w/paper-R" --out $r --render
```

**公共接口和专属配方的分界：**

| 层 | 可以复用 | 每个人重做 |
|---|---|---|
| 原画 | [同尺正侧、宽深截面、内外角和眼座](../../anime-character-drawing/scripts/charfit/gates.py)、[画板](../../anime-character-drawing/scripts/charfit/sheetplate.py) | 读点表、分段掩码、角色轴、深度先验、笔形与纸面标尺 |
| 空间 | [开窗和回口](../scripts/charbuild/faceplate.py)、[球与色座](../scripts/charbuild/orbit.py)、[睑笔输运](../scripts/charbuild/lash_transport.py) | 眶口纬带、角位与后退量、压感余量、色座高度、眉与发交界 |
| 独立物件 | [`Piece`、放样、环、管](../scripts/charbuild/patterns.py)、[笔形函数](../scripts/charbuild/nib.py) | 裁片、发束、固定位和命名；零件输入为本例正图 u、v 和朝左侧图 u，不能直接当 Blender XYZ |
| 装配 | [`bench`](../scripts/charbuild/bench.py)约定纸稿、色表、命名部件与笔刷，独立网格、UV、骨与形态键分开 | [G 组装](../examples/gentian/build.py)的蓝花、手套、发尾、跟靴与[R 组装](../examples/reen/build.py)的发髻、银挑染、领片、铃袖、软褶是个案代码，不是全自动人体生成器 |
| 验收 | [`Edition`](../scripts/charbuild/observatory.py)将导出拆点映回原笼，[双眼与首交](../scripts/charbuild/contact_sheet.py)、[原画量测](../scripts/charbuild/gauge.py) | 面标签、骨名、眼墨分类、哪些方向实际可见、哪些地标算登记。换绑定方式必须适配，不能将“未识别”记作零错 |

[`delivery.py`](../scripts/charbuild/delivery.py)适用于其声明范围内的自包含三角 GLB。上述 `Edition`、`style_pair`、`style_body` 等不是未知模型的自动语义分类器。G/R 的样例是头眼动作、静态服装；要十指、步态与布料，转到[动作与支撑](motion.md)和[衣料](cloth.md)，不能以这两份静态成品证明全身绑定。

## 2　实际三维读数

`$Mglb` 指向已有的 `midolan_v016b.glb`，`$g`、`$r` 是分别含 `plan.json` 与 `Gentian.glb`、`Reen.glb` 的目录，沿用第 1 节变量。已有原件不做另存。私有输入的绝对路径不要写入分发文件。

```powershell
New-Item -ItemType Directory -Path "$w/read" | Out-Null
python -B "$e/style_pair.py" $Mglb $g $r --out "$w/read/head.json"
python -B "$e/style_body.py" $Mglb $g $r --out "$w/read/body.json"
python -B "$e/style_views.py" $Mglb "$g/Gentian.glb" "$r/Reen.glb" "$w/read/head.json" --out "$w/views"
```

[头眼读回](../examples/style_pair.py)取 GLB 默认姿态；M 在旧 atlas 的 UV 岛间找同位接缝，G/R 用编辑笼与杯口公共顶点。拟合未切去的球面支撑，测弦面、表面最高点、角点、边缘和中性最短距离。**球的最前点、虹膜最前点、印在表面的亮点、角膜和眼睑笔尖是五个量。** 用皮肤最近三角面到球心的距离减支撑半径，不用边缘顶点距离代替；对切口头还要核对球心的内外侧和各机位可见域。

| 中性实物，U（各自尺） | M | G | R |
|---|---:|---:|---:|
| 右眼球心 `(X,Y,Z)` | −19.724, 0, 31.174 | −14.975, −.040, 12.769 | −18.242, .067, 22.365 |
| 右内角 X / Y / Z | −14.339 / 3.421 / 52.326 | −9.925 / 2.550 / 31.570 | −11.014 / 5.300 / 44.450 |
| 右外角 X / Y / Z | −45.566 / 1.720 / 32.878 | −31.525 / 4.050 / 13.400 | −39.326 / −1.570 / 24.300 |
| 球半径 / 虹膜半径 | 17.693 / 11.077 | 13.295 / 7.101 | 16.633 / 12.512 |
| 弦面离心距 / 实际色座拱高 | 13.796 / 3.897 | 11.239 / 2.055 | 10.959 / 1.598 |
| 周缘采样最小球隙，右 / 左 | 1.067 / 1.067 | 1.237 / 1.795 | 1.633 / 1.867 |
| 中性最近三角面球隙，不含透明层 | .351 | .481 | .767 |
| 支撑半径/H；虹膜半径/球半径 | .393；.626 | .371；.534 | .376；.752 |
| 脸部标称笔宽 U | .930 | .426 | .499 |

H 为眼至颏。只按本表看，半径/H 的差异远小于虹膜/球半径的差异；不要为了放大花心把整颗眼推到脸外。固定主视线时看外角的 Y 差与 Z 差；G 的上扬和 R 的下落不能互换。M 的白睫内侧红尖、G 的蓝色环、R 的花心有各自的表面偏置，不强制共享画面横坐标。活体间隙另按[眼窗与动作实测](benchmark.md)检查。

| 实物统计 | M | G | R |
|---|---:|---:|---:|
| 部件数 / 脸三角 | 21 / 15,196 | 231 / 27,884 | 98 / 33,568 |
| 本体三角 / 含文件内墨壳 | 76,842 / 76,842 | 171,328 / 298,514 | 153,437 / 261,345 |
| 材质 / 内嵌图 | 1 / 3 | 83 / 2 | 61 / 3 |
| 骨数 / 动画轨组 | 175 / 9 | 4 / 1 | 4 / 1 |

M 的 `Midolan_PBR` 和舞台默认平涂显示分开算，运行时压力描线不在 76,842 内。G/R 的平涂材质用内嵌无光照扩展和实际 `Stroke.*` 反壳。不同预算、设备或画风下先定轮廓像素误差再简化；不要把研究用面数当低模门槛。外壳近处和远处都要检查接缝，不靠全局平滑消去断口。

[全身读回](../examples/style_body.py)按衣片与全层分别采 42 个同高站和 34 个具名截面，正背左右的可见段与隐藏几何分开记录。[同尺实渲](../examples/style_views.py)需 Three.js、esbuild，以及 Python Playwright 和本机 Chromium。和[观察镜](viewer.md)相同，依赖从当前工作目录解析；调用本机安装版也应站在装有这些依赖的项目中，脚本与画板可用绝对路径。每个模型 13 个成片头窗、13 个去发脸窗和 6 个全身窗，共 96 张。头窗高度 4.15 H，整身 1.22 S；不按角度重居中。去发保留原贴图上的投影，不当白模。M 的[专属显示适配](../examples/style_views.mjs)取底色及压力壳，G/R 保留原材质。按 `face.png`、`turn.png`、`stand.png`、`volume.png` 浏览，实际表见 `views.json`。只要同名不同版的颊形或面数不合，就停下核对版本。

## 3　再交回绘画侧

沿用[足部测量](soles.md)输出和变量 `$f`，必须有原配动作行程。下例只写新分析表，不覆盖随附数据。

```powershell
python -B "$e/reference_data.py" "$w/read/head.json" "$w/read/body.json" "$f/shape.json" "$f/toes.json" "$f/motion.json" "$f/layers/layers.json" --out "$w/read/rulers.json"
```

[交接程序](../examples/reference_data.py)保留头部曲线输入精度，全身和足区是结构化摘要。发布前复核素材使用范围，只交允许的分析参数。**验收顺序**：源画的可读性 → 裸形 → 墨线与固有色 → 实际成片和动作 → GLB 读回 → [未训练图与明确失败记录](benchmark.md)。角色的审美选择和跨画法的几何准确性分开签字。
