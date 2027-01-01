# 米多岚 · 角色画室

**Midolan Atelier** · 两套可以配合使用的角色制作 Skill，从数学原画到带骨骼与动作的 Blender 模型。

**[打开 3D 预览画室 ↗](https://asakitan.github.io/midolan-atelier-skills/)**　[米多岚](https://asakitan.github.io/midolan-atelier-skills/#midolan) · [发电机](https://asakitan.github.io/midolan-atelier-skills/#gentian) · [日寄郁](https://asakitan.github.io/midolan-atelier-skills/#reen) · **[GLM v003](https://asakitan.github.io/midolan-atelier-skills/#glm)**

[GLM v002b · 四视图与动作图解](gallery/README.md#glm-v002b)　·　[脸型返修](anime-character-drawing/references/glm.md)　·　[肩腕与比心](anime-character-drawing/references/glm-reach.md)　·　[尾巴、衣发与碰撞](lowpoly-character/references/glm.md)

[MITNC-1.1 · No Capture](LICENSE) · [浏览全部 68 张例图](gallery/README.md) · [绘画 Skill](anime-character-drawing/SKILL.md) · [建模 Skill](lowpoly-character/SKILL.md) · [衣发与步态公式](lowpoly-character/references/kinetics.md)

<table>
  <tr>
    <th width="25%" align="center"><a href="gallery/README.md#米多岚-v016b">米多岚</a></th>
    <th width="25%" align="center"><a href="gallery/README.md#发电机">发电机</a></th>
    <th width="25%" align="center"><a href="gallery/README.md#日寄郁">日寄郁</a></th>
    <th width="25%" align="center"><a href="gallery/README.md#glm-v002b">GLM</a></th>
  </tr>
  <tr>
    <td width="25%"><a href="gallery/midolan_v016b_face.png"><img src="gallery/midolan_v016b_face.png" alt="米多岚 v016b：银发、黑角与十字瞳" width="100%"></a></td>
    <td width="25%"><a href="gallery/gentian_face.png"><img src="gallery/gentian_face.png" alt="发电机：蓝色虹膜与菱形发饰" width="100%"></a></td>
    <td width="25%"><a href="gallery/reen_face.png"><img src="gallery/reen_face.png" alt="日寄郁：黑白挑染、花心瞳与贴布" width="100%"></a></td>
    <td width="25%"><a href="gallery/glm_v002b_face.png"><img src="gallery/glm_v002b_face.png" alt="GLM v002b：星光眼、眼罩与双铃" width="100%"></a></td>
  </tr>
</table>

[![四位角色的同尺全身正面实渲：米多岚、发电机、日寄郁、GLM](gallery/characters_mgrz.png)](gallery/characters_mgrz.png)

上排按眼高至下巴的距离对齐，下排按主发冠至地面的高度对齐。对照[相同镜位的去发与带发图](gallery/characters_heads.png)，可以看出鬓发如何改变脸的可见宽度。

## 换角色，从哪一步开始

**迁移造型方法，不迁移固定脸和骨架。** 两套 Skill 都以米多岚的精确线条、眼角转折、发束层次与赛璐璐平涂为美术基准。先画出能独立成立的二次元原画，再由可编辑曲面承载。角色像橡皮人，或只在正面像，数值达标也要返修。

| 手里有什么 | 用什么 | 交给下一步 |
|---|---|---|
| 文字设定、单图、多视图 | [开工单](anime-character-drawing/references/brief.md)和[相机标定](anime-character-drawing/references/calibration.md) | 人物锁定项、观测与先验、同尺原画和留出镜位 |
| 眼部标点、转面、眨眼 | [眼睛的几何](anime-character-drawing/references/eyes.md)和[眶口绑定](lowpoly-character/references/eye-rig.md) | 中性角点、眼窝、球心与半径、独立视线、动睑与开口检查 |
| 全身与衣发 | [头身截面](anime-character-drawing/references/volumes.md)、[结构装配](lowpoly-character/references/transfer.md) | 控制笼、关节、裁片与蒙皮；再做[布料](lowpoly-character/references/cloth.md)和[步态](lowpoly-character/references/motion.md) |
| 导出文件、难看的局部或动作帧 | [视觉退回表](anime-character-drawing/references/style.md)、[历次返修](lowpoly-character/references/lessons.md)和[GLB 读回](lowpoly-character/references/delivery.md) | 同相机对照、首命中归属、问题位置与修前修后证据 |

### 先看四份标准的实际差异

**米多岚 v016b** 示范连续眼窝、精细用线、十指和衣发动作；**不稳定发电机（Gen）** 示范蓝眼、不同的脸型与高挑分层服装；**日寄郁（Yuji）** 示范花心瞳、黑白分发和宽袖外套。**GLM v002b（Z）** 示范如何保住眼型、修鬓发和颈领，再把肩腕、比心、裙摆与狐尾放入同一套动作中。Gen 和 Yuji 的身体为静态；米多岚和 GLM 有全身动作。四份定稿都是具体人物，不是平均人体模板。

```powershell
python -B anime-character-drawing/examples/rulers.py --out output/rulers
```

只需 NumPy 和 Pillow，读取[随附实测数表](anime-character-drawing/examples/style-rulers.json)，得到 `faces.png`、`figures.png`、`foot.png`。无需私有原稿或模型。先对比眼高、颧下、下颌及发间开窗，再量胸腰、袖端、裙摆、足底和前缘。**轮廓和神态是硬验收，数值只是定位原因。**

| 想解决的问题 | 先画 | 再建模和复查 |
|---|---|---|
| 换角色后比例与体量不对 | [四份角色数据和坐标变换](anime-character-drawing/references/rulers.md) | [读回四份网格、统一镜位与可复用接口](lowpoly-character/references/standards.md) |
| 正脸太宽，眼角和鬓发难同时保住 | [分别量裸颅、露肤、眼距和外侧空白](anime-character-drawing/references/frontal.md) | [Aster 的三档局部修形、实际眼窗与颈顶干涉](lowpoly-character/references/front-fit.md) |
| 无鞋足形呆板、白袜下像五根管子 | [足弓、前掌、趾缘与短褶](anime-character-drawing/references/stocking.md) | [原件六视图、骨骼接地与独立薄层实验](lowpoly-character/references/soles.md) |
| 转面或表情不合原画 | [色座、姿态分歧与有界修形](anime-character-drawing/references/limits.md) | [原图留出报告和保留的反例](lowpoly-character/references/benchmark.md) |

实物投影、软件数值检查和独立原画匹配分别记录。G、R 的眼部几何和同镜位实渲检查通过，部分未参与拟合的眼角、色弦和颌线仍有失配。M 的白袜是连续不透明衣面；半透明层为单独计算样片，未替换原件。四人的例图、测量数据和示例程序保留原标尺版本。GLM 的实测基准仍是 v002b；[在线预览](https://asakitan.github.io/midolan-atelier-skills/#glm)使用精修后的 v003，两个版本的拓扑计数不同。

### GLM v002b · 从“脸显宽”查到“飘带穿发”

[![GLM 中性与眨眼比心](gallery/glm_v002b_duet.png)](gallery/README.md#glm-v002b)

同一镜位下，退回版眼线附近的亮区横跨 253 px，初测的 248 px 是裁框截断的下界。锁住眼型、恢复鬓发轮廓，定稿回到选定头像的 203 px。接着查立体深度：旧版跑步的一个时刻，左侧蓝带与鬓发有 28 对三角面相穿；只让局部发束向后退，复测为 0 对。看[同镜位眼窗对照](anime-character-drawing/references/glm.md)、[肩袖与双手](anime-character-drawing/references/glm-reach.md)和[局部修形及复验](lowpoly-character/references/glm.md)。

安装下方依赖后，在仓库根目录运行。以下五条都不需要角色原件，输出请指定新目录。

~~~powershell
python -B anime-character-drawing/examples/glm/plate.py --out output/glm-window
python -B anime-character-drawing/examples/glm/reach.py --out output/glm-reach
python -B lowpoly-character/examples/glm/clearance.py --out output/glm-contact
python -B lowpoly-character/examples/glm/secondary.py --out output/glm-secondary
python -B lowpoly-character/examples/glm/motion.py --out output/glm-motion
~~~

前两条重画测量板，中间两条用**小型合成几何**练习穿插与[惯性解算](lowpoly-character/references/glm-secondary.md)。最后一条读取 8 段动作的公开摘要，另传 `--glm FILE` 才会[从本机 v002b 实物重测](lowpoly-character/references/glm-motion.md)。解算结果已烘焙，不能据此推断 GLB 播放时会实时解布。

### 实测示范：Kite 短发飞行员

[从原图标点](anime-character-drawing/references/measurement.md) · [解脸部曲面](anime-character-drawing/references/inverse.md) · [全身尺度和不确定性](anime-character-drawing/references/body-data.md) · [联合版运行步骤](lowpoly-character/references/editions.md) · [结果、反例与未通过项](lowpoly-character/references/field-results.md)

**Kite / Aster 是另一份历史练习，不是发电机，也不属于这四份定稿。** 使用经认可的米多岚头像、四视图和多张立绘的数值观测，设计有自己眼型、短发、制服、掌指与鞋的另一位角色。角色的具体尺寸、头身、发束与骨骼预算都不是统一标准。找其他资料时先确认出处、授权与角度，再按画法和体型分组。公开部分不附私有原图，也不从历史模型反推画稿真值。

完成下方环境准备后，在仓库根运行。第一次看 `observed.csv` 是图像读数，`sections.csv` 是估计的三维截面；再看 `board.png`、`draft.png` 和 `uniform/figure.png`。先把设计画对，再进入 Blender。

```powershell
$d = "anime-character-drawing"
$obs = "$d/examples/atelier_measurements.json"
& $py -B "$d/scripts/fit_portrait.py" $obs --out output/kite-measured/fit
& $py -B "$d/scripts/score_portrait.py" $obs output/kite-measured/fit/solution.json --out output/kite-measured/scores --band .020
& $py -B "$d/examples/combined_fit.py" output/kite-measured/fit/solution.json --out output/kite-measured/aster-study
```

按[后续命令](lowpoly-character/references/editions.md)可生成全身工程、头眼动作 GLB、[三张独立定格和手部对照](lowpoly-character/references/reach.md)、同镜位解析曲线、白模、墨线、平涂和离线观察镜。若已运行上面三条命令，复用结果，从联合版装配起步，不要把旧解和新画板混用。

**如何读成绩。** [初次实测](lowpoly-character/references/results.md)中 I07 转面的颌线和眼角偏离明显。联合版以它作为返修材料，六张登记图共享同一脸型；它不再算盲测。另取的同人分镜仍有失配，按[镜位和画法](anime-character-drawing/references/editions.md)区分重新登记的收益与瞳色轮廓的代价。对照[倾斜原画的独立复核](lowpoly-character/references/guides.md)，可看到同一网格何时更接近原画、何时反被错认的下巴带偏。完整十指、走跑和衣发动画仍由下方米多岚案例示范。

**三分之四脸怎么修。** [原画侧的三条独立棱线](anime-character-drawing/references/ridges.md)与[实物 A/B 和独立图成绩](lowpoly-character/references/ridges.md)把镜头、尺度和眼姿锁住，分别检验后颌和前颊的横向修形。含[先画后建、逐度转面和实色眼宽的复现命令](lowpoly-character/references/ridge-run.md)。正侧轮廓守住了，部分斜面的重叠增加，但新图通过数没有增加；不要将收窄当作通用美化规则。

[此前的合成眼部与头肩对照](lowpoly-character/references/kite.md)继续可跑，用于核对单位、视线、校正键与导出，不是独立美术验收。新工具 `charfit`、`charbuild` 在右手系工作，图右 +X、向上 +Y、朝前 +Z；原画像素向下的 Y 只转换一次。换角色时重做观测表与适配器，不把 `charfit.plan/1` 当作自动整模服务。

## 两套 Skill 怎么配合（米多岚全身例）

[![米多岚 v016b：全身、眉眼与手势](gallery/midolan_v016b_cover.png)](gallery/midolan_v016b_cover.png)

**v016b · 从同一张画稿到两个立绘姿势。** 闭眼时内外眼角一起落下，眉毛只画在额头。刘海挡住的地方不透眉，发缝里保留原来的笔画。对照[眼睑分解](gallery/midolan_v016b_paper_eyelids.png)、[模型近景](gallery/midolan_v016b_eyes.png)与[正背发层](gallery/midolan_v016b_layers.png)，或查看[计算和复查方法](lowpoly-character/references/ink.md)。

| 入口 | 输入 | 输出 |
| --- | --- | --- |
| [anime-character-drawing](anime-character-drawing/) | 角色比例、头部角度、视线和姿态 | SVG、PNG、逐笔回放页面、人体透视画板与裁片参数 |
| [lowpoly-character](lowpoly-character/) | 同一版的中性曲线和 `midolan_plan.json` | 可编辑的 Blender 工程、贴图、带动作的 GLB 和离线预览页 |

这个例子按同一版画稿转换坐标。比如，眉眼随颅球转面，虹膜按独立视轴投影；走跑时先画世界坐标里的脚印，再由腿长解膝盖。这样可以在建模之前发现比例或支撑问题。

示例角色是米多岚。换角色时请重新标定脸型、衣装、骨轴和幅度。这里提供的是可修改的参数化示例，并非把任意照片自动转成模型的服务。

## 快速开始

从仓库根目录运行以下 PowerShell 命令。两套 Skill 保持同级即可，直接运行脚本不需要安装到个人配置目录。

```powershell
git clone https://github.com/Asakitan/midolan-atelier-skills.git
cd midolan-atelier-skills
python -m venv .venv
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
& $py -m pip install -r requirements.txt
$a = "./anime-character-drawing/scripts/atelier"
$m = "./lowpoly-character/scripts/atelier"
$work = "output/v016b"
```

示例环境：Windows、Python 3.11、Blender 5.1.2。绘画依赖装到普通 Python，三维脚本由 Blender 自带 Python 执行。带文字的整身画板用到 `NotoSerifSC-VF.ttf`、`msyh.ttc` 和 `georgiai.ttf`；字体不随仓库分发，其他系统可在 [figure.py](anime-character-drawing/scripts/atelier/figure.py)、[plates.py](lowpoly-character/scripts/atelier/plates.py)、[editorial16.py](lowpoly-character/scripts/atelier/editorial16.py) 和 [diptych16.py](lowpoly-character/scripts/atelier/diptych16.py) 指定本地字体。

### 1 · 画一张头像

```powershell
& $py -B -X utf8 "$a/draw.py" --out "$work/portrait" --stem midolan --pose -22 -9 0 --rest --scale 2
```

打开 `output/v016b/portrait/midolan.html` 看逐笔回放。`--pose` 依次为水平转角、俯仰、侧倾，单位为度。`--rest` 保留自然视线；想看跟随镜头的眼神，可换成 `--follow`。

| 眼部构造 | 彩色原画 |
| :---: | :---: |
| [![眼框与虹膜](gallery/eye-study.png)](gallery/eye-study.png) | [![米多岚头像](gallery/midolan_study.png)](gallery/midolan_study.png) |

### 2 · 先画全身与动作

```powershell
& $py -B -X utf8 "$a/ruler_book16.py" --out "$work/board"
```

打开 `output/v016b/board/midolan_proportions.html`，核对颈肩、腰封、指尖和足底，再看两个姿势中袖口与手的前后关系。走路、跑步、转身三张画板还标出了左右脚的支撑时段。确认画稿后，用同目录的 `midolan_plan.json` 建模。

| 同尺正侧与骨架 | 拢手与侧首 |
| :---: | :---: |
| ![正侧原画](gallery/midolan_v016b_paper_proportions.png) | ![立绘原画](gallery/midolan_v016b_paper_cels.png) |

| 走路 | 跑步 | 转身 |
| :---: | :---: | :---: |
| ![走路](gallery/midolan_v016b_paper_walk.png) | ![跑步](gallery/midolan_v016b_paper_run.png) | ![转身](gallery/midolan_v016b_paper_turn.png) |

### 3 · 从裁片生成 3D 角色

先把 `blender` 加入 PATH，或把 `$b` 设成 Blender 可执行文件的完整路径。以下步骤从零生成六骨站姿，然后用 `atelier` 装配 v016b。**无需另找 v012 模型文件**。请逐条执行，某一步失败时先停在该步。再次制作时请从画板起改用新的 `$work` 目录。

```powershell
$b = "blender"
$plan = "$work/board/midolan_plan.json"
$out = "$work/model/midolan_v016b"
& $b --factory-startup -b --python-exit-code 1 -P "$m/sculpt.py" -- paint "$work/rest" --size 4096 --plan $plan
& $b --factory-startup -b "$work/rest/atelier.blend" --python-exit-code 1 -P "$m/release.py" -- deliver "$work/model" v012
& $b --factory-startup -b "$work/model/midolan_v012.blend" --python-exit-code 1 -P "$m/perform.py" -- atelier $plan "$out.blend"
& $b --factory-startup -b "$out.blend" --python-exit-code 1 -P "$m/perform.py" -- export "$out.glb"
& $py -B -X utf8 "$m/motion_glb.py" "$out.glb" --out "$work/check.json"
& $py -B -X utf8 "$m/forehead16.py" "$out.glb" --out "$work/front.json"
& $py -B -X utf8 "$m/eyeline16.py" "$out.glb" --out "$work/lids.json"
& $py -B -X utf8 "$m/occlusion16.py" "$out.glb" --out "$work/closed.json"
```

![四向同尺立姿](gallery/midolan_v016b_views.png)

- **两个定格**：I00 拢手闭眼、I04 侧首。它们有单独的镜头和动画段，可以旋转查看，不占七段动作的循环时间。
- **七段动作**：待机、挥手、比耶、提步、走路、跑步、转身。走跑在随行坐标内播放，前进里程保存在 `_cloth.json`；转身由根骨完成一整圈。
- **衣发联动**：10 根发骨、24 根裙骨、32 根袖口骨。动作已烘焙，工程内有手动重算脚本；修改动作后要重新检查穿插。
- **示例规格**：175 根骨骼、76,842 个本体三角面、单套四张 4K 贴图。数值属于示例，不是其他角色的硬性预算。

![七段动作与手部、发束、袖口细节](gallery/midolan_v016b_actions.png)

### 4 · 可选：打包离线动作台

安装 Node.js 与 npm 后，在仓库根目录执行。保留同目录、同名前缀的 GLB 和 `_cloth.json` 到打包结束。

```powershell
npm ci
node "$m/stage-pack.mjs" "$out.glb"
```

打开 `output/v016b/model/midolan_v016b.html`，可以旋转镜头、逐帧查看、调单个指节，或在同一帧开关头发与衣料跟动。页面已内嵌模型和动作数据。通用 GLB 查看器可显示标准材质；要还原笔压描边，请使用离线台。

| 查看内容 | 在页面地址末尾添加 |
| --- | --- |
| 拢手、侧首 | `#I00`、`#I04` |
| 双眼闭合、单眼眨动 | `#closed`、`#wink` |
| 正面发型、比耶侧发 | `#locks`、`#curl` |
| 同帧肩侧与背面长发 | `#layers`、`#cascade` |

要生成封面、双立绘、四视图和影片，或按像素反查发片，见[完整出图命令与验收范围](lowpoly-character/references/ink.md)。

## 作为 Skill 使用

将 `anime-character-drawing` 和 `lowpoly-character` 两个完整目录并排放进客户端的技能目录，例如 `~/.agents/skills/`。若已有同名目录，先比较差异。只需要绘画时可单独使用第一套。示例提示：

> 使用 anime-character-drawing，先画同尺正侧全身和跑步支撑图，锁定肩宽与足长，让头发在摆臂后方留出空间。再用 lowpoly-character 从同版裁片生成带动作的 Blender 工程，检查袖口、手指、裙摆和头发在导出后是否相交。

## 延伸阅读

[人体与手足](anime-character-drawing/references/formulas.md) · [四视图定尺](anime-character-drawing/references/tailoring.md) · [肩袖与十指](lowpoly-character/references/acting.md) · [步态、发束与接触检查](lowpoly-character/references/kinetics.md) · [双立绘、发影与遮眉](anime-character-drawing/references/ink.md)

历史对照章节中提到的原始参考图、旧工程、字体和原版导出文件不在仓库内。跨渲染器自动实拍步骤单独使用 Playwright 和本地 Chromium，不是绘图、建模或人工看离线页的前置条件。

## 在线画室与本地预览

**[打开 GLM v003 · 在线 3D 预览 ↗](https://asakitan.github.io/midolan-atelier-skills/#glm)**　拖动旋转，滚轮或双指缩放，双击还原。可切换全身、半身和面部镜头，暂停后拖动时间轴查看任意时刻。

- **GLM** 从眨眼比心开始。试试「半身 → 比心」看指尖接触，或「全身 → 后斜 → 行进急停」看转身后狐尾、发梢与裙摆的回落。八段动作还包括待机、眼神、摇尾、走路、跑步与转身。十种表情选项含「随动作」、左右单眨、视线和两种笑容；左右按角色自身区分。转身与行进急停默认停在末帧，开启循环后从新朝向接着转。衣发与饰物随动作播放已烘焙的解算结果。
- **米多岚** 有七段全身动作和两个定格姿势；**发电机、日寄郁** 保持站姿，展示眼动、眨眼和预览页添加的轻微点头、转头。

[GitHub Pages](https://asakitan.github.io/midolan-atelier-skills/) 从 `main` 的 [docs/](docs/) 发布，无需安装 Skill。使用支持 WebGL 2 和 gzip 流解压的浏览器。页面只加载当前角色的模型（压缩后前三位约 5.7–7.9 MB，GLM 约 15.1 MB）。**浏览器可取得预览用的网格、绑定、动作和内嵌颜色贴图**。GLM 保留三张 4K 色图、原描线几何和动作采样，省去平涂不需要的顶点法线。原始参考、Blender 工程、完整制作贴图与可重算的物理解算器不随网页发布。

本地在仓库根目录执行 `python -m http.server 8000 --bind 127.0.0.1 --directory docs`，打开 `http://127.0.0.1:8000/`。修改 [预览器源码](web/) 后，运行 `npm ci` 和 `node tools/build-web.mjs` 重建脚本及[许可与署名](docs/NOTICE.txt)。浏览或重建网页脚本无需原版模型。维护者如需单独更新 GLM，可用 [资源打包脚本](tools/web-assets.py) 执行 `python tools/web-assets.py --glm path/to/GLM_v003.glb`，其余三个角色的资源保持不变。

## 许可协议

© 2026 Asakitan · [MIT + No Capture License（MITNC-1.1）](LICENSE)。NC 指 No Capture，不是非商业用途。第 2 条按行为界定授权排除范围，并列出例外情形。

复制或再分发时，请按第 1 条保留完整许可证、版权声明、SPDX 标识及相关署名。第三方依赖沿用各自的许可证。

[许可证原文来源](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) · `LicenseRef-MITNC-1.1`
