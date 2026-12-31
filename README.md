# 米多岚 · 角色画室

**Midolan Atelier** · 两套可以配合使用的角色制作 Skill，从数学原画到带骨骼与动作的 Blender 模型。

![米多岚 v015：正面、左侧、背面、右侧](gallery/midolan_v015_views.png)

[MITNC-1.1 · No Capture](LICENSE) · [浏览全部 17 张例图](gallery/README.md) · [绘画 Skill](anime-character-drawing/SKILL.md) · [建模 Skill](lowpoly-character/SKILL.md) · [衣发与步态公式](lowpoly-character/references/kinetics.md)

## 两套 Skill 怎么配合

| 入口 | 输入 | 输出 |
| --- | --- | --- |
| [anime-character-drawing](anime-character-drawing/) | 角色比例、头部角度、视线和姿态 | SVG、PNG、逐笔回放页面、人体透视画板与裁片参数 |
| [lowpoly-character](lowpoly-character/) | 同一版的中性曲线和 `midolan_plan.json` | 可编辑的 Blender 工程、贴图、带动作的 GLB 和离线预览页 |

两边共用一套坐标。比如，眉眼随颅球转面，虹膜按独立视轴投影；走跑时先画世界坐标里的脚印，再由腿长解膝盖。这样可以在建模之前发现比例或支撑问题。

示例角色是米多岚。换角色时请重新标定脸型、衣装、骨轴和幅度。这里提供的是可修改的参数化示例，并非把任意照片自动转成模型的服务。

## 快速开始

从仓库根目录运行以下 PowerShell 命令。两套 Skill 保持同级即可，直接运行脚本不需要安装到个人配置目录。

```powershell
git clone https://github.com/Asakitan/midolan-atelier-skills.git
cd midolan-atelier-skills
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$a = "./anime-character-drawing/scripts/atelier"
$m = "./lowpoly-character/scripts/atelier"
```

示例环境：Windows、Python 3.11、Blender 5.1.2。绘画依赖装到普通 Python，三维脚本由 Blender 自带 Python 执行。带文字的整身画板用到 `NotoSerifSC-VF.ttf`、`msyh.ttc` 和 `georgiai.ttf`；字体不随仓库分发，其他系统可在 [figure.py](anime-character-drawing/scripts/atelier/figure.py) 和 [plates.py](lowpoly-character/scripts/atelier/plates.py) 指定本地字体。

### 1 · 画一张头像

```powershell
& $py -B -X utf8 "$a/draw.py" --out output/portrait --stem midolan --pose -22 -9 0 --rest --scale 1
```

打开 `output/portrait/midolan.html` 看逐笔回放。`--pose` 依次为水平转角、俯仰、侧倾，单位为度。`--rest` 保留自然视线；想看跟随镜头的眼神，可换成 `--follow`。

| 眼部构造 | 彩色原画 |
| :---: | :---: |
| [![眼框与虹膜](gallery/eye-study.png)](gallery/eye-study.png) | [![米多岚头像](gallery/midolan_study.png)](gallery/midolan_study.png) |

### 2 · 先画全身与动作

```powershell
& $py -B -X utf8 "$a/ruler_book15.py" --out output/board
```

打开 `output/board/midolan_proportions.html`，对照正面与侧面的颈肩、腰封、指尖和足底。走路、跑步、转身三张画板还标出了左右脚的支撑时段。确认后使用同目录的裁片文件建模。

| 走路 | 跑步 | 转身 |
| :---: | :---: | :---: |
| ![走路](gallery/midolan_walk.png) | ![跑步](gallery/midolan_run.png) | ![转身](gallery/midolan_turn.png) |

### 3 · 从裁片生成 3D 角色

先把 `blender` 加入 PATH，或把 `$b` 设成 Blender 可执行文件的完整路径。以下步骤从零生成六骨站姿，然后装配 v015。**无需另找 v012 模型文件**。按顺序执行，某一步失败先检查该步；重复制作请换新输出目录。

```powershell
$b = "blender"
$plan = "output/board/midolan_plan.json"
$out = "output/model/midolan_v015"
& $b --factory-startup -b --python-exit-code 1 -P "$m/sculpt.py" -- paint output/rest --size 4096 --plan $plan
& $b --factory-startup -b output/rest/atelier.blend --python-exit-code 1 -P "$m/release.py" -- deliver output/model v012
& $b --factory-startup -b output/model/midolan_v012.blend --python-exit-code 1 -P "$m/perform.py" -- kinetic $plan "$out.blend"
& $b --factory-startup -b "$out.blend" --python-exit-code 1 -P "$m/perform.py" -- export "$out.glb"
& $py -B -X utf8 "$m/motion_glb.py" "$out.glb" --out output/model/check.json
```

![七段动作与手部、发束、袖口细节](gallery/midolan_v015_actions.png)

- **七段动作**：待机、挥手、比耶、提步、走路、跑步、转身。走跑在随行坐标内播放，前进里程保存在 `_cloth.json`；转身由根骨完成一整圈。
- **衣发联动**：10 根发骨、24 根裙骨、32 根袖口骨。动作已烘焙，工程内有手动重算脚本；修改动作后要重新检查穿插。
- **示例规格**：175 根骨骼、76,842 个本体三角面、单套四张 4K 贴图。数值属于示例，不是其他角色的硬性预算。

### 4 · 可选：打包离线动作台

安装 Node.js 与 npm 后，在仓库根目录执行。保留同目录、同名前缀的 GLB 和 `_cloth.json` 到打包结束。

```powershell
npm ci
node "$m/stage-pack.mjs" "$out.glb"
```

直接打开 `output/model/midolan_v015.html`。可旋转镜头、拖动帧条、调单个指节，在同一帧开关头发或衣料跟动。生成的页面可单独离线使用。

## 作为 Skill 使用

将 `anime-character-drawing` 和 `lowpoly-character` 两个完整目录并排放进客户端的技能目录，例如 `~/.agents/skills/`。若已有同名目录，先比较差异。只需要绘画时可单独使用第一套。示例提示：

> 使用 anime-character-drawing，先画同尺正侧全身和跑步支撑图，锁定肩宽与足长，让头发在摆臂后方留出空间。再用 lowpoly-character 从同版裁片生成带动作的 Blender 工程，检查袖口、手指、裙摆和头发在导出后是否相交。

## 延伸阅读

[人体与手足](anime-character-drawing/references/formulas.md) · [四视图定尺](anime-character-drawing/references/tailoring.md) · [肩袖与十指](lowpoly-character/references/acting.md) · [步态、发束与接触检查](lowpoly-character/references/kinetics.md)

仓库包含 Skill、配套脚本和示例图片。历史对照章节中提到的原始参考图、旧工程、字体和预生成模型不在仓库内。

## 许可协议

© 2026 Asakitan · [MIT + No Capture License（MITNC-1.1）](LICENSE)。NC 指 No Capture，不是非商业用途。第 2 条按行为界定授权排除范围，并列出例外情形。

复制或再分发时，请按第 1 条保留完整许可证、版权声明、SPDX 标识及相关署名。第三方依赖沿用各自的许可证。

[许可证原文来源](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) · `LicenseRef-MITNC-1.1`
