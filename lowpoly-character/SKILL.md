---
name: lowpoly-character
description: "按二次元角色设定和同尺原画制作、修整可编辑的 Blender 低模与带动作 GLB。适用于原画反求、米多岚式赛璐璐造型、脸宽与眼窝修正、手足拓扑、薄层白袜、衣发、骨骼蒙皮、动作穿插及导出复查。含 GLM 的狐尾、铃铛、飘带跟动与急停回摆案例。"
---

# 二次元角色建模：用真实曲面承载原画

**美术硬标准是米多岚最终版的二次元完成度，不是任意卡通模型。** 换人设要换比例、发束、眼型、配色与拓扑，不要换成橡皮人。鼓眼或眼睛贴墙、颅颊过圆、下颌平底、香肠肢体、塑胶高光、全局平滑糊发、发片透眉，任一出现都退回。数字通过但神态、轮廓或用线仍错，先修结构再交付。

**四份定稿标尺**：[米多岚 v016b、发电机 Gen、日寄郁 Yuji、GLM v002b](references/standards.md)。先看本角色原画，再借对应标准的比例关系、结构和线条。蓝眼的发电机与琥珀星眼的 Aster 分开。定稿文件只读；另一份试改、合成自测、相同人设异画法，都不是可替换的独立真值。

## 输入、分支、输出

- 输入：确认过的同尺正侧、关键角度和表情，局部基、尺度、分层笔形、裁片、需独立控制的部位、动作和目标设备预算。标明观测、推定与锁定项。先读[从原画到工程](references/transfer.md)。
- **原画比旧模型优先。** 数据首选用户认可的米多岚原画、四视图和原画参数；新角色用本人的观测定身份。其次才用来源与用途明确的日式动画设定图，按画法与体型分组。没有可信样本就保留先验范围，不虚构统一动漫标准。旧模型的错误和合成自测成绩均非真值。[私有标点与证据边界](../anime-character-drawing/references/measurement.md)
- **只有人设或原图** → 先用 [anime-character-drawing](../anime-character-drawing/SKILL.md) 画眼型、颅面、体块与关键动作。没有侧图就明确深度先验和候选；不要凭单张彩图直接堆几何。
- **正脸显宽** → [裸线与发间开窗分量](../anime-character-drawing/references/frontal.md) → [局部横移与动态眼眶保护](references/front-fit.md)。守住五官、眼裂、颏长、视线与侧面，复查鬓发、耳和隐藏颈顶。
- **眼型已定，改发后脸宽、飘带穿鬓发** → 按 [GLM 的三版开窗](../anime-character-drawing/references/glm.md)定位层，再做[局部退深与共点穿插复验](references/glm.md)。只修导致问题的表面，保留正面线条，补验侧面、动态和墨壳。
- **袖口、尾巴或长发跟动** → [先定肩腕和手势](../anime-character-drawing/references/glm-reach.md)，再[固定步长试算](references/glm-secondary.md)，最后[读回蒙皮与局部余摆](references/glm-motion.md)。覆盖连续起步、走路、制动、转身和静止，分开根骨移动、骨端、尾尖顶点和接触。
- **正侧合格但斜脸显宽** → 先看[独立棱线画板](../anime-character-drawing/references/ridges.md)，再做[固定镜头的几何对照](references/ridges.md)。检查连续转面、真实遮挡下的近远眼宽比与新图误差；局部收窄不等于更像原画。
- **赤足、无鞋或白袜** → [足形、厚度与趾缘画板](../anime-character-drawing/references/stocking.md) → [切面、接地与薄层首交](references/soles.md)。先区分裸足、单层连袜和真正双层，原件没有的结构不能列成观测。
- **已有工程** → 只读重开，记故障镜位、时刻和归属面。沿用已批准部分，独立出修订；先比较关材质、关描线和关跟动的同帧，再决定改哪一层。保留原件、旧版本、图例与脚本。
- **新人物** → 在 `scripts/charbuild/` 选几何与验收接口，按该人物重写装配、裁片、控制名和阈值。**米多岚**才用下方历代工序。**Kite** 是转移比例、重新设计的全身样例，另有合成头肩对照；两者都不是通用模板。
- 输出：有命名层和独立控制的源工程、可追溯贴图与参数、与需求相符的 GLB/动作、实渲对照和验证记录。说明采样范围、推定项和未覆盖部分。按目标平台分别计本体、外扩壳与额外层；没有通用的固定面数、骨数、色值或贴图规格。

## 执行：前一道失败先返修

1. **先验裸形，后做细节。** 新轴 +X 图右、+Y 上、+Z 朝前，U 为本案单位；Blender 映射 `μ(x,−z,y)`。在同一尺上从额、颊、颏、颈肩到胸髋、腕踝分段拟合不对称截面。先量斜面和侧线，后分配折弯环。保留控制笼和角点对应，不靠整模细分。[脸部联合拟合](../anime-character-drawing/references/inverse.md) · [全身实测](../anime-character-drawing/references/body-data.md) · [截面算法](../anime-character-drawing/references/volumes.md)
2. **眼部单独过关。** 按[眼型、球心、视轴与投影](../anime-character-drawing/references/eyes.md)切真实眼眶。皮肤接开口、内折和后杯，虹膜瞳孔同球，眉色只在额面。头、双眼转动、左右睑独立；内外角随闭眼下落。切横断和矢状面，测局部前突量、侧隙、球冠弧度、透明外层与帧间最小净空。[眼睑绑定](references/eye-rig.md) · [球与回口](scripts/charbuild/orbit.py) · [实物剖面读回](references/seat.md)
3. **组织结构。** [手足](references/extremities.md)用掌拱、对掌和足底站截，指节逐根测试；[发束](references/locks.md)从根渐缩至自由端，分层查后脑、发缝与侧脸；[衣料](references/cloth.md)区分固定缝、自由边、薄边和暗衬。肩袖共用肩肘腕链，袖底不作腕心。
4. **绑定和动作。** 按[骨轴、蒙皮、动作与支撑](references/motion.md)先验静止和主动作，再算衣发惯性并烘焙。用世界足印查滑移和穿地。肩缝、腋下、虎口、裙摆和后发查动静、峰值、半帧和回落。接触代理不代替真实面检查。
5. **用线与平涂。** 做[角点 UV、笔宽和色阶](references/finish.md)。线条跟表面，固有色与投影分离；主明暗硬边、局部柔化。逐层排查误绘、胶块与反壳露刺。稀疏发片与透明层也要遵守深度。
6. **同镜位验收。** 对照裸头、完整造型、正面、±30/45/60/90°、俯仰、侧倾、背面及各表情。用[最近点与首交](references/surfaces.md)和[逐面可见性](scripts/charbuild/visibility.py)证明开口外不露球，闭眼无残色；还要对照原设看神情。按[二次元视觉退回表](../anime-character-drawing/references/style.md)逐项看实际交付尺寸。
7. **从交付物复查。** 源工程冷开，检查贴图和控制；[GLB 读回](references/delivery.md)后比较真实节点、形态键、蒙皮、时间与轮廓，最后在[离线观察镜](references/viewer.md)或指定引擎看真实渲染。对未实测的设备、自定义动作或实时物理不作通过判断。

## 可执行入口

- **先读尺**：从两套技能上级执行 `python -B anime-character-drawing/examples/rulers.py --out output/rulers`。看[四份实物及可复用接口](references/standards.md)和[原画、头眼与实渲分项验收](references/benchmark.md)。现成工程直接读回，缺源图时不造独立验证。G/R 只有头眼动作，M 与 Z 另有全身和衣发流程。
- **复现 GLM 诊断**：从本 Skill 根执行 `python -B examples/glm/clearance.py --out output/clearance` 与 `python -B examples/glm/secondary.py --out output/secondary`，无需原件即可练习辨别接触和回摆。`python -B examples/glm/motion.py --out output/motion` 只读公开摘要；另传 `--glm FILE` 才重新测量本地成品。
- **历史反求练习：[共同脸型与实际原画](references/editions.md)** → [三种姿态与手部近景](references/reach.md) → [实测与未通过项](references/field-results.md)。主体只有一个三维形状，不按相机重捏。用[同一原画尺](../anime-character-drawing/references/editions.md)对照解析线、白模、实物墨线和成片。保留原始测试；事后用原图重解相机或换组合必须另记为登记试验。新图能标出眼角和部分颊线时，按[同点成对复核](references/guides.md)隔离控制点与验收点；口颏间距超出投影上限时先停下查原画。
- [可运行的 A / J / B 几何试验](references/ridge-run.md)：保留原工程与相机，只改局部 X。先看正侧、双向 30/45/60°、俯仰的白模/墨线/平涂，再分别读原画误差与 A/B 变化。
- [初次实测基线](references/measured.md)。先检视实测眼稿、双视头稿和全身板，再运行 [studio.py](examples/kite/studio.py)。[重投影](examples/kite/reproject.py)、[眼部](examples/kite/audit.py)、[全身截面](examples/kite/bodycheck.py)、[肩袖与裙摆](examples/kite/seams.py)各验不同问题。读[实测结果与反例](references/results.md)，包括留出角度失配。原画、白模、线稿、成片必须同尺，正面、侧面、斜视、俯仰与表情逐张实看。
- [合成头肩工程](references/kite.md)用于眼型迁移和旧版对照；示范的头眼四骨、表情和静态身体校形不是全身动作绑定。完整步态与衣发流程见下方历史示例。[公共函数与个案边界](references/lessons.md)。
- 一般自包含三角 GLB，从本 Skill 根运行 `python -B scripts/charbuild/delivery.py INPUT.glb --out NEW.json`。按合同加 `--require-uv`、`--require-skin` 等。退出 0 仅代表已选数据检查合格；动作、遮挡和视觉另验。

## 公式建模入口

米多岚旧工序从[原画参数到可编辑三维](references/atelier.md)进入。只给对应版本使用 `scripts/atelier/sculpt.py`、`perform.py`、`forehead16.py` 等。不要用角色特定的骨名、时间表、原点或阈值验证另一个人。

## 历史示例索引

[旧入口、基础低模和命令](references/legacy.md) · [人体与服装](references/formulas.md) · [手足和腰封](references/tailoring.md) · [动作与肩口](references/acting.md) · [步态与衣发](references/kinetics.md) · [双立绘与墨线](references/ink.md)。按历史案例的单位和输入运行，不将私有工程、未公开参考或生成物随技能发布。
