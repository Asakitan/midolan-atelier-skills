---
name: anime-character-drawing
description: "将二次元人设、参考图或文字设定画成米多岚式精确线条与赛璐璐原画。用于原画地标与身形反求、正侧斜转面、宽脸与眼窝校准、视线与眨眼、手足与白袜、服装动作画板和建模前定稿。含 GLM 的鬓发开窗、颈领与双手比心案例。"
---

# 二次元角色原画：先画出神态，再签发空间参数

**改变人物，不放弃米多岚最终成片的美术标准。** 要清楚的颅面转折、可辨的眼角与压感、成组有根的发束和分层平涂。上脸膨成球、眼珠外凸、四肢像香肠、发片糊成盔、塑料高光或眉毛画到刘海上，均退回。像橡皮人的稿，即使误差和剪影分数合格也不签发。

**先认准四份标准。** [米多岚、发电机、日寄郁和 GLM 的同尺实测](references/rulers.md)分别示范精细线面与动作、蓝眼长双尾与分层裙、花心瞳与宽袖外套、鬓发围合与比心姿势。只借量法和美术质量，不套同一头身或调色板。要修已有角色，只对指定版本另存修订。Kite / Aster 是纠错示例，不是发电机。

## 输入与交付

- **先确认数据源。** 角色身份以用户最后确认的设定和修正为准。校准这种画风，首选可用且认可的米多岚原画、四视图和原画参数；另一个角色用自己的地标，不换成米多岚的脸。其次才用来源、使用许可和镜位明确的日式动画设定，按作品、画法、体型分组。没有可信库就用手头原画，别编造统一头身或平均脸。指定成品能证明自己的三维几何，旧模型及其渲染不充当独立原画。
- 记录锁定项、预期机位/表情、画幅和格式。先看现状和失败帧。只有文字就自行设计并标注推断；影响身份的实质冲突才交给用户选择。
- 先做[角色开工单](references/brief.md)：观测像素、真实空间量、角色拟合和可选风格参数分开记。输出同尺原画、眼部与关键局部、可见性说明、可重算中性参数及误差记录。全身加正侧背、动作支撑与四肢局部；要过程时保存完整笔序、压力和颜色。只要成品就内部逐张看稿。
- 公开示例与私有输入分离，保留原画、旧版和已验证脚本。只使用有使用依据的材料；不要把参考视频中的可见过程说成对内部算法的证明。

## 根据输入选路

| 情况 | 下一步 |
|---|---|
| 只有单图或只有文字 | 定主尺，显式选深度范围，画多个可行的侧面。被挡位置留空，不能用一张图宣称唯一解。 |
| 原画、多视图或复现脸型 | 先[标点并隔离留出观测](references/measurement.md)，按[标定与交会](references/calibration.md)解镜头，再做[截面和眼窝联合拟合](references/inverse.md)。分表情和姿态；镜像不是第二份独立证据。 |
| 正脸盘宽、眼外留白或颧下鼓 | [先按眼尺和面高复测](references/frontal.md)。裸面、发间开窗、描线中点分别画；锁住喜欢的五官，不用全头缩放。 |
| 喜欢眼睛，换了发型脸却显宽 | 看 [GLM 的同镜位三版眼窗](references/glm.md)。沿同一行保留各段和两侧端点；触到框边先扩大测区。只有发间露肤改变时，先修鬓发而非颅骨。 |
| 手臂太长、双手张得宽或脖子太长 | 看 [GLM 的肩肘腕、颈领与比心板](references/glm-reach.md)。分开量骨长、正侧投影、露肤和衣缘。锁肩轴，先解腕目标，再查指腹接触和袖口。 |
| 多角度虹膜大小不对、表情与转向混淆 | [色弦、相机可辨识与受限修形](references/limits.md)。先查上睑、鼻梁、鬓发和视轴，再看局部几何；不用每图独立修形。 |
| 正侧合，斜视或留出图失配 | 保留原分数。做[双眼弦反解与画法冲突检查](references/editions.md)，先[排除矛盾标点](references/editions.md#先验算控制点能否共存)，把头姿、视线、开合和投影分离。决定哪些图重新列作设计输入，再锁定另一个独立测试。 |
| 正侧正确，三分之四脸仍过宽 | 按[正面、斜颌、前颊三条棱线](references/ridges.md)画水平切片。锁定镜头与眼姿，先单测后颌 X，确认支撑位置后再试颊线。不压全脸深度。 |
| 特写、侧脸、斜视、闭眼 | 先读[眼部几何](references/eyes.md)。定眼裂与眼窝，灰瞳试视线，再画睫与发；不从一个完整球体反推眼型。 |
| 全身、手足、衣发、运动 | 按[全身测量及置信范围](references/body-data.md)与[体块画板](references/volumes.md)，先画支点、手足、裸形假设与轨迹，再包衣发。 |
| 无鞋脚、足弓、半透明白袜 | 先画[足形与承重板](references/stocking.md)，分开趾端高区、浅谷、短褶与真正趾间隙。 |
| 是米多岚旧工程 | 用下方的历史入口。只有明确要该案例时才加载它的固定尺、材质和裁片。 |

## 实作顺序与退回点

1. **锁镜位。** 新工具以头局部 +X 图右、+Y 上、+Z 向前，长度 U，角度为度。像素向下；旧纸面 +Y 向下只在入口反一次。转头、俯仰、侧倾用 `Q=Rz(−ρ) Rx(φ) Ry(θ)`。颅球用于定位；真实颊颌、耳、头发和服装各有表面。投影过的远眼不再压宽。
2. **先画单眼和脸侧线。** 标内外角 XYZ、上下缘拱度、角肩、眉峰、鼻唇和颏点。只镜像眼型，不镜像瞳孔偏移。两眼锁同一远方或分别取 `N=normalize(T−C)`；头转、视线、开合与常态画心偏置独立。闭眼时两角随会合线运动。球心与半径未定，就画眶口横切、眉颊支撑和两组候选，不凭正面放行。
3. **自上而下建形。** 同高量宽、前后深度与转折，先颅—颊—颏—颈—肩，再胸髋与关节。腿足、掌指、袖口、腰封和下摆分段量。发束画根、弧肩、收锋与层序，衣料画固定缝和松量。手与袖共享臂链，布边不是腕轴。
4. **落笔。** 依次画辅助线、开口、上缘与眉、灰虹膜、视线校正、真实遮挡、瞳光与压感细节。眉色只在皮肤，发缝自然露眉。用[笔路工具](scripts/charfit/strokes.py)保存方向与宽度，线和阴影跟承载面走。
5. **实看再交。** 执行[视觉退回表与轮廓比较](references/style.md)：同镜位正面、两侧及斜侧、俯仰、侧倾、极限视线和表情。保留最差角度。看[可见弧的距离与重叠](references/traces.md)，不拿全身 IoU 替代脸部。跨风格差异单列，不调验证尺抵消它。失败时先改观测或局部曲面，不能靠加阴影、追镜头或遮罩过关。三维交接给 [lowpoly-character](../lowpoly-character/SKILL.md)，传中性空间而非带透视的截图。

## 可执行入口

从本 Skill 根执行，普通 Python 装 NumPy、SciPy、Pillow。每次用新目录。先看真实参考标点，画板之后才进入三维。

```powershell
python -B examples/rulers.py --out output/rulers
python -B scripts/fit_portrait.py examples/atelier_measurements.json --out output/fit
python -B scripts/score_portrait.py examples/atelier_measurements.json output/fit/solution.json --out output/score --band .020
python -B examples/combined_fit.py output/fit/solution.json --out output/aster-study
```

- **只需读尺**：第一条即出脸、身、足三张实测图，不需要私有素材。四份标准的[实物投影与脚本](../lowpoly-character/references/standards.md)、[真实留出和失败视图](../lowpoly-character/references/benchmark.md)分开查。
- **先练局部返修**：`python -B examples/glm/plate.py --out output/glm-window` 和 `python -B examples/glm/reach.py --out output/glm-reach` 生成眼窗和动作对照板。两例只用随附量值；原始半身像未露出的鞋、背面和另一只瞳孔始终是设计推断。
- **练习反求**：其余三条是 Kite 的基础流程。后续[一套脸型、六个已登记机位](../lowpoly-character/references/editions.md)保留重投影与真实失败。进入三维之前须看 `curves/` 去发投影、眼稿和双视身形。先量真实原画，不把上一轮的三维渲染当作原画真值。六个机位是校准，另有同一人物的新图与后量的虹膜检查。看[结果和失败界限](../lowpoly-character/references/field-results.md)。
- 该练习从[米多岚原画数表](examples/atelier_measurements.json)与[独立全身站位](examples/uniform.json)出发，重新设计银发飞行员 Kite。看 `scores.csv` 的分阶段留出成绩、`observed.csv` 与 `sections.csv` 的观测/估计之别，以及 `board.png`、`draft.png`、`uniform/figure.png` 和 `body-fit.json`。若镜位未约束、出现异常轮廓或留出失配，标明限制并定位再画。演示的数值复现不是对所有原图一致的承诺。
- 换自己的角色：[私有像素表入口](scripts/prepare_art.py) → 自己的镜位、主尺、先验和点名 → [拟合接口](scripts/charfit/inverse.py) → 自己的画板。镜头不明时用[有界登记、眼动与色块支撑](scripts/charfit/posing.py)；[成对衔接检查](scripts/contrast_views.py)只检查假设。整身及手部看[站姿、交腕与展臂](../lowpoly-character/references/reach.md)。[初次拟合](../lowpoly-character/references/measured.md)保留单独的外推对照。
- 只有眼型时走[独立眼部求解](scripts/fit_eyes.py)与[字段说明](references/brief.md)。[合成眼部旧例](../lowpoly-character/references/kite.md)只测程序与画笔；用自己生成的点再拟合，即使误差很小，也不是原画验收。

## 先定标，再建形

米多岚历史工序从[数学原画工作法](references/atelier.md)进入。`scripts/atelier/draw.py`、`figure.py`、`ruler_book16.py` 等是可运行示范，不是换人物的公共解析器。旧的 `midolan_plan.json` 不与 `charfit.plan/1` 混用。

## 历史示例索引

[旧入口及笔触公式](references/legacy.md) · [人体与布面](references/formulas.md) · [四视图与修形](references/tailoring.md) · [肩袖与十指](references/acting.md) · [走跑转身](references/kinetics.md) · [双立绘、眉发与闭眼](references/ink.md) · [按失败现象查实装](../lowpoly-character/references/lessons.md)。
