# 真实站姿与三张动作原画：先画关节，再测衣袖内的手

[全身标尺与置信度](../../anime-character-drawing/references/body-data.md) · [掌指与脚底](extremities.md) · [衣物](cloth.md) · [连续动作的检查](motion.md)

## 从全身读到局部

1. 正侧背站姿先锁眼高、颈根、直立轴和接地面。另记发尖、颏、胸廓侧弧、腰封两端与中部、袖山、袖缝、袖口、露掌、裙缘、袜窄和鞋底。深度只从侧图及斜面支持的截面来；衣料内的体表是估计。对分镜单独解 `s=(v底−v颈)/(B底−B颈)`、平移与整身偏航，B 为设定格。一个镜位共用一把尺。
2. 给每个动作预先分两张表。`anchors` 只含允许驱动的量；另一张留出没有参与摆姿的袖口外缘、可见手指、裙低点和小腿截面。双手遮挡时记谁在前；拇指根、腕心藏在袖内就保留空值，不按袖口半径反推掌长。另画斜面与反面，别用正面轮廓替代深度。
3. `Q头局部=Q身ᵀ Q参考头`；眼骨用头局部方向。颈部过渡只在颈底与颅底间平滑改变插入量。脸部专用镜头与全身镜头的眼距不一致时，把比值、颈偏移及其限幅单列。不能把每个特写的头各放大一次。
4. 按[两段骨解](../scripts/charbuild/motion.py)定肘平面。若肩至束口距离为 d、上臂长度 a、肘转角 γ（伸直为零），则覆盖到束口的前臂段长 `b=√(d²−a²sin²γ)−a cosγ`。这是衣料束点，不是腕骨。根号不可行、b 过短或越过腕留量时，回到肘角、深度和布量，保留剩余偏差。求腕点 `W=E+L前臂·normalize(束口−E)`。肩帽随上臂转，深色袖身重新分配纵向站，亮色翻边顺腕轴和手向；严禁肘弯时把腕骨随衣摆拉长。
5. 掌由连续截面接成，虎口与指缝是真正的共享网格；分叉后才允许五指扇开。按指根圈到指尖的弧长在近端平滑引入截面转角，检查虎口尖刺、指节粗细和袖内残段。手掌整体绕腕转，不能把每段当独立漂浮胶囊。本例是同拓扑校形，**并非十指骨控绑定**。需要持续控制见[肩袖与十指案例](acting.md)。
6. 先用整身镜位，再裁局部。头顶、肩、手尖、鞋底越界时增加画布，不缩放其中一只手。手部窗口只跟注册束口与预先指定方向，不跟事后看见的指尖。用有深度的首交区分近袖、手指、下垂内衬和裙。标为五根手指的部件不代表从该镜位就应当看见五根。

### 已知手尖为何仍够不到

锁正交、肩 S 投影、长度和姿态下的手型。设 r 是本姿势**实际导出手套顶点**到对应腕枢轴的最大距离。任何不改长度的关节转动都满足：

`‖p尖−Π(S)‖ ≤ s(L上臂+L前臂+r)`。

观测点每轴允许误差 ε，令 `δ=p观−Π(S)`。到误差盒最近距离是 `‖max(|δ|−ε,0)‖`。该距离减上界若为正，至少还差这么多像素。若为负只说明没被排除；还要看关节活动范围、指姿、透视和遮挡。`ortho_reach` 接收任意数量的链段、每单位像素和相对点击误差。若肩位或相机也不确定，先把它们的影响计入，不能把固定条件结论说成原画不合人体。

## 复现

先执行[联合版](editions.md)的第 1 段并检视纸稿，变量沿用该页。基础版可用 `$joint=$solution`。旧两姿势路径照常保留；下面是三姿势路径。

```powershell
$p = "$out/posture"
$open = "$out/reach"
$h = "$out/keys"
python -B "$k/posture.py" $joint $plan --out $p
python -B "$k/reach.py" $plan --out $open
```

打开两份 `poses.png`；核对头相对躯干、肩不拉伸、手与袖共享腕轴、膝踝折面、脚底和裙摆。两表同图稿才接入。[I00 与 I04](../../anime-character-drawing/examples/pose_marks.json) 分开登记；[L061 的构图条件](../../anime-character-drawing/examples/reach_control.json) 与[预留读数](../../anime-character-drawing/examples/reach_reserve.json) 在两个文件里。手形与袖边另有[独立站位表](../../anime-character-drawing/examples/cuff_readings.json)。

```powershell
& $b --factory-startup -b "$out/Kite.blend" --python-exit-code 1 -P "$k/snapshots.py" -- $plan $p --reach $open --out $h
foreach ($i in "I00","I04") {
  python -B "$k/foldcheck.py" $plan "$h/$i.glb" $i --out "$h/$i-cut"
}
python -B "$k/reach_score.py" $plan "$h/L061.glb" --joints "$open/joints.json" --out "$h/L061-cut"
python -B "$k/cuffcheck.py" $plan $glb "$h/I00.glb" "$h/I04.glb" --out "$h/cuffs"
& $b --factory-startup -b "$h/Kite-poses.blend" --python-exit-code 1 -P "$k/stages.py" -- "$h/views.json" --out "$h/planes"
foreach ($i in "I00","I04","L061") {
  python -B "$t/delivery.py" "$h/$i.glb" --out "$h/$i-delivery.json" --require-uv --meters-per-unit .001
  node "$t/viewer.mjs" "$h/$i.glb" "$h/$i.html" --views "$h/$i-web.json"
  python -B "$t/film.py" "$h/$i.html" "$h/$i-web.json" --out "$h/$i-web"
}
python -B "$k/poseproof.py" $h --out "$h/proof"
```

[快照脚本](../examples/kite/snapshots.py)另存工程和三个静态 GLB。源工程 F98 轻合、F99 斜身交腕、F100 展臂是**阶跃展示**，不是一秒内连做三次手势。联合版 I04 从 F70 复制头局部眼动，颈部另算。`poseproof.py --sources` 可读本地私有源表，`I00,I04,L061` 分别登记颈根像点和 px/B，自动反算手部裁窗。后视或侧面没有对应姿态原画时只查接缝、体积和同镜位输出，不标为原画命中。

## 实际读回与失败边界

- 站姿共 405 条比较。发帽约 6.47 头身，含翘发约 6.37，裸颅重建约 6.92。含袖肩宽 102.75 B、颈宽 16.90 B、黑白衬片下的胸前弧 6.91 B、腰封高 47.33 B、宽深 72.30×57.20 B；踝至鞋底另量，鞋宽长 30.65×76.78 B。左右鞋各 27 个面片落在承载面。保留裙正宽 236.18 B；背图画得宽，差约 12.22 B。不能因此把整个腰腹拉宽。
- 正面站姿每侧可读 3 个指端群，两个近侧镜头各 5 个。手套最下端正面相对原画横差约 ±.2 px；左向侧面约 +.50 px，右向侧面约 −3.44 px。袖内不可见腕点不是实测。动作 I00、I04 的原图没有可稳认的整只手，不强制配指。
- I00、I04 袖缝横向间距与原画差约 .51、1.49 px，但两袖白边总展幅分别为 93 对 134、147 对 235 px，I04 有四行没有相应白色袖面。较窄的制服手套与包手花边不是同一版型。三行双腿中心横差 MAE 分别 5.64 和 6.16 B。颈部纵向移动已触界，眼高仍分别差 9.23 和 10.58 B；参考局部头尺约为整身标定的 1.23、1.19 倍。头特写合格不能覆盖整身差异。
- L061 身体正面，s≈.89165 px/B。两臂骨段 121.60、109.64 B，实物手型半径 65.85 B。肩固定时投影上限 264.90 px；计入指尖 ±1.5 px 后的最近目标仍为 280.70、274.73 px，左、右手下界超出 15.80、9.82 px。实际两端相差 42.71 和 31.40 px。原图只能分清 3、4 个端群，模型各露出 5 个；原图翻边张口弦约 146、169 px，制服约 55 px。要还原相同装束，应另标裁片、动肩与镜头，而非改手的骨长。中央裙缘比图低 5 px，六个小腿截面中心横差绝对值不超过 5 px。
- 站姿及三个定格各检查 33 件身体分件共 561 组含自身组合；未测到非许可的交叉。F99 校正的下垂发束顶点到立领表面最小距离约 4.58 B。手套腕帽入袖与颈根入头是受限连接，不算任意穿透许可。十六个 Blender / 离线页配对镜位含四个局部窗口，数值核对无告警。身体动态、全指骨和布面时序另验，不能从定格外推。

[交腕双臂](../examples/kite/fold_arms.py) · [展开双臂](../examples/kite/reach_arms.py) · [站姿与袖边](../examples/kite/cuffcheck.py) · [展臂首交与长度上界](../examples/kite/reach_score.py) · [实际定格镜位](../examples/kite/poseproof.py)
