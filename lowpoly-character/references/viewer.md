# 离线正交观察镜

用[观察镜打包器](../scripts/charbuild/viewer.mjs)检查**导出的 GLB**，不读建模工程或角色专用骨名。先做[交付读回](delivery.md)，再把同机位的原画、工程渲染和观察镜 PNG 并排看。面数和剪影相符，仍可能有眼角悬空、发片透眉或反壳漏黑。

## 打包与复现

在装有本项目 `three`、`esbuild` 的目录运行。项目根目录有锁文件，首次可用 `npm ci` 安装。运行时只需支持 WebGL 2 的浏览器。

```powershell
node lowpoly-character/scripts/charbuild/viewer.mjs output/figure.glb output/inspect.html
node lowpoly-character/scripts/charbuild/viewer.mjs output/figure.glb output/registered.html --views output/views.json
```

输出必须是新文件。HTML 内含原 GLB、Three.js 及其许可；移动到其他目录后仍可双击打开。只接受自含的 glTF 2.0 二进制文件；外置缓冲区、图片要先嵌入。没有随包提供 Draco、KTX2 或 Meshopt 解码器。模型中的原始元数据也会随文件交付。

可选镜位表是 UTF-8 JSON 数组。下例演示同尺转面和眼部取景，数值只适用于相应镜头，不是通用头身尺。

```json
[
  {"name":"正面","anchor":[0,-0.026,0],"span":0.327,"size":[920,1000],"clip":0,"t":0.041666666666666664},
  {"name":"斜侧","anchor":[0,-0.026,0],"span":0.327,"size":[920,1000],"yaw":-38,"pitch":-6,"roll":3,"clip":0,"t":0.041666666666666664},
  {"name":"眼睑","anchor":[0,0.001,0.05],"span":0.147,"size":[1100,580],"clip":0,"t":0.375}
]
```

- 首项为初始镜位；各项省略的字段取文件默认值，不继承上一项。无镜位表时只按文件初始姿势的包围盒定尺一次，不跟着动画追焦。动作出框时，给整组镜头一起留余量。
- `clip` 从 0 计数，`-1` 指不播放动作的文件初始姿势。以真实动画采样器的**绝对秒数**填 `t`；首键不一定为 0。例如 24 帧/秒、第一键在 1/24 秒时，工程第 9 帧为 0.375 秒。不要从文件名或默认帧率猜测。
- 切换方向时暂停在当前秒数，保留锚点和跨度；切换动作保留秒数，超出新片段时停在末端。选择已登记镜位会同时恢复该项的动作和取景。拖动转面、Shift 拖动平移、滚轮改跨度，数字框回车确认。
- 暂停后复制地址中从 `#` 开始的部分，接在同一模型的 HTML 文件名后即可复现。例如 `#anchor=0,-0.026,0&size=920x1000&span=0.327&yaw=-38&pitch=-6&roll=3&clip=0&t=0.041666666666666664`。记录完整片段，不分享本机文件路径。

## 配准与实看

采用 glTF 世界坐标，+X 向右、+Y 向上、+Z 朝观察者。角度用度，正侧倾在画面内顺时针。设跨长边 `span` 米，原生画幅 `size=[W,H]`，锚点 `a` 为画面中心的三维位置（米）。与[绘画相机](../../anime-character-drawing/scripts/charfit/camera.py)同向：

```text
q = Rz(-roll) Rx(pitch) Ry(yaw) (p - a)
s = max(W,H) / span
u = W/2 + s q.x         v = H/2 - s q.y
```

这里从画幅左上边界计数；若标记以第一个像素中心为 (0,0)，两个坐标再减 0.5。与 Blender 对照时用正交、传感器适配 AUTO、方形像素、无画幅偏移，填相同的长边跨度与原生画幅。窗口自适应只缩放显示；**保存 PNG** 导出原生像素与透明底，不含衬纸或控件。单幅不超过 16,777,216 像素，并受设备缓冲尺寸限制。

同一时点检查正面、左右斜侧、两纯侧、背面与俯仰，再锁定眼部镜位检查睁眼、半闭、闭眼、单眼和转视。缺什么样本就标记未验，不拿另一个动作或贴图覆盖代替。观察镜不额外描边，不改材质和面朝向；模型里的反壳按实际遮挡显示。`KHR_materials_unlit` 保持不受光；场景无灯时为普通受光材质补中性环境光与单向光，不保证与工程环境或色彩管理相同。

## 可选的离线实拍

若已准备 Playwright 与 Chromium，可用 [film.py](../scripts/charbuild/film.py) 读取自己生成的观察镜。只输入可信的本地 HTML；将同一份镜位表与页面一起传入。每项用唯一、可作 PNG 文件名的名称。相对路径从两套 Skill 的共同父目录算起：

```powershell
python -B lowpoly-character/scripts/charbuild/film.py output/registered.html output/views.json --out output/captured
```

工具启动离线浏览器，从界面选择镜位，检查画布原生尺寸和登记的状态，保存原生 PNG、首屏与 `film.json` 并关闭页面。它验证相机字段及运行错误，**不验证画面好看**。浏览器与 Blender 的合成、混合和抗锯齿可能不同。按相同位置看实际衣缝、瞳光、睑缘和发梢，结合 [Kite 的配准实测](kite.md) 与自己的目标画幅定容差。
