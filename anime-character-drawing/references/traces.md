# 用可见弧线拟合轮廓

颊边、下颌、衣袖外沿随镜头换切点，不能把不同视图里同序号的点当成同一个三维标记。先[标定镜头](calibration.md)，分部位和左右标注有向开口曲线；每次迭代从同一组空间参数重算各镜位的可见轮廓，再用[折线工具](../scripts/charfit/traces.py)量距离。像素 u 向右、v 向下，左上首个像素中心为 (0,0)。工具只依赖 NumPy，不代做遮挡判断。

## 一段断开，一段独立

- `line` 为 (K,2) 像素坐标。用 `[np.nan, np.nan]` 隔开发缝、衣物遮挡或缺测段；也可传逐顶点布尔 `visible`，只有两端可见的边才参与。已知遮挡边界时先插入交点。相邻重合点不构成边；不自动闭合，也不跨空白补线。
- `resample(line, step_px=1., visible=...)` 保留断点，每段长度 L 均分为 `ceil(L/step_px)` 份，包含两端。用于取样，不用采样后的弦替换目标折线；弦可能切掉尖角。观测采样一次，剔除分隔行再传给 `project`。不要在最小二乘迭代中随长度改变残差条数。
- `h = project(points, line)` 将有限的 (N,2) 查询点投到最近线段。设段起点 A、终点 B，`T=(B−A)/‖B−A‖`，`n=(−Tᵥ,Tᵤ)`。未截断参数 `raw_t=(P−A)·T/‖B−A‖`，`t=clip(raw_t,0,1)`，`point=A+t(B−A)`。返回的 `segment` 是原始起点行号；`endpoint` 标识整段可见弧的首尾，内部折点也可有 t=0 或 1。
- `signed_px=(P−point)·n` 沿右行笔为下正上负；反向会翻转法线，不代表轮廓内外。开口端外沿切向错位时它可能为零，另看 `distance_px=‖P−point‖`。真正的端点另加锚点残差，裁断或遮挡端别强行配对。最近段切换时分段光滑，等距取较早的边。固定分支上 `h.signed_jacobian()` 的 (N,3,2) 各行为 P、A、B 的梯度：`n, (raw_t−1)n, −raw_t n`，不是截断后的 t。
- `bending(line)` 每个连续内结点返回有向转角除以相邻两边平均长度的平方根；平方和近似 `∫κ²ds`。只给连续圆转区小权重，护住眼角、发钩等设计折点。跨视图比较时先按同一标尺无量纲化；别用大平滑权重拉直原画。

## 可运行例：同一个弧面参数，留一台相机检验

在本技能 `scripts/` 下运行。这里用已知三维曲线模拟标好的边，不是从单幅图恢复深度。实际外轮廓要替换为每个视图各自重求的切线。优化示例另需 SciPy。

```python
import numpy as np
from scipy.optimize import least_squares
from charfit.camera import Camera
from charfit.traces import project, resample, bidirectional

s = np.linspace(-1., 1., 19)
basis = np.column_stack((s + .12*s**2, s**2 - .1*s**3, 1. - .9*s**2 + .21*s))
views = [Camera(70, (128, 154)), Camera(75, (125, 160), yaw=53, distance=8),
         Camera(62, (150, 135), yaw=-42, pitch=-8, distance=9)]
observed = [c.project(basis * [1.11, .81, .37]) for c in views]
observed[1][8:11] = np.nan
training = []
for c, line in zip(views[:2], observed[:2]):
    p = resample(line, step_px=3.)
    training.append((c, p[np.isfinite(p).all(axis=1)]))

def residual(x):
    return np.concatenate([project(p, c.project(basis*x)).signed_px
                           for c, p in training])

fit = least_squares(residual, [.94, .76, .45])
held = bidirectional(observed[2], views[2].project(basis*fit.x), step_px=.25)
print(fit.x, held["p95_px"], held["peak_px"])
```

## 只在已知局部验收

`bidirectional(reference, prediction, step_px=1., roi=None, valid=None)` 先把**两条真实折线**裁到同一连续窗 `(xmin,ymin,xmax,ymax)` 和布尔图 `valid[v,u]` 所示的已观测像素格。取交集，不沿窗边造线，不用未知背景填分母。遮挡缺口须对双方设同一可见域；只在参考线上断开，并不会自动豁免预测中多出的线。没有可比较的正长弧时报错。

分别用原稿→预测查漏画、预测→原稿查多画。按源弧长采样，到目标**线段**量欧氏距离；每段等距样本按步长加权，首尾各半，累计到 95% 得该方向 P95。返回 `reference_to_prediction`、`prediction_to_reference` 以及两方向较大的 `p95_px` 和 `peak_px`。同时查看最坏点 `worst_xy` 与对应投影 `nearest_xy`；占比小于 5% 的短刺可能逃过 P95。按部位、镜位和留出图分报，不能用大片平顺弧线掩盖一只眼角。
