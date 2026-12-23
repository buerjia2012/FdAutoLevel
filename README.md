# FdAutoLevel

DaVinci Resolve 可加载的 OpenFX 自动水平调平插件（Windows x64），用于把手持拍摄中拍歪的镜头自动转正，并自动放大隐藏旋转露出的边角。

插件 ID：`com.buerjia.FdAutoLevel`  
Effects 面板位置：`Open FX → Fd 工具 → Fd 自动调平`

## 功能

- **两遍分析模式（推荐）**：第一遍 Python 用背景特征 KLT 光流 + RANSAC 跟踪镜头运动，用稀疏竖直消失点锚定绝对角度（360 宽主检测 + 600 宽/0.25s 补漏），输出时间→角度 CSV；第二遍 OFX 插件按时间读取曲线旋转画面
- **内置逐帧兜底模式**：把 `角度曲线 CSV 文件` 留空时，自动退回插件内置的竖直消失点逐帧检测 + 确定性平滑
- 自动放大填满画幅（`自动放大填满`），避免旋转黑边
- 手动微调：`微调角度 (°)`、`调平强度`、`额外缩放`
- 参考线：`显示参考线` 叠加两条水平参考线，方便人工确认
- 自动按帧率把 Resolve 帧号换算为秒，并自动适配时间线起点；`曲线时间偏移 (秒，保持 0)` 只用于手动对齐，异常大值会自动忽略

## 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `自动调平` | 开 | 自动调平开关 |
| `微调角度 (°)` | 0 | 手动附加角度，正值逆时针校正 |
| `调平强度` | 1.0 | 自动角度采用比例，0–1 |
| `动态平滑` | 0.70 | 仅在未加载曲线、使用内置逐帧检测时生效；越大越稳 |
| `自动放大填满` | 开 | 自动放大遮住旋转黑边 |
| `额外缩放` | 1.0 | 额外缩放倍率 |
| `最大检测角度 (°)` | 10° | 内置检测器的最大角度，3–20° |
| `显示参考线` | 关 | 显示参考线 |
| `角度曲线 CSV 文件` | 本片曲线路径 | 第一遍生成的时间-角度曲线；留空也使用默认/内置曲线，填 `-` 才使用内置逐帧检测 |
| `曲线时间偏移 (秒，保持 0)` | 0 | 一般保持 0；异常大值（>600s）会被自动忽略 |

## 构建

需要 MinGW-w64 g++（支持 C++17）。修改 `build.ps1` 里的 `$Gcc` 路径后运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
```

输出：

- `FdAutoLevel.ofx.bundle\Contents\Win64\FdAutoLevel.ofx`
- `test_core.exe`

核心算法测试（需要 Python 3 + OpenCV + NumPy，且本机存在测试素材）：

```powershell
python .\test_core.py
```

## 安装

Windows 版 DaVinci Resolve 会扫描以下公共目录，复制时保留 `.ofx.bundle` 整个文件夹：

```text
C:\Program Files\Common Files\OFX\Plugins\FdAutoLevel.ofx.bundle
```

没有管理员权限时，也可以把 bundle 放到任意用户目录，并设置环境变量 `OFX_PLUGIN_PATH` 指向 bundle 所在父目录，然后重启 Resolve：

```powershell
[Environment]::SetEnvironmentVariable(
  'OFX_PLUGIN_PATH',
  'C:\Users\<用户名>\AppData\Roaming\Blackmagic Design\DaVinci Resolve\Support\OFX\Plugins',
  'User'
)
```

如果 Resolve 没有立刻出现插件，删除缓存文件 `%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\OFXPluginCacheV2.xml` 后重启 Resolve。

## 使用

### 两遍分析模式（当前成片已生成曲线）

```powershell
# 第一遍：生成时间-角度曲线（需要 Python + opencv + numpy 和同目录 test_core.exe）
python .\pass1_track.py "视频.mp4" "曲线.csv" --fps 15 --anchor 0.5
```

1. 重启 Resolve，在 Edit 或 Color 页打开 Effects → Open FX → Fd 工具 → Fd 自动调平。
2. 把效果拖到 V1 的素材片段上（不要拖到 V2 花字/调整层；如果要保护花字不变，请把插件加在带原始画面的素材轨上，而不是加了字幕的成片轨）。
3. 确认 `角度曲线 CSV 文件` 指向刚生成的曲线；`曲线时间偏移` 保持 0 即可自动适配 `01:00:00:00` 时间线。
4. 打开 `显示参考线` 检查是否水平，确认后关闭。

### 内置逐帧模式

1. 把 `角度曲线 CSV 文件` 填成 `-`。
2. 一般保持默认参数即可；仰拍透视明显的镜头如果觉得角度过大，把 `调平强度` 降到 0.5–0.8，或用 `微调角度` 手动补角度。

## 说明与限制

- 仅做 Roll（旋转）校正，不做透视校正；仰拍门头这类透视变形需要 Resolve 的 Perspective 校正或裁切。
- 两遍模式中，第一遍只针对对应视频生成曲线；换素材要重新运行 `pass1_track.py`。没有可靠竖直建筑线的镜头（纯菜品特写、桌面近景）曲线输出 0°，保持不动。
- 如果直接对已经烧录字幕/花字的成片加插件，字幕会跟着画面一起旋转；更推荐在 Resolve 里对原始素材轨加插件，花字放在上层独立轨。
- 支持上下文：OFX Filter；像素格式：Float RGBA（Resolve 自动转换）。
- 第一遍曲线对《费大厨探店》成片的角度范围约 -3.8° ~ +4.6°，有效覆盖约 51%（门头、餐桌对话、结尾商场等）；纯菜品近景（约 6.2-7.7s、40.3-49.1s、59.2-67.5s）没有可靠竖直建筑线，保持 0° 不动。
- 开头 0-1.9s 门头本身接近水平，曲线幅度只在 ±0.8° 内；明显的调平从 2.0s 开始（-3.6°），结尾 68-72s 约 +3°~+4.5°。

## 第三方头文件

`include/` 中的 OpenFX 头文件来自 OpenFX 官方仓库，遵循其原许可证（BSD-3-Clause）。