# FdAutoLevel

DaVinci Resolve 可加载的 OpenFX 自动水平调平插件（Windows x64），用于把手持拍摄中拍歪的镜头自动转正，并自动放大隐藏旋转露出的边角。

插件 ID：`com.buerjia.FdAutoLevel`  
Effects 面板位置：`Open FX → Fd Tools → Fd Auto Level`

## 功能

- 自动检测画面倾斜角并旋转调平（优先使用强垂直线，避免仰拍/俯拍时水平线透视收敛导致越调越歪）
- 横纵方向一致时按统一角度校正；两者矛盾时取更接近水平的角度，构图不明确时跳过，不盲目旋转
- 自动放大填满画幅（`Auto Zoom to Fill`），避免旋转黑边
- 时间平滑：相邻帧角度变化按 `Angle Smoothing` 过渡
- 手动微调：`Fine Tune (deg)`、`Level Strength`、`Extra Zoom`
- 参考线：`Show Guide Lines` 叠加两条水平参考线，方便人工确认

## 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `Auto Level` | 开 | 自动调平开关 |
| `Fine Tune (deg)` | 0 | 手动附加角度，正值逆时针校正 |
| `Level Strength` | 1.0 | 自动角度采用比例，0–1 |
| `Angle Smoothing` | 0.70 | 相邻帧角度平滑系数，0–0.95 |
| `Auto Zoom to Fill` | 开 | 自动放大遮住旋转黑边 |
| `Extra Zoom` | 1.0 | 额外缩放倍率 |
| `Max Detect Angle` | 10° | 参与检测的最大角度，3–20° |
| `Show Guide Lines` | 关 | 显示两条水平参考线 |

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

1. 重启 Resolve，在 Edit 或 Color 页打开 Effects → Open FX → Fd Tools → Fd Auto Level。
2. 把效果拖到 V1 的素材片段上（不要拖到 V2 花字/调整层）。
3. 一般保持默认参数即可；仰拍透视明显的镜头如果觉得角度过大，把 `Level Strength` 降到 0.5–0.8，或用 `Fine Tune` 手动补角度。
4. 打开 `Show Guide Lines` 检查是否水平，确认后关闭。

## 说明与限制

- 仅做 Roll（旋转）校正，不做透视校正；仰拍门头这类透视变形需要 Resolve 的 Perspective 校正或裁切。
- 自动检测基于画面线条方向，无明确直线结构的镜头（纯菜品特写、模糊画面）可能判定为不确定并保持 0°，此时可手动 `Fine Tune`。
- 支持上下文：OFX Filter；像素格式：Float RGBA（Resolve 自动转换）。
- 测试：合成图 0° / 2.5° / -4° / 6° 均准确检出；真实帧在门头、夹菜口播、商场口播上分别给出约 -1.5° / -0.5° / -0.4° 的校正，点单菜单透视镜头保持不动。

## 第三方头文件

`include/` 中的 OpenFX 头文件来自 OpenFX 官方仓库，遵循其原许可证（BSD-3-Clause）。