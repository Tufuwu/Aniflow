# AniFlow 独立视频后期剪辑

## 接入位置和实现阶段

AniFlow 的 Flask / Socket.IO 主应用通过 `pipeline/orchestrator.py` 调用 `pipeline/compositor.py`，从分格图片、配音和配置产出分格视频及整片。故事审核流程由 `pipeline/shot_pipeline.py` 读取已审核选镜与实测配音，使用 `timeline_director.py` 生成故事时间轴，再交由 `timeline_compositor.py` 导出。两条路径都可以把图片、分格 MP4 或整片 MP4 的路径交给后期剪辑。

1. `timeline.py` 定义版本化 Timeline、结构验证、镜头边界和工程读写。相对素材路径以工程所在目录为基准，自动规划写入绝对路径。
2. `media.py` 和 `render.py` 使用 FFmpeg 解码、编码和封装，使用 OpenCV 变换画面、合成各轨和检测边缘。预览与成片共用时间轴、音轨与合成逻辑。
3. `director.py` 从有序分镜、画面采样、运动量和主体框生成草稿，`tools.py` 提供 CLI 和 Agent 共用的 Python 入口。现有分镜、配音、视频任务状态与产物由原入口管理，后期剪辑通过单独命令启动。

## 使用方法

将分镜存为 JSON 数组。相对素材路径以这个分镜文件所在目录为基准。`duration` 和 `source_in` 在分镜输入中以秒计，`pace` 可选 `fast`、`normal` 或 `slow`，`scene_change` 表示此处是场景变化。可用 `subject` 补充人工确认的主体框。

```json
[
  {"path": "panel.png", "text": "她凝视远处", "subject": [0.22, 0.12, 0.46, 0.57]},
  {"path": "generated.mp4", "text": "转入回忆", "scene_change": true, "source_in": 0.5, "duration": 2}
]
```

```powershell
python -m pipeline.postproduction plan storyboard.json output/edit.json
python -m pipeline.postproduction validate output/edit.json
python -m pipeline.postproduction render output/edit.json output/preview.mp4 --preview
python -m pipeline.postproduction render output/edit.json output/final.mp4
```

预览长边最多 640 像素。正式输出默认 1920×1080，`plan --width 1080 --height 1920 --fps 30` 可建立竖屏工程。再次编辑时直接修改并保存 `edit.json`，用 `validate` 检查后渲染到新的 MP4 路径。素材保留在原有位置，移动工程及素材后可调整引用路径。`plan --replace` 会用新草稿替换已有剪辑工程。

默认在本地结合脚本关键词、跨帧变化、边缘分布与可用的动漫人脸检测规划。`plan --vision-model MODEL` 可选用现有 Ollama 或兼容 OpenAI 的 endpoint，并将分镜文本和素材缩略帧交给所选模型。人工给定的主体框和时长会优先使用，视频时长受素材末尾限制。模型建议经过枚举与几何检查，调用失败时保留本地决策并在 `decisions` 记录错误类型。

## Timeline JSON v1

| 字段 | 含义 |
| --- | --- |
| `format`、`version` | 固定为 `aniflow.postproduction` 和 `1` |
| `canvas` | `width`、`height` 为 2–4096 的偶数像素，`fps` 为 1–120 的整数 |
| `assets` | 素材 ID 到 `{kind, path}` 的映射，类型为 `image`、`video`、`audio` |
| `tracks` | 依次绘制的 `video` 轨，以及参与混音的 `audio` 轨，每条轨包含按时间排序的 `clips` |
| `decisions` | 自动规划的决策和画面分析，可选，供审核使用 |

每个镜头包含唯一 `id`、素材 ID `asset`、起始帧 `start` 和输出帧数 `duration`。`source_in` 默认 0，单位是按画布帧率换算的源媒体帧。`speed` 是由 `{frame, rate, ease}` 组成的数组，`rate` 默认 1，允许 0.125–8，视频与原声使用同一变速曲线。变速音频会随速度改变音高。`volume` 默认为 1，设为 0 可静音。独立音轨可引用音频文件或带声音的视频。

视频镜头的可选参数如下。

- `rect` 是镜头占据的画布区域，默认 `[0, 0, 1, 1]`。两条视频轨使用 `[0, 0, 0.5, 1]` 和 `[0.5, 0, 0.5, 1]` 可做左右分屏。把上层轨的区域设为 `[0.68, 0.05, 0.27, 0.27]` 可做画中画。`opacity` 默认为 1。
- `crop` 是素材的取景区，`subject` 是原始素材上的主体框。矩形格式统一为归一化的 `[x, y, width, height]`。`fit` 可选 `cover` 或 `contain`，后者使用模糊背景填充剩余画面。
- `camera` 列出 `{frame, x, y, zoom, rotation, ease}`。`x` 和 `y` 是取景区内归一化的运镜中心，`zoom` 相对于基础适配倍率，`rotation` 为度数。`shake` 为相对于取景区尺寸的抖动量，范围 0–0.05，在开场 0.5 秒内衰减。可直接填写 `motion` 选择下表预设，由渲染器根据裁切后图片、画布和人脸框生成关键帧；显式 `camera`（包括空数组）优先于 `motion`。
- `camera` 和 `speed` 的帧号均从镜头内第 0 帧开始递增。目标关键帧的 `ease` 控制前一段插值，可选 `linear`、`ease_in`、`ease_out`、`ease_in_out`、`smooth`（两端速度和加速度归零）、`expo_out`（快速起动并收稳），最后一个关键帧之后保持其值。
- `transition` 为入场转场，格式是 `{type, frames}`。`cut` 对应 0 帧；保留 `dissolve`、`black`、`white_flash`、`slide`、`mask`、`zoom`、`radial_blur`，并支持下表的新转场。转场两端使用相同 `rect`，时间轴重叠帧数等于 `frames`，黑场与闪白至少占 3 帧，其余至少占 2 帧。未放置镜头的画布区域为黑色。
- `faces` 是原始素材上的人脸框数组，`subject` 是单个主体框，均为归一化 `[x, y, width, height]`。未给框时，人脸相关预设会在首帧调用现有动漫人脸检测；视频使用首帧固定锚点，不进行逐帧追踪。`fx_origin` 是裁切后源图内的归一化 `[x, y]`，会随运镜投影。
- `fx` 可填一个预设字符串，也可填最多 16 项的数组，按数组顺序叠加；`grade` 为单个调色预设。`fx_strength` 为 0–1 的整体特效强度，默认 1，0 关闭特效；分镜审核页提供强度滑杆。旧工程的单字符串格式继续有效。

## 运镜、特效和转场目录

分镜审核页的“调整裁切 / 运动”可选择全部运镜、转场、调色，并勾选多个特效；主应用的两处 Animation Style 也已补齐运镜。保存后沿用原有的镜头审核和导出流程。

| 新运镜 `motion` | 行为 |
| --- | --- |
| `pan_left` / `pan_right` / `pan_up` / `pan_down` | 取景中心沿对应方向移动，保留方向，不再合并成水平或垂直平移 |
| `scroll_reveal` | 长竖图按宽度覆盖画布，线性从顶部滚到底部，完整运动占当前镜头时长 |
| `snap_zoom` | 约 0.2 秒推到 1.3 倍，然后保持；极短镜头在最后一帧到位 |
| `dolly_zoom` | 2D 眩晕近似：推近同时反向轻转 |
| `focus_pull` | 从全景推到最大人脸或指定主体框，保留周边留白，最大 4 倍 |
| `two_shot` | 在最大的两个人脸之间停留、平移并返回；不足两张脸时保持已有焦点 |
| `drift` | 固定随机相位的连续低频漂移，避免随机关键帧连接处停顿 |
| `impact_shake` | 多频率冲击抖动，指数衰减并在 0.5 秒内停止；振幅相对于可见画面，长图不会因源图高度而猛跳 |
| `tilt_reveal` | 从画面下方向上摇至人脸或主体中心 |

`camera_preset(motion, frames, focus, fps=30, source=(w,h), target=(w,h), faces=..., subject=...)` 仍返回 `(camera, shake)`。`source` 指裁切后的图像尺寸；直接调用时框也应位于该坐标系。Timeline 中的框则位于原图坐标系，渲染器负责换算。长图和人脸运镜建议 `fit: "cover"`；自动规划与导出入口会为这些预设选择覆盖模式。滚动时长以已经分配给该镜头的配音帧数为准。导出器用 `camera_duration` 保留运镜的原始帧数，转场延长的尾帧保持最终位置；手工 Timeline 未填此字段时使用整个镜头时长。

| 新特效 `fx` | 效果 |
| --- | --- |
| `speed_lines` / `concentration_lines` / `halftone` | 速度线、放射集中线、随亮度变化的网点 |
| `impact_flash` / `rgb_shift` / `screen_crack` | 开场 1–3 帧闪白、RGB 色差抖动、屏幕裂纹 |
| `rain` / `snow` / `sakura` / `falling_leaves` / `embers` | 雨、雪、樱花、落叶、上升余烬 |
| `lightning` / `heat_wave` | 周期雷电闪烁、热浪扭曲 |
| `aura_glow` / `flame_outline` / `magic_circle` | 主体光芒、动态火焰光环、旋转魔法阵 |
| `film_grain` / `old_film` / `depth_of_field` / `bloom` | 胶片颗粒、划痕、主体清晰背景模糊、亮部光晕 |

主体光环与景深在源图上用人脸/主体框初始化 GrabCut，提取一次人物轮廓，再随运镜投影。速度线、天气粒子、热浪和魔法阵也会在有主体依据时复用轮廓保护人物。没有框或检测能力时，光环/景深尝试中心区域估计；提取不可靠时退回柔化遮罩。复杂背景、多人物和人物出框仍需逐镜检查，可用 `subject` 指定完整人物范围改善结果。视频采用首帧轮廓，不进行逐帧人物追踪。原 `aura_pulse`、浮尘、雾气、毒烟、烛光等预设继续保留。

天气粒子使用三层远近景、透明度和预乘透明度虚焦；樱花/落叶有尖端轮廓和翻转形变。速度线采用渐细笔触和主体保护，网点采用抗锯齿软边。胶片颗粒降低强度并按亮度分布，老电影划痕采用稀疏持续轨迹。光晕使用软阈值和多尺度扩散，保留漫画墨线与亮部层次。

新调色：`black_white` 黑白、`faded_warm` 褪色暖黄、`cold_blue` 高对比冷蓝、`selective_red` 去饱和只留红色。

| 新转场 `transition.type` | 效果 |
| --- | --- |
| `whip_pan` | 快速横甩并叠加横向运动模糊 |
| `slide_up` / `slide_down` / `slide_right` / `slide_left` | 四向推移；`slide` 保留为向左推移 |
| `iris` | 圆形展开，可通过 `transition.center: [x,y]` 设置画布区域内的归一化圆心 |
| `page_turn` | 带曲面卷边、纸张背面、亮脊和投影的二维翻页 |
| `panel_split` | 优先沿明显的白色横/竖分格线裂开，未识别时使用 2×2 分格 |
| `glitch` | 色差、条带错位与块状闪烁 |
| `ink_bleed` | 带连续噪声边缘的墨水晕开 |
| `shatter` | 非规则 Voronoi 碎片旋转、带重力飞散与运动拖影 |
| `luma_fade` | 按下一张画面亮度显现，亮部先出 |
| `flash_cut` | 多次闪白快切 |
| `blur_dissolve` | 模糊增强后叠化并恢复清晰 |

Storyboard 输入也可直接携带 `motion`、`transition`（名称字符串）、`grade`、`fx`、`faces`、`subject`、`fx_origin`，例如：

```json
[
  {"path":"long_panel.png","duration":5.2,"motion":"scroll_reveal","fx":["snow","bloom"],"fx_strength":0.7,"grade":"cold_blue"},
  {"path":"reaction.png","duration":2.4,"motion":"snap_zoom","transition":"whip_pan","fx":["impact_flash","concentration_lines"]}
]
```

`tools/render_comic_video.py` 的 CSV/JSON 镜头表仍使用 `camera` 作为预设名称列，支持上述新增运镜；自定义 `camera_keyframes` 优先。`fx` 可使用字符串或 JSON 数组（CSV 中按标准 CSV 规则转义），`subject` 与 `faces` 也可使用 JSON 数组。原工具独有的 `push_ultra_slow`、`wobble` 等名称继续有效。

## 按口播触发与逐项参数

分镜审核页的“调整镜头”现在提供逐项特效列表。每项可以设置开始、持续时间、强度、淡入/淡出和归一化中心；可添加同一种特效多次，用上移/下移控制叠加顺序。整体强度滑杆仍控制整个特效栈。生成配音后，可试听并点击“使用试听当前时间”定位触发点。

触发方式有三种：镜头内秒数、本段口播秒数和口播文字起点。口播文字支持选择第几次出现，以及正负秒数偏移。文字定位仅采用当前音频的实测 TTS 字词或配音语义段起点，不在段内按字数推算；没有精确边界、原文/音频已变化或触发点不在该画面显示范围时，排轴会报错。此时改用试听确认的秒数，或提供更细的实测配音边界。当前语义段边界可能含起始静音，须结合试听校准偏移。

`fx` 继续接受原字符串和字符串数组，也可填对象或混合数组，最多16项。例如镜头开始1.8秒后闪红、前2秒下雨：

```json
{
  "fx": [
    {"type":"rain", "start":0, "duration":2, "strength":0.6,
     "fade_in":0.2, "fade_out":0.3,
     "params":{"density":1.5, "speed":0.8, "size":1.2, "angle":15, "color":"#bbccff"}},
    {"type":"impact_flash", "start":1.8, "duration":0.1, "strength":0.8,
     "params":{"flash_duration":0.067, "color":"#ff4444"}}
  ]
}
```

时间单位为秒，帧数按当前 fps 四舍五入，触发窗口左闭右开；每项动画从自己的触发帧开始计时。`duration` 留空到镜头末尾，`strength` 默认1、淡入淡出默认0；`origin:[x,y]` 相对于裁切后源图，留空继承镜头的 `fx_origin`。自动拆分为多个语义镜头时保持同一个触发点及动画相位，避免重复闪光。排轴后的负 `start` 表示在上一个片段已经触发，当前片段继续播放。

审核选镜数据中可把 `start` 换成 `anchor:{"time":1.8}`（本段口播秒数），或 `anchor:{"text":"突然","occurrence":1,"offset":0.05}`。两者不能同时填写；生成时间轴时编译为镜头内秒数，并在 `effect_cues` 记录最终触发帧和定位依据。独立后期 Timeline 与 CSV/JSON 渲染工具使用已解析的秒数，不接受未解析的口播锚点。

动画特效支持 `params.speed`（0.1–4倍动画速度）；景深、光晕、网点等静态特效按对应参数调节。不适用或超出范围的参数会被拒绝。

| 特效 | 专用参数 |
| --- | --- |
| 雨、雪、樱花、落叶、余烬 | `density` 数量0–3倍、`size` 大小0.25–3倍、`angle` 运动方向偏转−180–180度、`color` |
| 速度线 / 集中线 | `density`；速度线 `angle`，集中线 `radius` 0.25–3倍；均支持 `color` |
| 冲击闪光 / RGB色差 | 闪光 `flash_duration` 0.01–1秒、`color`；色差 `amount` 0–4倍 |
| 主体光芒、火焰光环 / 魔法阵 | 光环 `radius`，魔法阵 `size`；均支持 `color` |
| 景深 / 光晕 / 胶片颗粒、老电影 | 景深 `blur` 0.1–4倍；光晕 `threshold` 0–0.95、`radius`；颗粒 `amount` 0–4倍 |

颜色使用 `#RRGGBB`。API `/api/editing/effect-capabilities` 返回与渲染器一致的参数名称、范围和默认值，界面不显示未实现参数。

“运镜时间与参数”提供同样三种触发方式，另可调整运动时长、幅度0–2倍、震屏幅度0–0.05和缓动。保存为 `motion_control`，例如 `{"start":1.8,"duration":0.5,"amount":0.8,"ease":"expo_out"}`；触发前保持起始构图，结束后保持最终构图，震屏从触发点开始衰减。CSV/JSON 镜头表也支持 `motion_control` 对象（CSV中使用标准JSON转义）。转场可分别设置 `transition_duration`（0–5秒，实际受相邻镜头可用帧数限制）和 `transition_center`（圆形/墨水转场），主流程默认仍为8帧。

## 视觉对比与复核

`tools/preview_comic_presets.py` 用两张真实漫画画面生成 50 项预设的前后对比视频、分类对照图和逐项时间表。它接受保存的旧引擎目录作为基线，并使用与导出相同的运镜、轮廓、合成与编码函数。输出路径须是新文件，完成后会对整条预览执行解码检查。

```powershell
python tools/preview_comic_presets.py --image panel.png --second other.png --baseline output/preset_polish/baseline --output output/preset_polish/comparison.mp4
```

`--subject '[x,y,w,h]'` 指定完整人物框，`--face '[x,y,w,h]'` 指定运镜脸框。对照图检查人物是否被遮挡、轮廓是否偏移；视频检查漂移是否连续、粒子是否跳变、转场是否有最后一帧突跳。单元测试覆盖这些几何、时间和合成约束，观感仍需结合具体镜头观看。

渲染报告按镜头返回 `camera_clamped_frames` 和 `subject_cropped_frames`，分别统计为保证画面覆盖而限位的帧，以及已知主体框被裁切的帧。主体框来自人工、采样脸框或视觉模型，`subject_known` 为 `false` 时，诊断缺少主体依据。主体检查基于镜头的运镜和裁切，转场内的图形遮蔽属于转场效果。黑边按约半秒间隔抽样，分别报告源画面与镜头画面四边的最大黑边比例，顺序为左、上、右、下。黑边与主体框属于图像估计，素材暗场和快速主体运动会影响结果。

## MCP、Remotion 和 OpenCut

`plan_project`、`validate_project` 和 `render_project` 具有文件输入和可序列化返回值，可由未来 MCP 服务直接注册。当前入口用于本地可信调用。MCP 部署时可在服务层配置工作目录和素材访问范围，并将长渲染挂到任务队列。

Remotion 官方的 `renderMedia()` 可以接收 composition 和 `inputProps`，适合在浏览器预览或动态图形需要时，将同一 Timeline 转为 Remotion composition。当前 FFmpeg / OpenCV 渲染器已能复用项目的 Python 环境，Remotion 适配属于后续独立接入。 [Remotion renderer](https://www.remotion.dev/docs/renderer/render-media)

OpenCut 官方主分支处于重写阶段，其 README 将 Editor API、MCP、无界面运行列为计划能力。Classic 版可独立运行，项目级 JSON 导入导出也有上游议题。现阶段保持 AniFlow Timeline 自包含，待公开接口可用后，可先验证素材引用、裁切和硬切镜头的往返，再评估运镜及转场映射。 [OpenCut](https://github.com/OpenCut-app/OpenCut) [OpenCut Classic](https://github.com/OpenCut-app/opencut-classic) [项目导入导出议题](https://github.com/OpenCut-app/OpenCut/issues/719)
