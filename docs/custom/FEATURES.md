# X-AnyLabeling fork 自研功能索引（FEATURES.md）

本文件给人读：职责、入口、挂载点、依赖的上游状态、行为级契约与已知坑。
与另外两份文档的分工：

- `docs/custom/contract.json` —— 机器可读的唯一事实源：路径、挂载点锚点 + 行号快照、
  上游依赖符号。只放能被脚本判定的硬数据。
- 本文件 —— 人读叙述。**不写行号**，不重复 contract.json 的硬数据；锚点原文与行号
  快照一律以 contract.json 为准（行号会漂移，锚点不会）。
- `docs/custom/MAP.md` —— 入口主链、热文件表与「想改 X 看哪里」定位表。

坐标系（三处 custom 一一对应）：

    anylabeling/custom/<feature>/   实现代码（自研代码只放这里）
    tests/custom/<feature>/         与实现一一对应的测试
    docs/custom/                    契约与人读文档（contract.json / FEATURES.md / MAP.md）

改动自研功能前后各跑一次 `tests/custom/test_fork_contract.py`（纯标准库、1 秒级）；
新增功能的完整步骤见 `.dsh/skills/xal-add-custom-feature/SKILL.md`。

## 总览

| 功能 | 一句话职责 | 代码 | 测试 | 挂载点 | 软挂载 |
|---|---|---|---|---|---|
| edit_extras | 普通滚轮 = 以光标为中心缩放 | `anylabeling/custom/edit_extras/` | `tests/custom/edit_extras/` | 1 个（1 行 import + 1 行调用） | 1 |
| ensure_label_file | 打开无标注图片时自动建同名空 json | `anylabeling/custom/ensure_label_file/` | `tests/custom/ensure_label_file/` | 1 个（1 行 import + 1 行调用） | 1 |
| model_validation | 模型验证子窗口（数据集上跑推理出报告；改标注在主窗口） | `anylabeling/custom/model_validation/` | `tests/custom/model_validation/` | 5 个（import、菜单 action 定义与挂载、方法定义、方法内调用） | 1 |
| smudge_tool | 涂抹修复：取别处纹理覆盖缺陷并撤销 | `anylabeling/custom/smudge_tool/` | `tests/custom/smudge_tool/` | 1 个（1 行 import + 1 行调用） | 5 |
| rename_tool | 按主分类批量重命名（先打包备份 zip，再永久删除无图 json，最后在源目录内直接改名，json imagePath 同步；删除可从备份 zip 恢复；可选后缀生成 `<分类>_<序号>_<后缀>_<YYYYMMDDHHMM>sf`（点击按钮那一分钟），已带后缀只改前置分类标记，可勾选「强制后缀修改」重写已有后缀） | `anylabeling/custom/rename_tool/` | `tests/custom/rename_tool/` | 1 个（1 行 import + 1 行调用） | 1 |
| label_filter | 按标签分类过滤文件列表（Tool 菜单运行时追加，实例级包装 import_image_folder） | `anylabeling/custom/label_filter/` | `tests/custom/label_filter/` | 1 个（1 行 import + 1 行调用） | 2 |
| crash_log | 崩溃与运行日志落盘 `~/.xanylabeling/logs/xany-*.log`（faulthandler + 异常钩子 + Qt 钩子；异常退出检测） | `anylabeling/custom/crash_log/` | `tests/custom/crash_log/` | 1 个（1 行 import + 1 行调用） | 0 |
| keep_zoom_on_switch | 换到另一张图片时保持上一张的缩放百分比（不再自动适应窗口）、滚动条复位到 0（有意压过 keep_prev_scale；同文件重载不改视图） | `anylabeling/custom/keep_zoom_on_switch/` | 同目录 `tests/custom/keep_zoom_on_switch/` | 1 个（1 行 import + 1 行调用） | 1 |
| crop_tool | 拖入目录（含子目录）后用固定 W×H 裁切框逐张裁图（第二行可指定保存尺寸做上下采样）：左侧目录树 + 文件、右键裁切后停留在当前图（换图靠 A/D）、文件名即记录、裁切全部直接落在输出目录根（不建子目录）、窗口可最大化、Del 经确认删自己的裁切子图 | `anylabeling/custom/crop_tool/` | `tests/custom/crop_tool/` | 1 个（1 行 import + 1 行调用） | 1 |
| preview_tool | 拖入图片目录（含子目录）按目录树顺序预览并叠加 LabelMe 标注；左侧目录树 + 文件；按得分/尺寸/类别过滤（总开关）；把当前图与边车 json 直接拷进所选输出目录（扁平、不建子目录）或把同 stem 副本移入 dsh-trash，输出目录不得等于输入目录，单文件处理后自动跳下一张（跨目录连续）；窗口可最大化；启动空窗口、输出目录不持久化 | `anylabeling/custom/preview_tool/` | `tests/custom/preview_tool/` | 1 个（1 行 import + 1 行调用） | 2 |
| filter_tool | Tool 菜单「滤镜工具」：像素值过滤 / 直方图均衡化 / 高斯滤波 / Sobel 梯度增强按右侧列表顺序叠加，左侧并排显示原图与滤镜预览；确认后当前图与之后所有图片自动应用；只改画布显示，不修改原图与标注；可用左侧工具栏「显示原图」或按 H 切换；可把当前滤镜链导出到所选目录下的「原目录名_filtered」并复制边车 json | `anylabeling/custom/filter_tool/` | `tests/custom/filter_tool/` | 1 个（1 行 import + 1 行调用） | 2 |
| yolo_to_labelme | Tool 菜单「YOLO 转 LabelMe」：把导出的 YOLO 数据集（图片 + 同名 txt，或 images/ + labels/）按 class.txt 还原成图片旁的 labelme json；已有同名 json 默认跳过，可勾选覆盖 | `anylabeling/custom/yolo_to_labelme/` | `tests/custom/yolo_to_labelme/` | 1 个（1 行 import + 1 行调用） | 1 |
| cluster_analysis | Tool 菜单「聚类分析」：DINOv2 特征数据集数据体检（有目标→逐目标裁剪、无目标→整图），重复/疑似错标/聚类/候选新类 + 报告导出；缩略图右键标记删除（遮罩提示）+ 导出数据 zip（zip 内 valid/ 有效数据、deleted/ 已删除数据）；拆分训练/验证集并导出 YOLO 检测 zip（重复组优先、簇内两边保底、比例上下限严格校验；类别文件必填且支持选择/拖拽，zip 带 data.yaml + class.txt），只读不改数据 | `anylabeling/custom/cluster_analysis/` | `tests/custom/cluster_analysis/` | 1 个（1 行 import + 1 行调用） | 2 |
| target_inference | Tool 菜单「目标推理筛选」：数据目录 + 文件正则 + ONNX + class.txt + 阈值 + 分类筛选；推理所有匹配图片，把达标图片与生成的 LabelMe json 输出到指定目录；源只读，可用于缺陷/误报筛查 | `anylabeling/custom/target_inference/` | `tests/custom/target_inference/` | 1 个（1 行 import + 1 行调用） | 2 |
| file_list_delete | 文件列表右键把图片 + 生效 json 移入 `<temp>/dsh-trash/<时间戳>/`（一次操作一个目录，可恢复），删当前图后自动跳下一张；菜单由上游构造后追加一项 | `anylabeling/custom/file_list_delete/` | `tests/custom/file_list_delete/` | 3 个（import、install 调用、菜单 hook 调用） | 0 |

依赖分类的含义（下表每行都标一个）：

- `direct`：custom 代码直接读或写该上游状态，contract.json 已登记。
- `wrapped`：上游方法被实例级包装（软挂载），行为是「上游原实现 + 叠加」，不在上游 diff 里。
- `mirrored`：custom 里复刻了上游的分支条件，上游改了必须同步改 custom。
- `transitive`：只能间接得到的状态（例如磁盘路径由上游若干属性组合而来）。

## edit_extras

### 职责

普通滚轮 = 以光标为中心缩放（等价 Ctrl+滚轮）。Alt+滚轮微调选中矩形、Alt+Shift+滚轮
拖动对比分割线这两个上游手势保持原样；画笔模式下滚轮仍归画布（Alt+滚轮调
画笔半径）；`wheel_navigation_mode: traditional` 时普通滚轮交还画布滚动。

### 代码与体量

`anylabeling/custom/edit_extras/`（2 个文件 181 行）；测试 `tests/custom/edit_extras/`（2 个文件 496 行）。

### 入口符号

`anylabeling.custom.edit_extras.install_edit_extras`（幂等，装一次）、
`anylabeling.custom.edit_extras.wheel_zoom.install_wheel_zoom`。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.edit_extras import install_edit_extras`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`）：`install_edit_extras(self)`
- 软挂载：`Canvas` 的事件过滤器，由 `WheelZoomFilter` 在
  `anylabeling/custom/edit_extras/wheel_zoom.py` 里安装，上游文件零改动。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.canvas` | direct | 事件过滤器的宿主 |
| `Canvas.zoom_request` | direct | 以光标位置发缩放请求 |
| `Canvas.editing`、`Canvas.selected_shapes` | direct | 判断 Alt+滚轮是否归画布 |
| `Canvas.enable_wheel_rectangle_editing`、`Canvas.auto_highlight_shape` | direct | 同上 |
| `Canvas.compare_pixmap` | direct | 判断 Alt+Shift+滚轮是否归画布 |
| `Canvas.is_brush_mode` | direct | 画笔模式让出滚轮 |
| `Canvas.wheel_navigation_mode` | direct | traditional 模式让出普通滚轮 |
| `Canvas.wheelEvent` | mirrored | `_canvas_owns_wheel` 的分支条件照抄上游分支 |
| `Shape.shape_type`、`Shape.locked` | direct | 判断选中的是不是可微调的矩形 |

### 行为级契约（不可机器校验）

- `Canvas.wheelEvent` 里判断「哪些滚轮事件归画布」的分支被镜像到
  `_canvas_owns_wheel`（含 `wheel_navigation_mode: traditional` 的普通滚轮滚动）：
  上游新增/调整分支时两边必须一起改，否则会出现「某手势既缩放又执行原动作」或
  「某手势彻底失效」。
- 纯水平滚轮（`angleDelta().y() == 0`）先被过滤器吃掉，避免上游把它当成向下滚轮。
- 安装是幂等的：重复调用复用同一个 `WheelZoomFilter`，不会叠加第二个过滤器。

### 测试

`python -m pytest -p no:cacheprovider tests/custom/edit_extras -v`（需 PyQt6）。
本机无 PyQt6，未能运行。

### 已知坑

- 过滤器装在 `canvas` 上，画布被替换（切换图片不会替换画布，重建窗口会）时必须重装。
- 事件过滤器只在 `obj is self._canvas` 时生效，子控件上的滚轮不走这里。
- 缩放请求的坐标是 `event.position()`（QPointF），与上游 Ctrl+滚轮一致。

## ensure_label_file

### 职责

打开一张没有标注文件的图片、且加载成功后，自动在同名 json 路径写一个空标注文件。
文件内容与落盘格式完全交给上游 `save_labels`，本功能只决定「什么时候需要建」。

### 代码与体量

`anylabeling/custom/ensure_label_file/`（2 个文件 173 行）；测试 `tests/custom/ensure_label_file/`（2 个文件 966 行）。

### 入口符号

`anylabeling.custom.ensure_label_file.install_ensure_label_file`（幂等安装）、
`anylabeling.custom.ensure_label_file.ensure_label_file`（判定 + 落盘）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.ensure_label_file import install_ensure_label_file`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`）：`install_ensure_label_file(self)`
- 软挂载：`LabelingWidget.load_file` 被实例级包装，包装体在
  `anylabeling/custom/ensure_label_file/label_file.py`；只有上游返回成功才补建，异常一律吞掉。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.load_file` | wrapped | 包装点：成功后触发补建 |
| `LabelingWidget.save_labels` | direct | 唯一的落盘实现，写入空 json 并设置标注文件实例 |
| `LabelingWidget.get_label_file` | direct | 解析目标 json 路径 |
| `LabelingWidget.has_label_file` | direct | 建完文件后同步 delete 动作 |
| `LabelingWidget.filename` | direct | 判定当前是否加载了图片、是否为 json |
| `LabelingWidget.label_file` | direct | 非 None 说明上游已加载到标注文件 |
| `LabelingWidget.dirty` | direct | keep_prev 且未自动保存时会残留上一张的 shapes |
| `LabelingWidget.image` | direct | 图片确实解码成功 |
| `LabelingWidget.label_list` | direct | 必须为空，写出的才是空文件 |
| `LabelingWidget.canvas` | direct | 画布上没有残留 shape |
| `LabelingWidget.actions` | direct | 取 delete_file 动作 |
| `LabelingWidget.delete_file`（`actions` 字段） | direct | `set_clean` 在「没有标注文件」时禁用了它 |
| `LabelingWidget._config` | transitive | 上游 `save_labels` 内部读的配置 |
| `LabelingWidget.image_path`、`other_data`、`flag_widget`、`_annotation_checked` | transitive | 上游保存路径沿途会读写的状态 |

### 行为级契约（不可机器校验）

- 判定条件（`_missing_label_file`）：已加载图片且 `filename` 不是 json；`label_file`
  为 None；`dirty` 为假；`canvas.shapes` 为空；`image` 非空且未 null；
  `label_list` 为空；`get_label_file()` 解析出的路径**不存在**（`osp.lexists`）。
  全部满足才交给 `save_labels`。
- 落盘复用上游：json 的内容、缩进、`imagePath`/`imageData` 写法都随上游 `save_labels` 变，
  custom 不复制这套逻辑。
- 代价：`save_labels` 会覆盖目标文件，因此「检查存在」与「写盘」之间被别的进程
  抢先建出的 json 会被覆盖（接受的窄窗口）。
- 建完之后调 `actions.delete_file.setEnabled(has_label_file())`：上游 `set_clean` 在
  「没有标注文件」的分支里禁用了 delete 动作，那是文件存在之前做的决定，现在要补回来。
- 安装幂等：重复安装不会把 wrapper 套在 wrapper 上（否则一次加载会保存两次）。

### 测试

`python -m pytest -p no:cacheprovider tests/custom/ensure_label_file -v`（需 PyQt6）。
本机无 PyQt6，未能运行。

### 已知坑

- 只有 `load_file` 返回 `True`（上游成功语义）才补建；返回其它值一律不动。
- `label_list` 为空是必要条件：否则会把上一张图的标注写成新文件的初始内容。
- 上游若把 `get_label_file` 改成「无标注文件时返回 None」，这里会直接跳过（安全失败）。

## model_validation

### 职责

模型验证子窗口：在数据集上跑桌面端既有推理引擎，逐图出预测、人工判定、导出报告。
窗口本身**不带标注编辑器**：需要改标注时由主窗口**自动跟随**结果页的当前记录打开
（点选 / `A` / `D` / 过滤器切换 / 推理结束，200ms 去抖，无需按键），主窗口保存的结果
由文件监听同步回暂存标签，验证页只重新读盘。
「历史记录」页把系统临时目录里**既有的**运行目录列出来，选一条恢复到结果页继续查看、
标记与导出：历史 = 这些运行目录本身，**没有独立的历史索引或归档**；恢复能带回该次运行的
判定与标记，但**不还原配置页参数**。

### 代码与体量

`anylabeling/custom/model_validation/`（26 个文件 15368 行，含 `ui/` 子包）；
测试 `tests/custom/model_validation/`（54 个文件 25291 行）。（口径：目录内全部 `*.py`、
排除 `__pycache__`，行数取 `wc -l`；实测命令与时间：
`find <dir> -type f -name '*.py' -not -path '*__pycache__*' -print0 | xargs -0 wc -l`，
2026-09-15 20:42 +0800。）「编辑搬到主窗口」那一轮新增
`main_window_bridge.py`（跳主窗口 + 保存回写）与 `async_scan.py`（189 行：
异步目录扫描），并删掉 `ui/` 下的 `label_dialog.py`（内置标签弹窗整个文件移除）；
「固定 0.25 + 多标签 + 低分 NG」那一轮只改既有文件，新增测试
`test_mv_multilabel.py`（27 例）与 `test_mv_low_score.py`（10 例）；本轮（整图类无关
NMS + 一框多标签 + 框色聚合）新增 `multilabel.py`（360 行：整图 NMS 的合并、每类一行
的展开与 IoU）与 `test_mv_whole_image_nms.py`（19 例），`inference.py`（508 行）只做
接线，`ui/` 下的 `results_page.py` 涨到 1934 行；本轮（「切换过滤卡 UI」修复）
`anylabeling/custom/model_validation/ui/results_page.py` 2205 行、
`anylabeling/custom/model_validation` 下的 `main_window_bridge.py` 689 行，
`dialog.py` 当时仍是 1181 行（在 `ui/` 子包里；跟随闸门改非模态 + 合并式延迟重建 +
重建改在隐藏状态下完成，见下节「行为级契约」）。

本轮（历史记录）新增两个实现文件与 5 个测试文件：`history.py`（935 行：运行目录发现 +
`state.json` 读写 + 恢复装配，纯标准库，不 import PyQt6 也不 import 数值栈）、
`ui/` 下的 `history_page.py`（546 行：历史页 7 列 = 时间 / 数据来源 / 原图 / 增强 / 判定 /
标记 / 状态，双击恢复），`ui/` 下的 `dialog.py` 涨到 1789 行、`config_page.py` 涨到 994 行
（「历史记录…」按钮 + `history_requested` 信号）；新增测试 `test_mv_history_scan.py`
（12 例）、`test_mv_history_state.py`（11 例）、`test_mv_history_restore.py`（18 例）、
`test_mv_history_page.py`（27 例）、`test_mv_dialog_history.py`（20 例，其中 4 例由随后的
修复轮补上），共 88 例，`test_mv_staging_invariant.py` 由 7 例增到 9 例，
`test_mv_ui_dialog.py` 只同步控件计数与按钮文本（仍 40 例）。

### 入口符号

`anylabeling.custom.model_validation.launch_model_validation`（惰性启动、复用实例）、
`anylabeling.custom.model_validation.ui.dialog.ModelValidationDialog`（验证窗口本体）、
`anylabeling.custom.model_validation.main_window_bridge.MainWindowBridge`（`StagingSync`
回写）、`anylabeling.custom.model_validation.async_scan.DirectoryScanScheduler`（扫描调度）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

共 5 处，全部在 `anylabeling/views/labeling/label_widget.py`：

1. 模块级 import：`from anylabeling.custom.model_validation import launch_model_validation`
2. `LabelingWidget.__init__` 里的菜单动作定义：`model_validation = action(`（action 块本体）
3. `LabelingWidget.__init__` 里把动作挂进菜单：`model_validation,`
4. 上游文件里唯一新增的方法定义：`def open_model_validation(self):`
5. 该方法体内的一行调用：`launch_model_validation(self)`

本轮「编辑搬到主窗口」的重构**没有新增任何上游挂载点**：跳转、回写与异步扫描全部落在
`anylabeling/custom/model_validation/` 内（`label_widget.py` 保持这 5 处不变）。

软挂载：`widget._model_validation_dialog`（自研属性）由 `launch_model_validation` 持有，
窗口销毁时清空，因此反复点菜单只复用同一个窗口。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | 菜单动作挂载点 |
| `LabelingWidget.error_message` | direct | 启动失败时的统一报错 |
| `LabelingWidget.load_file` | direct | 在主窗口打开一条记录的暂存图片（跳转的唯一入口） |
| `LabelingWidget.may_continue` | direct | **本轮起不再调用**：它在 dirty 时会弹 Save/Discard/Cancel；改读下面的普通属性 `dirty` |
| `LabelingWidget.dirty` | direct | 为真时跳过本次自动打开（只写状态行说明，不弹框、不保存、不丢标注） |
| `LabelingWidget.output_dir` | direct | 非空时跳过本次自动打开并写状态行说明（不再弹确认框） |
| `LabelingWidget.filename` | transitive | 不直接读该属性：`load_file` 装载的当前图片；跳转依赖其兄弟 json 约定 |
| `LabelingWidget.window()` | direct | `dialog._activate_target()` 取顶层窗口，装「主窗口被激活 → 抬升验证窗口」的过滤器；基类 API 按约定不进 contract.json |
| `anylabeling.config.current_config_file` | direct | 推理前确保全局 rc 路径可用 |
| `anylabeling.config.get_work_directory` | direct | 同上，兜底拼 `.xanylabelingrc` |
| `anylabeling.views.labeling.utils.opencv.qt_img_to_rgb_cv_img` | direct | 把 QImage 解码成 RGB 数组 |
| `anylabeling.services.auto_labeling.engines.OnnxBaseModel` | direct | 读输入形状、做元数据校验 |
| `anylabeling.services.auto_labeling.__base__.yolo.YOLO` | direct | 复用上游预处理/NMS/建 shape 的整条链；另依赖 v8 分支的 `multi_label` config 键（本工具经 `TASK_FAMILY_MAP` 只会走 v8 分支），契约登记见下节 |
| `anylabeling.app_info.__preferred_device__` | direct | 线程池预算会话选 CPU/GPU |

### 行为级契约（不可机器校验）

- **复用约定**：判定结果必须来自上游 `YOLO` 的同一套预处理、NMS 与 shape 构造，
  custom 只做编排（数据集分批、并发、判定、报告），不重写检测后处理。
- `ThreadedOnnxSession` 只镜像 `OnnxBaseModel` 被 `YOLO` 用到的那部分接口
  （`sess_opts`/`providers`/`ort_session`/`get_ort_inference`/`get_input_name`），
  并把两个线程池钉到单 worker 预算；上游改这些成员名时这里要跟着改。
- 推理前必须让 `anylabeling.config.current_config_file` 有值（上游模型基类会读全局配置），
  未设置时用 `get_work_directory()` 兜底。
- `classes.txt` 是类名权威：模型内嵌 names 与它不一致只提示不阻断，只有**类数量**不一致才报错。
- 启动器把重依赖（onnxruntime、albumentations、Qt 对话框）放在函数体内 import，
  保证应用启动只付一次 `import` 的成本。
- **编辑搬到主窗口 + 自动跟随当前记录**：验证页不再自带编辑器，也没有「在主窗口编辑
  当前记录」的按键——`E` 快捷键（`open_in_main_shortcut`）、`open_in_main_requested`
  信号与提示/气泡里的「E = 在主窗口编辑当前记录」文案一并删除，只剩 `A`/`D`。结果页
  把「当前记录真的换了」统一发成页面级信号 `current_record_changed(record_id)`：点选
  另一行、`A`/`D`、过滤器切换、一轮推理后首次填充、`record_changed` 同步刷新之后；
  同一条记录重复触发不发。dialog 用它接上既有的 `MainWindowBridge.open_record` 入口
  `_open_current_in_main_window`，中间是 **200ms 重启式防抖**（`FOLLOW_DEBOUNCE_MS`、
  `follow_timer`）：连续 `A`/`D` 或快速点选只打开最后停在的那一条。原来的
  `QTimer.singleShot(0, ...)` 自动跳转已删除，推理结束后的首屏由同一条跟随路径覆盖，
  不保留第二条调用。
- **跟随的三个前提与去重**：只在 `bridge.main_window is not None`、验证窗口可见
  （`isVisible()`）且结果页是当前页（`stack.currentWidget() is results_page`）时才跟随；
  检查发生在防抖计时器触发时，因此「推理结束 → 切到结果页」也在 200ms 之后照常跟随。
  `_followed_record_id` 记住上一次自动打开的记录 id，同一条记录重复触发不再调用
  `open_record`（过滤器切回同一条、同步刷新都不会重开，也不会再问用户一次），
  被闸门拒绝的记录同样不重试；`start_validation` 开新一轮时清空跟随状态，本轮的第一条
  记录照常打开。`__main__` 独立启动（无主窗口）时静默不跟随，只在第一次写一行提示，
  之后切换不再刷状态行。
- **自动跟随永不弹模态**：跟随是自动动作，主窗口状态的两道门只「拒绝 + 一行状态说明」，
  不弹任何需要用户回答的框。旧版在 `output_dir` 非空时弹 `QMessageBox.question`、在
  `may_continue()` 里弹 Save/Discard/Cancel，而模态框的 parent 是主窗口、用户却在验证
  窗口上（Wayland/WSLg 下模态框还常常不自己置顶），于是「切一次过滤器 → 自动跟随」就能
  把验证窗口的输入挡死、框又看不见——用户看到的就是「UI 卡住、程序像卡死」。
  现在 `MainWindowBridge.open_record()` 的这两道门改读普通属性：
  `getattr(window, "output_dir", "")` 非空 → 跳过本次跟随并提示「主窗口已设置输出目录，
  自动打开会绕过暂存目录（编辑不进导出），已跳过」；`getattr(window, "dirty", False)`
  为真 → 跳过并提示「主窗口有未保存的标注，已跳过自动打开（保存后再切换）」（没有
  `dirty` 属性的主窗口视为未修改）。两道门都**不保存、不丢弃、不切换主窗口的当前文件**，
  数据安全与旧行为一致；`_confirm_output_dir()` 连同本文件不再使用的 `QtWidgets`
  import 一并删除，`load_file` 成功后的「已在主窗口中打开：…」保持不变。
- **拒绝原因只提示一次**：`_refusal_message` 记住上一条拒绝文案——同一原因连续出现只写
  一次（连续切过滤器不刷屏），一次成功打开后清除、原因变化时立刻重写；两个状态行仍由
  `_show_status_message` 同步。
- **过滤切换的表格重建被合并**：`filter_combo.currentIndexChanged` 只连到
  `ResultsPage._schedule_refresh()`——置 `_refresh_scheduled` 标志后
  `QtCore.QTimer.singleShot(0, self._run_scheduled_refresh)`，重建被搬到下一个事件循环
  轮次，不再发生在「下拉弹窗还在关闭」的同步栈里（一万多行的表在那里重建，正是「一换
  过滤器就卡」的体感来源）。一个轮次内连续切换只重建一次：`refresh()` 自己读
  `filter_combo.currentData()`，所以按最终过滤键建表。`set_records()` 等入口仍同步
  `refresh()`（同步入口顺带清掉待处理标志，同一状态不会建两次），表格内容、
  `visible_records()`、`record_at()` 与「当前记录还在过滤结果里就不换行」的语义都不变，
  只是重建时机推迟到下一个事件循环轮次（引用这些入口的测试要 `processEvents()` 一次）。
- **重建在隐藏状态下完成**：`refresh()` 在页面可见时先 `table.hide()`，把逐行创建交给
  `_rebuild_rows()`，`finally` 里再 `show()`，并把原来在列表上的键盘焦点 `setFocus()`
  还回去。可见的树每加一行都要布局 + 重绘：1500 条记录实测「可见重建 ~156 s / 隐藏重建
  ~0.14 s」（同一台机器、同一份列表），这才是「切过滤器卡死」的主因；页面本来就不可见时
  跳过 hide/show（没有可省的成本，`was_visible` 为假，隐藏的页面也不会被这一步弄成可见）。
  选择、滚动位置（隐藏期间不改布局，滚动条 value 不被夹回 0）与焦点在重建前后都保住；
  `_loading`、延迟重建标志与信号语义不变。
- **跳转前的安全闸门**：无主窗口 / 无记录 / 暂存图片缺失 / 该记录没有标签 /
  标签读不了或缺 `shapes`、`imagePath` / 主窗口 `output_dir` 非空 / 主窗口 `dirty`
  为真 / sibling json 写不出来。任一道不过只写一行状态说明，绝不抛异常、绝不跳转，
  **也绝不弹任何模态框**（闸门顺序与其余逻辑不变）。
- **跟随不抢焦点**：跳转只切换主窗口的当前文件。`MainWindowBridge.open_record()`
  既不抬升也不激活主窗口：原来的 `_activate` 方法连同它的调用已删除，
  `main_window_bridge.py` 全文对 `window()` / `raise_` / `activateWindow` /
  `showNormal` 的实际调用为 0（grep 一条也搜不到，只剩「不抬升、不夺焦点」的
  docstring 说明）。上游 `load_file` 结尾的 `canvas.setFocus()`（上游不可改）
  会把焦点交给主窗口里的画布，所以
  `anylabeling/custom/model_validation/ui/dialog.py` 的
  `_open_current_in_main_window()` 只在 `bridge.open_record(record)` 返回 True
  （成功）时才排一次 `QTimer.singleShot(0, self._restore_validation_focus)`；
  被拒绝的跟随不排、不抢焦点。`_restore_validation_focus()` 先看 `isVisible()` /
  `isMinimized()`，窗口不可见或已最小化就直接 return；否则 `self.activateWindow()`
  + `self.results_page.focus_results()`，焦点落到结果页的记录列表（`A` / `D` 仍
  只在结果页作用域生效）；整段 `RuntimeError` 兜底，窗口已销毁时静默。
- **桥接状态双写**：桥接的每一条状态/拒绝信息（跟随被拒、没有主窗口、暂存图片缺失、
  无标签项、`dirty` 为真 / `output_dir` 非空等）由 `_show_status_message` 同时写进配置页状态行与
  结果页汇总行。跟随只可能发生在结果页可见时，只写配置页会让用户以为「没反应」；
  结果页那一行会在下一次导出时交还给导出汇总。
- **兄弟 json 适配**：主窗口按「图片同名 json」找标注，而暂存把标签放在 `labels/`；
  跳转前把 canonical 暂存标签刷成图片旁的 sibling json（硬链接优先，失败降级 `copy2`），
  且以 canonical 为准（导出与结果页读的就是它）。
- **保存回写**：`StagingSync` 用 `QFileSystemWatcher` 盯暂存目录与 sibling，300ms
  去抖后把主窗口保存的 sibling 文本写回 canonical 标签（普通重写、不 replace，
  保住 inode 与硬链接）；坏 json 与半写文件直接丢弃，同一条记录每次去抖只发一次
  `record_changed`。
- **`record_changed` 只做幂等刷新**：`reload_record` + 导出汇总刷新，不重建列表、
  不从信号里再触发跳转（当前记录没变就不发 `current_record_changed`，因此也不会重开）；
  `attach(staging_root, records)` 在 `on_worker_finished` 装上，
  `start_validation` 与 `closeEvent` 时 `detach`。
- **内置编辑能力已拆除**：`image_view.py`（2200→1127 行，当时 1280 行）画布只读，不再有任何编辑
  信号/方法/常量（`set_edit_mode`、`editable_shapes`、`box_handles`、`hit_test`、
  `resize_points`、`_draw_edit_overlay` 等全删）；结果页删除编辑模式、编辑提示条与
  标签弹窗调用（`EDIT_*` 符号与 `__all__` 条目一并删）；`records.py` 删除
  `update_shape` / `update_shape_points` / `label_shape_types` 等写标注函数
  （保留 `read_staging_label` / `write_staging_label` 与 `edited` 字段）；
  `label_dialog.py` 整个文件删除。
- **数据集扫描异步化**：`async_scan.py` 的 `DirectoryScanScheduler` 只留最新请求、
  同一时刻最多一个 `DirectoryScanWorker(QThread)`；dialog 侧 400ms 防抖 + token 丢弃
  过期结果，预览行在前台显示「扫描中…」。UI 线程不再跑 `collect_pairs`，
  `_count_source_pairs` 只读缓存。
- **导出非模态**：导出的 `QProgressDialog` 由 `WindowModal` 改 `NonModal`，导出期间
  禁用导出按钮（`_exporting` 标志 + try/finally 防重入）；验证窗口本体本来就是非模态
  `Qt.Window`，导出不再把主窗口一起挡住。
- **导出进行中不能关窗**：`closeEvent` 在 `_exporting` 为真时直接 `event.ignore()`
  并提示「导出进行中，请稍候再关闭」。进度框改成非模态后，用户此前能在导出中途
  关掉窗口，让还在写盘的导出踩到已销毁的控件、拖垮整个应用；现在关窗请求被拒，
  窗口留到 zip 写完，导出收尾（关进度框、还原导出按钮与结果行）对已销毁控件也
  一律 `RuntimeError` 兜底。
- **主窗口激活时自动抬升**：验证窗口给主窗口装一个事件过滤器
  （`showEvent` → `_install_activate_filter`，幂等；`closeEvent` →
  `_remove_activate_filter`），收到 `WindowActivate` 后延后一拍
  `QTimer.singleShot(0, self.raise_)` 把自己抬到主窗口上方，用户在主窗口里编辑
  不再让验证窗口被压在下面。**不夺焦点**：全程不调 `activateWindow()`，画布继续
  可编辑；**不全局置顶**：不用 `WindowStaysOnTopHint`，不会浮到浏览器等其它应用
  之上；**尊重用户状态**：`isVisible()` 为假或 `isMinimized()` 为真时不抬；
  `__main__` 独立启动（`_main_window()` 为 None）时不装过滤器。
- **推理过滤固定 0.25**：推理期的置信度过滤只有 `app_config.INFERENCE_CONF_THRESHOLD`
  （= 0.25）一个来源。`ModelRunner` 与 `build_runner_pool` 都不再接收 `conf_threshold`
  形参，只把模块常量写进喂给上游 `YOLO` 的 config；报表快照
  `ValidationConfig.to_dict()` 记录 `inference_conf_threshold`（=0.25）与
  `inference_conf_threshold_fixed`（=True）。配置页那个分数阈值**不再是推理过滤阈值**，
  它只作 NG 判定规则（见下一条）。改这两个字段名或让页面值重新喂进推理，都是行为回归。
- **整图类无关 NMS（一框多标签的来源）**：推理后 `ModelRunner.predict()` 把整张图的
  所有预测行放在一起，跑一次**不分类别**的贪心 NMS（实现在
  `multilabel.merge_overlapping_predictions`，`inference.py` 只做接线）：按分数降序
  走，每个新行与已保留的簇逐一算 IoU，**严格 > 阈值**才并入第一个命中的簇（相等不并，
  与引擎 NMS 的规则一致），簇的几何取簇内**最高分行**。阈值就是配置页既有的
  「NMS IoU iou」，即 `ValidationConfig.iou_threshold`（默认 0.45），**与引擎的逐类
  NMS 共用同一个数**，不新增配置项（配置页 tooltip 已改成整图合并阈值的说法）。
  **只对 detect / segment 启用**；`obb` / `pose` 传 `None`，走遗留的
  `merge_multilabel_predictions` 路径（`shape_type` + 坐标四舍五入到 1e-6 完全相同才
  合并），理由：本工具定位检测类框验证。GT 侧保持单标签。
- **显示：一个簇 = 一个框，每类一行标签**：簇内**每类去重保最高分**（同一类的两个
  锚点只留最高分那条，否则一个框会被算成两个同类对象），标签块每类一行、按
  `(-score, label)` 排序（分数降序、同分按标签升序）；画布 `shape_label_rows` /
  `_stacked_glyphs` 逐行绘制整块标签，行距 =
  标签字体行高 × `LABEL_LINE_SPACING`（默认 1.0，8pt/96dpi 下 14.5px，随
  DPI 与字号自适应；整块夹取与丢弃，**不逐行截半**）。
- **判定与明细按每类一行**：pipeline 判定前用 `multilabel.expand_multilabel_rows` 把
  每个显示框展开成「每类一行」再交给 `judge_record`（judge 本身未改），因此判定的
  `matched` 里的 `pred_index` 与 `false_positives` / `low_score` 里的 `index`（三者都是
  **valid_pred 即「可匹配行」内下标**，不等于画布行位置：`detect` / `segment` / `obb` 的
  产出都属于可匹配类型，故恰好与行下标重合；`pose` 还会产出不参与匹配的 `point` 行，
  此时必须按下一个条目的 `valid[index]` 换回行位置），`predicted_labels` /
  `predicted_types` 也按行，`pred_total` / `pred_valid` 是**行数**：次类低于 NG 分数
  阈值会判 `LOW_SCORE`，多类框对上单类 GT 会判 `COUNT_MISMATCH`（有意的语义变更）。
  `detail["predictions"]` **仍是框级**（每框一条，带平行的 `labels`/`scores`，
  schema 不变）；**新增加性键** `detail["pred_row_boxes"]`（`List[int]`，行 → payload
  框下标）。**单类记录**的 payload 与 verdict 与改动前**逐键相等**。
- **结果页框色是绿 / 蓝 / 红三色**：`MATCH_COLOR = GT_COLOR`、`STATE_*` 状态串、
  `gt_statuses` / `pred_statuses` / `matched_pair_state` /
  `PRED_STATE_PRIORITY` 一律未动，只有**颜色**收敛：异常状态（`MISS` /
  `FALSE_POSITIVE` / `CLASS_MISMATCH` / `IOU_BELOW` / `LOW_SCORE`）全部落红
  `ERROR_COLOR`，其余状态（`None` / `""` / `OK_PAIR` / 未知串）保持该侧本色
  ——GT 绿 `#2ecc71`、Pred 蓝 `#3498db`。
  `shape_color(status, normal=None)` 就是这个口径：异常→`ERROR_COLOR`，其余→传入的
  `normal`（`shape_colors` 传自己的 `default`）。逐条语义：GT 匹配上且类别一致、IoU ≥
  阈值、分数 ≥ NG 阈值 → 绿；GT 匹配上但类别不一致 / IoU 低于阈值 / 分数低于 NG 阈值
  → 红；GT 漏检 → 红；预测匹配上且正常 → 蓝；预测误报 → 红；预测类别错 / 低分 /
  IoU 低 → 红。**一框多行只要有一行异常，整框红**：judge 的 `pred_index` 是
  **valid_pred（可匹配行）内下标**，实现按
  `valid[index]` 换回行位置，再经 `pred_row_boxes` 落到框上。没有 `pred_row_boxes`
  的旧 detail 走**冻结的 legacy 路径**（着色与改动前逐键相等）；map 本身读不出来
  （不是列表、长度与 `pred_total` 不符、下标越界）或按显示 payload 重建出来的行与它
  不相等时，同样回落到这条 legacy 路径。只有**可匹配行数与 `pred_valid` 不符**这一道
  护栏在重建之后触发**整单本色**（不半着色、不抛异常）。
- **五个旧颜色常量是历史别名**：`MISS_COLOR` / `FALSE_POSITIVE_COLOR` /
  `CLASS_MISMATCH_COLOR` / `IOU_BELOW_COLOR` / `LOW_SCORE_COLOR` 仍是模块常量、
  仍在 `__all__`（`__all__` 只追加了 `"ERROR_COLOR"`），但都改成 `ERROR_COLOR` 的
  兼容别名——旧调用方照旧导得进、比得动，画上去却只有一种红，不再各占一色。
  文件第一行新增 `ERROR_COLOR = QColor(231, 76, 60)`；颜色是纯显示量：报告、
  导出 zip、导出汇总、`records.py` / `report.py` / `exporter.py` 与所有 schema
  键**零影响**。
- **图例收成单行三色**：`LEGEND_HTML` 从两行六项改成一行三项，实测
  `sizeHint` 323×16（旧版 428×32），页面因此不再为图例多留一行；`legend_html()`
  仍是唯一的组装入口，只余 `{gt}` / `{pred}` / `{err}` 三个色值占位符（读的仍是
  `GT_COLOR.name()` / `PRED_COLOR.name()` / `ERROR_COLOR.name()`）；
  `LEGEND_TOOLTIP` 同步改成三色口径。图例与画布共用同一批常量，所以它不会漂移。
- **风险：高 IoU 的跨类框会被并成一框多行**。骑行者这类 person + bicycle 同时出现、
  IoU 超过阈值的框现在合成一个两行的框；若 `classes.txt` 的标注惯例只标一个类
  （如 rider），这两行就会对上单类 GT 而必然 NG。缓解 = 调高「NMS IoU iou」或让标注
  惯例与该合并规则对齐，**不做代码特判**。
- **像素变换排在几何变换之前**：`app_config` 的参数收敛把这条顺序变成硬契约——
  `augment.build_transforms` 先给 `HueSaturationValue` / `RandomBrightnessContrast`，
  后给 `Affine` 与两个翻转。亮度或对比度若作用在几何变换留下的黑边之上，会把
  纯黑的未覆盖边带抬离 0，黑边契约的证据链就断了。
- **低分判 NG**：`judge.LOW_SCORE`，原因优先级
  `CLASS_MISMATCH → LOW_SCORE → IOU_BELOW → MISS_FP`；`judge_record(..., ng_score_threshold=None)`
  是可选**尾参**，不传 = 规则关闭（与旧行为逐键相等）。detail 记 `ng_score_threshold`、
  `low_score`（每项 `{index, label, score}`，`index` 与 `false_positives` /
  matched pair 的 `pred_index` 同坐标系，都是 **valid_pred（可匹配行）内下标**：
  `detect` / `segment` / `obb` 下与画布行位置重合；`pose` 需按上文「结果页框色」
  一条的 `valid[index]` 换算）与每个 matched pair 的 `low_score` 布尔。
  画布上匹配对里低分的框与本轮其它异常一样是**红色**：`matched_pair_state` 的判定
  顺序是 `mismatch → low_score → iou_below → OK_PAIR`，**低分不论 IoU 是否达标都算**；
  未匹配的低分框按误报同样落红，不再各占一色（见「结果页框色」一条）。图例
  （`LEGEND_HTML` / `legend_html()` / `LEGEND_TOOLTIP`）由两行 6 项改成**单行三色**
  「绿色 = 原始标记正常 / 蓝色 = 推理结果正常 / 红色 = 异常」，`legend_html()` 保留，
  只余三个色值占位符；配置页标题为「**NG 分数 score**」
  （属性名/默认 0.5/范围/步进不变），tooltip 说明「≤0.25 时不会有框低于它，
  LOW_SCORE 永不触发」。
- **标签像素图缓存的契约**：`ImageCanvas._label_band(glyphs, corner, width, height)`
  把 `_draw_label` 原有的测量 + 水平夹取 + 翻转 + band 垂直夹取**整段搬进来、语义逐字
  不变**，返回 `(origin_x, origin_y, ink_left, ink_top, ink_right, ink_bottom)`；
  `_draw_label` 只调它，自己的早退分支（无 ink、band 超宽高、夹取后仍出右缘）逐条保留。
  新增两个**实例级**缓存：`_glyph_cache`（字形路径，键 = 文本 + 字体 + 字号 + 行距）
  与 `_label_cache`（标签像素图，键 = `(id(glyphs), anchor_left, anchor_top, 设备像素比)`），
  都在 `__init__` 建立、在 `clear()` 清空。只能缓存在实例上：测试里有大量
  `ImageCanvas._stacked_glyphs(font, text)` 这类**类级调用**，字形路径本身不得被缓存
  改写或变形。`_draw_label_at(painter, glyphs, left, top)` 先把 `left` / `top`
  **取整**再当锚点（本方案唯一的视觉变化），命中就 `drawPixmap` 直接 blit；未命中则在
  **同样的 QPainter 栈、字体、DPI、抗锯齿设置**下把描边 + 填充渲染进一张透明
  `QPixmap` 再 blit（这正是旧版逐帧重做的那一遍）。像素图必须按**设备像素**分配
  （`max(round(width * ratio), 1)` × `max(round(height * ratio), 1)`，再
  `setDevicePixelRatio(ratio)`）：`QPixmap(w, h)` 的 w/h 是设备像素，配
  `setDevicePixelRatio(ratio)` 后逻辑尺寸只有 `w / ratio`，而字形坐标是 widget 的
  **逻辑**像素，按逻辑尺寸分配会把标签裁到 `1 / ratio`（DPR 2 上只有一半大、
  不可读）；设备像素比同时是 `_label_cache` 键的一部分，换到另一种缩放的屏幕
  不会拿旧几何 blit。`QPixmap` 尺寸为 0 或 painter
  启动失败时**退回旧版直接 `strokePath` / `fillPath`**：缓存是纯加速，绝不改变
  正确性。有界：`_LABEL_CACHE_LIMIT = 256`（像素图）与
  `_GLYPH_CACHE_LIMIT = 256`（字形路径），任一超限都走 `_drop_label_caches()`
  把**两张表一起清空**（`_label_cache` 以 `id(glyphs)` 为键，只清字形表会制造
  id 复用、串到别的文本的像素图）。命中 / 未命中分别记
  `_label_cache_hits` / `_label_cache_misses`（只给测试与探针读，绘制不看）。
  **唯一的视觉差异**是锚点取整，每个标签最多 **0.5 px** 位移（实测 100 个标签
  `max |origin − round(origin)|` = 0.4844 px、均值 0.3164 px）；分数原点会让
  `drawPixmap` 插值糊字，所以必须取整。标签带几何契约（`corner.y() - LABEL_GAP`
  上沿、左缘对齐、整块丢弃、band 夹取）逐条保留，30 框左右采样对比中只有抗锯齿边缘
  像素有差异——不要写成「与旧版逐像素全等」。实测（主会话探针，900×600 widget +
  1280×960 图，中位数）：10 / 30 / 50 / 100 框单画布一次重绘 **1.14 / 1.55 / 2.03 /
  2.97 ms**，改前（同进程旁路缓存 + 每帧重建字形路径）**4.90 / 12.73 / 20.64 /
  40.46 ms** ⇒ **4.3× / 8.2× / 10.2× / 13.6×**。
- **空格 = 标记 / 取消标记当前图片**：`_install_shortcuts()` 里除 A / D 外新增第三个
  `QShortcut`（`Qt.Key.Key_Space`，上下文同样是
  `Qt.ShortcutContext.WidgetWithChildrenShortcut`），`activated` 接
  `ResultsPage.toggle_current_mark() -> bool`。语义：`current_record()` 为 None
  （列表空 / 过滤后无选中行）→ 返回 `False`、不动任何标记；否则
  `target = not mark_state(record)`，按 kind 发**既有信号**（原图 `toggle_deleted`、
  增强图 `toggle_export`），表格复选框、`refresh_rows()`、`refresh_export_summary()`
  全走 dialog 既有处理，**没有第二条状态更新路径**；取消标记就是取反，与鼠标点复选框
  完全等价。标记仍不写暂存 json、仍随新一轮验证清空。空格由页面级快捷方式在焦点控件
  **之前**处理：焦点在表格 / 页面本体 / 某行的标记复选框 / 「导出 Zip...」按钮 /
  过滤器下拉框 / 只读路径框上，都只切换**当前行**的标记，复选框自身不会被翻，
  导出按钮也不再被空格触发（可接受副作用）；下拉弹窗打开时不抢键。
  文案：`SHORTCUT_HINT` 现含「空格 标记 / 取消标记当前图片」，
  `SHORTCUT_TOOLTIP` 增加了同一句说明。
- **结果页「增强」列**：结果列表的第 5 列（`HEADERS = ("标记", "状态", "relpath", "kind",
  "增强")`；`COLUMN_AUGMENT = 4`，`COLUMN_MARK` / `COLUMN_VERDICT` / `COLUMN_RELPATH` /
  `COLUMN_KIND` 仍是 0 / 1 / 2 / 3，`COLUMN_EXPORT == COLUMN_MARK`），逐行显示该副本本次
  实际抽中的增强项——取 `record.aug_detail["selected"]`，按记录里的顺序（即抽签的
  **候选顺序**：对比度 / 亮度 / 旋转 / 平移 / 缩放 / 垂直翻转 / 水平翻转）映射为中文项名并以 `+` 连接（映射表
  `AUGMENT_FIELD_LABELS`，页面不认识的字段原名显示）；原图、以及没有抽签记录的副本显示 `—`。
  单元格 tooltip 给出副本序号、基种子、第几次尝试与尝试种子；该列只读、`ResizeToContents`
  （`relpath` 仍独占 `Stretch`），**纯显示**：不参与过滤与导出。`aug_detail` 只活在本次运行的
  内存里：它不写进暂存 json，只随报告文档的 `records[].aug_detail` 出现。
- **预览提示行常驻**：右键预览的状态行（`PreviewNoteLabel`）始终占一行、行高由字体度量固定
  （`setFixedHeight(fontMetrics().height())`、`minimumSizeHint()` 也返回一行高）、不折行
  （`setWordWrap(False)`），超长按宽度省略绘制而 `text()` 仍是全文并把全文放进 `toolTip()`；
  因此按住/松开右键、两种「没有父图」的提示、以及预览中切行都不会改变两块画布与列表的
  geometry（按住右键也不再重置用户设置过的缩放与平移：`begin_parent_preview` 与
  `end_parent_preview` 改调 `_refresh_canvases_keeping_view()`，预览前后逐一还原绝对缩放与中心；
  切行仍按既有语义重新拟合）。
- **一次验证 = 一条历史，事实源就是运行目录本身**：历史页列的就是系统临时目录里
  `xal_validation_*`（`dataset.STAGING_PREFIX`，由 `dataset.create_staging_root()` 建）
  的运行目录，**没有独立的历史索引、归档或数据库**。`history.list_runs()` 只做一遍
  `readdir` + 每候选一次 `stat`，按 mtime 倒序，默认最多取 `DEFAULT_SCAN_LIMIT`（400）
  条、超出时列表尾部标「已显示前 N 条（历史较多被截断）」；这趟遍历在
  `_HistoryScanWorker(QThread)` 里跑，UI 线程不遍历临时目录（dialog 用
  `_start_history_scan` / `_retire_history_scan` 起停与退休线程）。
- **运行目录内的 `state.json` 是判定与标记的唯一磁盘事实源**：它在运行目录根部、与
  `meta.json` 同级（`history.STATE_FILENAME`，`STATE_VERSION = 1`），是紧凑 JSON
  （`separators=(",", ":")`）、每条记录经 `json_safe.sanitize` 后写盘、用 `os.replace`
  原子换入；记的是 `summary`（judged / skipped / marked / verdicts）、`records` 的判定 /
  标记 / `aug_detail`、类表与 `shown_record_id`。它**不复制任何图片**，也**没有第二份
  索引**；落盘由 dialog 的 800 ms 去抖（`STATE_SAVE_DEBOUNCE_MS`、`_state_timer`）触发，
  `closeEvent` 里先停表再 flush 一次。写失败只写一行状态说明（`OSError` 不往上抛，运行
  照常），临时文件名 `state.json.tmp` 有意留着、由下一次保存覆盖。
- **旧目录恢复成「有图有框、无判定」，绝不重跑推理**：`state.json` 缺失或读不动时
  `read_restore_state` 降级成 `readable=False`（**不抛异常、不让图片不可达**），
  `restore_records` 只用 `meta.json` 与 labels / images 两棵树重建记录，每条都从
  `PENDING` 起，状态行与页内提示如实写「该历史没有判定数据（仅图片与标签）」；
  恢复过程不碰推理引擎，也不顺手补写一份 `state.json`。暂存图片已不在的记录只被计数
  丢弃（`dropped_missing_images`），被清理了一半的运行目录照样能打开。
- **恢复不还原配置页参数**：`restore_run` 只把该次运行的 `staging_root`、`records`、
  类表（优先用 `state.json` 里记的 `classes`，没有才退回窗口当前的类表）与 `meta.json`
  接回结果页，配置页上的模型路径 / 数据来源 / 增强参数 / 阈值**一个字都不改**——恢复是
  「把那次结果拿回来看」，不是「重放上一次的表单」，下一次运行仍按表单当前的值跑。
- **恢复与运行互斥**：`_history_guard()` 在导出进行中（`_exporting`）或本窗口还有活着的
  worker（`_history_idle()`：`worker is None and not _detached_workers`，即上一次运行
  仍在收尾）时拒绝，只写一行「运行或导出进行中，历史记录暂不可用」；`restore_run` 额外
  要求历史页就是当前页（`_history_mode`），迟到的信号不可能在用户脚下换掉正在看的那一轮；
  反过来，停在历史页时 `start_validation` 也被 `_history_mode` 拒绝：它写一行
  `HISTORY_OPEN_STATUS`（「历史记录已打开，请先关闭历史记录再开始验证」）后**直接返回**，
  **不创建 worker**、stack 仍停在历史页，不会一边浏览列表一边把马上要恢复的目录覆盖掉。
- **历史只读**：列表、打开目录与恢复都不删除、不隐藏、不移动任何运行目录——目录里唯一
  「不可逆」的操作（删掉一次运行）**有意不提供**。恢复后 `record_id`（`kind::relpath`）、
  `staging_image_path` / `staging_label_path` 与 `dataset.staging_paths()` 的公式仍然
  自洽，所以导出公式（暂存路径 → zip 内路径）不变、导出汇总照旧；`refresh_from_roots`
  只把「文件没了」翻译成「记录没了」，或按同目录 / 同后缀 / 同 `_augN` 序号唯一匹配到
  一次重命名时**改指**该记录，判定与标记都保留。

### 单图增强参数（本轮收敛）

单图增强只有一条官方栈：Albumentations 的 `ReplayCompose`，一次调用把整条栈作用在同一张图
与同一批关键点上，标签跟着回放走。本轮把参数面收敛成 10 个字段（`AugmentParams`），
其余旧参数整条删除。

界面版式（本轮参数面版式微调）：参数网格只列**增强参数网格的 9 项**——对比度 / 亮度 /
旋转 / 平移 / 缩放 min / 缩放 max / 垂直翻转 / 水平翻转 / 随机种子，正好 3 列 × 3 行；
`select_prob`（选中概率 p）是唯一不在网格里的增强参数，它的控件排在**数量行**上、
紧挨着「比例 r」：两者解释的是同一个抽签（比例 r 决定抽多少张、p 决定每张各项抽不抽中），
所以同处一行。它仍然属于「勾选框关闭时整组置灰」的那组控件——由
`ConfigPage._augment_param_widgets()` 显式返回（网格单元格 + 这一项，共 10 个），
`_sync_augment_enabled()` 与`augment_params()` 的读值逻辑都不变。

| 字段 | 界面标签 | 默认 | 范围 | 映射到的变换 |
|---|---|---|---|---|
| `contrast` | 对比度 contrast | 0.2 | 0-1 | `RandomBrightnessContrast` 的 `contrast_limit`，以黑为轴的乘性增益；`brightness_limit` 固定 (0,0)，亮度由 `hsv_v` 承担，不重复计数 |
| `hsv_v` | 亮度 hsv_v | 0.4 | 0-1 | `HueSaturationValue` 的 `val_shift_limit`（未选中写 0.0） |
| `degrees` | 旋转角度 degrees | 15.0 | 0-180 | `Affine` 的 `rotate`（未选中写 (0,0)） |
| `translate` | 平移 translate | 0.1 | 0-1 | `Affine` 的 `translate_percent`（未选中写全 0） |
| `scale_min` / `scale_max` | 缩放下限 / 上限 scale min·max | 0.8 / 1.5 | 各 0-10 | `Affine` 的 `scale`（两者算同一组 scale 抽签；未选中写 (1,1)） |
| `flipud` | 垂直翻转 | 勾选（bool 启用位） | 勾选 / 不勾选 | 进入抽签即 100% 翻转；生效概率 = `select_prob`，报告的 `official_names.flipud` 写的就是它 |
| `fliplr` | 水平翻转 | 勾选（bool 启用位） | 勾选 / 不勾选 | 同 `flipud`，报告的 `official_names.fliplr` |
| `select_prob` | 选中概率 p | 0.1 | 0.05-1（必须 > 0） | `draw_selection` 里每个候选各自独立抽签的概率 |
| `seed` | 随机种子 seed | 0 | 0-2147483647 | `attempt_seed` → `ReplayCompose.set_random_seed` |

已删除：色调 `hsv_h`、饱和度 `hsv_s`、剪切 `shear`、透视 `perspective`、通道互换 `bgr`、
随机擦除 `erasing`、裁剪 `crop_fraction`（后两个本来恒不生效）。

三条行为契约：

1. **叠加语义**：一次 `ReplayCompose` 调用把整条栈作用在同一张图与同一批关键点上；像素变换
   （亮度 / 对比度）必须排在几何变换之前，黑边才保持纯黑（见上节最后一条契约）。
2. **选中概率与「空选中 → 下一轮」**：每个增强项在每次尝试各自独立抽签（概率 = `select_prob`）；
   未选中的项按恒等处理；只有被勾选的翻转进入抽签集合，候选数 K = 5 + 被勾选的翻转数 = 5 / 6 / 7。
   某次抽签一项都没抽中就写不出副本，该次作废并自动进入下一次尝试（每样本 5 次，种子由
   `attempt_seed` 从「基种子 + 样本下标 + 尝试号」派生）；5 次用尽仍无副本的样本被丢弃，
   报告计入 `discarded_empty_selection`，与形状越界丢弃的 `discarded_unfittable` 分开计数，
   `discarded` 列表逐条带 `reason`。
3. **数量模式固定为比例 r**：先按比例从有效原图（有标签、未跳过 / 删除）中**无放回**随机挑选
   round(有效原图数 × r) 张，每张最多 1 份；r ∈ [0, 1]，r=0 不生成任何副本、r=1 时全部原图
   各 1 份。倍数 k 与总数 N 两种模式已取消（报告里仍留字段，便于旧数据比较）。
   默认不开启增强：`ValidationConfig.augment_enabled` 默认 False，配置页读 `ValidationConfig()`。

概率表（单次尝试全空 = (1-p)^K；5 次用尽 = (1-p)^(5K)）：

| p \ K | 5 | 6 | 7 |
|---|---|---|---|
| 0.05 | 77.4% / 27.7% | 73.5% / 21.5% | 69.8% / 16.6% |
| 0.1 | 59.1% / 7.18% | 53.1% / 4.24% | 47.8% / 2.50% |
| 0.2 | 32.8% / 0.378% | 26.2% / 0.124% | 21.0% / 0.0406% |
| 0.3 | 16.8% / 0.0134% | 11.8% / 0.00225% | 8.24% / 0.000379% |
| 0.5 | 3.12% / 2.98e-6% | 1.56% / 9.31e-8% | 0.78% / 2.91e-9% |
| 1.0 | 0 / 0 | 0 / 0 | 0 / 0 |

出厂默认（p=0.1、两个翻转都勾选，K=7）的观感要分两种口径看。**每次尝试**：平均抽中约 0.7 项、
约 85.0% 的尝试抽中 0 或 1 项。**实际产出的副本**（空选中那一次不产副本，故必有 ≥1 项）：
平均约 1.3 项、约 71.3% 只带 1 项增强。计划副本的丢弃率约 2.5%，该数字只统计「空选中」那一类
（(1-p)^(5K)），不含形状越界丢弃的 `discarded_unfittable`。

报告快照口径：`official_names` 只列仍存在的官方参数（`hsv_v` / `degrees` / `translate` /
`scale` / `flipud` / `fliplr`），其中 `flipud` / `fliplr` 写的是**实际生效概率**
（勾选时 = `select_prob`，未勾选 = 0.0）；`non_official_names` 登记 `contrast` 与
`select_prob`；`not_applied` 现在是空数组（`erasing` / `crop_fraction` 已随参数收敛删除）；
`asdict` 部分的 `flipud` / `fliplr` 是 bool 启用位，与 `official_names` 里的同名键不同义。

### 上游改动（挂载点之外，需逐行审计）

本功能对上游文件只有 1 行功能性改动，逐字给出前后原文，供同步上游时核对：

文件：`anylabeling/services/auto_labeling/__base__/yolo.py`，第 388 行
（v8 分支的 `non_max_suppression_v8(...)` 调用点）

原：`                multi_label=False,`
新：`                multi_label=self.config.get("multi_label", False),`

说明：默认 `False` ⇒ 主窗口自动标注等既有调用方行为零变化；v5 分支（约 354 行）
保持 `multi_label=False` 不动。本工具经 `TASK_FAMILY_MAP` 只会走 v8 分支，
因此这条改动只影响本工具传入的 config。

本轮（整图类无关 NMS + 一框多标签 + 每类一行判定 + 框色聚合）**0 行上游改动**：合并、
展开、判定与着色全部落在 `anylabeling/custom/model_validation/` 内，上面这个唯一挂载点
（`yolo.py` 的 `multi_label` 一行）不变。

### 测试

`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -p no:cacheprovider
tests/custom/model_validation -v`（需 PyQt6 + numpy，本工作区用仓库里的 `.venv`）。
本轮删掉 5 个编辑用例（`test_mv_edit_mode.py`、`test_mv_edit_drag.py`、
`test_mv_edit_persist.py`、`test_mv_edit_exit_on_switch.py`、`test_mv_label_dialog.py`），
新增 `test_mv_main_window_bridge.py`（本轮起 23 例）、`test_mv_staging_sync.py`（14 例）、
`test_mv_async_scan.py`（6 例）、`test_mv_dialog_wiring.py`（本轮起 25 例）、
`test_mv_export_nonmodal.py`（6 例）、`test_mv_raise_on_activate.py`（12 例）；
固定 0.25 + 多标签 + 低分 NG 这一轮又新增 `test_mv_multilabel.py`（27 例）与
`test_mv_low_score.py`（10 例），并改写 `test_mv_records_labelme.py`、
`test_mv_image_view.py`（23 例）、`test_mv_ui_dialog.py`、`test_mv_cancel.py`、
`test_mv_status_colors.py`（26 例，含框色聚合与旧 detail 两节）、
`test_mv_inference_runner.py`（17 例）、`test_mv_infer_workers.py`（18 例）。
本轮（整图类无关 NMS + 一框多标签 + 框色聚合）新增
`test_mv_whole_image_nms.py`（19 例：`predict()` 的整图 NMS、`multilabel` 的合并与
展开、pipeline 交给 judge 的每类一行、`pred_row_boxes` 的写出），并在
`test_mv_status_colors.py` 里补上「一个框多行 → 框色取最高优先级状态」与「旧 detail
走冻结 legacy 路径」两组像素用例。
本轮（单图增强参数收敛）新增 `test_mv_augment_selection.py`（7 例：候选集合随两个启用位增长、
未勾选的翻转不进候选、抽中翻转才触发、出厂 `select_prob` 为 0.1、零对比度字节恒等、
`outcome.selection` 记录本次抽签、p=1 等价于不抽签），并在
`test_mv_app_config.py`（22 例）、`test_mv_augment.py`（17 例）、`test_mv_augment_retry.py`
（15 例，含空选中 → 下一轮与 `discarded_empty_selection` 两个用例）、
`test_mv_border_modes.py`（14 例）、`test_mv_count_planner.py`（14 例）、
`test_mv_defaults.py`（本轮起 10 例）、`test_mv_grayscale.py`（12 例）、`test_mv_augment_workers.py`
（12 例）、`test_mv_staging_invariant.py`（7 例）与 `test_mv_ui_dialog.py`（本轮起 40 例）里改写
参数面与报告快照的用例；本轮（参数面版式微调）在 `test_mv_ui_dialog.py` 的网格 /
数量行 / 置灰用例里把「选中概率 p 在网格里」改成「它在数量行、不在网格」，并在
`test_mv_defaults.py` 新增 1 例钉住同一件事；目录合计 47 个文件 **627 个用例**，
每条例数都用 `--collect-only -q` 逐个文件核实过（口径见上）。
以上一轮的 627 例为基数，本轮三处新增（空格 6 + 标签成本 3）把目录合计推到
**636 例**（627 + 6 + 3；navigation 只改断言、不增例），本轮相关文件的
`--collect-only -q` 实测：`test_mv_status_colors.py` 26、
`test_mv_results_space_mark.py` 6、`test_mv_label_render_cost.py` 3、
`test_mv_results_navigation.py` 16。
本轮（结果页「增强」列 + 预览提示行常驻）新增
`test_mv_results_augment_column.py`（7 例，`--collect-only -q` 实测：列头与列序、逐行增强项、
原图无内容、未知字段原名显示、映射表齐全、点更新后单元格仍在、单元格 tooltip 给出副本与种子），
在 `test_mv_results_preview.py`（本轮起 15 例）补「提示行常驻 + 几何不变 + 预览保视图」用例，
并在 `test_mv_results_marks.py`（12 例）与 `test_mv_results_edit.py`（7 例）各改写 1 例以覆盖第 5 列。
本轮（框色三色收敛 + 多框卡顿优化 + 空格标记）在 `test_mv_status_colors.py`（26 例）里把
7 处旧颜色常量断言更名成 `ERROR_COLOR`、把口径改写成三色（异常→红，正常 / 未知 /
无判定记录→该侧本色，一个框多行→整框红，旧 detail 走冻结 legacy 路径两组像素用例保留），
新增 `test_mv_results_space_mark.py`（6 例：快捷方式属于页面与其子控件、空格切换原图的
删除标记、空格切换增强图的选择标记、空列表上按空格什么都没变、**焦点在复选框与导出
按钮上按空格只翻转一次**的防双触发、标记与表格行和导出汇总同步），新增
`test_mv_label_render_cost.py`（3 例：一百个标签的整条 pass 不超过同一视图不带标签的
2.5 倍、同一画布第二次渲染不慢于第一次且命中数 ≥ 10 倍未命中数、十个框的视图稳在
40 ms 一帧内），并改 `test_mv_results_navigation.py`（16 例，把「提示里有 A / D」
的最小断言改成**同一行再断言「空格」**，不新增用例）。本轮实测：
`test_mv_status_colors.py` 26 passed、`test_mv_results_space_mark.py` 6 passed、
`test_mv_label_render_cost.py` 3 passed、`test_mv_results_navigation.py` 16 passed。

本轮把 3 个测试文件里 11 条「按作者机器绝对像素写死」的断言改成按平台字体度量推导
（`test_mv_label_placement.py` 7 条、`test_mv_image_view.py` 3 条、
`test_mv_border_modes.py` 1 条）：口径是亮像素盒 ≠ 几何 ink 盒（见「已知坑」）。
**当时目录合计 636 例全绿带一个前提**：带 `HOME`（fontconfig 命中 Microsoft YaHei、
`config_page.sizeHint()` 571）时 636 全绿；剥离 `HOME`（DejaVu Sans、`sizeHint()`
532）时 `test_mv_ui_dialog.py` 的
`test_the_window_height_follows_the_configuration_page` 会红
（`dialog.height()` 600 落不进 `hint + 56` = 588），这是既有现象、超出本轮改动
范围；`test_mv_border_modes.py` 的同类窗口高度断言本轮已与 600px 下限对齐，
两种字体环境下都绿。

本轮（历史记录）新增 5 个测试文件共 **88 例**（`--collect-only -q` 逐个文件实测）：
`test_mv_history_scan.py`（12 例：只列 `xal_validation_*`、mtime 倒序与 `scan_limit`
截断标记、大 `meta.json` 只读文件头也给出计数、四种 reason（目录消失 / 缺 meta / meta
损坏 / 没有已拷贝标签））、`test_mv_history_state.py`（11 例：`state.json` 的紧凑写盘与
`os.replace` 原子换入、读回逐键相等、`staging_root` 不一致与更高 `schema_version` 的
降级提示、暂存图片已不在的记录被丢弃并计数（`dropped_missing_images`，正例在本文件）、
写失败抛 `OSError` 而旧文件仍完整）、`test_mv_history_restore.py`（18 例：无 `state.json`
时的 PENDING 重建、判定与标记的回带、`_augN` 父链与唯一重命名的改指、缺图或缺标签的
增强记录仍被保留（丢弃计数为 0））、`test_mv_history_page.py`（27 例：7 列口径与冻结的
原因枚举、双击 / 「恢复选中」只在可恢复行上发信号、扫描中与空列表的提示行）、
`test_mv_dialog_history.py`（20 例、833 行：后台扫描线程（关窗时仍未结束的扫描交给
模块级孤儿集合、不再算窗口的子线程；超时后提前结束的线程仍被跟踪）、三条拒绝路径、
历史页上按开始只写 `HISTORY_OPEN_STATUS` 且不起 worker、恢复接回结果页与状态行、
同一 `record_id` 恢复后跟随重新武装、800 ms 去抖落盘与关窗 flush；其中 4 例由随后的
修复轮补上）。
另在 `test_mv_staging_invariant.py` 追加 2 例（`state.json` 的写入不动源数据集、
`list_runs` 不落盘，7 → 9 例），在 `test_mv_ui_dialog.py` 同步控件计数（23 → 24）与按钮
文本列表（仍 40 例）。**目录合计 54 个文件 728 例**（`HOME=/home/zhoujin
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -p no:cacheprovider
tests/custom/model_validation --collect-only -q` 实测）；上面各轮的 627 / 636 是那一轮的
口径，现状以本段为准。跑法（带 `HOME` 与 offscreen，逐个文件或几个一起）：
`HOME=/home/zhoujin QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest
-p no:cacheprovider tests/custom/model_validation/test_mv_history_scan.py -q`；
本轮 7 个文件一起跑 **137 passed**（12 + 11 + 18 + 27 + 20 + 9 + 40，8.50 s）。

### 已知坑

- 上游文件里唯一新增的函数体是 `open_model_validation`；上游若在 `LabelingWidget`
  近邻新增同名方法或改菜单挂载写法，锚点会失配，先跑自检再动手。
- `__preferred_device__` 是 `anylabeling/app_info.py` 里 `__getattr__` 动态提供的名字，
  普通 IDE 跳转看不到定义。
- 会话只换线程预算，不改 provider 选择逻辑；GPU 仍由上游配置决定。
- 跳转依赖上游 `load_file` 的「图片同名 json」约定，以及 `dirty` / `output_dir`
  这两个属性名：改名不会报错（`getattr` 兜底 + `dirty` 缺失视为未修改），但会静默降级成
  「不检查」；`may_continue` 已不再被本模块调用，`contract.json` 的 upstream 登记
  也已由它换成 `dirty`；
  `window()` 是 `QWidget` 基类 API，按契约约定不进 contract.json。
- 结果页的 `edited` 标记来自 `records.edited`（主窗口保存回写时置位），
  不再由验证窗口自己的编辑动作产生。
- 抬升只在 **窗口管理器真的把 `WindowActivate` 发给顶层窗口** 时发生：X11 上
  点主窗口的标题栏/画布会把激活交给主窗口，抬升照常生效；但也有 WM 把点击当作
  「不改变激活窗口」的焦点翻转（focus-follows-mouse、部分平铺 WM 的
  raise-on-click 关闭时），主窗口本来就没被激活，验证窗口也就不会被压下去，
  这正是要的效果。抬升用 `raise_()` 而不是置顶，WM 仍可自行决定是否理会。
- 过滤器的目标是 `main_window.window()`（`LabelingWidget` 不是顶层窗口，
  `WindowActivate` 只发给顶层窗口）；`_main_window()` 为 None 时整条链路是空操作。
- **Wayland/WSLg 上回抢焦点可能失败**：`_restore_validation_focus()` 的
  `activateWindow()` 是应用自身的请求，Wayland 合成器可以忽略（WSLg 走的就是
  Wayland），上游 `canvas.setFocus()` 于是把键盘留在主窗口，跟随之后 `A` / `D`
  不再响应，要手动点回验证窗口；X11 下正常。这是平台限制，不是跟随逻辑的缺陷
  （本项目就在 WSLg 上运行，该平台差异已确认存在）。
- **像素用例的容忍量必须从平台字体度量推导**：测试里的宽度取自
  `_label_glyphs/_stacked_glyphs(...).boundingRect()` 的**路径 ink 盒**，
  高度与容忍量同样按 `QPainterPath.boundingRect()` 现算，不要抄作者机器上的
  绝对像素数；`QFontMetricsF` 在产品里只用于多行标签的行距（字体无法整形时
  才作兜底），不是宽度的来源；亮像素盒 ≠ 几何 ink 盒，前者受抗锯齿与阈值
  影响，后者是路径的几何外沿。
- `LABEL_POINT_SIZE=8pt` 在 96dpi 只有 11px，`text_mask`（RGB≥150）读不到下划线、
  句点这类细笔画的半覆盖行：**亮像素下沿**到角点的 gap 比几何带下沿
  （`corner.y()-LABEL_GAP`）约大 4 px（亮像素 gap 6/7 对几何带 gap 2/3，
  两种字体环境一致；「比 ink 盒矮 3 行」按 11.61−8=3.6 行这个口径才成立），
  而**描边外沿**严格等于 `corner.y()-LABEL_GAP`（几何恒等式，与字体无关）。
- 页面 `sizeHint()` 与标签宽度随字体度量变化，同一容器里 fontconfig 命中哪套字体
  由 `HOME` 决定：带 HOME → Microsoft YaHei，无 HOME → DejaVu Sans，
  页面高度 571/532。
- **标签像素图缓存会让标签最多位移 0.5 px**：`_draw_label_at` 必须把锚点取整，
  否则 `drawPixmap` 会插值糊字（见「标签像素图缓存」一条），所以任何按绝对像素
  钉标签位置的用例都要按这半像素留余量，别写「与旧版逐像素全等」；这半像素就是
  本轮唯一的视觉差异，除此之外几何与绘制次序逐条不变。
- **五个旧颜色常量已是 `ERROR_COLOR` 的历史别名**：`MISS_COLOR` /
  `FALSE_POSITIVE_COLOR` / `CLASS_MISMATCH_COLOR` / `IOU_BELOW_COLOR` /
  `LOW_SCORE_COLOR` 现在互相相等、也都等于 `ERROR_COLOR`，
  `test_mv_results_preview.py` 里「漏报红 vs 误报红」这类**组合**断言因此不再能
  区分两者（拿两色互比会变成永真）；该文件现有的 `canvas_stroke(...) == 0` 一条
  仍然成立、不空转，但后来者要按新的三色口径写断言（拿红与绿 / 蓝比，而不是拿
  两个异常色互比）。
- **空格被页面级快捷方式接管**：`WidgetWithChildrenShortcut` 的 `Space` 在焦点
  控件**之前**吃掉按键——焦点在「导出 Zip...」按钮上时空格**不再触发导出**（改成
  切换当前行标记），挂在页面里的其它按钮同理；`QComboBox` 下拉弹窗打开时由
  弹窗自己拿键，页面快捷方式不抢。这是有意的作用域取舍，不是缺陷；要改回按钮的
  空格行为就得给该按钮更高的短路优先级。
- **包内禁止删除，`dataset_dir` / `source_dir` 是受限字样**：
  `test_mv_staging_invariant.py` 的 `test_static_module_scanning_rules` 对
  `anylabeling/custom/model_validation/` 下每个 `.py` 拦 `shutil.rmtree` /
  `os.remove` / `os.unlink` 的调用（`tests/custom/model_validation/` 下的测试同样
  只拦这一条），并把除白名单（`dataset.py`、`report.py`、`app_config.py`、
  `pipeline.py`，以及 `ui/` 下的 `config_page.py` 与 `dialog.py`）之外出现 `dataset_dir` /
  `source_dir` 字样的文件判成违规（`exporter.py` 另有一条单独的规则）。新模块要写
  数据来源，用 `source_display` 这类既有字段，别起这两个名字；只有 `x: str` / `x=`
  这种形参写法不算命中。
- **labels 树的文件名 = images 树的文件名，没有 `.json` 后缀**：暂存把标签写在
  `labels/<relpath>`，最后一段就是图片自己的文件名（`a.jpg` 的标签也叫 `a.jpg`，
  不是 `a.json`），所以配对**只能按 relpath**：任何「把 `.json` 换成图片后缀」或
  「按后缀找配对」的写法都会失配；`history._list_relpaths` 两边各列一遍、只按 relpath
  建立集合对应关系。
- **真实 images 树里混着杂散 `.json`**（主窗口另存留下的标注文档；真机两轮运行分别有 194
  与 379 个），所以增强记录的发现是「**labels 树不过滤 + images 树按
  `labelme_io.IMAGE_EXTENSIONS` 过滤**」（`history._augmented_relpaths`）：labels 是权威
  （标签可能不带任何已知后缀），images 只贡献真图片。两边都不过滤时，一次运行会凭空多出
  成百条伪记录。
- **pytest 默认带 `--doctest-modules`**：`pyproject.toml` 的
  `[tool.pytest.ini_options]` 里 `addopts = "--doctest-modules ..."`，新模块不要写
  `>>>` 形式的示例——它们会被当成用例执行，写错一条就让目录测试变红。
- **`state.json` 随运行目录落在系统临时目录**：系统清理临时目录（重启、磁盘清理、手工
  清空 `/tmp`）之后，那条历史只剩一行「临时文件已失效」（`REASON_MISSING` 经
  `REASON_STATES` 映射），目录整个不在时 `list_runs` 干脆不再列出它；判定与标记**只此
  一份**，没有归档副本可以找回。要长期留存就导出 zip，别指望历史页。

## smudge_tool

### 职责

涂抹修复：右键取源点、左键拖框，用别处纹理覆盖缺陷区域，写回原图并支持 Ctrl+Z 撤销。

### 代码与体量

`anylabeling/custom/smudge_tool/`（4 个文件 2747 行：`texture_fill.py` 算法 598 行、
`operations.py` 读写/备份/几何 516 行、`smudge_filter.py` Qt 层 1570 行、
`__init__.py` 导出）；
测试 `tests/custom/smudge_tool/`（6 个文件 3884 行，含写回编码参数、TIFF
Orientation 与画布绘制态的回归）。

### 入口符号

`anylabeling.custom.smudge_tool.install_smudge_tool`（幂等安装）、
`anylabeling.custom.smudge_tool.SmudgeController`（按钮、事件过滤器、覆盖层、撤销栈）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.smudge_tool import install_smudge_tool`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`）：`install_smudge_tool(self)`
- 软挂载（5 处，全在 `anylabeling/custom/smudge_tool/smudge_filter.py`）：
  - `LabelingWidget.populate_mode_actions` ← `_wrap_populate_mode_actions`
  - `LabelingWidget.import_image_folder` ← `_wrap_import_image_folder`
  - `Canvas.mouseMoveEvent` ← `_wrap_canvas_mouse_move`
  - `Canvas` 事件过滤器 ← `SmudgeController`
  - `Canvas.set_editing` ← `_wrap_canvas_set_editing`

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.populate_mode_actions` | wrapped | 工具栏重建后重新挂按钮 |
| `LabelingWidget.import_image_folder` | wrapped | 换目录时清空撤销历史 |
| `Canvas.set_editing` | wrapped | 任何画布模式切换都先退出涂抹模式（按钮回弹、覆盖层收回、恢复编辑态），再由上游切换 |
| `Canvas.mouseMoveEvent` | wrapped | 上游把它改回箭头光标后，包装体把模式十字放回去 |
| `LabelingWidget.canvas` | direct | 事件过滤器宿主与视图刷新 |
| `LabelingWidget.tools` | direct | 工具栏：按钮加进去、撑高 |
| `LabelingWidget.actions` | direct | 与上游动作共存 |
| `LabelingWidget.actions.edit_mode` | direct | 安全地请上游把画布切回编辑模式（触发它，而不是直接改 `canvas.mode`） |
| `LabelingWidget.set_edit_mode` | direct | 拿不到编辑动作时的回退：请上游把画布与工具栏切回编辑模式 |
| `LabelingWidget.actions` 的 11 个 `create_*` 绘制动作 | direct | 进入时连接其 `triggered`、退出时断开；保持可用，触发被接管（见行为级契约） |
| `LabelingWidget.filename`、`image_path` | direct | 解析当前图的磁盘路径 |
| `LabelingWidget.image_data` | transitive | 确认画布上确有图像 |
| `LabelingWidget.brightness_contrast_processor`、`brightness_contrast_values` | transitive | 刷新视图时不覆盖显示参数 |
| `LabelingWidget.status`、`statusBar`、`error_message` | direct | 状态与报错出口 |
| `Canvas.transform_pos`、`offset_to_center`、`scale`、`out_off_pixmap` | direct | 屏幕坐标与图像坐标互换 |
| `Canvas.load_pixmap`、`pixmap` | direct | 写回后重载画面 |
| `Canvas.override_cursor`、`restore_cursor` | direct | 模式光标；让路给绘制模式时不弹栈（见行为级契约） |
| `Canvas.editing` | direct | 退出前确认画布真的回到编辑态，没回到就补一次 `set_editing(True)` |
| `Canvas.is_loading` | direct | 上游加载中时不抢事件 |
| `Canvas.is_brush_mode`、`is_magic_wand_mode`、`drawing` | direct | 判断是否已切到别的绘制模式（拒绝叠加） |
| `Canvas.current` | direct | 是否有未收尾图形（有则拒绝切换） |
| `Canvas.is_auto_labeling` | direct | 是否自动标注会话（有则拒绝，编辑动作会清标记） |
| `anylabeling.views.labeling.utils.image.img_data_to_pil` | direct | 备份/读取路径上的图像转换 |

### 行为级契约（不可机器校验）

- **工具栏重建后按钮回来**：上游 `populate_mode_actions` 会先清空工具栏再重新添加动作，
  包装体在调用原实现之后重新 `addAction` 自己那个 already-created 的按钮；
  原方法体一行未改，包装只叠加，且只包装一次。
- **原图备份**：第一次改写某个文件前，把原图复制到
  `operations.default_backup_dir()`（系统临时目录下的 `dsh-smudge/<时间戳>-<pid>`），
  同名冲突加数字后缀；只复制、不移动、不删除，一个目录里同一文件只备份一次。
- **撤销**：历史在内存里按图片分组，记录 ROI、原像素块与磁盘路径；Ctrl+Z 把像素放回
  屏幕与磁盘。
  - **保留范围**：切图**不丢**——同一文件夹里的每张图各有一份自己的步骤记录，
    切走再切回这张图，之前的步骤仍在，Ctrl+Z 照常把像素放回屏幕与磁盘；
    换文件夹（打开另一个目录，或经 `LabelingWidget.import_image_folder` 打开
    另一个目录的文件）才把上一批图的步骤全部丢掉，进程结束也丢（磁盘上的备份
    一直保留）。「重新打开同一个文件夹」不算换文件夹：目录按规范路径比较
    （`_folder_changed` 对两边都做 `normcase + normpath + abspath`），命中同一个
    目录时历史留着。
  - **模型验证工作流**：验证窗口的「自动跟随」用 `LabelWidget.load_file(单张
    暂存图片)` 切图，主窗口的文件列表因此跟着导入**同一个**暂存图片目录；这属于
    「重新打开同一个文件夹」，不触发清空，所以涂完 A、跟到 B、再回到 A 时 A 的
    步骤仍在，Ctrl+Z 能撤销。
  - **只对当前图生效**：Ctrl+Z 撤销的是**当前显示**那张图的最后一步；别的图的步骤
    留在历史里、等切回那张图才能撤销（`_can_undo` 只看当前文件），状态栏的
    「已涂抹修复 · 可撤销 N 次」也只在模式开着时按当前图计数。
- **写回保留原编码参数（按格式分流）**：读图时从已打开的 PIL 对象取出参数，
  写回时只把属于该格式的参数交给 Pillow（门控见 `operations.JPEG_FORMATS`、
  `operations.ICC_FORMATS` 与 `operations.EXIF_FORMATS`）：
  - JPEG 与 MPO：量化表、色度抽样因子、ICC、EXIF。Pillow 对多图 JPEG 报
    `format == "MPO"`，它与 JPEG 同族，抽样因子同样保留；MPO 写回为单帧
    JPEG，多帧 MPO 的其余帧会丢失（与旧行为一致）。
  - PNG：ICC 与 eXIf。
  - TIFF 及其他格式：**仍走旧路径，一个参数都不传**，与旧行为逐字节一致。
    ICC 与 EXIF 一样按格式门控，但两者纳入的原因不同（见
    `operations.ICC_FORMATS`）：EXIF 是因为 TIFF 的 IFD 合并会覆盖宽高，
    ICC 是纯载荷、没有 tag 合并语义，门控只为守住「TIFF 一个参数都不传」
    的基线——writer 会把参数写成自己的 IFD tag 34675（源文件不带 profile
    时旧代码也不带该 tag），收集侧与写出侧都不认它，带 profile 的 TIFF
    写回后与旧路径逐字节一致。
    TIFF 的 `getexif()` 会把整个 IFD 读进来（含 256 ImageWidth / 257
    ImageLength / 278 RowsPerStrip / 284 PlanarConfiguration），回传后 writer
    会把这些 tag 合并进新 IFD 并**覆盖它自己刚设好的宽高**：Orientation 5~8 的
    TIFF 必然写坏（Pillow 读图时已按 Orientation 就地旋转像素并交换
    `image._size`，IFD 里还是旋转前的宽高），`PlanarConfiguration=2` 的文件
    则被标成 chunky。
  只改框内像素时整图不再按默认 q75/4:2:0 重编码（q95/4:4:4 由约 25 dB 提升到
  约 54 dB）。抽样因子的唯一来源是 `JpegImagePlugin.get_sampling(im)`（`im.info`
  里没有该键，传路径/句柄得 -1）；灰度图返回 -1，写回为 4:4:4（CMYK 与非标准
  sampling 元组同样返回 -1，CMYK 在读取时就被拒）。参数被写入器拒绝时回退到
  普通保存，绝不让整张图写不出去；回退后磁盘上是 Pillow 默认参数，而
  `_work_info` 仍是读入时的参数，下次写回会再试一次原参数（只多一次被拒的
  尝试，不影响像素）。
- **几何门槛**：ROI 小于 6 像素拒绝执行；源点必须先右键选；没有磁盘文件的图像拒绝写回。
- **外边界权重：边界处贴片占优，向内淡出**：ROI 最外圈的新鲜贴片权重是
  `port + (1 - port) * feather`，`texture_fill.edge_feather`（块间羽化
  `feather_alpha` 的**补集**，两者相加恒为 1）在最外一圈 ≈1（`r = 4` 时 0.962），
  向内 `r` 像素回落到端口原有的权重。**方向不能反**：把权重乘上 `(1 - feather)`
  会让最外圈权重趋 0，也就是把被替换的像素（缺陷）原样留在圈上，一条接缝变两条
  （旧版实测圈均值 26.4/22.5，缺陷色 20；跳变 79.8/112.9）。未写过的像素 `port`
  本来就是 1，羽化对「第一次写入」的圈像素是恒等变换——**接缝的消除靠的是源窗口
  放大，不是羽化**（见下一条），羽化只决定重叠带上谁说了算。
  宽度 `r = edge_ramp_for(高, 宽) = clamp(round(min(高, 宽) / 10), 0, 8)`
  （`50×40` 的框 → 4px、短边 50 → 5px、短边 ≥80 → 8px）。`fill_roi` 在两种场合把
  自动宽度压成 0：短边 ≤ 10 像素；以及框内有块装不下「块 + 边距」、整框由「对齐
  贴片」1:1 取源窗口像素时——后者羽化会破坏「贴片原样」这个承诺。窗口装得下
  「块 + 边距」的其余小框走正常匹配（见「已知坑」），同样取 0：保住 `r == 0` 的
  逐字节等价（本轮实测 48 组 dtype × 通道 × 形状组合全部逐字节相同）。
  宽度可经 `fill_roi(..., edge_ramp=...)` 显式指定（默认 `None` = 按尺寸自适应），
  Qt 层不传、永远用自适应值。
- **源点在框内：提示且不处理**：判定 = 源点取整后落在半开 ROI 内
  （`operations.point_in_box`：`x0 <= int(x) < x1` 且 `y0 <= int(y) < y1`，正好落在
  右/下边界上的源点不算框内）。命中时 `SmudgeController._execute` 在 `_target_file`、
  `_busy`、覆盖光标、读图、`validate_roi`、`before` 快照、`_source_window_for`
  （会写 `_source_box` 并驱动覆盖层重画）、`fill_roi`、`_write`（备份的唯一入口）、
  `_remember`、`_refresh_view` **之前**返回，只发一条 `_status` 提示（不是 `_error`）：
  磁盘字节、`_history`、`_backups`、光标与 `_source_box` 都不动。守卫只能认「源点
  本身」：源窗口**必含**源点（居中后整体 `np.clip` 平移、绝不裁短），而「源点在框外、
  窗口仍与框重叠」是常态路径（窗口是框的 3 倍，源点离框 30 像素就必然重叠），两者
  在几何上不可区分，不能整体拦下。源点在框内 = 让算法到缺陷自己身上取纹理，按约定
  直接拒绝并提示；命中时窗口其实覆盖到框外，但这条守卫是策略、不是几何必然。
- **源窗口 = 框的 3 倍**（`operations.SOURCE_WINDOW_FACTOR`）：窗口仍以源点为
  中心、受图像边界整体平移（`np.clip` 平移、绝不裁短），只是宽高各放大到 ROI 的
  3 倍。理由是可复现的：1× 窗口下匹配窗与搜索区高度相同，代价图只剩**一行**
  （50×40 的框，最外圈一个整块 40×40 匹配窗 → 1×11 个落点），最小值被挤到区间
  边缘（实测 12 个块全落到同一个 `(118,153)`，离对齐位置 68 行 93 列），接缝跳变
  57.25；放大到 3× 后代价图 81×121，能找到与周围同灰阶的落点（实测其中一块代价
  0.0），跳变 6.5~8.3。
  窗口与框相交不是错误：`_forbid_roi` 逐候选剔除会复制 ROI 自身的贴片（实测
  3× 窗口下 9801 个落点里剔除 2184 个），其余照常；窗口小到装不下「块 + 边距」时
  `fill_roi` 把边距逐级减到 0（退回对齐贴片），连匹配窗都装不下时退回**全图搜索**
  （`search = work`，`_forbid_roi` 按图坐标判定）。
- **小框填充（对齐贴片）**：匹配窗口里没有任何已确定像素时（图像比「块 + 边距」还小、
  或压根没有源窗口）这类块不被跳过（跳过会留下缺陷像素），而是按「块在 ROI 内的
  相对偏移」从源窗口同位置取同尺寸贴片。贴片落回 ROI 自身（源窗口与框重叠、对齐
  位置落在框内）、源窗口装不下对齐贴片、或根本没有源窗口时仍然跳过；这类块同样走
  `_blend_block`。**源点落在框内**这一情形由上面的守卫在更早处拦下并提示，不再落进
  「未发生变化」。**行为变化（本轮）**：窗口放大后，10×10 这类小框的块周围有了
  8 像素已知边距，于是走正常匹配而不再 1:1 盖源点纹理，
  `test_a_small_drag_fills_the_region_and_writes_the_file` 随之改写。
- **源点标记**：右键当下就在覆盖层上画绿色十字（不依赖后续填充或画布重绘）；
  源窗口矩形只在尺寸已知时才画（拖框中或填充过一次之后）。
- **标记坐标**：覆盖层的十字与源窗口矩形都用画布局部坐标表示，`paintEvent`
  每次现算 `_canvas_origin()`（`mapFromGlobal(canvas.mapToGlobal(0,0))`）后平移
  画笔；覆盖层无论是画布的兄弟（滚动区布局）还是子控件（无父画布的单测）都对。
  `sync()` 的几何镜像仍要保留：它决定覆盖层在哪里，`_canvas_origin()` 只决定
  标记画在覆盖层的哪个位置。
- **模式光标**：进入模式设十字；上游 `Canvas.mouseMoveEvent` 在没有命中 shape 时
  改回箭头，包装体在**原实现之后**把十字放回去（事件过滤器在上游之前，压不住）；
  `_busy`（填充中，用 WaitCursor）或当前画布不可绘制时不动光标；退出模式
  `restore_cursor()` 归还。**唯一例外**是这次退出在为别的绘制模式让路
  （`_handing_over is False`，即画布正要切到 CREATE）：上游紧接着会在下一次
  移动时装上自己的绘制光标并覆盖这一条，此时弹栈只会有弹掉别人条目的风险，
  所以那一次不弹；这个标志只描述那一次退出，`_exit_mode` 在光标判定之后把它
  复位，之后的每一次退出都照常弹栈。
- **画布归属（进入即绘制态 + 工具接管）**：进入模式时由工具自己把画布切到 CREATE
  （`canvas.set_editing(False)`），**先**切换、后置 `_mode`：顺序反了的话，包装过的
  `set_editing` 会立刻把模式打回去。随后把上游 **11 个 `create_*`** 绘制动作
  （`DRAW_ACTION_NAMES`：`create_mode`、`create_brush_polygon_mode`、
  `create_magic_wand_mode`、`create_rectangle_mode`、`create_cuboid_mode`、
  `create_rotation_mode`、`create_quadrilateral_mode`、`create_circle_mode`、
  `create_line_mode`、`create_point_mode`、`create_line_strip_mode`）的 `triggered`
  信号逐个连到 `_on_draw_action`（`functools.partial` 带上动作本身，连接对象存进
  `_draw_connections`，退出时按这个字典精确 `disconnect`）。它们**保持可用**，只是
  触发被接管：见下一条与「快捷键」一条。`_mode_switched` 记住「画布欠一个编辑态」。
  动作名一律 `getattr` 取，缺动作或根本没有 `actions` 的替身（单测）全程不报错。
- **绘制类动作的接管（点按钮与按快捷键同一条路）**：涂抹模式开着时触发任一
  `DRAW_ACTION_NAMES` 动作，`_on_draw_action` 先 `_handing_over = False`（这是用户
  主动切模式，不是「让路」，与 `Canvas.set_editing` 那条让路语义区分开）→ 按钮
  `setChecked(False)` → `set_mode(False, use_action=False)`（走 `_exit_mode`：
  断连接、清标记、把画布切回 EDIT）→ **不再 `action.trigger()`**：用户自己的这次
  激活本来就会执行动作，接管槽又插在 `triggered` 上，再 trigger 一次就会让上游
  处理器跑第二遍。退出后由用户自己的激活路径执行该动作（一次操作一次副作用），
  画布照常切到它的模式（按 R 直接进矩形模式、工具栏高亮跟手）。槽位顺序两种都
  成立：接管槽在前时它先退出、上游处理器随后只跑一次；上游处理器在前时它先把
  画布切走（经包装过的 `set_editing` 让涂抹模式退出），接管槽再进来时 `_mode` 已
  是 False，直接 `return`（防递归，不重复退出、不重复执行）。
- **编辑动作不走接管**：`edit_mode` 与 `edit_brush_mode` **不在名单**——点
  「编辑对象」「画笔编辑」时工具没有连接它们的 `triggered`。上游处理器经
  `set_edit_mode` / `toggle_brush_mode` → `toggle_draw_mode(True)` → 包装过的
  `Canvas.set_editing` 让涂抹模式让路退出，天然只跑一次；对它们再挂一个接管槽
  没有意义——用户激活它们时画布本来就会经 `Canvas.set_editing` 让路退出一次。
- **菜单条目无需接管（有意为之）**：菜单条目就是 `self.actions.create_*` 的同一批
  `QAction`——`populate_mode_actions` 用 `utils.add_actions` 把它们塞进
  `menus.edit` 与 `canvas.menus[0]`——点条目等于 `QAction.trigger()` 等于发
  `triggered`，走的是与工具栏、快捷键完全相同的那条接管路，工具不需要给菜单
  装什么事件过滤器。两种槽位顺序的净结果都对：上游处理器先跑时它经包装过的
  `Canvas.set_editing(False)` 让路退出，接管槽再进来时 `_mode` 已是 False 直接
  `return`（防递归）；上游将来改成安装之后才连处理器时，接管槽先退出、处理器
  随后照跑。两种顺序都有真 `QAction` 用例钉住：处理器在前（真实窗口的顺序）
  是 `test_a_real_action_runs_once_in_the_order_of_the_widget`，接管槽在前是
  `test_a_real_action_runs_its_upstream_handler_exactly_once` 与
  `test_a_real_menu_click_runs_the_handler_exactly_once`。
- **退出即回编辑态**：`_exit_mode(use_action=True)` 先 `_disconnect_draw_actions()`
  （把 11 个 `create_*` 动作的 `triggered` 连接原样还回去）再清状态（拖框/源点/覆盖层/
  橡皮筋/工作数组），`_mode_switched` 为真时恢复编辑态：`use_action=True`（按钮、
  Esc 等工具自己发起的退出）优先 `actions.edit_mode.trigger()`，该动作缺失或
  **被禁用**（触发禁用的 `QAction` 是静默 no-op，不算已触发）时退到
  `widget.set_edit_mode()`，再退到 `canvas.set_editing(True)`；
  `use_action=False`（接管路径：用户正在激活某个绘制动作）只执行最后那一步
  `canvas.set_editing(True)`，不碰上游的编辑动作，也不碰 `widget.set_edit_mode()`
  ——两者都会再跑一遍上游处理器。**这个参数是刻意保留的**：让路路径若改用
  `use_action=True`，会在用户手势进行中再跑一次上游编辑动作（`set_edit_mode`
  → `toggle_draw_mode(True)`），把画布拉回 EDIT，结果按 R 之后停在 EDIT、矩形
  模式丢失。最后都确认 `canvas.editing()` 为真，否则补一次 `set_editing(True)`。
  退出幂等：重复调用只清已经空掉的状态。换图
  （`_adopt_file` → `_container_file`）**不退出模式**：只清本图的源点、拖框与
  工作数组，模式保持开启。
- **快捷键（全部放行，动作自己接管）**：上游任何模式切换都经包装过的
  `Canvas.set_editing`，它先让涂抹模式退出（`use_action=False`：**让路退出不代跑
  上游编辑动作**——簿记（按钮可用态、文本编辑态、自动标注清理）由发起切换的上游
  路径自己完成，本工具只保证画布交还到编辑态），把画布摆回 EDIT，然后执行上游
  自己的切换——数字键 `digit_shortcut_*` 与画笔、魔棒都走这条。字母快捷键同样
  有效：11 个 `create_*` 动作没有被置灰，Qt 的快捷键系统照常发出 `triggered`，
  由接管槽先退出涂抹模式再执行原动作（按 R 直接进矩形模式）。事件过滤器只保留
  `Ctrl+Z`（`ShortcutOverride`）与 `Esc`/`Ctrl+Z`（`KeyPress`）两条，其余
  `return False`——**不再比对 `action.shortcut()` 吃键**：那会把已经可用的快捷键
  再废一次。`Ctrl+Z` 与 `Esc` 的优先级不变。
- **让路退出为何 `use_action=False`（真实 `QAction` 探针）**：让路那次若改用
  `use_action=True`，会多跑一次上游编辑动作（`set_edit_mode()`，即
  `clear_auto_labeling_marks()` 与 `set_text_editing(True)` 各多一次），一次
  用户手势两个副作用。带选中形状切走再回来时，选中在两条路径下都由上游
  `Canvas.set_editing(False)` 自己的 `deselect_shape()` 丢掉，与该标志无关：
  `False` 挡掉的是重复的上游簿记，不是选中状态。
- **模式互斥（进入侧）**：涂抹模式与任何画布绘制/编辑模式不共存。上游每次
  `Canvas.set_editing`（九个绘制动作、数字键、画笔多边形、魔棒、编辑对象、
  画笔编辑，以及自动标注与画笔进入时画布自己的调用）都先退出涂抹模式——按钮
  回弹、覆盖层与橡皮筋隐藏——再执行原实现；反过来，画布处于 create
  模式（`drawing()` 为真）时点涂抹工具，只要**能安全切回**编辑模式就先触发上游
  编辑动作（`actions.edit_mode.trigger()`）自动切回，然后直接进入涂抹模式：不提示、
  也不需要用户多点一次「编辑对象」。只有**不安全**时才拒绝并提示「请先退出绘制模式，
  再使用涂抹工具」；不安全 = 正在画一个还没收尾的图形（`canvas.current` 非 None）、
  处于自动标注会话（`canvas.is_auto_labeling` 为真）、拿不到上游编辑动作或它被
  禁用、或触发之后画布仍在绘制模式（兜底，防上游行为变化）。走编辑动作而不是直接
  赋 `canvas.mode`：它经 `set_edit_mode → toggle_draw_mode(True) →
  canvas.set_editing(True)` 更新动作与工具栏簿记，而此时涂抹模式尚未进入，包装过的
  `set_editing` 是 no-op。
  `Canvas.mode_changed` 不能承担这件事：它只是设置里「自动切回编辑对象」的信号，
  而 `set_editing` 改了 `mode` 却什么都不发，故工具改从 `set_editing` 退出。
- 事件过滤器只在涂抹模式时消费事件，其余一律放行；鼠标手势三条：左键按下
  **无论落在图像内还是图像外都消费**（图像外 `_to_image` 返回 `None`、不开始框选，
  只在状态栏提示「请从图像内部开始框选」）——画布已处于 CREATE，放过去上游就会
  从图像外起手画出形状；右键按下取源点并消费；左右键双击（`MouseButtonDblClick`）
  同样消费，否则上游 `mouseDoubleClickEvent` 会在 CREATE 下把没收尾的图形收尾；
  其余按键（中键等）不碰。

### 测试

`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -p no:cacheprovider tests/custom/smudge_tool -v`
（需 PyQt6 + numpy + OpenCV；本工作区用仓库里的 `.venv`，全套 200 个用例：
`test_st_operations.py` 29（本轮 +1：源窗口默认 3×，几何两条显式传 `factor=1`）+
`test_st_texture_fill.py` 64（本轮 +2：渐变与颗粒材质两条「1× 窗口有接缝、3× 窗口
接缝消失、最外圈均值 = 材质真实值且远离缺陷色 20」的统计 / 边界权重对未写像素恒等、
对已写像素接管 / 羽化宽度区间表 / 补集关系与形状 dtype / 贴角框四边都变化 /
uint8·uint16 × 1·3·4 通道 / `edge_ramp=0` 即旧基准）+ 
`test_st_filter.py` 54（本轮 1 条既有用例改写：小框走匹配不再走对齐贴片；其余
源点在框内零痕迹、Ctrl+Z 撤的是上一步正常填充、源点正好在右·下边界上不被拦、
源点在框外但窗口与框相交照常执行都没动）+
`test_st_jpeg_metadata.py` 22（含 TIFF 逐字节 + Orientation 5~8 与 MPO）+
`test_st_draw_mode.py` 31（进入接管 / 按键与按钮切走 / 不递归 / 连接成对 /
退出回编辑态与三级 fallback（含禁用动作退到 widget 回退）/ 图像外按下不画形状 /
双击被吞 / 菜单条目经 `triggered` 接管、真菜单点击一次执行 / 编辑条目一次执行 /
接管不残留 `_handing_over` 标志、下次退出仍弹栈 / 让路退出不代跑上游编辑动作 /
真实 QAction 上下游处理器恰好执行一次：工具栏、快捷键、菜单、编辑动作，两种
槽位顺序各钉一遍，退出后真实动作上只剩上游的槽）。
本文件此前记的 `test_st_filter.py` 49 与全套 169 是笔误，这里按实测重记）。

### 已知坑

- 所有软挂载都在实例上，不在类上：上游同步后必须逐条核对，contract.json 的
  `soft_mounts` 是这份清单的唯一事实源。
- 备份目录永不清理，长期使用会累积原图副本（有意为之：撤销与追溯优先）。
- **源窗口放大后，小框不再 1:1 盖源点纹理**：ROI 短边小于一个纹理块时，旧路径是
  从同尺寸源窗口取对齐贴片；窗口放到 3× 之后块周围有了已知边距，改走正常匹配。
  代价是「小框 = 把源点处的同尺寸纹理盖过来」这条承诺只在图像小到装不下
  「块 + 边距」时仍然成立。要恢复旧行为，把调用处的
  `operations.SOURCE_WINDOW_FACTOR` 传 1。
- **单调渐变的大图仍有接缝（本轮自报的残留）**：材质本身没有同灰阶延续时（单调
  渐变），源点离框较远的大图仍可能在框边出现接缝——正常匹配也会选中另一灰阶的
  贴片。根因是端口 `gain=False`：它不做增益/偏置补偿，贴片照抄源像素的灰度，
  所选窗口又以源点为中心、只有框的 3 倍，够不到远处同灰阶的落点。实测（400×300
  图、框 50×40）：源点距框 60px 跳变 14.55、150px 跳变 82.50，高于本轮测试自
  立的 ≤10 / 材质 + 8 门槛；同构造成颗粒材质 9.4~10.2 达标。缓解办法是把源点选
  得离框更近。框最外圈不残留缺陷这一条不受影响：任何场景都不残留（实测
  89.9~98.9，真值 96.65）。
- **外边界权重对「第一次写入」的圈像素是恒等变换**：`port` 对未写过的像素本来就是
  1，`port + (1 - port) * feather` 因此还是 1，缺陷不会残留在圈上；接缝的消除靠
  源窗口放大，羽化只决定重叠带上谁说了算。旧版把权重乘 `(1 - feather)` 会保留被
  替换的像素，已被本轮修正（回归：圈均值必须接近材质真实值，不得接近缺陷色）。
- **`feather_alpha(..., ramp=RAMP)` 与 `fill_roi(..., ramp=RAMP)` 的默认值在定义期
  绑定**：运行时改 `texture_fill.RAMP` 对已经定义好的默认参数无效（本轮有意不动，
  要换块间羽化宽度必须重载模块或显式传参）。
- 细长碎块（ROI 某边减去 12 后剩 1~5 像素，例如 29x29 的 5 像素条带、40x30 的
  4 像素条带）仍走 `MIN_SIDE=6` 的跳过分支，那条带会保留缺陷像素；对齐贴片机制
  本可覆盖它，但会改变 40x30 这类「正常尺寸」ROI 的结果，属独立决策。
- 按钮图标名是 `brush`，取自带 icon 的生成资源 `anylabeling/resources/resources.py`；
  换图标要同时改这里的名字。
- 上游 `Canvas.offset_to_center` 等几何方法改名时会静默失效（运行时才炸），
  靠 contract.json 的 upstream 清单在同步时兜住。
- 覆盖层标记**不能再用 `canvas.geometry().topLeft()` 做父坐标补偿**：那只在覆盖层
  自己 `pos()==(0,0)` 时成立；滚动区布局下 `overlay.geometry()==canvas.geometry()`，
  画布滚动后 `geometry().topLeft()` 为负，会多减一次，标记平移 `-canvas.pos()`。
- 实例级包装（`canvas.mouseMoveEvent = ...`）依赖 PyQt 让虚函数按实例属性派发，
  且必须在首次真正派发事件前安装；`label_widget.py` 的挂载点满足这一点，若上游
  改成在 C++ 侧转发或缓存绑定，包装会静默失效。
- 模式互斥靠包装 `Canvas.set_editing`：`Canvas.mode` 目前只在 `__init__` 与
  `set_editing` 里赋值；上游若换入口，包装静默失效，涂抹模式会再度赖着不走。
- 进入侧依赖上游 `LabelingWidget.actions.edit_mode` 存在且可用：缺失、被禁用或
  改名时退化为「拒绝并提示」，即 create 模式下再也进不去涂抹模式（安全失败）。
  被接管的 11 个 `create_*` 动作名取不到时逐个跳过（`getattr`），不报错，只是少
  接管一个按钮。这 11 个名字是 `LabelingWidget.__init__` 里 `action(...)` 造的
  局部动作、不是类成员：`self.actions.create_mode` 的 AST 值是 Attribute 而不是
  Name，`_class_member_ok` 找不到它们（已用自检脚本的函数逐个核实），故只在
  `contract.json` 的 `upstream` 里以 `LabelingWidget.actions` 与 `set_edit_mode`
  登记，11 个动作名本身不进 AST 清单。`edit_mode` 不进接管名单：它只作退出
  回编辑态（`actions.edit_mode.trigger()`，见上）与 create 模式下点涂抹按钮时的
  进入侧让路用；`edit_brush_mode` 工具从不读它，它的让路走上游
  `toggle_brush_mode → toggle_draw_mode(True)`。
- **菜单条目与工具栏共享同一 `QAction`，接管只靠 `triggered`**：上游一旦改成
  绕过 `QAction.trigger()` 直接切模式，或在菜单里放动作副本而不是动作本体，
  被接管的那一层就静默失效——模式仍由包装过的 `Canvas.set_editing` 让路退出
  （画布切换的兜底还在），但「先退出涂抹再跑原动作、一次手势一次副作用」的
  保证就只剩这条兜底；上游若连 `set_editing` 也绕开（直接改 `Canvas.mode`），
  涂抹模式就会赖在画布上。同步上游时按 `Canvas.set_editing` 的调用点清单核对
  （**需要真机验证**）。
- **为什么不用 `setEnabled(False)` 置灰**：Qt 把「动作被禁用」和「动作的快捷键」
  绑在一起——禁用 `QAction` 会连带停掉它的 `shortcut()`，实测（真实 `QAction` +
  画布事件过滤器，见本轮探针）按 R 时 `ShortcutOverride` 被过滤器接受、动作又被
  禁用，`triggered` 永远不发，按键根本到不了 `toggle_draw_mode`，直接违背「按
  矩形/多边形/魔棒的快捷键要能切走」这条需求。所以改用「连接 `triggered` 接管」：
  动作可用、快捷键有效，模式由接管槽先退出。**推论**：以后再想「临时停用某个上游
  动作」时，不要用 `setEnabled(False)`，否则会顺手废掉它的快捷键。
- 接管是连接在动作的 `triggered` 信号上的，不是包装上游方法，因此**不依赖**
  `LabelingWidget.toggle_draw_mode` 这个名字或它的方法体（`_draw_connections` 里
  存的是 `(signal, slot)`，退出时按 signal `disconnect(slot)` 精确断开，不会顺手
  断掉上游自己的槽）。**但槽位顺序会影响谁先跑**：真实窗口在构造函数里连好上游
  处理器、之后才 `install_smudge_tool(self)`，所以接管槽排在最后、上游处理器先跑
  （它经包装过的 `set_editing` 让涂抹模式退出）；接管槽在前（该动作的处理器在
  安装后才连上）时则接管槽先退出、上游处理器随后照跑。两种顺序下上游处理器都
  恰好执行一次，这正是「退出后不再 `action.trigger()`」要保证的（真实 `QAction`
  探针把两种顺序各测一遍）。上游若改用
  `QAction.setShortcutContext` 之外的派发路径（例如自己在 `Canvas` 里处理按键），
  接管仍然生效，但只覆盖动作本身被触发的那条路。

## rename_tool

### 职责

Tool 菜单里的「重命名」：按标注主分类把一份扁平数据集里的图片与同名 json 批量
改名，并顺手清掉没有对应图像文件的孤立 json。执行分三步、顺序固定：**先备份、
再永久删除无图 json、最后直接在源目录里改名**。备份写到数据集同级目录
（`<源目录名>_backup.zip`，重名自动 `_2`、`_3`…），内容是执行前的完整快照
（每个顶层文件用当前名字、当前字节，含无图 json）；备份写盘并关闭后才开始删改，
因此删掉的 json 与改过的文件都有还原依据。无图 json 只删「同 stem 没有任何其它
非 json 顶层项」的那部分（保守判定：`.tif`/`.gif`/`.heic` 等 rename 不认识
的图片、`.txt` 边车、同名子目录都算保护），删除是**永久删除**（`os.remove`，
不进回收站），恢复方式是从本次备份 zip 按原名取回。源目录里只改需要改名的图片与
json，json 的 `imagePath` 同步改到新图片名；已经符合规范的文件、受保护的无图
json、`classes.txt` 等其它文件原样不动。源目录可以从文件对话框选择，也可以直接
拖进窗口；界面上没有备份名输入框、没有输出目录选择控件，也没有预览步骤，点一次
「备份并重命名」就串起扫描、阻塞检查、备份、删除无图 json 与原地改名。结果是
**只读文本显示器**：选择或拖入目录即解析、逐行打印汇总 / 忽略数 / 待删除的无图
json 名单 / 阻塞明细或待改名映射，有阻塞就禁用主按钮（不弹窗）；没有待改名项时
按钮同样禁用，不产生空备份、也不会删除任何 json。写阶段实时打印被改名的文件，
结束时给备份路径、删除数量与跳过明细、改名数量与四桶汇总；**成功后不再重读
json**：用本次结果的旧标签与目标名直接重建计划
（`rename_core.result_plan`，不碰显示器），`check_entry_names` 只列一次目录做
新鲜度守卫，所以第二次点击会因「没有需要改名的文件」被禁用。**失败才真正重扫**
（`plan_directory` 带进度条 + `processEvents`，窗口保持响应），因为回滚可能只
成功了一半。大目录的末尾卡顿由此消除：旧实现成功后会把刚写过的 json 全部再读一遍
（首读还要过杀软扫描），二千对文件可卡 20 秒以上。

界面上另有一个可选的**后缀输入框**：填了后缀，没有后缀块的图片/json 目标名追加
`_<后缀>_<YYYYMMDDHHMM>sf`，时间是**点击「备份并重命名」那一分钟的本地时间**
（预览先显示解析时的分钟，点击时重算并重绘）；即使原名已符合
`<主分类>_<序号>` 也照样加块；已经带 `_<后缀>_<时间>sf` 块的文件（含旧版
8 位日期块）保留该块不变，只重算前面的 `<主分类>_<序号>`。勾选旁边的
**「强制后缀修改」复选框**时改为强制模式：所有文件都用输入的后缀与点击分钟重写
块（输入为空则去掉后缀块），不再保留已有后缀与时间。
后缀含下划线、非法文件名字符或两个连续点时，显示器打印「后缀不可用」并禁用主按钮。
大目录的首次解析、改后缀与收尾都有针对性的响应性处理：标签并行读取、显示器
一次性写入、成功路径不重读 json、暂存阶段分段泵事件。

### 代码与体量

`anylabeling/custom/rename_tool/`（4 个文件 2818 行：`rename_core.py`
规则、备份、清理与原地改名 1458 行、`dialog.py` Qt 层 1250 行、`launcher.py`
惰性启动 33 行、`__init__.py` 导出 77 行）；测试 `tests/custom/rename_tool/`
（11 个文件 4821 行、403 个用例）。

### 入口符号

`anylabeling.custom.rename_tool.install_rename_tool`（幂等，挂 Tool 菜单）、
`anylabeling.custom.rename_tool.launch_rename_tool`（惰性启动、复用实例）、
`anylabeling.custom.rename_tool.rename_core.plan_directory`（只读扫描出计划）、
`rename_core.write_backup`（原样备份 zip）、
`rename_core.delete_orphan_jsons`（按保守候选永久删除无图 json，逐项复核）、
`rename_core.resolve_targets`（按主分类/后缀/分钟时间算目标名；后缀非法抛
`RenameError`）、
`rename_core.normalize_suffix` / `split_suffixed_stem` / `now_stamp`
（后缀校验、后缀块反解（8/12 位）与当前分钟）、
`rename_core.result_plan`（成功后用旧标签与本次目标名重建计划，不重读 json）、
`rename_core.apply_renames`（目录内直接改名）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.rename_tool import install_rename_tool`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`）：`install_rename_tool(self)`
- 软挂载：`widget._rename_tool_dialog`（自研属性）由 `launch_rename_tool`
  持有，窗口销毁时清空，因此反复点菜单只复用同一个窗口。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | Tool 菜单动作的挂载点；`menus` 或 `menus.tool` 缺失时安静返回 None |
| `anylabeling.views.labeling.utils.qt.new_action` | direct | 菜单动作工厂，与其它自定义菜单项一致 |
| `anylabeling.views.labeling.utils.qt.new_icon` | transitive | 由 `new_action(icon="convert")` 间接调用 |

### 行为级契约（不可机器校验）

- **R1 扫描与配对（不递归）**：只读源目录顶层（`os.listdir`）。图片扩展名
  `IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")`，大小写不敏感；
  `<stem><ext>` 与 `<stem>.json` 按 stem 精确同名配对（stem 区分
  大小写）；目录项按自然排序（`1.jpg` < `2.jpg` < `10.jpg`）。
  标签读取由 `plan_directory(..., workers=N)` 用 `SCAN_WORKERS = 8` 的
  线程池并行读取（首次读每个 json 都要过杀软扫描，并行可快一个数量级），
  但结果仍在**主线程按自然顺序**消费、`plan.items` 顺序不变，进度回调仍是
  主线程、每对一次（`(1,N)…(N,N)` + `Done`）；`workers=1` 是旧行为。
- **R2 主标签与清洗**：`shapes` 里出现次数最多的 label（并列取先出现者）；
  `shapes` 为空或全部没有 label → `background`；标签先做
  `sanitize_label`（连续非法字符 `\/:*?"<>|` 折成单个下划线 →
  折叠连续下划线 → strip 两端的点/下划线/空格 → 空则 `unnamed`），
  **清洗之后再计数比较**。
- **R3 编号**：无后缀时目标 stem = `<label>_<n>`，带后缀时是
  `<label>_<n>_<suffix>_<YYYYMMDDHHMM>sf`。第一遍为「前缀 label 与主分类一致」
  的项占号（不论它有没有后缀块、最终是否改名），其余项按自然排序取该 label
  下最小的空号；`n >= 1` 且是规范十进制（无前导零）。`person_0` /
  `person_01` / `person_1_extra` 都不算符合规范。已带后缀的项前缀 label
  变了（如 a→b）时按新类别取最小空号，后缀块原样保留。
- **R4 符合命名规范**：某项算出的目标名与当前文件名完全相同（图片名与 json 名都
  相同）→ `already`（不改名、占编号）；否则 `rename`。
- **（R5/R6 已移除）**：`_aug` 后缀不再有任何特殊处理——`_aug`
  只是普通 stem 文本，与其它文件一样走 R1–R4。规则编号 R7–R14 保持不变。
- **R7 阻塞条件**（任一存在即不执行：不写备份、不改名、不碰 `.part`；
  blockers 每项一句中文，带文件名）：B1 图片没有同名 json；B3 json 无法解析或顶层
  不是对象；B4 目录内有子目录（只处理顶层文件）；B5 同一 stem 有多张图片或多份 json。
- **R7b 忽略与清理语义**：顶层 `.json`（大小写不敏感）且同 stem 没有图片 →
  **忽略**：不进 `items` / `mirrored` / `entries()` /
  `total_files()`，不参与改名，不阻塞；只进 `plan.ignored`
  （自然排序）。它**仍会进入备份 zip**（备份是整目录快照），并在真正的运行里被
  **永久删除**。`plan.cleanable` 是 `ignored` 的保守子集：该 json 的 stem
  （转小写）在顶层没有任何**非 json** 项（任意扩展名的文件、同名目录都算保护）才
  可删，因此与 `.tif`/`.gif`/`.heic` 等 rename 不识别的图片配对的 json 永不
  误删；`plan.ignored` 可能大于 `plan.cleanable`。显示器对可删项列名字（因为
  是永久删除），备份 zip 里留有原名原字节。`RenamePlan.stats()` 给出
  `{total, images, json, ignored, other}`，满足
  images+json+ignored+other==total 与 total-ignored==total_files()；四个桶按**目录
  清单**归类（图片 / 有图的 json / 无图的 json=ignored / 其余），因此同 stem 出现
  大小写变体 json（B5）时也没有文件落空；目录读不了时全 0（不抛异常）。
- **R8 目标名校验**：目标名非空、不含斜杠、不含 `..`、非绝对路径；每个源
  文件名在计划里恰好出现一次（`check_entry_names` 会重新列一遍源目录顶层
  文件，漏镜像、重复计入、幽灵文件、忽略集合与计划重叠都算问题；
  `plan.ignored` 是完整性守卫的唯一例外，既不被要求镜像、也不允许出现在
  计划里）；任何改名目标名不得等于任何「保持原名」文件的名字（already 项 /
  `target_stem` 为空的未解析项 / mirrored 三类），否则阻塞。
  `entry_name_ok` 拒绝任何含连续两个点的名字（`v1..2.txt` 即
  非法），比「不含 `../`」更严；`execute()` 会把
  `check_entry_names` 的结果并入阻塞项，非法目标名在解析阶段就阻塞
  （按钮禁用），而不是等到备份或改名才失败。
- **R9 备份 zip**：`write_backup(plan, zip_path)` 把源目录**每个顶层文件**
  按当前名字、当前字节写进一个 zip（含 ignored json、`classes.txt`、隐藏
  文件、任意二进制文件）。先写 `<最终名>.part`，成功后
  `os.replace` 到最终名；最终名执行时由 `<源目录名>_backup.zip`
  派生、已存在则取 `_2`、`_3`…（界面没有文件名输入框）；自身
  把关：`plan.blocked()`、目标名问题、最终名已存在、`.part` 已
  存在、zip 落在源目录内，全部 `raise RenameError`。返回 dict 含
  `backup_path` / `files`（顶层文件数）/ `entries` /
  `ignored` / `mirrored`。`progress(done, total, name)`
  **每个文件回调一次**（不节流），终止回调 `progress(total, total, "Done")`。
  失败时**不删除** `.part`，异常信息里带上它的完整路径；图片条目
  `ZIP_STORED`，其余 `ZIP_DEFLATED`，`allowZip64=True`，
  不写目录条目。
- **R10 惰性单实例 + 主线程**：`launch_rename_tool(parent)` 内延迟 import
  对话框，复用 `parent._rename_tool_dialog`；只读的标签文件由
  `SCAN_WORKERS = 8` 线程池并行读取，计划构建与进度回调仍在主线程且顺序
  不变；备份与改名在主线程完成，`QCoreApplication.processEvents()` 驱动
  进度、期间 `dialog.setEnabled(False)`，**不引入会改文件的线程、不提供
  取消**（取消备份会留下 `.part`，取消改名会留下半完成目录）。
- **R11 交互（只读显示器 + 选择即解析 + 一键备份并重命名）**：
  `setAcceptDrops(True)`；`dragEnterEvent` /
  `dragMoveEvent` 走同一辅助方法，只在拖入项里有文件夹时接受；
  `dropEvent` 取第一个文件夹（`os.path.abspath` 归一化），非
  文件夹项与多余文件夹在状态栏提示「已忽略: 名字（仅支持文件夹 / 仅取第一个文件
  夹）」，没有文件夹时提示「仅支持文件夹」；拖拽只设定目录、绝不自动执行。界面 =
  源目录一行 + **后缀一行**（`QLineEdit` objectName `suffix_edit` +
  `QCheckBox`「强制后缀修改」objectName `force_suffix`）+ 只读提示行
  （「先备份到数据集同级目录：`<源目录名>_backup.zip`
  （重名自动加 `_2`、`_3`…），随后在源目录内直接重命名，并删除没有对应图像
  文件的 json（备份 zip 可恢复）」）+
  按钮行 + **只读显示器** `QPlainTextEdit`（objectName
  `rename_log`、等宽、NoWrap、上限 `DISPLAY_MAX_BLOCKS = 5000`）+
  进度条 + 状态栏一行；**没有表格 / 统计标签 / 阻塞标签 /
  `QProgressDialog`**，也没有输出目录控件（`output_button` /
  `output_label` / `pick_output_dir` / `set_output_dir` /
  `output_dir`）、预览按钮、备份名控件与二次确认。
  `pick_source_dir()` 与 `dropEvent()` 同走
  `set_source_dir(path)` = 清显示器 → 记源 → 立即
  `parse_source()`（主线程同步跑，进度条 + `processEvents`，
  `setEnabled(False)` 防重入、finally 恢复），解析完即刷新按钮。主按钮
  「备份并重命名」（objectName `primary`）仅在**五条件**同时满足时启用：
  源目录非空、`export_dir(源)` 非空、`self._plan is not None and not
  self._plan.blocked()`、`self._plan.valid_items()` 非空（没有待改名
  项就不执行）、不在忙碌中；`_refresh_actions()` 是唯一出口。显示器逐行
  输出（行顺序固定、不折叠、不列 ignored 名字；一次 `setPlainText` 写入并把
  可见行截到最近 `DISPLAY_MAX_BLOCKS` 行，`self._lines` 仍保留全量，大目录
  解析/改后缀不会逐行 append 卡顿）：①汇总行「共 N 个文件：图片 i、
  成对 json j、其他 o、忽略 k（原样镜像 m）」；②忽略行（只数量）；③阻塞时「发现
  N 处阻塞，不能重命名，未写入任何文件（含 .part）：」+ B1 明细「图片缺少同名
  json（N 张）：」与每行一个文件名 + 「其他问题：」与每行一条；④无阻塞时「待改名
  N 个：」与每行一个 `a.jpg -> person_1.jpg`（N==0 打印「没有需要改名的
  文件（不备份、不修改源目录）」；目录为空打印「目录为空：没有可重命名的文件」），
  然后仅当 `valid_items()` 非空且 `cleanable` 非空时追加「待删除 N 个无图
  json（备份 zip 中留有存档，可恢复）：」+ 每行一个文件名（阻塞目录 / 无可改名
  项不打印，因为不会执行也不会删除）；⑤解析失败打印「无法解析目录：<RenameError
  文案>」（按钮禁用）。**阻塞不弹窗**：靠显示器首行 + 状态栏 + 禁用按钮提示。点击后：校验源目录（缺失则告警）；派生备份
  目录 `os.path.dirname(os.path.normpath(os.path.abspath(源)))`，派生不出
  上级（根目录 / 上级规范化后等于源目录）则告警「源目录没有上级目录，无法备份」并
  中止；再校验 `self._plan` 存在且未阻塞（防御性），没有
  `valid_items()` 则告警「没有需要改名的文件，未做任何操作。」并中止；
  然后按 R9 备份、按 R13 删除无图 json、按 R12 改名。写阶段只打印**真正被改名**
  的文件「a.jpg -> person_1.jpg    12/45」（i/N = 第 i 个改名文件 / 待改名文件
  总数，未改名者不打印，进度条也**只随改名的文件前进**、不因未改名条目回跳）；
  删除阶段只更新进度条与状态栏（不逐条打印）。结束打印「已备份：<zip 绝对路径>」、
  （有可删项时）「已删除 N 个无图 json（备份 zip 中留有存档，可恢复）」与（有跳过
  时）「跳过 D 个无图 json：名字（原因）…」、「已重命名：N 个文件（源目录内直接
  改名）」、「已清除 N 个文件的只读属性：名字…」（只在本次真的清过位时打印）与
  「共 N 个文件：改名 X、保持原名 Y、原样镜像 Z、忽略 K」，四个桶互斥且
  加起来就是顶层文件总数（忽略桶按执行前的计划口径，删除行单独报告动作）；状态栏
  同步备份路径；成功弹窗给备份路径 + 改名数量（有删除时再加删除数量）。失败**不
  追加成功行**，追加「重命名失败：<原因>」与（有则）「半成品已保留：<path>.part」；
  若删除已经发生，追加「已删除 N 个无图 json（可从备份 zip 恢复）」；若备份已经写
  成，再追加「已备份：<zip>（可从该 zip 恢复源目录）」；状态栏同步，**备份 / 删除 /
  改名失败弹窗保留**（裁决 1 只针对阻塞）。跑完**显示器不动**、只刷新
  `self._plan`：成功路径用 `rename_core.result_plan(plan, 结果)` 复用旧标签与
  本次目标名重建计划（**不重读 json**，这是大目录末尾不卡的关键），再由
  `check_entry_names` 重列一次目录兜住运行期间的外部变化；失败路径才调用
  `plan_directory(directory, progress=self._scan_progress)` 真重扫（窗口仍禁用、
  进度条 + `processEvents` 保持响应）。
- **R12 目录内直接改名**：`apply_renames(plan, progress=None)` 只处理
  `valid_items()`：图片与 json 都改成目标名，json 的 `imagePath`
  重写成新图片名（保留原有目录前缀），其余字段与字节尽量保持不变；already 项、
  mirrored 文件、ignored json 完全不动。实现是**两阶段暂存**：先把每个要改名的源
  文件改到 `.xal-rename-<n><ext>` 私有暂存名，再把图片改成目标名，再改
  json 内容并改成目标名，因此「目标名等于另一项的源名」（交换 / 环）也不会互相
  覆盖；目标已存在时 `raise RenameError` 拒绝覆盖。写 json 前先清掉只读保护
  （Windows 只读属性 / POSIX 缺 owner 写位）：只读文件能改名，但
  `open(..., "wb")` 会 `PermissionError`（errno 13），所以先清位再写、**不还原**，
  被清的目标名进返回 dict 的 `read_only_cleared`。任一步失败会尝试
  **尽力回滚**（逆序移回、写回 json 原始字节），错误信息带「已回滚」或「回滚不
  完整：…」，有清过位时再接一句「已清除只读属性：N 个文件（…）」；备份 zip
  是最终兜底。`check_entry_names` 在动任何文件前再跑
  一次，目录在解析后新增/删除文件会被拒绝。`progress(done, total, source,
  target)` 每个改名文件回调一次，终止回调
  `progress(total, total, "Done", "")`；没有待改名项时不回调。暂存阶段另有
  `stage_progress(done, total)`：开始时一次、每 `_STAGE_PROGRESS_EVERY = 64`
  个暂存文件一次、结束时一次（dialog 用它推进度条 + `processEvents`，避免
  整段暂存没有一个消息泵导致窗口「未响应」）。返回 dict
  含 `renamed`（改名的文件数）/ `renamed_items` /
  `kept`（保持原名的图片+json 数，不含 mirrored）/ `mirrored` /
  `ignored` / `moves` / `read_only_cleared`（本次清掉只读属性的 json 目标名
  列表）。注意：`apply_renames` 本身仍不碰 ignored json；
  无图 json 的删除由 dialog 在它之前调用 R13，`ignored` 计数仍是执行前计划的
  `len(plan.ignored)`。
- **R13 无图 json 自动清理**：真正的运行（主按钮可点）顺序固定为备份 → 删除无图
  json → 改名。`delete_orphan_jsons(plan)` 只处理 `plan.cleanable`，在最新
  目录清单上逐项复核：名字必须是合法顶层名、文件仍存在、是普通文件、非符号链接、
  仍无同 stem 其它非 json 顶层项；不合格按原因（非法文件名 / 文件已不存在 / 不是
  普通文件 / 符号链接 / 已有同 stem 的其他文件）进 `skipped` 并继续其它文件；
  `os.remove` 失败的单个文件同样进 `skipped`（删除失败：…），绝不影响改名。
  `plan.blocked()`、目录读不了抛 `RenameError`；没有可删项返回
  `{deleted:0, deleted_names:[], skipped:[]}`。`progress(done,total,name)`
  每个候选一次 + 终止 `progress(total,total,"Done")`。删除是**永久删除**，不进
  dsh-trash；恢复途径是本次运行先写好的备份 zip（名字、字节都在）。阻塞目录与没有
  待改名项的目录不执行运行，因此也不删除。删除先于改名执行：若某无图 json 恰好
  占用了改名的目标名，删除后改名不再撞名；改名目标与**受保护**的无图 json 同名时
  仍按 R12 拒绝覆盖。
- **R14 后缀标识**（`sf` = suffix）：后缀输入框可选；非空时，**没有后缀块**的
  图片/json 目标名追加 `_<后缀>_<YYYYMMDDHHMM>sf`，时间取**按下主按钮那一刻**
  的本地分钟（`now_stamp()`；预览先显示解析时的分钟，`execute()` 再用点击
  分钟重算并重绘）；即使原名已符合 `<label>_<n>` 也照样加块（只保留原
  序号，如 `person_5` → `person_5_春勤_202611291827sf`），`a0_zangwu1`
  这种名字先按 R3 规范化为 `a0_zangwu_1` 再加块。已经带块的项**永不改后缀与
  时间**：输入别的后缀、甚至清空后缀，`_<后缀>_<时间>sf` 都原样保留，只重算
  前缀 `<label>_<n>`（label 不变且序号不重复时即 already）；类别变化时按新
  类别最小空号改名、块保留。旧版生成的 **8 位日期块**仍被识别并按同样规则
  原样保留（不迁移、不改写）。后缀校验：`_`、`\ / : * ? " < > |`、`..`
  一律拒绝（会破坏反解或让目标名非法），显示器打印
  「后缀不可用：<原因>（修正后才能重命名）」、主按钮禁用、`execute()`
  防御性拒绝，目录零改动。反解规则：stem 末尾必须是
  `_<suffix>_<8 或 12 位数字>sf`（12 位 = 新分钟时间，8 位 = 旧日期），
  suffix token 不含 `_`，base 用与 `COMPLIANT` 相同的贪心 label 规则匹配
  `^.+_[1-9][0-9]*$`；不满足（外部工具写入的含 `_` 后缀、位数不对、base
  无序号）就按普通 stem 处理。空后缀 = 完全旧的命名与 already 行为；后缀
  输入不持久化。勾选「强制后缀修改」复选框（objectName `force_suffix`）后切换
  为**强制模式**：**所有**项都用输入后缀与点击分钟重写块（输入为空则去掉块），
  不再保留已有后缀/时间；预览行显示「强制后缀：…」或「强制清除后缀：…」。
  强制模式下同一分钟重复点是 already，跨分钟再点会把整个目录再改名一次。
  输入框 `textChanged` 与复选框 `toggled` 都只启动 150ms 单次定时器
  （`SUFFIX_DEBOUNCE_MS`），停止操作后才重算/重绘；`execute()` 先
  `flush_suffix()` 强制应用，所以点按钮前刚输入的后缀/勾选不会丢；
  `_clear_display()` 会停掉定时器。
- **例子**（`tests/custom/rename_tool/test_rt_plan.py` 逐条断言，与旧版
  一致）：
  - E1 `a.jpg`+`a.json`(person) → `person_1.jpg` / `person_1.json`（rename）
  - E2 `person_1.jpg`+`person_1.json`(person) → 目标 == 当前 → already，占位 1
  - E3 E2 + `IMG_2.jpg`(person) → `IMG_2` → `person_2`
  - E4 `person_2.jpg`(already 占 2) + `a.jpg`(person) → `a` → `person_1`
  - E5 幂等：对 E1 执行后的结果目录再跑一遍 → 0 个 rename，全部 already
  - E6 `a` + `a_aug1` + `a_aug2`(person) → `person_1` / `person_2` / `person_3`（3 个 rename）
  - E7 `person_1`(person) + `person_1_aug1`(person) → `person_1` 保持（already，占号 1）、`person_1_aug1` → `person_2`
  - E8 `a`(person) + `a_aug`(person) → `person_1` / `person_2`
  - E9 单独 `a_aug1`(person) → `person_1`（rename，不再「保持原名、不占号」）
  - E9b `a_aug_1`（主标签恰为 `a_aug`）→ 命中通用已符合规则，保持原名
  - E10 同名陷阱：改名目标撞上原样镜像的名字 → 阻塞（见「已知坑」）
  - E11 后缀「春勤」、点击时间 202611291827：`a.jpg`(person) → `person_1_春勤_202611291827sf`
  - E12 后缀「春勤」：`a0_zangwu1`(a0_zangwu) → `a0_zangwu_1_春勤_202611291827sf`
  - E13 后缀「春勤」：`person_5`(person) → `person_5_春勤_202611291827sf`（保留 5，仍 rename）
  - E14 已带新块：`person_1_春勤_202611291827sf`(person) → already；输入「冬勤」或留空也不改块
  - E15 已带旧 8 位日期块 + 类别变化：`a_5_春勤_20200101sf`(dog) → `dog_1_春勤_20200101sf`
  - E16 后缀填 `春_勤` → 后缀不可用、按钮禁用、零写入
  - E17 勾选强制 + 后缀「冬勤」：`person_1_春勤_20251231sf`(person) → `person_1_冬勤_202611291827sf`
  - E18 勾选强制 + 空后缀：`person_1_春勤_202611291827sf`(person) → `person_1`

### 测试

`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -p no:cacheprovider tests/custom/rename_tool -v`
（用仓库根下的 .venv/bin/python 跑；需 PyQt6；本工作区收集 403 个用例：401 通过，
2 条在大小写不敏感文件系统（Windows）上环境性失败——`test_rt_blockers.py::`
`TestB5StemCollision::test_two_json` 与 `test_rt_plan.py::TestPlanStats::`
`test_case_variant_json_without_image_stays_classified`，改动前基线同样失败）。
无图 json 清理的用例在 `test_rt_cleanup.py`（计划候选、逐项复核、跳过原因、
删除先于改名、备份可恢复、对话框结果行）；后缀的用例在 `test_rt_suffix.py`
（校验/反解/编号共享/已带块保留/类别变化/二次运行幂等）与
`test_rt_dialog.py::TestSuffix`（输入框、实时预览、非法后缀禁用、执行落盘）。

### 已知坑

- 备份是**执行前的快照**：要还原就把 zip 解压覆盖回源目录；源目录跑完就是新名字，
  被删的无图 json 也在这个 zip 里（按原名取回）。第二次跑应该全是「符合规范」，
  按钮禁用、不会产生第二个备份。
- 空目录、或没有任何待改名项的目录不写任何文件、也不删任何无图 json：按钮禁用
  （旧版会导出 0 条目 / 全镜像 zip，现已取消，避免无意义的空备份）。
- 缺 json、坏 json、子目录、同 stem 多文件都会**整体阻塞**，一项都不改；显示器给出
  原因（全部列出，界面上限 5000 行），主按钮禁用、状态栏同步提示，数据集同级目录里
  不会出现任何文件，包括 `.part`。**只有 json 没有图片不再阻塞**：rename 规则
  忽略它，只报数量；真正运行时它会在备份写成之后被永久删除（备份 zip 可恢复），
  与 `.tif`/`.gif`/`.heic` 等 rename 不识别的图片配对的 json 受保护、不删。
- `_aug` 名字是普通名字：不再跟随父项、也不再保留「孤儿保持原名」的口子；
  单独一个 `a_aug1`(person) 照样改名成 `person_1`。
- 失败出口（扫描 / 备份 / 删除 / 改名四条分支）都在显示器里追加失败原因、不追加
  成功行，已经打印的写进度行保留；备份失败同时回退按钮（`_refresh_actions()`）并
  弹窗，状态栏同步。删除先于改名：若删除已经发生、改名才失败，失败信息会追加
  「已删除 N 个无图 json（可从备份 zip 恢复）」。改名失败的**回滚是尽力而为**：
  正常 IO 失败会逆序移回并写回 json 原始字节（错误信息带「已回滚」）；进程被强杀
  或回滚自身也失败时，目录里可能残留 `.xal-rename-<n><ext>` 暂存文件或半完成改名
  （错误信息带「回滚不完整：…」），用备份 zip 还原即可。备份/改名本身不删文件；
  无图 json 清理是唯一会删的动作，且只删备份里已有存档的项；暂存文件要用户确认后
  自行处理。
- 显示器开了 `setMaximumBlockCount(5000)`：Qt 到上限会丢行，
  `toPlainText()` 可能返回空串，读回一律用自有的 `plain_text()` /
  `log_lines()`（那一份不受上限影响）。
- 失败留下的 `.part` 要自行处理：工具不会自动清理它，下一次执行会被
  「临时文件已存在」挡下来，需要人工确认后处理。
- 清理候选是 `ignored` 的保守子集（`plan.cleanable`）：同 stem 只要有任意
  非 json 顶层项（`.tif`/`.gif`/`.heic` 图片、`.txt` 边车、同名目录）就保护，
  因此显示器「忽略 k」可能大于「待删除 N」；显示器只列真正会删的名单。
- 无图 json 的删除**不可撤销**（不进 dsh-trash）：恢复只能从本次运行的备份 zip
  按原名解压回源目录。删除先于改名，所以无图 json 若占用了改名目标名，删除后改名
  反而能成功；改名目标与受保护的无图 json 同名时仍会撞名失败（与旧版一致）。
- 图片条目 `ZIP_STORED`、其余条目 `ZIP_DEFLATED`：图片本来就
  不压缩，再套一层 deflate 只会变慢；json 文本压得动。
- R8 第 3 条（改名目标不得等于保持原名的文件）分两种来源：
  ① 光看 `plan.mirrored` 在可解析的目录里撞不上——图片形状的名字只有在
  同 stem 已被另一张图片占用（那是 B5，已阻塞）时才会进 mirrored，`.json`
  形状则只可能是 B5 重复，所以扩展名形状互斥；白盒用例（手工往
  `plan.mirrored` 里加撞名）钉的就是这个分支。
  ② `plan.unchanged_names()` 还包含未解析项的当前名字（B1 缺 json / B3
  坏 json 的项没有编号、不进 `reserved`、`target_stem` 为空、按
  原名保留）。真实目录里撞得上：`person_1.jpg` + 坏掉的
  `person_1.json`(B3) + `a.jpg`/`a.json`(person) 时
  `a -> person_1`，与保持原名的 `person_1.jpg` /
  `person_1.json` 同名，于是追加一条撞名 blocker（该目录本来就因 B3
  阻塞，这条只是叠加）；用例 `test_rt_blockers.py::TestCollisionWithKeptName::`
  `test_target_collides_with_kept_name_of_an_unresolved_item`。
  健康目录里撞不上：already 项的编号会进 `reserved`，mirrored 里出现图片
  形状的名字必是 B5，两者都已经先阻塞——所以这条检查现在是纵深防御。
- 只读的标签读取用 8 个线程并行，备份与改名仍在主线程：几千个文件的大目录
  首次解析不再逐文件卡顿，但仍取决于磁盘/杀软速度；备份、删除、暂存与改名都
  分段 `processEvents` 维持响应，不提供取消（取消会留下用户看不见的
  `.part` 或半完成改名）。
- 阻塞不弹窗（裁决 1）：只有显示器首行 + 状态栏 + 禁用按钮；备份 / 改名失败仍然弹窗。
- 后缀时间取**按下按钮那一刻的分钟**：预览显示解析时的分钟，点击时会用点击分钟
  重算并重绘；已带后缀（含旧 8 位日期块）的文件再跑不会改时间。
- 默认后缀是一次写死：已带后缀的文件再跑不会把后缀改成输入框里的新值；要换后缀
  勾选「强制后缀修改」重跑（空后缀 = 去掉块），或手动改名 / 从备份还原。
- 强制后缀模式按**点击分钟**重写：勾选后跨分钟再点会让整个目录再改名一次（时间戳
  更新），同一分钟重复点是 already；这是强制语义，只想给无后缀文件补块时不要勾选。
- 后缀含 `_` 的外部文件不被识别（贪心反解要求 suffix token 不含 `_`），会当
  普通文件重命名；这是有意的取舍，避免 `a_1_2` 这类前缀被拆错。
- 后缀输入框不持久化，重开窗口为空；空输入不会清掉已有后缀块。

## label_filter

### 职责

Tool 菜单里的「标签过滤」：按标签分类过滤文件列表。窗口列出当前目录的**分类**——
目录里 json 出现过的每个标签，外加「背景」（没有任何标注的图片）——勾选的分类就是
文件列表保留的图片；多选分类之间是「或」，分类名与标签精确匹配。

### 代码与体量

`anylabeling/custom/label_filter/`（5 个文件 1368 行：`core.py` 分类规则 305 行、
`installer.py` 挂载点与包装 510 行、`dialog.py` 选择窗口 478 行、`launcher.py`
惰性启动 43 行、`__init__.py` 导出 32 行）；测试 `tests/custom/label_filter/`
（5 个文件 1859 行）。

### 入口符号

`anylabeling.custom.label_filter.install_label_filter`（幂等：挂 Tool 菜单并装包装）、
`anylabeling.custom.label_filter.launch_label_filter`（惰性启动、复用实例）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.label_filter import install_label_filter`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`）：`install_label_filter(self)`
- 软挂载 1：`LabelingWidget.import_image_folder` 由 `LabelFilterController` 做实例级
  包装（安装点在 `anylabeling/custom/label_filter/installer.py`）：上游方法整体照跑，
  包装只在它返回之后删掉不命中的行。
- 软挂载 2：`widget._label_filter_dialog`（自研属性）由 `launch_label_filter` 持有，
  窗口销毁时清空，反复点菜单只复用同一个窗口；复用分支在每次重新显示前调用
  `LabelFilterDialog.rescan()`，因此窗口始终列出当前 `last_open_dir` 的分类与计数，
  首次打开仍只由构造函数扫描一次。
- 行为级的第三条接管：包装体在调用上游前把 `may_continue` 探针临时装在实例上，
  调用一结束立刻还原（`_gate_probe`，见行为级契约与已知坑）。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | Tool 菜单动作的挂载点；`menus` 或 `menus.tool` 缺失时安静返回 None |
| `LabelingWidget.import_image_folder` | wrapped | 唯一的过滤入口：上游重建列表后按选择删行 |
| `LabelingWidget.may_continue` | wrapped | 探针：判定上游这次调用是否真的跑到（取消即回滚） |
| `LabelingWidget.file_list_widget` | direct | 读行文本、删行 |
| `LabelingWidget.fn_to_index` | direct | 删行后重建；上游 `open_next_image` 与右键菜单都按它取行 |
| `LabelingWidget.open_next_image` | direct | 当前图被过滤掉时定位到第一张命中项（仍命中时不调用） |
| `LabelingWidget.filename` | direct | 包装前记录画布当前图，过滤后据此决定保留还是换图 |
| `LabelingWidget.last_open_dir` | direct | 分类扫描的目录来源 |
| `LabelingWidget.output_dir` | direct | 标注目录：json 在它下面，而不是图片旁边 |
| `LabelingWidget.statusBar` | direct | 状态栏提示（重置 / 清除 / 生效张数） |
| `anylabeling.views.labeling.utils.qt.new_action` | direct | 菜单动作工厂，与其它自定义菜单项一致 |
| `anylabeling.views.labeling.utils.qt.scan_all_images` | direct | `core.collect_files` 复用上游目录扫描（递归 + 自然排序），保证与文件列表同序 |

### 行为级契约（不可机器校验）

- **多选 = 或**：勾选的分类取并集，图片的任一标签命中即保留；**分类名精确匹配**
  （不做大小写折叠），因为候选名就是 json 里原样的标签。
- **无标注 = 真实分类「背景」**：json 缺失 / 读不了 / 坏 / 顶层不是对象 / 没有
  shapes、以及 shape 的 label 为空串，都归到同一个「背景」；数据集里本来就有同名标签
  时两者**合并为一行**（计数相加），绝不出现两行同名分类。
- **空勾选确认 = 清除过滤**：一个分类都不勾不是「过滤掉全部」，而是「不启用过滤」，
  文件列表恢复显示全部，用户不会得到一张空列表。
- **确认过滤后画布落在命中图片上**：应用前画布上的那张图若仍在过滤结果里，画布**保持
  不动**（不重新加载、不闪回第一张），文件列表当前行指向它（移动当前行时屏蔽列表
  信号，避免触发上游 `file_selection_changed` 的重新加载）；被过滤掉（或本来没有
  当前图）时加载结果里的**第一张**；结果为空（0 张）时不动画布、不加载任何文件
  （列表为空、`filename` 为 `None`，与上游空目录的表现一致）。这套接管只发生在
  调用方要求加载时（`load=True`，即确认过滤）；搜索框与「修改标注目录」等
  `load=False` 的调用仍按上游分工走（不选行、不加载），免得改标注目录后不再重载标注。
- **换目录自动重置并提示**：过滤属于它建立时所在的目录，上游方法收到另一个目录时先
  清掉过滤再照常打开，并在状态栏提示「已切换目录，标签过滤已重置」。
- **拖拽单文件不经过包装、始终可见**：只有目录调用走包装
  （`import_dropped_image_files` 不经包装），单张拖入的图片不受过滤影响。
- **取消「未保存标注」提示即回滚**：上游 `import_image_folder` 的第一个动作是问
  `may_continue`，答否时当场返回；探针据此判定「这次没真的跑」，把状态回滚成上一次
  的选择并提示「标签过滤未生效（操作已取消）」，过滤不生效。
- **不写任何配置键**：状态只存在 widget 实例属性上（`_label_filter_state` 等），
  不碰 `_config`、不落盘，重启后无残留。
- **扫描发生在对话框打开时、带进度且可取消**：窗口构造时就扫当前目录，主线程跑
  `QProgressDialog`、每 64 张 `processEvents` 一次；取消的扫描不产生结果，窗口不改
  变任何状态。
- **再次打开对话框回显生效勾选**：过滤正在生效时重新打开窗口，对应分类预先勾上，
  用户看到的就是文件列表当前保留的分类。
- **重新显示按当前目录重扫**：复用窗口在每次重新显示前 `rescan()`，行、计数、状态行
  与生效勾选都按当前 `last_open_dir` 重建；重扫被取消时窗口回到「从未扫描」状态
  （空列表 + 取消提示、确认按钮禁用），**不动**仍生效的过滤。
- **换目录被取消时不报「已重置」**：换目录时「是否保存标注」提示被取消，上游当场
  返回：过滤、状态栏与 tooltip 均保持不变（列表仍是旧过滤结果），不提示
  「已切换目录，标签过滤已重置」。
- **「清除过滤」与「空勾选确认」同走 reset()**：两者都调用 `controller.reset()`；
  取消时 `reset()` 返回 False，对话框保持打开并提示这次操作未生效，不提示「已清除」。
  **清除后画布保持当前图**：重建出的全量列表必然含它，恢复到同一张并选中其行，
  不重新加载（否则列表当前行会指向别的图，后续导航从错误的图片开始）。
- **回显只发生一次**：打开对话框时按当前生效过滤回显一次；之后搜索框触发的列表
  重建不再回显，用户手动取消的勾选不会被重新勾上。

### 测试

`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -p no:cacheprovider tests/custom/label_filter -v`
（需 PyQt6；本工作区 60 个用例全部通过，其中 `test_lf_reopen.py` 的 4 条覆盖复用窗口
重新打开时按当前目录重扫、回显生效过滤、首次只扫一次与重扫取消不动过滤，
`test_lf_filter_apply.py` 的 5 条新增覆盖确认 / 清除过滤后画布与列表当前行的表现，
其中 1 条守住 `load=False` 调用（搜索框、改标注目录）的上游分工）。

### 已知坑

- 包装链依赖「`may_continue` 是上游 `import_image_folder` 的**第一个动作**」：上游若
  把这声确认挪到后面或改掉属性名，探针就拿不到「这次没真的跑」的证据，取消保存提示时
  过滤会错误地留在列表上（失败方向是「不回滚」，不会崩）。
- 空目录（或目录里一张图片都没有）时分类表里仍会列出「背景（0 张）」，但**确认按钮
  禁用**：没有任何图片时过滤没有意义。
- 事后过滤是 `takeItem` 删除：删完必须重建 `fn_to_index`，否则 `open_next_image` 与
  右键菜单会按旧索引取到错行；已用 1 万条目用例兜底。
- 复用窗口的刷新依赖 launcher 复用分支调用 `rescan()`：删掉这个调用，同一会话里切目录
  后再打开窗口就会显示上一个目录的分类与计数（窗口构造只扫一次）。

## crash_log

### 职责

无控制台（打包版 `console=False`）时的崩溃取证：把 faulthandler、三个 Python 级异常钩子
（`sys.excepthook` / `threading.excepthook` / `sys.unraisablehook`）、应用日志器与
Qt message handler 的输出全部镜像到当天的 `xany-YYYYMMDD.log`，并用 session marker
区分正常退出与异常退出（崩溃、被强杀、断电）。只做记录，不改变任何原有行为。

### 代码与体量

`anylabeling/custom/crash_log/`（5 个文件 968 行：`handlers.py` 518 行、
`install.py` 160 行、`session.py` 139 行、`paths.py` 123 行、`__init__.py` 28 行）；测试
`tests/custom/crash_log/`（8 个文件 1040 行，46 个用例）。

### 入口符号

`anylabeling.custom.crash_log.install_crash_log`（幂等安装，永不抛）、
`anylabeling.custom.crash_log.uninstall_crash_log`（完整回滚，测试用）、
`anylabeling.custom.crash_log.get_log_directory`（本次会话解析出的目录，降级时为 None）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/app.py`（**模块顶层，位于 `LabelingWidget` 之前**）：
  `from anylabeling.custom.crash_log import install_crash_log  # fork 挂载点`
- `anylabeling/app.py`（模块顶层）：`install_crash_log()  # fork 挂载点`
- 软挂载：无（`soft_mounts: []`）。所有接管都发生在进程全局钩子与 `logging` 上，
  不包装任何上游方法，上游文件 diff 只有上面两行。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `anylabeling/app.py` 的导入顺序 | direct | 挂载点必须留在 `sys.path.append(...)` 之后、`import yaml` 之前：要早于 PyQt6 与上游包初始化，才能覆盖这些导入链上的异常 |
| `anylabeling.views.labeling.logger.logger` | direct | custom 不 import 该模块，只按硬编码名 `"X-AnyLabeling"` 取同名 logger 并挂 StreamHandler；上游改名即静默丢日志（已有测试钉住） |

### 行为级契约（不可机器校验）

- **挂载点不可挪**：`install_crash_log()` 在 `anylabeling/app.py` 模块顶层执行，必须位于
  `sys.path.append(...)` 之后（否则 custom 包 import 失败）、`import yaml` 与
  `from PyQt6 import ...` 之前（否则覆盖不到这些导入链上的异常）；挪进 `main()`
  就晚于 PyQt6 导入，也晚于上游 logger 的创建。
- **日志目录三级降级**：`XANY_LOG_DIR`（非空时按 `expanduser` + `abspath` 用）→
  `~/.xanylabeling/logs` → 系统临时目录下的 `xanylabeling-logs` → 都建不出来则目录为
  None（只镜像 stderr、不开 faulthandler）。与 `--work-dir` 无关：这里刻意不 import
  `anylabeling.config`，避免安装时刻引入会崩的依赖链。
- **只清理自有模式**：prune 只列、只删匹配 `^xany-\d{8}\.log$` 的文件名，同目录里
  他人的文件永不触碰；保留最新 14 份（`KEEP_LOGS`），删除失败静默。
- **`install_crash_log()` 永不抛**：目录解析、开流、faulthandler、三个 Python 钩子、
  app logger、session marker、Qt handler 每一步各自 try/except，任一步失败只降级、
  不影响启动；`XANY_LOG_DISABLE=1` 时零副作用（连 marker 都不写、目录都不建；
  已有测试覆盖，含目标目录未被创建）。
- **四钩子链式且不吞原行为**：三个 Python 钩子先写日志再调用安装时捕获的前一个钩子
  （前一个抛异常也吞掉，绝不把可恢复错误升级成致命错误）；Qt handler 有前一个就转交给它、
  没有才退回 stderr。`uninstall_crash_log()` 精确还原安装时捕获的对象（含「原本不存在」
  的 `sys.unraisablehook`），可反复安装 / 卸载。
- **跨天惰性轮转**：每次写日志时若日期变了，两个 append 句柄切到新文件、顺手 prune，
  并让 faulthandler 重新指向新文件描述符（faulthandler 直接写 fd，不切就会留在旧文件）。
- **worker 子进程不碰会话标记**：spawn / fork / frozen 三条路径（以及 frozen 下的
  `resource_tracker` 助手）都会重跑 `anylabeling/app.py` 的挂载点。`install_crash_log()`
  先用三层判据识别 worker（`multiprocessing.parent_process()`、「真的名为 `__mp_main__`
  的模块」、frozen 的 `spawn.is_forking(argv)`），`session.prepare_session_marker()`
  再兜一层：marker 的 pid == `os.getppid()` 说明父进程还活着 → 不报 stale、不覆写、
  不注册 atexit。worker 仍写自己的 SESSION START / faulthandler / 钩子，但绝不写、
  不删 marker——marker 是「该日志目录有一个存活会话」的单例事实，属于整个进程组。

### 测试

`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -p no:cacheprovider tests/custom/crash_log -v`
（需 PyQt6；本工作区 `--collect-only` 核实 8 个文件 46 个用例）。覆盖目录降级、prune 只删
自有文件、三个钩子的链式与回滚、Qt handler 的等级过滤、子进程里的真实 SIGSEGV / SIGABRT /
SIGKILL、真实 spawn worker 不抢父进程 marker 的回归、跨天轮转后 app logger 重绑定到新流、
`XANY_LOG_DISABLE` 零副作用（目标目录不被创建）。

### 已知坑

- **C++ 帧不符号化**：faulthandler 采到的 Qt / onnxruntime 原生栈只有地址没有函数名；
  要符号化得另配符号表，本功能不做。
- **SIGKILL / OOM / 断电只能靠会话标记**：这些情况下没有任何 Python 代码会执行，
  日志里只会有下一次启动写下的 `PREVIOUS SESSION DID NOT EXIT CLEANLY`；
  因此不能指望「日志最后一行」，要看这条标记。
- **spawn worker 的 SESSION START 是设计内的取证**：模块级挂载点会在 worker 里重跑，
  实测每次启动多出 2 条 SESSION START（worker 自己 + frozen 下的 `resource_tracker`
  助手）；它们不是噪音，不做过滤。
- **PID 复用只会推迟 stale 报告，不会丢标记**：`prepare_session_marker()` 用
  `pid == os.getppid()` 判定「marker 属于还活着的父进程」。崩溃进程的 pid 恰好等于
  当前父进程 pid 时这一次不报 stale；marker 仍在，下一次启动照样报出来。
- **`anylabeling` 包初始化链自身的导入崩溃不覆盖**：挂载点在 `anylabeling/app.py` 里
  执行，若崩在 `import anylabeling` 的包 `__init__` 阶段，日志里不会有记录。
- **Linux 上 PyInstaller 忽略 `--noconsole`**：Linux 下 `sys.stderr` 始终存在，
  `stderr is None` 的分支只在 Windows / macOS 的 windowed 打包里才走得到。

## keep_zoom_on_switch

### 职责

切到**另一张**图片后，缩放保持在切图前的百分比（**不再**适应窗口），两个滚动条回到 0
（大图左上角 / 小图居中），缩放模式转为手动、两个「适应」动作都取消勾选；该文件在缩放/滚动
记忆里的条目被改写成这次视图（由上游 `set_zoom` / `set_scroll` 写入），所以再重载同一文件
仍是这个视图。同文件重载（改标签、gid、形状管理器、删除标注、成组解组、涂抹后刷新、批量
回写触发的重载）**不动**视图与记忆，加载失败也不动。该行为**有意压过**配置项
`keep_prev_scale`（产品决策：切图不缩放，见下）。

### 代码与体量

`anylabeling/custom/keep_zoom_on_switch/`（2 个文件 376 行：`__init__.py` 37 行只导出两个
公开符号，`view.py` 339 行是包装与「保持缩放 + 复位滚动」实现）。

本文件不写行号；入口与内部函数的分工用符号名定位，快照行号以
`docs/custom/contract.json` 为准。

### 入口符号

`anylabeling.custom.keep_zoom_on_switch.install_keep_zoom_on_switch`（幂等安装实例级包装，
重复调用不会套两层；widget 的 `load_file` 不可调用时安静返回 None）、
`anylabeling.custom.keep_zoom_on_switch.keep_zoom_on_switch`（`(widget, zoom)`：把缩放设回
`zoom` 百分比、缩放模式转手动并取消两个适应动作，再把两个滚动条设回 0；永不抛，返回 True，
跳过某一步时只写 warning 日志）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom import keep_zoom_on_switch`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`，紧跟在
  `install_label_filter(self)` 之后、`install_preview_tool(self)` 之前）：
  `keep_zoom_on_switch.install_keep_zoom_on_switch(self)  # 换图保持缩放`
- 软挂载：`LabelingWidget.load_file` 的实例级包装，由 `install_keep_zoom_on_switch` 在
  `anylabeling/custom/keep_zoom_on_switch/view.py` 里安装，上游类零改动。
- **包装层序**：`ensure_label_file` 也实例级包装 `load_file`，且它先安装，所以后装的本次
  包装是**最外层**：调用链是「keep_zoom 包装（外层）→ ensure 包装 → 上游 load_file」。
  这也要求新包装一律**追加在挂载点 2 之后**；把调用行挪到 `install_ensure_label_file(self)`
  之前会让本次包装变成内层，切图与失败恢复都看不到最终文件名（不会崩，只是缩放不保持）。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.load_file` | wrapped | 软挂载点：切图判定、成功判定与保持缩放都在包装层 |
| `LabelingWidget.filename` | direct | 上游 load_file 结束时写入的最终文件名（与上次成功加载的文件比较） |
| `LabelingWidget.recent_files` | direct | 首图由构造函数在包装之外加载，包装第一次运行时用 `recent_files[0]` 补出「切图前显示的是哪张」 |
| `LabelingWidget.canvas` | direct | 读 `canvas.scale`（精确缩放，避免每次切图按整数百分比漂移）；取不到时退回 `zoom_widget` |
| `LabelingWidget.zoom_widget` | direct | 缩放百分比的兜底来源；`set_zoom` 会写它 |
| `LabelingWidget.zoom_values` | direct | per-file 缩放记忆；切图前删目标条目（防上游闪回旧视图），切图后由 `set_zoom` 写成「本次视图」 |
| `LabelingWidget.scroll_values` | direct | per-file 滚动记忆；切图前删目标条目，`set_scroll(…, 0.0)` 再写 0 |
| `LabelingWidget.zoom_mode` | direct | 保持缩放后写 `MANUAL_ZOOM`（`set_zoom` 已写，这里兜底） |
| `LabelingWidget.MANUAL_ZOOM` | direct | 手动态的取值来源（取不到时回退 2） |
| `LabelingWidget.set_zoom` | direct | 唯一的缩放落地入口：应用缩放、转手动态、取消两个适应动作、写记忆 |
| `LabelingWidget.set_scroll` | direct | 两个方向都设 0.0，顺带刷新导航器视口 |
| `LabelingWidget.scroll_bars` | direct | `scroll_values` 不是 dict 时用它取方向；缺了就只写 warning |
| `LabelingWidget.actions` | direct | `fit_window` / `fit_width` 两个动作取消勾选（`set_zoom` 已做，这里兜底） |
| `LabelingWidget.settings` | direct | `load_file()` 无参时按上游同样规则解析目标文件名 |

### 行为级契约（不可机器校验）

- **切图后的视图**：

  | 状态项 | 目标值 |
  |---|---|
  | `zoom_widget.value()` | 切图前的缩放百分比（取自 `canvas.scale * 100`，取不到时取 `zoom_widget.value()`） |
  | `canvas.scale` | `zoom / 100`（经 `set_zoom` / `paint_canvas` 生效） |
  | `zoom_mode` | `MANUAL_ZOOM`（2），不再是 `FIT_WINDOW` |
  | `actions.fit_window` / `actions.fit_width` | 都不勾选 |
  | 两个滚动条 | 0.0 |
  | `zoom_values[filename]` | 本次设置的 `(MANUAL_ZOOM, zoom)`（不是「无条目」） |
  | `scroll_values[方向][filename]` | 0.0 |
  | `navigator_dialog.set_zoom_value` | `round(zoom)`（经 `set_zoom` / `set_scroll` 内部 path） |

- **唯一判定规则**：包装器自己记录「上次成功加载的文件」（`_keep_zoom_on_switch_state`，
  首图那次由 `recent_files[0]` 补种），成功加载后取 `widget.filename`；仅当它是 `str`、与
  「上次成功加载的文件」不同、且确实有前一张图（种子非 None）时，才执行保持缩放。
  这个判定**不依赖调用前 `widget.filename`**，所以上游 `open_next_image` 在调用 `load_file`
  之前预置 `filename` 也被正确识别成切图（旧实现正是被这一点骗过，才出现「向后切图才复位」）。

  | 触发场景 | 是否保持缩放 |
  |---|---|
  | 切到另一个文件（列表 / 上下张 / 最近文件 / 拖入 / 概览 / 导出跳转 / 批处理 / 模型验证跟随） | 保持 |
  | **切回看过的文件** | 保持「刚离开那张」的缩放（该文件的旧记忆不被恢复） |
  | 同一个文件重新加载（改标后重载、删除标注、成组解组、涂抹刷新、批量回写） | 不改视图（包装器不介入） |
  | 加载失败（`load_file` 返回 False）或中途 `return` | 不改视图，且预删的记忆条目原样恢复 |
  | `filename=None` 且 settings 里为空 | 不改视图（目标为空，不预删） |
  | 首图加载（构造函数 `queue_event` 那次） | 不介入（包装在排队之后安装；首图仍由上游决定，见下） |

- **keep_prev_scale 被有意压过**：切图不读该配置键，`_config["keep_prev_scale"] = True` 时
  仍然保持缩放。理由是「回退点只有一处判断」（写在 `_load_file_wrapper` 里），要改回「尊重该
  设置」只需在这一处加条件。
- **记忆的处理语义**：切图前把目标文件的 `zoom_values` / `scroll_values` 条目**删掉**（备份，
  失败时写回），这样上游的恢复分支不会先闪一下旧视图；上游随后可能按 `keep_prev_scale` 或
  「没记忆就 fit」走一遍，接着 `keep_zoom_on_switch` 用 `set_zoom` 覆盖成上一张的缩放，并让
  `set_zoom` / `set_scroll` 把该文件的记忆写成「本次视图」，所以**同文件重载**（包装器不介入）
  由上游恢复的也是这个视图。
- **never-raise**：`install_keep_zoom_on_switch` 与 `keep_zoom_on_switch` 每一步都
  `getattr` + `callable` 判定，任何异常都被吞成 `LOGGER.warning`，一次成功的加载绝不会
  因为保持缩放失败而变成错误。widget 缺 `set_zoom` / `set_scroll` / `actions` / `canvas` /
  `zoom_widget` 时只降级（少做一项）并写 warning，不抛。
- **异常透传**：上游 `load_file` 抛异常时包装器先把备份写回记忆再原样 `raise`（`BaseException`
  一并捕获），错误类型与栈不因包装而改变。
- **不在上游文件新增函数体**：上游 diff 只有挂载点 1（1 行 import）与挂载点 2（1 行调用），
  其余全部在包内。

### 测试

`QT_QPA_PLATFORM=offscreen python -m pytest -p no:cacheprovider tests/custom/keep_zoom_on_switch -v`
（需 PyQt6）。目录里实际落地 20 个用例：`test_kzs_wrapper.py` 15 个（假 widget）与
`test_kzs_real_widget.py` 5 个（真离屏 `LabelingWidget`，覆盖挂载点两行）。假 widget 用例是：
① `test_first_load_leaves_upstream_state`、② `test_switch_keeps_the_manual_zoom`、
③ `test_switch_back_keeps_the_previous_zoom_not_the_memory`、
④ `test_preassigned_filename_is_still_a_switch`（回归：预置 filename 仍算切图）、
⑤ `test_canvas_scale_wins_over_the_rounded_zoom`、⑥ `test_same_file_reload_keeps_view_and_memory`、
⑦ `test_failed_load_keeps_entries_and_view`、⑧ `test_failed_load_is_reported_without_error`、
⑨ `test_missing_helpers_degrade_without_error`、⑩ `test_missing_set_zoom_is_reported`、
⑪ `test_switch_without_zoom_information_keeps_the_scale`、
⑫ `test_keep_prev_scale_true_is_overridden`、
⑬ `test_filename_none_resolves_the_target_through_settings`、
⑭ `test_filename_none_without_a_target_keeps_the_memory`、
⑮ `test_install_is_idempotent_and_needs_callable`。真窗口用例覆盖挂载、预置 filename 的切图、
切回/重载与导航器同步。

### 已知坑

- 离屏（offscreen）下布局未定型，`zoom_widget` 的绝对值与真实 GUI 不同：断言必须用实时值
  比较，不要写死数字。
- `import anylabeling.custom.keep_zoom_on_switch` 会经既有包依赖链间接拉入
  `anylabeling.views.*`（不是本模块 import，也不导入 `label_widget`），所以不能写
  「导入后无任何上游模块」这类断言。
- 首图加载**不经过本包装**：构造函数的 `queue_event`（挂载点 2 之前）捕获的是 ensure
  包装，所以新会话首图仍由上游决定（通常是 fit）；包装第一次运行时用 `recent_files[0]`
  补出「切图前显示的是哪张」，因此**只处理后续的换图**。
- 包装层序依赖「新包装追加在挂载点 2 之后」：把本功能的调用行挪到
  `install_ensure_label_file(self)` 之前会让它成为内层包装，切图与失败恢复都会被
  ensure 包装挡住（不会崩，只是缩放不保持）。
- **不做自适应**：切到大图/小图都保持同一缩放百分比，大图会超出窗口；要回适应窗口请点
  「适应窗口」动作（本功能不再自动点它）。
- **滚动条仍归零**：这是「固定复位」的部分；只固定缩放、不保持滚动位置。

## crop_tool

### 职责

数据集逐张裁切：把图片目录（含任意层子目录）拖进子窗口，用一个固定的 W×H 裁切框（可选内边距）
逐张裁图，右键裁切、A/D 换图；左侧是「目录树 + 文件」的联合列表。第二行「保存尺寸」的 W/H 决定
落盘文件的像素尺寸：0 表示该轴跟随裁切尺寸，非零则按固定 Lanczos 滤镜上下采样（见 R15）。
**文件名即记录**：裁切子图的名字里编码了原图 stem、区域、内边距与序号，
所以输出目录一读就知道「哪些原图裁过、每张裁了哪些区域」，不写 `.crop_record.json`、不读
输入目录里的任何文件。唯一的删除入口是 Del：先弹确认框、默认答「否」，确认后只删输出目录里
名字符合裁切模板的自己的子图。

裁切结果**全部直接落在所选输出目录的根下**：不镜像输入的相对子目录、不建任何子目录（左侧
目录树依旧按输入的子目录组织，只影响浏览与导航）。成功裁切**不换图**：下一次右键直接裁
同一张。子窗口可最小化/最大化，重新打开时保留最大化状态并回到默认输出目录。

### 代码与体量

`anylabeling/custom/crop_tool/`（6 个文件 3038 行：`crop_core.py` 902 行是不依赖 Qt 的文件层 ——
递归扫描、可逆命名与解析、补齐与内边距、保存尺寸上下采样、原子写、白名单删除，
`dialog.py` 1145 行是窗口与交互，`viewer.py` 741 行是缩放/平移/裁切框/标记，`settings.py` 156 行、
`__init__.py` 49 行、`launcher.py` 45 行）；测试 `tests/custom/crop_tool/`（7 个文件 3956 行，297 个用例）。

本文件不写行号；入口与内部函数的分工用符号名定位，快照行号以 `docs/custom/contract.json` 为准。

### 入口符号

`anylabeling/custom/crop_tool/__init__.py` 导出的 `install_crop_tool`（幂等安装，重复调用不会加出
第二个 Tool 菜单项）与 `launch_crop_tool`（非模态窗口，复用已有实例）；
`anylabeling/custom/crop_tool/crop_core.py` 导出的 `crop_image` / `scan_crops` / `delete_crops` /
`resolve_save_size`（文件层公开入口：裁一张、扫一个目录、按白名单删若干张、保存尺寸规则
「0 轴跟随裁切尺寸」的唯一实现）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.crop_tool import install_crop_tool`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`，追加在
  `keep_zoom_on_switch.install_keep_zoom_on_switch(self)  # 换图保持缩放` 之后）：
  `install_crop_tool(self)  # 裁图工具`
- 软挂载：`widget._crop_tool_dialog` 由 `launch_crop_tool` 在
  `anylabeling/custom/crop_tool/launcher.py` 里读写（第二次打开复用同一个窗口，`destroyed` 时清空
  引用），上游类零改动。
- **只改上游两行**：本功能对上游文件的全部影响就是这两行挂载点，其余逻辑（含 Tool 菜单项）
  都在包内；锚点原文（`install_crop_tool(self)`）必须**恰好命中 1 行**才是「装上了」，
  命中 0 行即「没装上」。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | 运行时把「裁图工具」动作追加进 Tool 菜单（无静态菜单挂载点） |
| `anylabeling/views/labeling/utils/qt.py` 的 `new_action` | direct | 构造菜单动作 |
| `anylabeling/views/labeling/utils/qt.py` 的 `new_icon` | direct | 取菜单动作图标 |

以上三项与重命名工具同形：上游把 `LabelingWidget.menus` 改名、或 `new_action` / `new_icon`
换名/换签名时，契约自检立刻报 FAIL；菜单报错只影响入口，裁切文件层不受影响。

### 行为级契约（不可机器校验）

- **R1 递归扫描与排序**：递归输入目录的任意层子目录；每个目录内「文件在前、子目录在后」，
  文件与子目录都按**自然序**（`2.jpg` 在 `10.jpg` 之前），深度优先先序展开 —— 扁平条目顺序
  与左侧目录树的视觉顺序一致。扩展名 `.jpg`、`.jpeg`、`.png`、`.bmp`、`.webp`、`.tif`、
  `.tiff`、`.gif`，大小写不敏感。排除自家产物 = 文件位于输出根（含任意层子目录）且名字能被
  `parse_crop_name` 解析；输出目录若位于输入树内部，递归时整棵输出子树剪掉（不把裁图当输入）；
  目录不存在或不可读 -> 空列表，不报错；**目录符号链接不跟随**（防环），文件符号链接照旧可用。
- **R2 可逆命名模板**：`<stem>__x<X>_y<Y>_w<W>_h<H>__px<PX>_py<PY>[__<SEQ>].<ext>`；解析用贪婪
  正则取**最右一个**坐标块，回得 stem + x + y + w + h + pad_x + pad_y（有则再加 seq 与 ext）；
  数字段必须是 ASCII 十进制；字符集只有字母、数字、下划线与点（Windows 合法，无尾随点/空格）；
  UTF-8 名长超过 240 字节 -> `CropError`。填充色固定 0，**不编码进名字**。
- **R3 不覆盖 + 原子写**：同名（含悬空软链、含残留同名 `.part`）一律跳号到 `__2`、`__3`…
  （最多 1000 次）；先判最终名是否存在（`lexists`），再 `open(<最终名>.part, "xb")` 独占创建，
  写成功后 `os.replace` 到最终名；失败保留 `.part` 并在错误文案里给出路径；**永不覆盖任何既有文件**。
- **R4 格式与 mode**：`.jpg`/`.jpeg` -> JPEG(quality=100, subsampling=0)、`.png` -> PNG、
  `.bmp` -> BMP、`.webp` -> WEBP(lossless=True)、`.tif`/`.tiff` -> TIFF(deflate)，其余 -> `.png`；
  mode 归一：`L`/`RGB`/`RGBA`/`I;16*` 直通，`1` -> `L`、`P` -> `RGB`、`PA`/`LA` -> `RGBA`，
  其余（CMYK/YCbCr/I/F）含 A 转 RGBA、否则转 RGB；保存前再按格式收敛（JPEG 只收 L/RGB 等）。
- **R5 裁切几何**：先按 W×H 建填 0 背景（L/I;16* -> 0、RGB -> (0,0,0)、RGBA -> (0,0,0,255)），
  把「源图 ∩ 裁切框」贴到对应位置（越界区域显式填 0，不依赖 PIL 的隐式补零），再画内边距带
  （夹到 `min(pad, 边长 // 2)`）涂 0；x/y 夹取到 ≥ 0；越界与「图片小于裁切框」由同一条规则补齐，
  都不报错。组合完成后按 R15 处理保存尺寸（需要时再缩放）。
- **R6 EXIF 方向**：两侧都不做 exif_transpose（与主画布一致，物理纠正留给上游
  `process_image_exif`）-> 所见即所裁；测试用 orientation=6 的 JPEG 钉死这条。
- **R7 上限保护**：源图 W*H > `MAX_IMAGE_PIXELS`(1e8) 既拒绝显示也拒绝裁切；框 w*h >
  `MAX_CROP_PIXELS`(1e8) -> `CropError`；PIL `DecompressionBombError` 转 `CropError`；
  上限常量在调用时读模块属性（便于测试 monkeypatch）；视图用 `QImageReader.size()` 只读头不解码。
- **R8 交互与快捷键**：A/D 为主快捷键换图（←/→ 是等价别名）；滚轮以光标为锚缩放
  （1.0 = 适应窗口，上限 20×，低于下限回落适应窗口）；左键拖动平移；鼠标移动时裁切框中心跟随
  光标并夹取（图片小于框 -> 钉在 (0,0) 并提示「右侧/下侧填 0」）；右键裁切 —— **这是唯一的裁切
  入口**，没有任何键盘裁切绑定（Enter/Return 无裁切语义）；双击左键复位视图；Del 删除裁切子图
  （见 R10）；Esc 关闭；文件列表在左、图像视图在右；状态栏常驻提示含「A/D 换图」「右键裁切」
  「Del 删裁切」；视图的 `keyPressEvent` 对 Left/Right/Delete/Escape 一律 `ignore()` 冒泡，
  dialog 另装 `eventFilter` 保证焦点在任意子控件时快捷键都生效；文件列表设 `NoFocus`，
  以免 A/D 被键盘搜索吃掉。左侧是「目录树 + 文件」的联合树（见 R12）。
- **R9 输入目录只读 + 文件名即记录**：不读也不写输入目录里的任何文件（尤其不读 `.json`）；
  不写 `<stem>.crop_record.json` —— 命名模板本身可逆（原图 stem + 区域 + 内边距 + 序号 + 扩展名），
  解析输出目录即可重建「哪些原图裁过、每张裁了哪些区域」，所以文件名就是记录：不会出现记录与磁盘
  不一致，也没有跨会话丢失。
- **R10 删除（唯一删除入口与不变量）**：删除范围 = 当前图片 **stem** 名下的裁切子图；输出是
  扁平的，所以不同输入子目录里同名的两张图共享这一批裁切（见 R11 的取舍）。Del 先弹确认框，
  列出「将删除 N 个裁切子图」与全部路径，默认按钮是「否」；取消 -> 什么都不做。确认后逐条
  白名单校验（输出目录可用 -> 名字匹配裁切模板 ->
  非符号链接且是普通文件 -> realpath 位于 realpath(output_dir) 之内 -> `os.remove`），任一不满足
  就跳过并在状态栏报告原因（中文常量：输出目录不可用 / 文件名不符合裁切模板 / 符号链接 /
  不是普通文件 / 不在输出目录内 / 删除失败）；绝不递归、绝不删目录、绝不删模板之外的文件；
  删完重建解析缓存，标记消失、徽标计数下降、状态栏报告。**不变量**：除 Del 删除本工具自己的裁切
  子图外，本功能不删除任何文件（`.part` 残留不清理，属人工处理）。
- **R11 标记来源与缓存**：标记 = `scan_crops(output_dir)` 的解析结果按 **source stem** 归属到原图
  （`CropRecord{path, source_stem, x, y, w, h, pad_x, pad_y, seq, ext}` -> 画成
  `(x, y, w, h)` 矩形；`scan_crops` 只扫输出根、返回 `Dict[stem, List[CropRecord]]`）；徽标 `✓N`
  （N=0 时不显示徽标）与状态栏「已裁切: N 次」同源；重建时机：打开目录、改输出目录、每次裁切
  成功（append 新记录）、每次 Del 后（整表重建）。**取舍**：输出目录里没有原图的身份、只有
  裁切文件名，所以两个不同子目录里同 stem 的原图共享同一批裁切（徽标合并计数、标记合并绘制、
  Del 合并 family）；需要区分时按输入子目录各选一个输出目录。
- **R12 目录树与导航**：左侧是 `QTreeWidget` 的「根目录 + 子目录 + 文件」联合树，顶层唯一
  节点是输入根；目录节点可展开/折叠且**选中目录不换图**，只有选中文件叶子才换图；只为「下面有
  图片」的目录建节点（空目录剪掉、父目录链保留），文件叶子仍显示 `✓N` 徽标。换图只有三种
  触发：点文件叶子、A/D（←/→）或树内选择；成功裁切**不换图**（失败/无图同样不动）。重扫
  （换目录/改输出目录）后树恢复全展开。
- **R13 持久化、默认值与线程**：`QSettings("anylabeling", "anylabeling")` 只存
  `custom/crop_tool/{width,height,pad_width,pad_height,save_width,save_height}`，默认
  640/640/0/0/0/0；**目录都不落盘**：
  输入目录只在内存里，输出目录默认是 `<程序所在目录>/crop`（源码运行 = 仓库根，冻结版 =
  exe 所在目录，每次现取、不缓存、不写回），用户在窗口里选的输出目录也只对本次窗口有效；
  旧版本留下的 `input_dir` / `output_dir` 键一律被忽略。窗口永远空着打开；填充固定 0，不
  持久化；不用线程（扫描与重建标记各一次 `scandir`），非模态窗口 + 每主窗口单实例复用
  （`widget._crop_tool_dialog` + `destroyed` 清理），无取消按钮。
- **R14 同尺寸换图保持视图**：换到另一张图时，若新图与当前图的宽、高**完全相同**，视图缩放、
  水平/垂直滚动位置与固定裁切框左上角原样保留（按保存的滚动条值精确恢复，不重算相对中心）；
  宽或高不同、以及打开新目录后的第一张图，则重新适应窗口、视图居中、裁切框居中（仍按
  `_crop_size` 夹取）。加载失败不改动视图与裁切框。
- **R15 保存尺寸（上下采样）**：裁切先在 W×H 画布上组合（R5），随后若「保存尺寸」与裁切尺寸不同，
  用固定 Lanczos 滤镜（`crop_core.RESAMPLE`）缩放到恰好 `(save_width, save_height)` 再编码；
  **0 表示该轴跟随裁切尺寸**（两轴都 0 = 不缩放，走与改动前完全相同的路径，不调用 resize），
  两轴独立，因此允许非等比缩放。保存尺寸只影响落盘文件的像素尺寸，不改变裁切框、源坐标、marks、
  徽标、删除 family 与文件名（和填充色一样不编码进名字；实际尺寸读文件头即可）；`CropResult.size`
  返回的是落盘尺寸。上限与错误：保存像素数 > `MAX_CROP_PIXELS` -> `CropError`（上限常量调用时读
  模块属性，便于测试）；负数/非整数 -> `CropError`；Pillow 不支持的模式（旧版 Pillow 的 `I;16*`）
  -> `CropError("缩放裁切结果失败…")`，三者都不留半成品文件。UI 在顶行下方独占一行：
  「保存尺寸: W [ ] H [ ]」+ 提示「0 = 与裁切尺寸相同（不缩放）」，两个框都进键盘过滤器（焦点在
  它们上面时 A/D/Del 仍生效）；参数持久化见 R13。

### 测试

`QT_QPA_PLATFORM=offscreen python -m pytest -p no:cacheprovider tests/custom/crop_tool -v`
（用虚拟环境里的 python 跑；需 PyQt6）。目录里实际落地 **297 个用例**（本机 Windows 上
293 passed + 2 条环境性失败 + 2 skipped；两条失败为基线既有：`test_name_too_long` 是 Windows
长路径、`test_symlink_is_skipped` 是当前账户没有建符号链接的特权）：
`test_ct_core.py` 与 `test_ct_crops.py` 覆盖文件层
（递归扫描顺序、输入的 `rel_dir`、输出子树跳过、扁平落盘、命名与解析、跳号与原子写、
格式与 mode 收敛、越界补齐与内边距、保存尺寸（0 轴跟随、上下采样、mode 保持、超限/负数/非整数、
缩放失败）、上限与 `DecompressionBombError`、程序目录默认输出），
`test_ct_viewer.py` 覆盖缩放/平移/裁切框跟随、光标锚定缩放、快捷键冒泡与同尺寸换图的
缩放/滚动/裁切框保留（异尺寸重新适配并居中、加载失败不动），
`test_ct_dialog.py` 覆盖目录树、裁切后不换图、确认框与白名单删除、标记与徽标、扁平输出与
同 stem 合并 family、窗口 flags 与空窗口启动、同尺寸换图保留视图与框、换目录首图复位、
保存尺寸两框（默认/载入/写回/实际文件尺寸/失败告警），
`test_ct_settings.py` 覆盖默认值、「输出目录只在内存」与保存尺寸键的读写夹取，
`test_ct_install.py` 覆盖挂载点两行、菜单项幂等安装与重开保留最大化/最小化状态。

### 已知坑

- `.part` 残留只能人工清理：Del 既不删非模板文件、也不删 `.part`，而残留的同名文件会让同一区域的
  下一次裁切跳到 `__2`。
- 输入目录里若有文件名**恰好符合模板**（用户自己命名的），会被当成自家产物跳过，不再出现在列表里。
- 输出目录 == 输入目录时，靠模板名排除自家产物；裁完要**重扫**才刷新列表。
- 默认输出目录 = `<程序所在目录>/crop`：程序目录不可写（例如装在 Program Files）时裁切会报
  「输出目录不可写」（不崩溃；在窗口里改输出目录，本次窗口有效）。
- 扫描集合不含 heic/heif：这类图片不会被列出。
- 裁切丢 EXIF 与 ICC（只写像素与 mode，不搬元数据）。
- 输出扁平：两个不同子目录里同名的原图共享同一批裁切（徽标计数合并、标记合并、Del 的
  family 合并），因为输出目录里只有裁切文件名、没有原图身份；要区分就按输入子目录分输出目录。
- 目录符号链接不跟随（防环）；文件符号链接照旧可用。
- 重扫后目录树恢复全展开，折叠状态不持久化。
- 裁切成功**不换图**：连续裁同一张图直接再点右键；换图靠 A/D 或点目录树。
- 滚轮锚定缩放只在两轴都能滚动时完全生效：某一轴放大后仍小于视口时，QGraphicsView 在该轴
  保持居中（滚动条范围为 0），这是视图对齐机制的限制。
- 与上游「保存裁剪图像」（按标注形状批量裁切）是两件事：本功能按固定框裁，不读标注。
- 保存尺寸是**渲染参数**，不编码进文件名（与填充色一致）：同一区域在不同保存尺寸下得到不同尺寸的
  文件，名字只差序号；要确认某张裁切图的尺寸，读文件头即可。
- 上采样不增加信息、下采样会丢细节；反复缩放会逐次劣化（工具不做无损中间层）。
- `I;16*` 等 16 位模式的缩放依赖 Pillow 的 16 位重采样支持（本机 Pillow 12.3 已验证）；更老的
  Pillow 会报「缩放裁切结果失败」而不是崩溃。
- 保存尺寸为 0 表示「跟随裁切尺寸」（逐轴），不是特殊含义的 1 像素；改裁切框不会改保存尺寸，
  两者相互独立。
- 保存尺寸只影响落盘，不影响 marks（marks 是源图坐标的矩形）、徽标计数与 Del 的删除 family。

## preview_tool

### 职责

拖入（或经 Ctrl+O 选择）一个图片目录（含任意层子目录），按 R1 的目录树顺序逐张预览，
并把同名 LabelMe json 的标注叠加在图上（矩形可按设定像素外扩）；第二行工具栏是过滤：
总开关打开后，
**得分轴**与**尺寸轴（4 模式）**必须同时通过，**类别轴**（候选 = 全部 label 并上伪类别
「背景」）独立判定。挑选是按当前图的**双向开关**：未挑选时把图与边车 json 直接拷进
<输出目录>/（扁平：不镜像相对子目录、不建子目录），已挑选时把该输出目录里该 stem 的
**全部副本移入 dsh-trash**（移动，不是删除）；单个文件处理成功后自动跳到下一张
（见 R18）。另有「全部拷贝」。输出目录**不允许等于输入目录**（扁平副本与源图无法区分，
窗口会拒绝该选择）。窗口是非模态 QDialog，可最小化/最大化（重开保留最大化状态），除输出
目录外的参数走 QSettings 持久化，**没有历史栈**：源图永不被改动，反向操作随时可以再执行一次。
窗口**启动即空**：不自动打开主窗口上次的目录，输出目录也不跨会话记忆（默认
`<程序所在目录>/picked`）。
布局与其它工具一致：**目录树 + 文件**在**左**、图片视图在**右**，底部是标准 QStatusBar，
不设任何自己的样式表。

### 代码与体量

`anylabeling/custom/preview_tool/`（13 个文件 6102 行：`dialog.py` 1835 行是窗口与交互，
`pick_core.py` 719 行是不依赖 Qt 的挑选与移除文件层（`dsh-trash` 的移动、stem 家族匹配、
一次列目录的 `output_families` 探测、输出目录==输入目录的冲突判定），`core.py` 534 行是递归
扫描、标注解析与过滤（纯数据层，含程序目录与默认输出目录「程序目录下的 picked/」），
`viewer.py` 539 行是缩放与平移视图，`worker.py` 493 行是递归目录扫描与 QImage 预加载，
`settings.py` 444 行是 QSettings 包装，`list_panel.py` 437 行是「目录树 + 文件」树控件与
picked 标记（增量重写），`pick_worker.py` 362 行是拷贝、移除与探测线程，`overlay.py` 338 行
是标注层与矩形外扩，`category_filter.py` 209 行是多选类别菜单，`installer.py` 75 行、
`__init__.py` 60 行、`launcher.py` 57 行只做入口与挂载）；
测试 `tests/custom/preview_tool/`（9 个文件 5183 行，共 332 个用例，其中 1 个图标用例在
offscreen 下 skip）。口径：目录内全部 `*.py`、排除 `__pycache__`，行数取 `wc -l`。

本文件不写行号；入口与内部函数的分工用符号名定位，快照行号以
`docs/custom/contract.json` 为准。

### 入口符号

`anylabeling.custom.preview_tool` 导出的 `install_preview_tool`（幂等安装：重复
调用不会加出第二个 Tool 菜单项）与 `launch_preview_tool`（惰性导入窗口、每个 widget
一个实例，第二次调用只把已有窗口再抬起来并请它重扫目录）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.preview_tool import install_preview_tool`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`，在
  `keep_zoom_on_switch.install_keep_zoom_on_switch(self)  # 换图保持缩放` 与
  `install_crop_tool(self)  # 裁图工具` 之间）：`install_preview_tool(self)`
- 软挂载（两条）：`widget._preview_tool_dialog` 由 `launch_preview_tool` 在
  `anylabeling/custom/preview_tool/launcher.py` 里读写（第二次打开复用同一个窗口，
  `destroyed` 时清空引用）；键盘事件过滤器由 `PreviewDialog.eventFilter` 在
  `anylabeling/custom/preview_tool/dialog.py` 里装到**窗口自己**身上。
- **只改上游两行**：本功能对上游文件的全部影响就是这两行挂载点（Tool 菜单项在包内的
  `installer.py` 里运行时追加），锚点原文必须**恰好命中 1 行**才是「装上了」。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | 运行时把「预览工具」动作追加进 Tool 菜单（无静态菜单挂载点） |
| `anylabeling/views/labeling/utils/qt.py` 的 `new_action` | direct | 构造菜单动作 |
| `anylabeling/views/labeling/utils/qt.py` 的 `new_icon_path` | direct | 取菜单动作图标（`anylabeling/resources/images/toolbar/image.svg`，qrc alias images/image.svg） |

上游把 `LabelingWidget.menus` 改名、或 `new_action` / `new_icon_path` 换名或换签名时，
契约自检立刻报 FAIL；菜单出错只影响入口，预览与挑选的文件层不受影响。

### 行为级契约（不可机器校验）

- **R1 递归扫描与顺序**：递归目录的任意层子目录；每个目录内「文件在前、子目录在后」，
  文件与子目录都按**自然排序**（数字段按数值比较，`image_2` 在 `image_10` 之前；只有
  ASCII 十进制数字段按数值走，其它字符逐字符小写比较），深度优先先序展开；扁平条目
  顺序 = 左侧目录树视觉顺序（导航/Home/End/自动跳转都用它）。没有「按修改日期」选项。
  输出目录落在输入树内部时，整棵输出子树在扫描时剪掉；输出目录 == 输入根时不跳过任何
  目录（副本与源图无法区分，窗口改为拒绝一切挑选动作，见 R9）。目录符号链接不跟随
  （防环），文件符号链接照旧可用。
- **R2 过滤总开关**：默认**关闭**；关闭 = 三项全部不生效，列表就是目录里的全部图片。
- **R3 三个轴的合成关系**：`keep = (无标注 且 勾了「背景」) 或 (至少一个命中勾选类别的
  shape 通过得分轴 且 至少一个通过尺寸轴)`；两根轴可以不是同一个 shape（与参考实现
  `should_filter = all_low_score or not any_size_match` 逐字等价）。**已知副作用
  （有意为之，不是 bug）**：得分阈值调到 0.00 只放宽得分轴，放宽不了尺寸轴；反之亦然。
- **R4 得分轴**：默认 0.45，范围 0..1、步进 0.05；缺失 score（XAL 手工标注）等价于不满足
  任何大于 0 的阈值（数值上与参考实现的 `None` 当 0.0 一致），叠加文本显示 `-`
  而不是 `0.00`；阈值 0.00 时得分轴关闭（该轴恒真）。
- **R5 尺寸轴 4 模式**：宽或高大于 / 宽和高都大于 / 宽或高小于 / 宽和高都小于；比较是
  **严格**小于 / 严格大于（正好等于阈值的 shape 两根轴都不通过）；阈值标签随模式在
  `宽大于` / `宽小于` 之间切换；宽、高阈值各自可调。
- **R6 类别轴**：候选 = 全部 label 并上伪类别 `背景`；`背景` = 无标注（label
  集合为空）的图片，**默认勾选**，它替代了参考实现里那个独立的「无标注」开关（两个控件
  会互相打架，故合并成一个）；全部勾选 = 不做类别过滤；**一个分类都不勾（菜单「清空」）
  会把全部图片过滤掉、列表为空**（该状态会被按目录持久化）。
- **R7 标注叠加与外扩**：拓展像素 `expand_px` 0..100（默认 5），**只对 rectangle
  生效**；文本标签跟随外扩后的左上角。其它 shape 类型按 LabelMe 的形态绘制。
- **R8 长按连发**：按左右方向键（或 A/D）首次按键**立即**翻 1 张；按住 500 ms 判定为
  长按后按 `speed`（1..30 张/秒，默认 5）连发；没有「步长」参数。
- **R9 挑选（拷贝）**：`pick_one` 把图**扁平**拷到 `<输出目录>/<文件名>`（不镜像相对
  子目录、不建子目录），同名边车 `.json` 一并拷到同一目录（存在才拷、名随实际目标名）；
  **绝不覆盖**同名文件，重名改 `stem_1.ext` / `stem_2.ext`…；输出目录不存在则自动创建；
  目标名用 `open(target, "xb")` **原子占名** + `shutil.copy2`，不创建任何待删的占位文件；
  输出目录默认 `<程序所在目录>/picked`（**每次现取、不回写**），用户在窗口里显式选择的
  目录**只对本次窗口有效**，不写 QSettings（旧版本留下的 `output_dir` 键被忽略）。**输出
  目录 == 输入目录被拒绝**：扁平副本与源图无法区分（会把源图当副本移入 trash），窗口在选择
  输出目录与三个挑选入口处都只写状态行提示、不改设置、不拷贝。
- **R10 移除 = 移入 dsh-trash，不是删除**：`unpick_one` / `unpick_stem` 用
  `shutil.move` 把输出目录里的文件移到系统临时目录的 `dsh-trash`
  下、命名为 <时间戳>-<原名>；预览工具在任何路径上**都不调用** `os.remove` /
  `os.unlink` / `Path.unlink` / `shutil.rmtree`；状态行与日志双写
  「已移除 N 个文件」并附每个**完整目标路径**（可从该目录恢复）。
- **R11 全部拷贝**：只处理列表里**尚未挑选**的图（同名即跳过、计入 skipped）；后台线程池
  并行 + 进度 + 可取消，开跑前有确认框（列出待拷张数，默认答「否」）。
- **R12 按图双向开关（每张图各自可撤回，无历史栈）**：工具栏第 1 行只有一个随状态切换的
  按钮，当前图不在输出目录时显示「拷贝到输出目录」、已在时显示「移入 dsh-trash」；
  换图 / 勾选 / 拷贝完成 / 移除完成后立即刷新（与行内对钩同步）。判定口径 =
  `pick_core.pick_state`（按 stem 家族匹配、忽略扩展名差异；只看图片扩展名白名单，
  **只有边车 json 不算已挑选**）。撤销**不需要历史栈**：源图从不被改动，反向操作随时
  可以再执行一次，「拷到 → 移除 → 再拷」的状态往返就是每图独立可逆的验收点，且与操作
  先后顺序、与其它图片的状态完全无关。
- **R13 移除范围 = 该 stem 的全部副本**：`unpick_stem` 移走输出目录里所有 stem 家族
  匹配的图片（`a`、`a_1`、`a_2`…）及各自边车；输出是扁平的，所以跨输入子目录同名
  家族共享编号空间，若只移走序号最小的那个，`pick_state` 仍为 True、按钮状态不翻转，
  开关就会是坏的。
- **R14 快捷键**：Space = 上述 toggle；Delete = **只做移除**（当前图不在输出目录时只写
  状态行提示，零文件操作）；← / → 与 A / D 翻图、Ctrl+O 打开目录、B 按住隐藏标注、
  Home / End 首末张、Esc 关窗；**没有 Ctrl+Z**。快捷键只在预览窗口激活时生效（事件
  过滤器装在 QDialog 自己身上且要求 `isActiveWindow()`）；数值 / 文本输入控件里按键
  一律放行。
- **R15 已挑选标记（探测）**：打开目录后、每次拷贝 / 移除后、输出目录变更后**后台探测**
  输出目录（按 stem 家族命中；输出扁平，跨子目录同名视为同一项），命中的行加对钩
  前缀；扫描期间到达的探测请求由 250 ms 合并处理，只跑一次。**一次探测只列一次输出
  目录**：`pick_core.output_families()` 把「base 本身 + 每个下划线后为纯数字的前缀」收成
  一个集合，随后逐条 entry 只做集合查询（`a_1`、`a_2` 属于 `a`，`a_1_2` 属于 `a_1`
  不属于 `a`，边车 json 不算），所以探测是 `O(N+M)`，而不是「每条 entry 一次
  `os.listdir` + 一次全表扫描」。探测有自己的作业槽（`_detect_job`）并且**不阻塞挑选**
  （`_pick_busy()` 只看拷贝 / 移除 / 全部拷贝），状态行写「正在更新已挑选标记 done/total」
  并带真实进度；新一轮挑选会取消旧探测，旧探测迟到的结果按 sender 身份丢弃——既不
  覆盖新一轮的状态，也不打断它的自动跳转。
- **R16 持久化**：7 项参数（过滤总开关、得分阈值、尺寸模式、宽阈值、高阈值、拓展像素、
  长按速度）写在 `anylabeling/custom/preview_tool/settings.py` 的键前缀 `KEY_PREFIX`
  之下（即 settings 键名的 custom/preview_tool 前缀），存储用
  `QSettings("anylabeling", "anylabeling")`；**输出目录不持久化**（只在本窗口内存里），
  输入目录也不记录，窗口启动即空。类别勾选**按目录**存储，最多 32 个目录，每目录的键做
  百分号转义成单段。
- **R17 万张级目录**：扫描 / 标注解析、预加载、拷贝 / 移除 / 探测全部在后台线程；
  改阈值 / 勾类别**不重新读盘**——过滤是对目录快照做的纯计算。实测（2026-11-24，
  `.venv` 的 Python 3.14.7）：19997 条 entry 对 5000 个文件的输出目录探测一次，改前
  **13.1 ms/条（≈261 s）**——每条 entry 都 `sorted(os.listdir)` 一遍输出目录再全表扫一遍；
  改后 **0.15 s**（一次列目录 + 逐条集合查询，见 R15，约 1700 倍）；单次挑选的标记刷新
  从 75 ms（20k 行全量重写）降到只重写变动的那几行，集合没变时零重写。
- **R18 目录树与自动跳转**：左侧是 `QTreeWidget` 的「根目录 + 子目录 + 文件」联合树，
  顶层唯一节点是输入根；目录节点可展开/折叠且**选中目录不换图**，只有选中文件叶子
  才换图；只为「过滤后还有图片」的目录建节点（空目录剪掉、父目录链保留），叶子仍显示
  拷贝的 ✓ 前缀。当前图**拷贝到输出目录 / 移入 dsh-trash 成功后自动跳到扁平顺序的
  下一张**：跨目录连续、列表末尾不循环、失败/取消/部分失败不跳、「全部拷贝」完成后
  不跳。树重建（换目录 / 过滤变化）时保留用户折叠状态；当前图被过滤掉时沿用既有
  「回到第一个可见行」行为；输出目录变化会重扫（跳过集合可能变化）。
- **R19 同尺寸换图保持视图**：换到下一张图时，若新图与当前图的宽、高**完全相同**，缩放级别、
  水平/垂直滚动位置与视图中心原样保留（按保存的滚动条值精确恢复，不做相对中心换算，长序列
  不累积漂移）；宽或高不同时回到适应窗口并居中。预加载线程对当前图的二次 `show_image`、
  过滤刷新重显当前图都走同一条同尺寸恢复路径，因此幂等。

### 测试

`python -m pytest -p no:cacheprovider tests/custom/preview_tool -v`
（本工作区用虚拟环境里的 `python` 跑；offscreen 由 conftest 设置）
（需 PyQt6）。目录里实际落地 **332 个用例**（Windows 上 330 passed + 1 skipped + 1 个
平台相关的 `test_normalize_rel_dir` 失败：它按 `os.path.sep + "abs"` 断言「绝对路径」，
而 `\abs` 在 Windows 上不是绝对路径；与预览工具的改动无关）：
`test_pt_core.py` 覆盖递归扫描顺序、`rel_dir`、标注解析、三轴过滤与默认输出
「程序目录下的 picked/」，`test_pt_pick.py` 覆盖扁平输出目录下的拷贝与移入 dsh-trash（含 `xb` 占名、
重名跳号、stem 家族、跨子目录同名合并、移除家族合并、`output_conflicts` 与不可逆性
防护），以及探测的家族规则（`a` / `a_1` / `a_1_2` / `a_b` / `a12` / 边车 json）、
`detect_picked` 与逐条 `pick_state` 的等价、**一次批量只列一次目录**（回归闸门）与进度回调；
`test_pt_tree.py` 覆盖目录树结构、剪枝、折叠保持、目录节点不发选中信号与**增量标记**
（集合不变零重写、只重写变动行、超过 `MARKUP_LIMIT` 回落全量、同 stem 两种扩展名都重写），
`test_pt_settings.py` 覆盖 7 项默认值、输出目录只在内存与按目录类别键，`test_pt_worker.py` 覆盖递归扫描、
预加载线程与取消、探测进度到 N/N，`test_pt_dialog.py` 与 `test_pt_ui.py` 覆盖窗口（含最小化/最大化
flags）、开关按钮、快捷键、状态行、输出==输入守卫、自动跳转（跨目录 / 末尾不循环 /
失败不跳）、光标锚定缩放与同尺寸换图保留缩放/视图位置（异尺寸重新适配），以及
**探测不阻塞挑选**、探测在跑时新请求保持挂起、`PROBE_TEXT` 进度文案、旧探测的迟到结果
被丢弃、关窗同时收掉两个作业、真实探测给行加对钩，
`test_pt_mount.py` 覆盖挂载点两行、菜单项幂等安装、每个
widget 一个窗口、空窗口启动（不读主窗口 last_open_dir）与重开保留最大化/最小化状态。

### 已知坑

- 探测不要退回「每条 entry 一次 `os.listdir`」：`pick_core.output_families()` 是家族集合的
  唯一来源，`pick_state(..., families=)` 与 `detect_picked()` 必须同源。20k 条 entry + 5k 个
  输出文件上这条差别是 0.15 s 与 ≈261 s；`detect_picked` 的 `progress_cb` 与
  `PickJob._report_progress` 是状态行「正在更新已挑选标记 done/total」的唯一来源。
- 上游 `shape.py` 的 `score` 可能为 `None`：**不要**写
  `float(shape.get("score"))`；数值上按 0.0 比较、显示成 `-`。
- 得分轴与尺寸轴是「与」：两根轴由**不同** shape 满足也算通过，调低一根轴的阈值
  **放宽不了**另一根轴（有意设计，不是 bug）。
- 删除必须走 `shutil.move` 到 `dsh-trash`；`os.remove` / `unlink` /
  `rmtree` 在本仓库一律禁止，移动后要把每个**完整路径**报给用户。
- 参考实现的 `pick_manager.pick` 用 `os.remove` 删占位文件、`unpick` 用
  `os.remove` 删文件，**不可照抄**。
- stem 家族匹配会把**非本工具**放入的同 stem 文件也视为已拷贝并移入 `dsh-trash`（不加
  确认框，改为在状态行与日志里报出每个完整路径）；扁平输出下这条跨输入子目录生效，
  所以输出目录应当专用、不要与其它图片混放。
- 目录符号链接不跟随（防环）；文件符号链接照旧可用。
- 输出目录 == 输入根会被拒绝（只写状态行提示）：扁平副本与源图无法区分，拷贝出来的
  副本会被当成源图、删除时会把源图移走；输出目录在输入树内部其它位置时整棵子树跳过。
- 目录节点选中只高亮目录、不换图；下一次导航会重新选中文件叶子（NoFocus + 事件过滤器
  架构下的有意行为）。
- 自动跳转只在单文件拷贝/移除成功后发生，列表末尾不循环，「全部拷贝」不跳。
- 窗口启动为空：不自动打开主窗口上次的目录；输出目录只在本次窗口有效，关闭后回到默认
  `<程序所在目录>/picked`（旧 settings 的 `output_dir` 键被忽略）。
- 工作线程里不能建 `QPointF` / `QGraphicsItem`；
  `ImageEntry.shapes[].points` 是 `tuple[tuple[float, float]]`。
- `QImage(path)` 可以**在线程池里**解码，而 `QPixmap` **只能**在主线程建。
- 事件过滤器只能装在预览窗口**自己**身上：装到 `QApplication` 上会吞掉主窗口的
  快捷键。
- 上游 `QSettings` 键名会做百分号转义，每目录的类别键必须转义成**单段**，否则
  Windows 路径会串键。
- 只有边车 json 不构成已挑选：判定只看图片扩展名白名单。
- Qt 资源 `export.svg` / `trash.svg` 只在 app 启动时注册，offscreen 测试下
  `QIcon` 为空，图标用例因此 skip。

## filter_tool

### 职责

Tool 菜单「滤镜工具」打开一个非模态窗口：左侧并排显示「原始图像」与「滤镜预览」，
右侧是滤镜链列表（从上到下依次执行）。四种滤镜：像素值过滤（上下界之外按通道填
指定值，默认 0）、直方图均衡化（可在直方图统计中排除一个亮度值，例如 0）、高斯滤波
（核大小 + σ）、梯度增强（亮度通道 Sobel，可叠加橙红高亮或输出灰度梯度图，带平滑 σ、
强度、阈值）。确认后链立即作用于当前画布，之后每次切换图片都自动套用；取消/关闭
丢弃本次编辑。链只存在会话内，不写配置。滤镜生效后可点击左侧工具栏
「显示原图」或按 H 切换原图/滤镜显示（Tool 菜单不再追加该入口）。
「导出...」把当前工作链应用到当前文件列表中的全部图像，输出到所选目录下的
「原目录名_filtered」，并复制边车 json；只读取原图与 json，不修改原数据。

### 代码与体量

`anylabeling/custom/filter_tool/`（8 个文件 2729 行）；测试 `tests/custom/filter_tool/`
（7 个文件 1647 行）。

### 入口符号

`anylabeling.custom.filter_tool.install_filter_tool`（幂等安装）、
`anylabeling.custom.filter_tool.launch_filter_tool`、
`anylabeling.custom.filter_tool.display.FilterDisplayController`、
`anylabeling.custom.filter_tool.core.apply_chain`、
`anylabeling.custom.filter_tool.core.apply_gradient_enhancement`、
`anylabeling.custom.filter_tool.export.export_images`（批量导出）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：`from anylabeling.custom.filter_tool import install_filter_tool`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`）：`install_filter_tool(self)`
- 软挂载：`Canvas.paintEvent` 由 `FilterDisplayController` 在 custom 内做实例级包装
  （`anylabeling/custom/filter_tool/display.py`），上游画布文件零改动；
  `widget.tools` 工具栏的「显示原图」action 与单键 H 快捷键由 `installer` 追加
  （action 不再加入 Tool 菜单；快捷键通过 `widget.addAction` 注册在同一 action 上），
  不包装上游菜单/工具栏方法；`widget._filter_tool_dialog` 由 `launch_filter_tool`
  持有并复用。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | Tool 菜单 action 追加 |
| `LabelingWidget.tools` | direct | 左侧 Tools 工具栏显示「显示原图」action（带单键 H） |
| `LabelingWidget.canvas` | direct | 显示钩子的宿主 |
| `LabelingWidget.filename` | direct | 预览窗口显示当前图片名；无文件列表时导出当前图 |
| `LabelingWidget.image_list` | direct | 导出时枚举当前文件列表中的全部图像 |
| `LabelingWidget.image` | direct | 画布像素缺失时的源图回退 |
| `LabelingWidget.statusBar()` | direct | 确认/关闭后的一行状态提示（Qt 基类 API，未登记 contract） |
| `Canvas.pixmap` | wrapped | 绘制期临时替换成 filtered，finally 还原 |
| `Canvas.compare_pixmap` | wrapped | 同一画布分屏的对照图也套同一链 |
| `Canvas.paintEvent` | wrapped | 唯一的显示挂载点 |
| `LabelingWidget.load_file` | transitive | 换图后由新 pixmap 自动触发重新过滤，无需额外挂载 |

### 行为级契约（不可机器校验）

- **只影响显示**：paintEvent 包装体保存 `canvas.pixmap`/`compare_pixmap`，替换成滤镜结果，
  `finally` 原样还原。画笔、魔棒、自动标注、`render_visualization`、保存与导出读到的
  仍是原图；`widget.image`、`image_data`、标注 json 和磁盘文件全程不被改写。
- **换图自动生效**：链存在 controller 上；新图通过 `Canvas.load_pixmap` 替换 pixmap，
  filtered 缓存键 `(cacheKey, w, h, version, dpr)` 变化后重算，不需要额外包装 load_file。
- **滤镜顺序**：列表从上到下执行；未勾选的行保留但不执行；空链或全部停用等于关闭滤镜。
- **双窗格同步**：原始图像和滤镜预览的滚轮缩放、左键拖拽、双击复位保持同步；
  两侧视口尺寸相同时复制相同变换与滚动位置，尺寸不同时对齐场景中心。
- **点击/快捷键切换原图/滤镜**：左侧 Tools 工具栏有一个 checkable「显示原图」action，
  带单键 H（`WindowShortcut`，通过 `widget.addAction` 注册到 widget），勾选时
  `set_bypass(True)` 让 paint 直接画 `canvas.pixmap` 原图，取消勾选恢复滤镜；
  无生效滤镜时 action 禁用（H 也不响应）；清空或替换滤镜链会自动取消原图状态；
  Tool 菜单不追加该 action；仍不写回 `Canvas.pixmap`。
- **导出所有图像与 json**：窗口「导出...」使用当前工作链（未确认的编辑也生效），
  处理 `widget.image_list` 的全部图像；在所选目录下创建
  `<源根目录名>_filtered/`，保留相对子目录，并把每张图的边车 json 复制到
  对应位置；只读取源文件，目标等于任一源文件时拒绝；目标已存在时先确认覆盖。
  输出为 8-bit RGB/RGBA，JPEG 质量 95；没有 json 的图像只导出图像并汇总提示。
- **像素值过滤**：逐通道，边界含；`low <= v <= high` 保留，否则置 `fill`；默认 0/255/0
  是无操作；UI 保证 `low <= high`。
- **直方图均衡化**：RGB→YCrCb 只均衡 Y，保留 Cb/Cr，灰度图输出仍精确灰度；直方图只统计
  未被排除的亮度值；排除值仍按 LUT 映射；全部排除或只有一个亮度级时返回原图。
- **高斯滤波**：`cv2.GaussianBlur` 作用 RGB，核大小取正奇数，σ=0 由核大小推导；alpha 不变。
- **梯度增强**：RGB→灰度后在亮度通道算固定 3×3 Sobel 梯度幅值，先按需高斯平滑；
  `mag = clip(mag * gain / 4, 0, 255)`，低于 threshold 的梯度归零；overlay 用固定橙红
  `(255, 64, 0)` 按 `alpha = mag / 255` 混合原图，gradient 模式输出三通道灰度；
  常量图 overlay 保持原样、gradient 全黑；alpha 仍由显示层保留。
- **QImage 转换**：使用 `Format_RGBA8888` 并处理 `bytesPerLine` 行填充；premultiplied 源先
  反预乘，半透明颜色不偏暗；alpha 与 devicePixelRatio 在 round-trip 中保留。
- **缓存与失败回退**：每个源 pixmap 至多缓存一个 filtered QPixmap（上限 2 项），失败也缓存
  null 标记防止逐帧重试；任何异常只让本轮回退原图，不影响图片数据。
- **预览基底**：取 `canvas.pixmap.toImage()`（当前显示、未套滤镜的像素，含已有的亮度/
  对比度调整），回退 `widget.image`；没有图片时窗口仍可编辑并确认，供之后打开的图片使用。
- **窗口生命周期**：非模态、每个 widget 一个实例；关闭/取消丢弃工作副本，确认后隐藏；
  重新打开时从 controller 读回生效链；窗口内「刷新」重新读取主窗口当前图。

### 测试

`python -m pytest -p no:cacheprovider tests/custom/filter_tool -v`（PyQt6 offscreen）。
纯算法、QImage 转换、paint 钩子、真实 Canvas 渲染、「显示原图」action 的点击切换、
单键 H 的元数据（WindowShortcut / 注册到 widget / 不在 Tool 菜单）与状态同步、
梯度增强的叠加/灰度/阈值/非法模式、导出目录命名/批量写入/边车 json
复制/取消/冲突/对话框流程、窗口列表/参数/确认与 launcher 均有覆盖。

### 已知坑

- `Canvas.pixmap` 被画笔/魔棒/标注编辑读取，所以滤镜结果绝不能被持久写回该属性；
  只能在 `paintEvent` 内临时替换并在 `finally` 还原。
- 缓存键必须同时包含 `cacheKey`、尺寸、版本和 dpr；只按尺寸缓存会在换图后命中旧结果。
- 亮度/对比度本身就是显示层替换，滤镜在其之后合成；预览基底也包含它，因此预览与画布一致。
- 大图首帧与参数预览是同步处理（只算一次，之后缓存）；不缩图、不跨线程。
- navigator 缩略图、预览/裁图工具窗口、文件列表缩略图不套滤镜（各自有独立显示管线）。
- 16-bit 图片按 Qt 显示层的 8-bit 处理；原始 16-bit 数据不变。
- 链不持久化；重启应用后默认无滤镜，避免下次启动意外带滤镜。
- 梯度增强只在亮度通道计算，等亮度但色相不同的边界可能较弱；默认 `gain=3.0`、
  `smooth=1.0`、`threshold=0`，噪声大时可提高平滑或阈值。Sobel 固定 3×3；
  1×1/2×2 等极小图的梯度为 0（overlay 原图、gradient 黑图）。
- 「显示原图」action 在 `populate_mode_actions` 之后追加到 `widget.tools`；它不再
  加入 Tool 菜单，单键 H 通过 `widget.addAction` 注册在同一个 action 上，不要另建
  QShortcut，否则勾选状态会分成两份。当前上游只在初始化时重建工具栏，若未来运行期
  重建，需要像 smudge_tool 一样包装恢复。
- 无生效滤镜时「显示原图」action 禁用，H 也不会响应；清空或替换滤镜链会自动取消
  原图显示，避免按钮勾选但没有滤镜生效。单键 H 不在设置页的可配置快捷键表中；
  若用户把别的 action 自定义成 H，Qt 会出现 ambiguous shortcut。
- `LabelingWidget.actions` 是上游 `utils.Struct`，会遮蔽继承来的
  `QWidget.actions()`；判断 action 是否已注册要用
  `QtWidgets.QWidget.actions(widget)`，不能写 `widget.actions()`（启动即
  `TypeError: 'Struct' object is not callable`）。测试的 FakeWidget 已模拟该遮蔽。
- 导出会按 EXIF 方向摆正后重编码（GIF 只写首帧），因此输出像素方向/编码可能与源文件
  的原始字节不同；源文件本身只读。边车 json 只复制、不改写；没有 json 的图只导出
  图像，并在完成提示中给出缺失数量。
- 导出的 json 来自磁盘上的边车文件（或 `output_dir` 中的同名 json）；当前尚未保存
  的标注不会被自动写入，导出前请先保存。
- 导出在所选目录下创建 `<源根目录名>_filtered/`；已有同名文件（图像或 json）时
  询问覆盖；目标路径等于任一源文件时永远拒绝。同步执行并逐张 `processEvents`，
  超大数据集期间界面仍可能阶段性忙。

## yolo_to_labelme

### 职责

Tool 菜单「YOLO 转 LabelMe」：选一个导出的 YOLO 数据集目录 + 一个 class.txt，
把每张图对应的同名 .txt（`class cx cy w h` 归一化检测框，或成对坐标的多边形）
还原成图片旁的 labelme json。

输入是 **YOLO**，不是 COCO：最初的需求写的是 COCO，用户随后用
`C:/Users/zhoujin/Desktop/dataset/五轴/finished/side_collapse/labels`
（图片 + 同名 txt，类别名在 `label.txt`）澄清，本轮按 YOLO 落地；COCO 仍由
Upload 菜单的 Upload COCO Annotation 与 CLI 的 `coco2xlabel` 任务处理。

### 代码与体量

`anylabeling/custom/yolo_to_labelme/`（6 个文件 1186 行：`yolo_core.py` 450、
`dialog.py` 494、`conversion.py` 105、`installer.py` 64、`__init__.py` 40、
`launcher.py` 33）；测试 `tests/custom/yolo_to_labelme/`（5 个文件 1017 行）。
（口径：目录内全部 `*.py`，wc -l，2026-10-30。）

### 入口符号

`anylabeling.custom.yolo_to_labelme.install_yolo_to_labelme`（幂等）、
`launch_yolo_to_labelme`（每 widget 复用一个窗口）、
`yolo_core.scan_dataset` / `load_class_names`、`conversion.convert_pairs`、
`dialog.YoloToLabelmeDialog`。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- `anylabeling/views/labeling/label_widget.py`：
  `from anylabeling.custom.yolo_to_labelme import install_yolo_to_labelme`
- `anylabeling/views/labeling/label_widget.py`（`LabelingWidget.__init__`）：
  `install_yolo_to_labelme(self)  # YOLO 转 LabelMe`
- 软挂载：`widget._yolo_to_labelme_dialog` 由 `launch_yolo_to_labelme` 持有，
  `destroyed` 时清空；Tool 菜单 action 由 installer 在运行时追加
  （`menus.tool.addAction`），不进入上游菜单元组。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | Tool 菜单挂载 |
| `anylabeling.views.labeling.utils.qt.new_action` | direct | 创建 QAction |
| `LabelConverter.classes` | direct | 写入 class.txt 解析出的类名表 |
| `LabelConverter.yolo_to_custom` | direct | 检测框 / 分割多边形的转换与落盘 |
| `LabelConverter.yolo_obb_to_custom` | direct | OBB 的转换 |
| `LabelConverter.get_image_size`、`save_json`、`reset` | transitive | 由 `yolo_to_custom` 内部调用 |

### 行为级契约（不可机器校验）

- **布局**：根目录的 images 与 labels 子目录 -> split；选中的目录名为 `images`
  且同级有 `labels` -> split；其余递归平铺，先找同目录同名 txt，再把最近的
  `images` 路径段换成 `labels` 找。split 里忽略 `labels/` 下的图片。
- **配对**：一图一 txt（同 stem）；没有 txt 的图片只计数；只有 txt 没有图片的
  只计数；同一目录两个图片同 stem（`a.jpg` / `a.png`）-> 输出冲突，整批禁用。
- **class.txt**：`utf-8-sig`、逐行 strip、空行丢弃、允许重名、全空报错；行号即
  YOLO 的 class index。
- **格式**：自动 = 5 列为检测框、>5 且坐标成对为多边形；显式模式与列数不符的
  文件记为无效；OBB 必须手选（9 列与 4 点多边形在自动模式下无法区分）。
- **输出**：`<图片目录>/<stem>.json`；已存在默认跳过，勾选「覆盖」才改写；
  空 txt 写成空 shapes；缺 txt / 非法行 / 类别越界 / 图片读不了 -> 该文件失败，
  其它文件继续；已完成的部分不回滚、不删除。
- **执行**：不启线程，逐张转换 + `processEvents`；转换期间禁用窗口并拒绝关闭；
  不写 QSettings、不记上次目录、不复制图片、不修改源图片。
- **复用上游**：标签文件结构、坐标换算和落盘全部交给
  `anylabeling/views/labeling/label_converter.py` 的 `LabelConverter`，本功能只
  做扫描、校验、调度与展示；不新增 schema。

### 测试

`python -m pytest -p no:cacheprovider tests/custom/yolo_to_labelme -q`
（需 PyQt6、Pillow、cv2/numpy：转换测试会走真实的 `LabelConverter`）。
本机 75 例全绿（core 34 / convert 11 / dialog 16 / install 14）。

### 已知坑

- 多空格或 Tab 分隔的 txt 会被扫描判为无效：上游 `yolo_to_custom` 按单个空格
  切分，本工具不做静默纠正。
- OBB 与 4 点多边形都是 9 列；自动模式按多边形处理，OBB 必须手选。
- split 只认 `images` / `labels` 这两个目录名，`images_processed` 之类不会自动配对。
- 覆盖已有 json 时上游 `save_json` 直接写盘（非原子）；中途失败可能留下半文件。
- 大数据集在主线程跑，每张之间 `processEvents`，超大目录期间界面仍可能阶段性忙。

## cluster_analysis

### 职责

Tool 菜单「聚类分析」打开非模态子窗口：对所选图片目录（及其子目录）扫描
`图片 + 同名 LabelMe json`，用 DINOv2 特征做训练前数据体检——重复/近重复、
类内离群与疑似错标、无监督聚类、类别混杂与候选新类，并导出复核清单。

**固定分析口径（不可配置）**：图片有至少一个有效标注目标 → 每个目标裁剪一个
特征样本，不再对整图提特征；图片没有任何有效目标（无 json / json 无 shapes /
shapes 全无效）→ 对整张图提取一个背景样本。目标级与背景级样本分别做重复、
聚类与统计，结果页用「目标 / 背景整图」浏览切换器查看。

工具只读：不修改图片与 json、不删除文件、不自动改标签；所有写盘只发生在
模型缓存、特征库与用户选择的报告目录内。

**结果页预览**：聚类页与重复组页的目标样本缩略图取标注框周围的方形上下文
（bbox 长边 ×2，最少 48px，clamp 到图片），缩放填满缩略图，并把标注框以绿框
画回（每边外扩 5 显示像素、线宽 2px），因此细长缺陷也能带背景看清；背景整图
样本显示整图且不画框。聚类页的缩略图网格按**图片**去重：同一张图有多个目标落在
同一簇时只显示一张缩略图（保留该图在此簇内 bbox 面积最大的目标），详情与成员行
显示「N 个成员（M 张图片）」，避免同一张图重复出现；重复组页也在分析阶段按图片
合并（见 R20），组内每张图只显示一张代表卡；问题页（本样本 + 近邻）仍按样本逐个
显示。问题页选中一行时，在表格下方预览区并排展示该
样本与最近 3 个近邻（标题带余弦相似度，双击缩略图可在主窗口打开对应图片）。

**结果页大图预览**：聚类页右侧、重复组页右侧、问题页近邻列表右侧各有一块大图
预览；选中缩略图/成员后显示整图：目标 bbox 为绿色，同一张图里其它标注目标用
蓝色框标出；结果是页工具栏有「自动聚焦目标」可勾选按钮（默认开）：开启时选中
样本后自动把目标居中并放大到预览区约 1/3（受 1~6× 缩放上限约束），关闭后首次
显示直接从 1× 整图开始；支持滚轮按固定步长缩放（1×~6×，不强制落在 1×）、
拖动平移，双击或右键/Esc 复位到 1×（整图居中，不回到聚焦视图）；**选中图片会
自动在主窗口打开**
（主窗口 dirty 或设置了输出目录时跳过并提示），不必再手动切回主窗口。

**标记删除与导出数据**：聚类 / 重复组 / 问题三处缩略图支持右键菜单，当前唯一
菜单项为「标记删除 / 取消标记删除」；标记单位是图片（`image_relpath`），不修改数据集。
被标记图片在三处缩略图上显示半透明遮罩 +「已标记删除」，标题变红，大图预览显示红色
角标并在详情行标注，工具栏显示「已标记删除 N 张」。结果页工具栏「导出数据...」把
本次扫描到的图片与同名 json 打包为 zip：zip 内分两个顶层目录，未标记图片进 `valid/`、
被标记图片进 `deleted/`，两者都保留数据集内相对目录结构，无 json 的图片只打包图片；
先写 `<zip>.part`、成功后原子换名，取消/失败时半成品移入 `%TEMP%\dsh-trash`。

**拆分训练/验证集（YOLO 检测）**：结果页工具栏「拆分数据集...」打开模态窗口，按
「重复组优先、聚类其次、单图最后」拆分本次分析覆盖的未标记图片；三个参数是目标
验证集比例、比例下限、比例上限。最终实际验证占比必须落在上下限内，否则拒绝写 zip；
严格保底导致比例无法满足时也会在预览红字说明。导出 zip 根目录为 `data.yaml` 与
`class.txt`，下面 images 与 labels 两个目录，各自再分 train/val，背景图写空
`.txt` 作为负样本；标签由分析样本生成（HBB），不重新解析 json；**类别文件必填**，
可用「选择...」浏览，也可直接把文件拖入类别文件输入框；按文件行号固定 YOLO
类别 ID（未选择时不能导出）；随机 seed 沿用分析 seed，拆分参数不持久化。

**目录拖拽**：可以把文件夹直接拖到窗口任意位置或配置页，立即成为数据目录并触发
扫描；拖入图片文件时取其所在目录；拖入其它文件不接收。分析/模型下载进行中拒绝拖拽
并提示（避免换目录打断当前运行）。

**参数说明**：配置页每个参数（裁剪、采样、推理、重复/离群/聚类）都在参数名与输入
框上带悬停说明，顶部有提示行；说明文本集中在 `config_page.PARAM_TIPS`。

### 代码与体量

`anylabeling/custom/cluster_analysis/`（36 个 `.py` / 17,733 行）：顶层
`types.py`、`config.py`、`settings.py`、`indexing.py`、`geometry.py`、
`preprocessing.py`、`model_store.py`、`embedder.py`、`feature_store.py`、
`pipeline.py`、`worker.py`、`report.py`、`zip_export.py`、`split_export.py`、
`bridge.py`、`installer.py`、`launcher.py`、`__main__.py`；`analysis/`
（6 个：vectors / duplicates / outliers / clustering / summary / `__init__`）；
`ui/`（11 个：dialog / config_page / results_page / progress_page / thumbnails /
scatter / reanalysis_dialog / big_preview / split_dialog / scan / `__init__`）。
测试 `tests/custom/cluster_analysis/`（29 个 `.py` / 11,204 行 / 489 个用例）。

### 入口符号

`anylabeling.custom.cluster_analysis.install_cluster_analysis`（幂等，运行时把
Tool 菜单项追加到 `widget.menus.tool`）、
`anylabeling.custom.cluster_analysis.launch_cluster_analysis`（单实例窗口）、
`anylabeling.custom.cluster_analysis.pipeline.run_analysis`（无 Qt 的纯函数
流水线，CLI 与冒烟复用）、
`anylabeling.custom.cluster_analysis.split_export.build_split_plan`（无 Qt 的
训练/验证拆分计算，返回 `SplitPlan`）、
`anylabeling.custom.cluster_analysis.split_export.export_split_zip`（把
`SplitPlan` 写成 YOLO 检测 zip）。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

- 模块级 import：`from anylabeling.custom.cluster_analysis import install_cluster_analysis`
- `LabelingWidget.__init__` 的 install 段：`install_cluster_analysis(self)`
- 软挂载：`widget._cluster_analysis_action` 由 `install_cluster_analysis` 持有
  （重复安装复用同一个 action）；`widget._cluster_analysis_dialog` 由
  `launch_cluster_analysis` 持有，窗口销毁时清空（反复点菜单只开一个窗口）。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.menus` | direct | 运行时把 action 追加进 Tool 菜单 |
| `LabelingWidget.error_message` | direct | 启动失败/异常兜底提示 |
| `LabelingWidget.load_file` | direct | 结果双击在主窗口打开对应图片 |
| `LabelingWidget.dirty`、`LabelingWidget.output_dir` | direct | 打开主窗口前的只读闸门（避免丢失未保存标注 / 绕过输出目录） |
| `anylabeling.views.labeling.utils`（`qt.new_action`、`qt.new_icon_path`） | direct | 创建菜单动作与图标 |
| `anylabeling.config.get_work_directory` | direct | 模型缓存、特征库与默认报告目录的根 |
| `anylabeling.services.auto_labeling.engines.OnnxBaseModel` | direct | ONNX 会话（与上游同一 provider/设备约定） |
| `anylabeling.app_info.__preferred_device__` | direct | 默认推理设备 |

### 行为级契约（不可机器校验）

- R1 **只读**：数据集目录只被读取；图片与 json 不写、不删、不移动；建议只导出。
- R2 **挂载最小化**：上游只允许 2 行（import + install 调用）；菜单项由 installer
  运行时追加，不进入上游菜单元组，不新增上游方法。
- R3 **启动惰性**：包 `__init__` 只导出惰性包装函数；对话框、onnxruntime、
  numpy 均在函数体内 import，应用启动不付额外代价。
- R4 **固定口径**：有目标 → 仅逐目标裁剪；无目标 → 整图；不存在范围开关。
- R5 **缓存键**：`feature_key = sha256(PREPROCESS_VERSION|model_id|image_sha1|scope|crop_spec)`，
  `crop_spec = kind | shape_type | bbox | pad_ratio | min_object_px | input_size`；
  label 不参与键，因此只改标签时特征复用；bbox / 外扩比例 / 最小目标尺寸 /
  输入尺寸 / 模型变化必须失效。
- R6 **线程生命周期**：ONNX 会话只在 worker 线程创建与使用；取消后断开信号并
  保留引用；窗口关闭时 `cancel + wait(3000)`，超时走 orphan 集合，绝不让
  QThread 在运行中被销毁。
- R7 **打开主窗口不弹模态**：主窗口 `dirty` 或 `output_dir` 非空只写状态行并跳过。
- R8 **导出**：目录重名自动追加序号；拒绝导出到数据集目录内部；不覆盖已有文件。
- R9 **删除政策**：**特征缓存清理按用户明确要求直接删除数据库文件（不可恢复，不进入
  dsh-trash）**；其余临时/损坏文件（模型损坏副本、下载中断的 .part）仍移动到
  `%TEMP%\dsh-trash\<时间戳>` 并在界面回显路径。
- R10 **阈值不可跨模型复用**：换模型变体后重复/离群阈值需重新校准（结果页提供阈值
  滑块与计数预览，无需重跑模型）。
- R11 **重复边与图片级合并**：目标级只用 embedding kNN 边（同一张图多个目标按文件
  哈希会被误判，故目标级不加 exact-file 边）；背景级（每图恰好一个样本）额外追加
  完全相同文件的边。所有样本级组件随后按 `image_relpath` 合并：共享同一张图片的
  组件并成一组，因此一张图最多出现在一个重复组；合并后只保留图片数 >= 2 的组
  （同一张图内部的近重复标注不再列为重复组）。混合组（exact-file 与 embedding）
  kind 记 embedding，全部来自 exact-file 才记 exact-file。
- R12 **大样本说明**：单级样本数很大时 kNN/聚类为 O(n^2) 级别，本版本不做自动抽样
  （见已知坑）；界面进度与报告会显示真实样本数，建议先用 max_images 截取或分目录分析。
- R13 **拖拽语义**：目录 → 本身；图片文件 → 其所在目录；其它文件不接收。拖拽入口在
  主窗口（QDialog）与配置页两处，分析/下载进行中拒绝拖拽。拖拽后自动切回配置页并
  显示"已载入数据目录"。
- R14 **预览上下文与标注框**：目标样本缩略图取 bbox 周围的方形上下文（边长 =
  bbox 长边 × `PREVIEW_CONTEXT_SCALE`(2.0)，下限 `MIN_CONTEXT_PX`(48px)，再
  clamp 到图片），缩放到填满缩略图盒（允许放大），再把 bbox 以 `BBOX_COLOR`
  绿框画回（每边外扩 `BBOX_MARGIN_PX`=5 显示像素、线宽 `BBOX_WIDTH`=2）；
  None/非法/退化/越界框回退整图，背景整图样本一律显示整图且不画框；聚类页、
  重复组页与问题页近邻预览共用同一规则。
- R15 **近邻信息**：离群问题 `OutlierHit` 携带 `nearest` / `nearest_sims`（最多
  `analysis.outliers.NEAREST_NEIGHBOURS = 3` 个、余弦相似度降序、round 4 位）；
  离群阶段 kNN 只计算一次（k = max(knn_k, 3)），问题页与 report.json 的
  outliers 条目（`asdict`）直接消费。
- R16 **大图预览**：聚类/重复组/问题三处的选中样本显示整图；目标 bbox 为绿框、
  同一张图的其它标注目标为蓝框（来自同名 LabelMe json，按 `geometry.shape_bbox`
  转换，按 image_relpath 缓存解析结果）。显示后自动聚焦：目标居中且占预览区
  约 1/3（`FOCUS_TARGET_RATIO`），缩放上限 `MAX_ZOOM`=6，并允许最多 35% 的空白
  边距（`FOCUS_EDGE_SLACK`）保证图片边缘的目标也能居中；重绘只发生在预览层，
  不改变特征/样本/报告。用户可滚轮按固定步长缩放（1×~6×，clamp 在 1× 与
  `MAX_ZOOM`，不强制落点）、拖动平移，双击或右键/Esc 复位到 1× 整图视图；尺寸
  为 0 的样本不画框。用户选中样本时自动经
  `bridge.open_in_main_window` 在主窗口打开（dirty 或输出目录时跳过并写状态行，
  不弹模态），重建/切换 scope 期间的自动选中由 `_suppress_open` 抑制；三处预览
  共用一个 loader（`BIG_CACHE_LIMIT` 条 LRU、`BIG_THUMB_SIZE` 解码上限），异步
  加载、旧 token 丢弃。自动聚焦只在载入样本时发生（`set_focus_on_load`），可用
  结果页工具栏「自动聚焦目标」按钮开关（默认开、不持久化，只影响首次显示）；
  双击/右键/Esc 后停在 1× 整图视图，重新选中样本才会再次聚焦。
- R17 **聚类缩略图按图去重**：聚类页缩略图网格中每个簇内每张图片只显示一次：同一
  图片的多个目标样本落在同簇时合并为一张卡片，保留 bbox 面积最大的目标
  （`_target_area`），因此细长/小目标不会顶掉大目标；成员计数（簇列表、详情）仍
  使用样本数，图片数不同时详情与成员行标注「（M 张图片）」。按 `image_relpath`
  判定同图；同一图片的目标分属不同簇时各簇各显示一次（簇是独立复核单位）。重复组
  页（成对相似）与问题页（本样本 + 近邻）不合并，仍按样本显示。
- R18 **标记删除与遮罩显示**：聚类 / 重复组 / 问题三处缩略图右键弹出单动作菜单，
  未标记时文案「标记删除」、已标记时「取消标记删除」；右键不改变选中项、不触发
  「选中即主窗口打开」，大图预览的右键仍是复位到 1×（R16 不变）。标记键是图片
  `image_relpath`：同一张图在三处网格的所有卡片同时显示半透明遮罩 +「已标记删除」
  并把标题变红，大图预览显示红色角标、详情行追加「已标记删除（导出到 deleted/）」；
  工具栏计数「已标记删除 N 张」与状态行即时更新。标记只存内存：不写数据集、不写
  报告、不重新分析；`set_result` 时同数据目录且新结果仍含该图片则保留（重新分析不
  丢标记），数据目录变化、结果清空或图片不在新结果中则丢弃；关闭窗口即丢失，不写
  QSettings。
- R19 **数据 zip 导出（valid/ + deleted/）**：工具栏「导出数据...」把本次扫描到的
  图片与同名 json 打包为 zip，zip 内分两个顶层目录：未标记图片进 `valid/`、被标记
  图片进 `deleted/`，两者都保留数据集内相对目录结构（arcname 用正斜杠）；无 json 的
  图片只打包图片，json 按字节原样复制；缺失的图片跳过并计数，缺失的 json 只影响计数。
  数据源是 `result.dataset.records`（`max_images` 截断时只含已分析子集；records 为空
  时回退 dataset.samples 去重）；只有 valid 与 deleted 都为空时才拒绝导出，全部图片
  都被标记时仍导出一个 valid/ 为空、deleted/ 有内容的 zip。默认文件名
  `<目录名>_export_<YYYYmmdd_HHMMSS>.zip`。目标路径不允许位于数据目录内部；重名不
  覆盖，自动 `_2`/`_3` 后缀；保存对话框关闭系统覆盖确认。写入 `<zip>.part`，成功后
  `os.replace` 原子换名；取消或失败保留 `.part`，由弹窗经
  `model_store.move_to_trash` 移入 `%TEMP%\dsh-trash`；导出进行中禁用按钮、拒绝
  二次导出与关窗；zip 内不写 manifest、classes 或报告。
- R20 **重复组按图片显示**：分析阶段按图片合并后，重复组表格第二列为「图片数」
  （组内不同 `image_relpath` 数量，等于选中组后网格里的卡片数）；组内每张图片只
  显示一张代表卡，取 bbox 面积最大的目标；标签分布与「跨类」按代表标签重算，
  数量之和等于图片数。排序与 `group_id` 按图片数降序、再按样本数降序。组内数据
  成员仍是全部目标样本，因此报告 duplicates.csv 的 members/size 仍按样本（size=组内
  样本数），与界面的「图片数」口径不同；阈值预览可传 samples 让「受影响」同样只
  统计图片数 >= 2 的组件。
- R21 **拆分为 YOLO 训练/验证集**：结果页「拆分数据集...」打开模态窗口，三个输入
  为目标验证集比例 T、比例下限 L、比例上限 U（默认 20% / 10% / 30%）；比例分母是
  **图片数**（不是样本数/目标框数）。候选集等于数据 zip 的 valid（本次扫描 records
  中未标记且图片存在的图片，`max_images` 截断时只含已分析子集），已标记删除的图片
  不参与；缺失图片跳过并计数。重复组先整组分配，绝不跨集；存在重复组时训练/验证
  各至少 1 组，只有 1 个重复组直接拒绝；没有重复组时跳过该阶段。随后处理排除重复组
  后仍有 >= 2 张图的簇：每簇训练/验证各至少 1 张；只有 1 张图的簇、未聚类图片进入
  最后池，先按目标比例补足再随机进训练/验证；剪枝后不足 2 张的重复组剩余图片先回到
  所在簇（簇仍 >= 2 张就按簇拆，只有簇也只剩 1 张才进最后池）。多图簇
  硬保底或整组粒度导致最终占比超出 [L, U] 时先做只动池图片、超保底簇图片或整组（来源
  侧仍 >= 1 组/边）的边界修复；修复后仍越界则拒绝导出，并显示实际张数/占比与限制来源。
  T 只是分配时的趋近值，实际占比只要落在区间内即可；低于下限与高于上限都拒绝。随机
  使用分析配置 seed（相同结果+参数+seed 得到同一划分）。YOLO 标签由分析样本
  （`dataset.samples` 的 object scope）生成：class_index cx cy w h 六位小数、坐标
  clamp 到 0..1、零面积框跳过；背景图写空 txt；同组形状沿用扫描阶段的合并结果；
  `max_objects_per_image > 0` 时只含分析保留的目标并在窗口警告；两图同目录同 stem
  （大小写不敏感）会冲突时拒绝并指出图片。没有目标标签或没有任何可转换目标框时拒绝。
  **类别顺序**：窗口必须选择一个类别文件（UTF-8，每行一个非空类别，不能重复；
  可用「选择...」浏览，也可直接把文件拖入输入框；第 1 行是 YOLO 类别 0）；
  按文件行号编号，数据集中的标签必须全部包含，缺失直接
  拒绝，文件里额外的类别允许保留（用于和已有 YOLO 模型对齐）；未选择类别文件时
  窗口禁用导出，不再自动排序。zip 根目录写 `data.yaml`
  （train/val、nc、names；**不写 path**，以 yaml 所在目录为根，解压到任意位置可直接
  训练；文件头注释记录实际比例/区间/seed）和 `class.txt`（每行一个类别，顺序与
  `data.yaml` 的 names 完全一致；YOLO 训练实际读 data.yaml，class.txt 供外部流程/
  人工核对）。目录为 images 与 labels 两个顶层目录（各自 train/val 子目录），保留
  数据集内相对路径，arcname 用正斜杠。默认名 `<数据集名>_yolo_split_<YYYYmmdd_HHMMSS>.zip`；重名自动
  `_2`；拒绝保存到数据目录内部；先写 `.part` 成功后原子换名，取消/失败移入
  `%TEMP%\dsh-trash`；导出中禁用按钮、拒绝二次导出和关窗。拆分参数不持久化；
  不做 manifest、分割/OBB/pose 或 CLI 拆分。

### 测试

`python -m pytest -p no:cacheprovider tests/custom/cluster_analysis -q`
（Python + PyQt6 offscreen；不联网、不下载模型——流水线测试注入 FakeEmbedder）。
实测 489 passed（约 24 秒）；契约自检 `python3 tests/custom/test_fork_contract.py`
普通与 `XAL_CONTRACT_STRICT=1` 严格模式均 PASS。

真机 E2E（主会话验证）：TEMP 合成 13 个样本的数据集（有目标/无目标/tags/重复副本），
用 cached onnx-community/dinov2-small 模型（88.5 MB，sha256 校验）跑
`python -m anylabeling.custom.cluster_analysis --dataset ... --export ... --quiet`：
0.6 秒完成，8 个报告文件齐全，目标级近重复组 2 组、背景级完全相同文件组 2 组，
samples.csv 13 行；模型冷下载实测 194 秒（hf-mirror，约 0.46 MB/s）。
2026-11-02 预览 UI 真机 E2E（主会话）：TEMP 合成 18 目标 / 2 背景数据集（含 4 个
细长条缺陷 b0 类），真 DINOv2 pipeline + offscreen 渲染结果页：聚类页 14 成员网格
0 重叠、切换簇后截图字节级一致；细长条目标显示为 160×160 方形上下文图（不再是一条
细缝）并带绿框；重复组页同样；问题页选中行下方 4 个缩略图（本样本 + 近邻 1-3，
相似度 0.97/0.96/0.93）。大图预览：打开即自动聚焦（目标居中、占预览区约 1/3，
a0_two 双目标样本聚焦到 ×1.38），同一张图的另一目标用蓝框标出；滚轮缩放到 ×1.95
后 bbox 仍跟随，缩小按 1.25 步长逐级变化、双击复位到 1× 整图；关闭工具栏
「自动聚焦目标」后选中样本首次显示为 ×1.0，重新勾选立即回到聚焦视图（×1.18）；
重复组页与问题页右侧预览同样加载成功；聚类缩略图同图去重：a0_two 的双目标落在
同一簇，簇 #0 由 14 个成员显示为 13 张卡片（a0_two 只出现一次，保留 bbox 更大的
`object:a0_two.jpg#1`），详情显示「14 个成员（13 张图片）」，遍历所有目标簇均无
重复图片。
2026-11-02 标记删除 + 有效数据 zip 真机 E2E（主会话）：同一 TEMP 数据集（19 条
records、36 个文件）真 DINOv2 pipeline + offscreen 结果页：标记 a0_01_copy 与
b0_strip_01 后，簇页 / 重复组页对应卡片显示半透明遮罩 +「已标记删除」且标题变红，
大图预览红色角标「已标记删除 · 导出到 deleted/」、详情行同步；工具栏「已标记删除
2 张」，右键菜单文案在标记前后分别为「标记删除」「取消标记删除」；导出 zip 共 36 个
条目 = `valid/` 17 张图片 + 15 个 json、`deleted/` 2 张图片 + 2 个 json（默认名
`<目录名>_export_<时间戳>.zip`，状态行「有效 17 张图片 + 15 个 json；已删除 2 张图片
+ 2 个 json」），namelist 与 records 推演完全一致；导出前后数据集 36 个文件 sha1
不变（只读）。
2026-11-03 重复组图片合并真机 E2E（主会话）：同一 19 条 records 数据集真 DINOv2：
目标级 3 个重复组，#0 为样本 10 / 图片 9（a0_two 的两个目标样本合并成一张代表卡，
保留 bbox 更大的 `object:a0_two.jpg#1`）；表格行 `[#0, 9, 否, 0.96 - 1.00, a0 9]`，
表头第二列为「图片数」，网格 9 张卡与图片数一致；遍历所有组确认没有任何图片出现在
两个重复组里；提示行显示「3 个重复组（按图片合并，同一张图只显示一张卡片）」。
既有回归 `edit_extras`（15 例）与 `ensure_label_file`（40 例）通过，应用 offscreen
启动冒烟 exit 0。
2026-11-03 训练/验证拆分真机 E2E（主会话）：TEMP 合成 26 条 records（24 张有目标 +
2 张背景，含 4 组完全重复图），真 DINOv2 pipeline + offscreen 拆分窗口：真实分析得到
4 个重复组（共 24 张，组内 6 张），标记删除 1 张背景图后候选 25 张；选择由数据集
标签生成的类别文件（a0..b3）后，目标 20% / 下限 10% / 上限 30% 下计划训练 19 张、
验证 6 张（实际 24.0%，8 类，训练/验证目标框 18/6），窗口预览显示「类别来自类别文件」、
导出按钮可用；导出的 zip 共 52 个条目 = train 19 图 + 19 txt、val 6 图 + 6 txt、
根 `data.yaml` 与 `class.txt`；yaml.safe_load 得到 train/val/nc/names 且无 path，
class.txt 为 a0..b3 共 8 行、顺序与 names 一致；背景图 txt 为空，选中重复组均完整在
同一侧，无图片同时出现在 train/val，数据集文件 sha1 不变。另有合成算法探针（4 个重复
组 + 4 个多图簇 ×4 图 + 2 背景）验证多图簇每边 >= 1、重复组整组与 23.1% 实际占比；
真实同色图片会被重复检测合并成重复组，因此多图簇路径主要由 test_ca_split_export.py
的 30 个用例覆盖。本机未安装 ultralytics，未执行真实训练，只验证 YAML/目录结构。

### 已知坑

- onnxruntime 会话不可跨线程共享：推理会话必须在 worker 线程创建与使用。
- QThread 在运行中被销毁会让进程 abort：取消后必须断开信号、保留引用，窗口
  关闭要 wait 或 orphan。
- 读图必须用 `bytes + PIL`（非 ASCII 路径安全）；不做 EXIF 自动旋转，与主窗口
  显示口径一致，含 EXIF 方向的图片会在扫描警告里列出。
- 模型来源为 hf-mirror（本机实测可达）；直连 huggingface.co 会超时，可配置
  `XAL_DINOV2_MIRROR` 或选择本地 ONNX 文件。
- QSettings 与其他自研功能共用 `("anylabeling","anylabeling")` store，所有键必须
  带 custom/cluster_analysis/ 前缀；数据集/导出目录有意不持久化。
- 单级样本数大（>50,000）时 kNN/聚类为 O(n^2) 级别，本版本不自动抽样；大数据集建议
  先用 max_images 截取或按子目录分开分析。report 导出时还会为样本表重算一次 kNN 与
  类质心统计，导出耗时随样本数增长。
- 层次聚类（agglomerative）只在 n<=5000 时可用（scipy O(n^2) 距离矩阵），超过会回退
  k-means 并写 warning；silhouette 最多采样 2000 点，自动 k 为启发式结果。
- 缩略图缓存键 = 图片路径 + 裁剪框（不含 mtime），同路径文件被替换后需重启窗口才
  刷新；完全越界但格式合法的 crop 会按自身 key 缓存一张等价整图的缩略图（无害，
  仅多占一条 LRU）。预览上下文比例、框颜色/边距等常量不参与缓存键，调整这类
  常量后需重启窗口（缩略图只在内存 LRU 中）。
- 缩略图网格**不要退回 QListWidget 的 IconMode**：异步 setIcon 与
  `setUniformItemSizes(True)` 组合会在切换数据后出现图片/文字重叠、丢图或丢文字；
  现采用自写 FlowLayout + 固定尺寸 cell（图片 QLabel 与标题 QLabel 是兄弟控件，
  结构上不可能重叠），选中边框必须用 paintEvent 自绘——stylesheet border 会挤掉
  布局高度，正是旧实现 2px 重叠的来源之一。
- 目标缩略图会被放大以填满 160×160 框（LANCZOS），放大只影响预览、不参与特征；
  背景整图样本仍只缩不放。首屏 500 个 cell 一次性建控件、不做虚拟滚动（500 量级
  真机可接受）。
- 聚类页网格按 `image_relpath` 合并同一张图的目标样本（保留 bbox 面积最大的目标）；
  只按图片路径判断，因此同一张图的目标分属不同簇时会在各簇各出现一次，这是有意的
  （簇是独立复核单位）；重复组页（成对）与问题页（本样本 + 近邻）不合并。
- 大图预览解码上限 `BIG_THUMB_SIZE`=(1024,1024)，三处共享 `BIG_CACHE_LIMIT`=24 条
  LRU；超大图放大后是缩略清晰度，但 bbox 用源图宽高映射、不受解码尺寸影响；
  源图宽高为 0 的异常样本不画框（不猜测）。
- 大图预览的自动聚焦受 `MAX_ZOOM`=6 限制（极小目标最多放大到上限）；聚焦会让
  目标居中并占预览区约 1/3，且允许最多 35% 空白边距（`FOCUS_EDGE_SLACK`），
  这样靠近图片边缘的目标也能居中，否则只能尽量居中。
- 「自动聚焦目标」按钮只影响结果页大图预览（默认开启、不写入 QSettings，窗口
  重新打开恢复默认）；关闭后首次显示为 1× 整图，双击仍是 1× 复位。
- 蓝色框来自同名 LabelMe json 的全部 shapes（`geometry.shape_bbox` 转换），无效
  形状跳过；json 读取失败时只画绿色目标框。框只标位置、不画标签文字。
- 大图预览的滚轮缩放（1~6×，固定 1.25 步长）/拖动平移只作用于预览控件，不改变
  任何数据与报告；双击或右键/Esc 复位到 1× 整图（不是聚焦视图），选中新样本时
  才重新自动聚焦。
- 选中图片会自动在主窗口打开（R7 闸门：dirty 或输出目录时跳过并提示）；分析
  结束后结果页重建时的默认选中不会自动打开（`_suppress_open`），避免一完成就
  跑图。
- 标记删除（R18）是纯内存状态：不写 QSettings、不写 sidecar，关闭窗口即丢失；重新
  分析同一数据目录保留，换目录/清空结果清空。大图预览右键仍用于复位 1×，右键菜单
  只在缩略图卡片上；右键不改变选中项、不触发「选中即主窗口打开」。
- 数据 zip（R19）的数据源是本次扫描的 records：`max_images` 截断时只含已分析子集；
  zip 内固定两个顶层目录 `valid/` 与 `deleted/`，无 json 的图片只打包图片，坏 json
  也按字节原样复制（按文件是否存在而非解析结果判断有效性）；zip 内不写
  manifest/classes/报告。全部图片都被标记时导出的是 `valid/` 为空、`deleted/` 完整的
  zip，只有两个目录都为空才拒绝。重名自动 `_2` 后缀（保存对话框关闭覆盖确认），不
  覆盖已有文件；取消/失败只留 `.part` 并由弹窗移入 `%TEMP%\dsh-trash`。
- 重复组按图片合并后：同一图片的目标样本只会出现在一个组；只有一张图片内的近重复
  标注不再列为重复组（报告/汇总同步减少）；组内数据成员仍是全部样本，界面「图片数」
  与报告 duplicates.csv 的 size（样本数）口径不同，见 R20。已有分析结果不会自动重算，
  需点「重新分析」（复用特征、不重跑模型）或重新分析后才应用新的分组。
- 拆分训练/验证集（R21）的比例分母是**图片数**，不是样本数或目标框数；标记删除、
  缺失图片会先排除，比例按剩余候选计算。目标 T 只是趋近值，实际占比在 [L, U] 内即可，
  但严格保底（重复组整组、每个多图簇两边各 >= 1）可能把实际占比顶到区间外，此时窗口
  直接拒绝并显示原因；不存在“尽量凑到目标”的二次抽样。空阶段（无重复组 / 无多图簇）
  跳过；只有 1 个重复组直接拒绝；单图簇、未聚类图片进入最后池，先补比例再随机；
  剪枝后只剩 1 张的重复组图片先回到簇阶段，只有所在簇也只剩 1 张才进最后池。
- 拆分标签来自本次分析样本（`dataset.samples` 的 object scope），不会重新读取 json：
  数据集在分析后被修改时，应先重新扫描/分析；`max_objects_per_image > 0` 时只导出
  分析保留的目标，窗口会警告，要完整标签请设为 0 后重新分析；`max_images` 截断时
  只拆分已分析子集。两个图片同目录同 stem（大小写不敏感）会让 YOLO 标签冲突，直接
  拒绝并指出图片。
- 类别文件是**必填的权威顺序**：未选择时窗口直接禁用导出；第 1 行就是类别 0，数据集
  标签必须全部出现在文件里，缺失会拒绝；文件允许包含数据集没有的额外类别（用于和已有
  YOLO 模型对齐）；空行、重复类别、空文件、非 UTF-8 都拒绝（空行会让行号与真实类别
  错位，不做自动跳过）。zip 里的 `class.txt` 与 `data.yaml` 的 names 顺序完全一致；
  外部流程若读 class.txt，以该文件为准即可。
- 拆分参数不写 QSettings、不做“重新随机”；seed 沿用分析配置 seed，同一结果+参数+seed
  得到同一划分。拆分依赖当前内存中的分析结果：关闭窗口或重启应用后需重新分析
  （特征缓存会复用、不重跑模型）才能再次拆分。zip 内不写 manifest/报告；
  `data.yaml` 故意不写 path，解压到任意位置以 yaml 所在目录为根；本机未安装
  ultralytics，E2E 只用 yaml.safe_load 与目录结构验证，未执行真实训练。
- `OutlierHit.nearest` / `nearest_sims` 是增量字段（默认空元组，旧构造兼容）；
  report.json 的 outliers 条目因 `asdict` 自动多出这两个键，报告 schema 版本未变，
  属向后兼容的增量字段。
- 「清理缓存」是**永久删除**特征缓存数据库（不可恢复，按用户要求直接删除）；其它内部
  移动（模型损坏副本、下载中断的 .part）仍移入 `%TEMP%\dsh-trash`。
- 参数说明是悬停 tooltip（标签与控件都带），没有额外的帮助窗口；说明文本改动集中在
  `config_page.PARAM_TIPS`。
- `low_res` 目前只是样本标记：写入报告 `samples.csv` 的 `low_res` 列（1/0），供人工复核
  筛选低清样本；不参与裁剪、模型输入、重复/离群/聚类，结果页也未画徽标。
- `min_object_px` 参与特征缓存键：调整它会让极小目标的特征重算（只改标签仍然复用缓存）。
- 「合并同组形状」按 LabelMe `shape.group_id`（主窗口「编辑 → 组 ID 管理器」设置）在
  **同一张图内**合并：bbox 取并集、代表 label 取 shapes 顺序中第一个成员的 label；
  同组内 label 不一致时后续成员的标签不会进入类别统计，建议标注时保证同组标签一致。
  关闭该开关则每个形状各算一个目标（同一实例可能被重复计数）。
- 模型变体切换后模型状态由主窗口刷新逻辑负责：配置页切换变体后如状态未更新，重新
  打开窗口或点一次"下载/重新下载"前的状态刷新即可（不影响开始分析时的实际校验）。

## target_inference

### 职责

通用目标推理筛选。输入 ONNX 模型、class.txt、数据目录、可选文件正则、
得分阈值和分类勾选；对数据目录中所有匹配正则的图片执行推理（不论有没有
同名 json），只保留 score >= 阈值（闭区间，含等于）且 label 属于勾选分类的
预测。只要图片至少有一个达标预测，就把原图和本次生成的同名 LabelMe json
复制到指定输出目录，所有命中数据平铺在同一层，不再保留子目录。

不再有背景图限制、工程目录、轮次、主窗口审查、DINO 去重、抽样或 zip 导出。
勾选缺陷类即可做缺陷筛查，勾选误报类即可做背景/误报筛查。
数据目录、ONNX 模型、分类表和输出目录输入框支持从文件管理器拖入；
目录框只接受目录，模型/分类框只接受文件。

### 代码与体量

anylabeling/custom/target_inference/（14 个 Python 文件，约 1847 行：
扫描/正则、模型校验、推理、目录输出、单页 Qt 窗口）；测试
tests/custom/target_inference/（12 个文件，约 1423 行）。

### 入口符号

- anylabeling.custom.target_inference.install_target_inference
- anylabeling.custom.target_inference.launch_target_inference
- anylabeling.custom.target_inference.ui.dialog.TargetInferenceDialog

### 挂载点与软挂载

- label_widget.py import：from anylabeling.custom.target_inference
  import install_target_inference
- LabelingWidget.__init__：install_target_inference(self)
- 软挂载：widget._target_inference_action（Tool 菜单运行时追加）、
  widget._target_inference_dialog（窗口复用）。
- 不打开主窗口、不读写 staging，也不依赖 load_file / save_labels。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| LabelingWidget.menus | direct | Tool 菜单项 |
| qt.new_action / new_icon_path | direct | 菜单 action 与图标 |
| engines.OnnxBaseModel、yolo.YOLO、app_info.__preferred_device__、opencv.qt_img_to_rgb_cv_img | transitive | model_validation.ModelRunner 的 ONNX 推理链 |

### 复用的自研模块

model_validation.inference.build_runner_pool/ModelRunner 与
onnx_meta.read_onnx_metadata/validate_meta。不依赖 cluster_analysis、
DINOv2 或训练集导出。

### 行为级契约

- 扫描阶段用线程池并发探测图片宽高/EXIF，默认线程数为 max(4, CPU 核数)，
  上限 8；结果仍按自然排序输出。
- CPU 推理默认使用 min(8, CPU//2) 个 runner，每个 runner 把
  intra_op 设为 CPU//workers（1~4），总线程数约等于 CPU 核数；
  16 核机器即 8 个 runner x 2 个 intra-op 线程。
- 设备自动选择：onnxruntime 提供 CUDAExecutionProvider 且设备管理器选择
  GPU 时使用 CUDA，否则用 CPU；GPU 只建 1 个 runner 避免显存重复；
  CUDA session 创建失败时回退 CPU；实际设备写入运行日志和结果。
- 路径输入框支持拖拽：数据目录、输出目录只接受目录；ONNX 模型、分类表
  只接受文件；拖入后与浏览选择走同一套后续联动。
- 文件过滤：对数据目录内的 POSIX 相对路径执行 re.search；留空为全部；
  非法正则或零匹配直接报错；匹配区分大小写。
- 所有匹配图片都推理，不论是否存在同名 json；源 json 不参与判断、不合并。
- 阈值是闭区间：score >= threshold 保留，等于阈值也保留。
- 分类筛选：class.txt 类名精确匹配，默认全选，至少一个；未勾选类的高分
  预测同样丢弃。
- 图片至少有一个达标预测才输出；输出目录中只有命中图片和同名 json。
- 输出平铺：所有图片和 json 直接放在输出目录根下；不同子目录的同名图片
  自动加 _2、_3 后缀，json 与 imagePath 同步改名；不复制源 json、不输出
  无命中图片、不接受非空输出目录、输出不能在输入目录内部。
- detect 模型写 rectangle（两个对角点），segment 模型写 polygon；
  任务从 ONNX 元数据自动识别。
- class.txt 决定类别名；模型内嵌 names 只告警；类别数必须一致。
- 模型只接受 .onnx；动态输入、非 detect/segment、类别数不一致、
  class.txt 为空或重复都阻止运行。
- 输出先写同级 staging 目录，成功后原子替换；取消/失败不留下最终目录
  或 staging。
- 源数据目录只读；不迁移、不删除旧工程数据。

### 测试

python -m pytest -p no:cacheprovider tests/custom/target_inference -v
（文件正则、扫描、阈值/分类过滤、LabelMe 生成、目录输出、模型校验、
worker/UI；不依赖真实 ONNX 或网络。）

### 已知坑

- 只支持固定输入导出的 ONNX；dynamic 导出会在校验或构建 runner 时报错。
- GPU 推理需要安装 onnxruntime-gpu 与匹配的 CUDA 运行库；CPU 版
  onnxruntime 不会检测到 CUDA，始终走 CPU。
- CPU 默认按核数并行，8 个 runner 会各自持有一份 ONNX session，内存占用
  明显高于串行；内存紧张的机器可降低并发。
- 阈值低于 0.25 时，内部把 YOLO 的 conf_thres 临时降到 min(0.25, 阈值)；
  最终输出仍严格按用户阈值过滤。
- EXIF 旋转或不可读图片会跳过，避免坐标与模型解码不一致。
- 同名不同扩展名（a.jpg / a.png）被拒绝，因为两者会共用同一个 json；
  不同子目录的同名图片则会平铺改名，不会覆盖。
- 输出目录不能位于输入目录内部；空目录可用，非空目录拒绝。
- 文件正则匹配相对路径，不是 basename；只需匹配文件名时写 (^|/)name。

## file_list_delete

### 职责

文件列表右键菜单在「复制文件名 / 复制文件路径」之后多一项「删除（移入临时目录）」：
把**右键那一行**的图片与它**生效的标签文件**移进 `<temp>/dsh-trash/<时间戳>/`
（一次操作一个目录，原名保留、可整目录恢复），然后从列表删掉该行；删除的是画布当前图时
自动打开下一张（末行则上一张）。不真删任何文件，也不改菜单里原有两项。

### 代码与体量

`anylabeling/custom/file_list_delete/`（3 个文件：`__init__.py` / `core.py` /
`installer.py`）；测试 `tests/custom/file_list_delete/`（4 个文件：`conftest.py` +
3 个用例文件，32 例）。

### 入口符号

`anylabeling.custom.file_list_delete.install_file_list_delete`（幂等，控制器挂在
`widget._file_list_delete_controller`）、
`anylabeling.custom.file_list_delete.append_delete_action`（菜单 hook，由上游
`pop_file_list_menu` 调用）、`FileListDeleteController`、`core.move_to_trash`。

### 挂载点（锚点原文，行号见 contract.json）与软挂载

共 3 处，全部在 `anylabeling/views/labeling/label_widget.py`：

1. 模块级 import（4 行括号形式）：`from anylabeling.custom.file_list_delete import (`；
2. `LabelingWidget.__init__` 里：`install_file_list_delete(self)`；
3. `LabelingWidget.pop_file_list_menu` 里、`menu.exec` 之前：
   `append_delete_action(self, menu, item.text())`。

菜单本身仍由上游构造，我们只在 `exec` 前往里追加一项——复刻整份菜单会在上游新增项时
静默丢失，所以选了这一条挂载点。没有实例级包装，`soft_mounts` 为空。

### 依赖的上游状态

| 上游 | 分类 | 用途 |
|---|---|---|
| `LabelingWidget.file_list_widget`、`fn_to_index` | direct | 定位/删除行、重建行号表 |
| `LabelingWidget.filename`、`get_image_file` | direct | 判断被删的是不是画布当前图 |
| `LabelingWidget.output_dir` | direct | 标签文件口径（标注目录优先） |
| `LabelingWidget.get_label_file` | direct | 当前图实际使用的 json（含别名 json） |
| `LabelingWidget.dirty`、`may_continue` | direct | 当前图有未保存标注时走上游保存/放弃/取消 |
| `LabelingWidget.reset_state`、`load_file`、`toggle_actions` | direct | 删当前图后的画布复位与跳转 |
| `LabelingWidget.update_browse_actions` | direct | 只删别的行时刷新行号相关动作 |
| `LabelingWidget.status`、`queue_event` | direct | 状态栏提示、菜单关闭后再动手 |
| `LabelingWidget._config`（`keep_prev`） | direct | keep_prev 守卫 |
| `anylabeling/views/labeling/utils/qt.py:@module`（`new_action`） | direct | 建菜单动作；图标复用 `:/images/images/toolbar/trash.svg` |
| 开启 `keep_prev` 时拒绝删除 | mirrored | 与上游 `delete_image_file` 同口径：否则被删图的 shapes 会被带到下一张 |

### 行为级契约（不可机器校验）

- 移动顺序：图片先移，图片失败则标签文件不动（不会出现「标签在回收站、图片还在原处」）；
  图片成功、标签失败 → `partial`，状态栏写「部分失败」并弹一次警告列出两端路径。
- 标签文件口径与上游一致：默认 `<图片去扩展名>.json`；设置了标注目录时只搬标注目录里的
  同名 json，图片旁的同名 json 上游从不读，也不搬。
- 回收站布局：`<temp>/dsh-trash/<%Y%m%d-%H%M%S-%f>/`，一次操作一个目录，重名加 `-1`
  序号，绝不覆盖。
- 列表同步：`takeItem` 前后屏蔽列表信号（否则 `itemSelectionChanged` →
  `file_selection_changed` → `load_file` 会在本功能决定加载谁之前乱跳），随后按剩余行
  整表重建 `fn_to_index`。
- 跳转：被删行是当前图才跳；选下一行，末行选上一行；列表删空则 `reset_state` +
  `toggle_actions(False)`，不自动加载。
- 守卫顺序：`keep_prev` → 当前图 `dirty` 且 `may_continue()` 拒答 → 任一不通过则
  一个文件都不动、列表也不动。
- 右键不改选中行（上游 `FileListWidget.mousePressEvent` 吞掉右键），所以删的永远是右键
  那一行；路径在菜单构造时就捕获。
- 动作被点击后不立刻执行：经 `queue_event`（`QTimer.singleShot(0)`）延到 `menu.exec`
  返回之后，避免在菜单的事件循环里重建列表。

### 测试

`python -m pytest -p no:cacheprovider tests/custom/file_list_delete -v`
（路径口径、回收站目录与重名、成功/缺图/图片失败/标签失败、菜单追加与触发、
删非当前行/当前行/末行/唯一行、dirty 取消、keep_prev、别名 json、标注目录 json；
临时文件全在系统临时目录，结束移入 dsh-trash。）

### 已知坑

- `keep_prev`（保留上一张标注）开启时拒绝删除并提示：否则 `load_file` 的 keep_prev 分支
  会把被删图的 shapes 带到下一张并标脏（上游 `delete_image_file` 同样拒绝）。
- 删的是当前图且 `dirty` 时会出现上游的「是否保存标注」三选一；选取消则整次删除放弃。
- 只删右键那一行；文件列表是 Qt 默认单选，不做多选批量。
- 只删单行、不重扫目录（大目录快）；行号表整表重建，与 label_filter 的过滤口径一致。
- 移动失败不退化为删除；跨卷移动由 `shutil.move` 内部复制 + 删源完成。
- 菜单第 3 项的锚点依赖 `pop_file_list_menu` 里的那一行 hook，上游重写该方法时契约自检
  会以 mount anchor missing 报出来。

## 变更台账

新增或删除一个自研功能，必须同时改三处并跑自检：

1. `docs/custom/contract.json` 的 `features.<id>`（新增一节或删掉一节）；
2. 本文件（加/删一个 `## <id>` 小节，标题必须是功能 id）；
3. `docs/custom/MAP.md` 的定位表（当入口或目录约定变化时）。

然后跑 `python3 tests/custom/test_fork_contract.py`：它会检查锚点、上游符号、
路径存在性、文档覆盖与体积预算（单节 ≤2560B、全文件 ≤1024+2560×N）。

复制模板（把 `<id>` 换成功能 id，锚点换成真实行内原文，两处 `<真实行号>` 换成该锚点在
目标文件里的真实行号）：

    "<id>": {
      "summary": "一句话职责。",
      "code": ["anylabeling/custom/<id>/"],
      "tests": ["tests/custom/<id>/"],
      "enter": [{"module": "anylabeling.custom.<id>", "symbol": "install_<id>"}],
      "test_cmd": "python -m pytest -p no:cacheprovider tests/custom/<id> -v",
      "mounts": [
        {"file": "anylabeling/views/labeling/label_widget.py", "line": <真实行号>, "anchor": "from anylabeling.custom.<id> import install_<id>", "matcher": "line", "form": "import", "owner": "<module>"},
        {"file": "anylabeling/views/labeling/label_widget.py", "line": <真实行号>, "anchor": "install_<id>(self)", "matcher": "startswith", "form": "call", "owner": "LabelingWidget.__init__"}
      ],
      "soft_mounts": [],
      "upstream": {"anylabeling/views/labeling/label_widget.py:LabelingWidget": ["canvas"]}
    }

模板里两个「空 / 占位」值的写法：

- `"soft_mounts": []`：**没有实例级包装就留空数组**，自检允许为空（空数组 = 该功能没有
  软挂载）；有包装时按 `{"target": ..., "wrapped_by": ..., "install_site": ...}` 逐条登记。
  同一个功能的多条软挂载共用一个目录时，用同节的 `soft_mounts_prefix` 写一次前缀，
  `install_site` 只留文件名:行号（省体积，路径仍可拼全；见 `features.smudge_tool`）。
- `"line": <真实行号>`：必须填锚点在目标文件里的真实行号；留 0 或照抄别人的旧行号，
  非严格模式下是永久 `line drift` 告警，`XAL_CONTRACT_STRICT=1`（同步上游后）直接 FAIL。
