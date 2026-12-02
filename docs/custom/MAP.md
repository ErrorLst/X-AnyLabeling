# X-AnyLabeling 架构与热路径地图（MAP.md）

给人读的导航图：从入口到画布的主链、数据怎么流、哪些文件最热、想改一件事该看哪。
配合 `docs/custom/FEATURES.md`（自研功能索引）与 `docs/custom/contract.json`（机器可读契约）使用。

坐标系（三处 custom 一一对应）：

    anylabeling/custom/<feature>/   实现代码（自研代码只放这里）
    tests/custom/<feature>/         与实现一一对应的测试
    docs/custom/                    契约与人读文档（contract.json / FEATURES.md / MAP.md）

三条阅读约定：

1. **本文件不写具体行号**（除了 `class X` 这类结构锚点）：行号会漂移，用 `glob` 找文件、
   用符号名定位代码；挂载点的行号快照只存在于 `docs/custom/contract.json`。
2. `anylabeling/resources/resources.py` 是生成物（约 10.9 万行）：**禁止打开、禁止扫描、
   禁止参与任何全树搜索**。
3. 找文件用 `glob` 工具的「工作区相对路径」模式（如 `**/canvas*.py`），不要做全树递归扫描。

## 入口与主调用链

    anylabeling/app.py            def main()
      -> anylabeling/views/mainwindow.py            class MainWindow
        -> anylabeling/views/labeling/label_wrapper.py     class LabelingWrapper
          -> anylabeling/views/labeling/label_widget.py    class LabelingWidget
               self.canvas = self.label_list.canvas = Canvas(...)
            -> anylabeling/views/labeling/widgets/canvas.py      class Canvas
            -> anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py
                 class AutoLabelingWidget
                   self.model_manager = ModelManager()
              -> anylabeling/services/auto_labeling/model_manager.py  class ModelManager
                -> 本地模型：anylabeling/services/auto_labeling/<model>.py
                -> 远端模型：anylabeling/services/auto_labeling/remote_server.py
                     class RemoteServer（HTTP 到 X-AnyLabeling-Server）

自研功能的挂载点绝大多数落在这条链的两个地方：`LabelingWidget.__init__`（1 行 import + 1 行调用）
与 `Canvas` 的实例级包装（事件过滤器 / 方法包装）；例外有五处：模型验证的菜单动作与
方法定义、重命名工具与裁图工具的 Tool 菜单动作追加、YOLO 转 LabelMe 与预览工具与标签过滤的 Tool 菜单运行时追加
（`menus.tool.addAction`）与 `LabelingWidget.import_image_folder` 的实例级包装，
换图保持缩放的 `load_file` 实例级包装，
以及崩溃日志的第五处——`anylabeling/app.py` **模块顶层**挂载（1 行 import + 1 行调用，
发生在 `LabelingWidget` 之前，是整个进程里最早安装的自研功能）。
逐条清单见 `docs/custom/contract.json` 的 `features.<id>.mounts`。

## 数据流

**① 打开图片到落盘**：`anylabeling/views/labeling/label_widget.py` 的 `load_file`
-> `anylabeling/views/labeling/label_file.py` 的 `LabelFile` 读 json
-> 形状进 `label_list` / `canvas.shapes` -> 用户编辑 -> `save_labels` 写回 json。
自研的 `ensure_label_file` 就挂在这个链条的两端：包装 `load_file`，缺文件时复用 `save_labels` 落盘。
同一链条上还挂着 `keep_zoom_on_switch`（包装 `load_file`，换图保持缩放、滚动条归零）。

**② 自动标注**：`AutoLabelingWidget` 面板 -> `ModelManager.load_model`
-> `Model.predict_shapes`（本地）或 `RemoteServer`（远端）-> 结果作为 marks 回到 `canvas`。
远端子链固定打在 Server 的 `/v1/models`、`/v1/predict`（视频系列走 `/v1/video/*`），
URL 在 `anylabeling/services/auto_labeling/remote_server.py` 里由 `server_url` 拼出。

## 热文件表（快照行数 = 2026-09-15）

| 文件 | 行数 | 说明 |
|---|---|---|
| `anylabeling/views/labeling/label_widget.py` | 7314 | 主窗口逻辑 + 全部挂载点 |
| `anylabeling/views/labeling/widgets/canvas.py` | 5541 | 画布：绘制、缩放、编辑、滚轮 |
| `anylabeling/views/labeling/ppocr/editors.py` | 4801 | PPOCR 编辑面板 |
| `anylabeling/services/auto_labeling/model_manager.py` | 2716 | 模型注册与加载 |
| `anylabeling/views/labeling/label_converter.py` | 2359 | 标注格式互转 |
| `anylabeling/views/labeling/settings/dialog.py` | 2175 | 设置对话框 |
| `anylabeling/views/labeling/utils/export.py` | 1953 | 导出实现 |
| `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py` | 1857 | 自动标注面板 |
| `anylabeling/services/auto_labeling/remote_server.py` | 878 | 远端模型客户端 |
| `anylabeling/resources/resources.py` | 109255 | **生成物：禁止打开 / 扫描 / 全树搜索** |

## 目录清单（快照 2026-09-15）

- `anylabeling/views/labeling/`：111 个 .py / 77331 行，含 8 个子包
  （`chatbot`、`classifier`、`ppocr`、`settings`、`utils`、`video_classifier`、`vqa`、`widgets`）。
- `anylabeling/services/auto_labeling/`：101 个顶层 .py + 8 个子包；一个模型一个文件。
- `anylabeling/services/auto_training/`：11 个 .py（ultralytics 训练链）。
- `anylabeling/custom/`：88 个 .py / 46310 行（目录内全部 .py；FEATURES.md 登记其中
  12 个自研功能；快照 2026-09-15 14:00 +0800，
  有并发会话在途写入，重测命令见下）。
- `anylabeling/custom/model_validation/`：26 个 .py / 15368 行（关键文件：`ui/` 下的
  `dialog.py` 1789、`results_page.py` 2237、`image_view.py` 1609，以及
  `main_window_bridge.py` 689、`async_scan.py` 189、`multilabel.py` 360、
  `anylabeling/custom/model_validation/ui/config_page.py` 994、
  `anylabeling/custom/model_validation/history.py` 935、
  `anylabeling/custom/model_validation/ui/history_page.py` 546）；本轮新增
  `multilabel.py`（360 行：整图类无关 NMS 的合并、每类一行的展开与 IoU），
  `inference.py`（508 行）只做接线；「编辑搬到主窗口」那一轮新增
  `main_window_bridge.py`（现 689 行，跳主窗口 + 保存回写）与 `async_scan.py`（189 行，
  异步目录扫描），删除 `label_dialog.py`（内置标签弹窗）；本轮（单图增强参数收敛）
  改 `anylabeling/custom/model_validation/app_config.py`、
  `anylabeling/custom/model_validation/augment.py` 与
  `anylabeling/custom/model_validation/ui/config_page.py`，参数面收敛成 10 个字段，
  候选取自 `selectable_fields`、每次尝试由 `draw_selection` 独立抽签（见 FEATURES.md
  的「单图增强参数（本轮收敛）」）；本轮（参数面版式微调）只改
  `anylabeling/custom/model_validation/ui/config_page.py`：参数网格是 9 项 3 列 × 3 行，
  `select_prob`（选中概率 p）排在数量行、紧挨「比例 r」，不在网格里；
  测试目录 54 个 .py / 25291 行，上一轮新增
  `tests/custom/model_validation/test_mv_augment_selection.py`（7 例），本轮新增
  `tests/custom/model_validation/test_mv_results_augment_column.py`（7 例）；
  本轮（历史记录）新增 `tests/custom/model_validation/test_mv_history_scan.py`（12 例）、
  `test_mv_history_state.py`（11 例）、`test_mv_history_restore.py`（18 例）、
  `test_mv_history_page.py`（27 例）、`test_mv_dialog_history.py`（20 例）共 88 例，
  `tests/custom/model_validation/test_mv_staging_invariant.py` 由 7 例增到 9 例、
  `tests/custom/model_validation/test_mv_ui_dialog.py` 只同步控件计数（仍 40 例）。
- `tests/custom/`：106 个 .py / 51309 行（含契约自检脚本 `tests/custom/test_fork_contract.py`；
  快照 2026-09-15 14:00 +0800，有并发会话在途写入，重测命令见下）。

上面两条大目录（`anylabeling/custom/` 与 `tests/custom/`）的 2026-09-15 14:00 +0800 快照
由并发会话在途写入，只作数量级参考；重测口径与命令：
`find <dir> -type f -name '*.py' -not -path '*__pycache__*' | wc -l` 与
`find <dir> -type f -name '*.py' -not -path '*__pycache__*' -print0 | xargs -0 wc -l | tail -1`。
`model_validation` 自己的两条数字按同一口径重测过（2026-09-15 20:42 +0800，见
FEATURES.md 的「代码与体量」）；该目录同样有并发会话在途写入，只作数量级参考。

## 想改 X 该看哪里

| 想改什么 | 看哪里 |
|---|---|
| 新增自研功能 | `anylabeling/custom/` + `docs/custom/contract.json` 的 features 一节（步骤见 `.dsh/skills/xal-add-custom-feature/SKILL.md`） |
| 画布交互与滚轮缩放 | `anylabeling/views/labeling/widgets/canvas.py`；普通滚轮缩放由 `anylabeling/custom/edit_extras/` 以事件过滤器接管 |
| 切换图片时保持缩放、滚动条归零 | `anylabeling/custom/keep_zoom_on_switch/`（实例级包装 `load_file`，切图保持上一张的缩放百分比、滚动条复位到 0、同文件重载不改视图、有意压过 `keep_prev_scale`；软挂载见 contract.json） |
| 数据集按主分类批量重命名 | `anylabeling/custom/rename_tool/`（Tool 菜单「重命名」，先打包备份 zip、再永久删除无图 json、最后在源目录内直接改名，json imagePath 同步更新；删除可从备份 zip 恢复；可选后缀生成 `<分类>_<序号>_<后缀>_<YYYYMMDDHHMM>sf`（点击按钮那一分钟），已带后缀的文件只改前置分类标记，可勾选「强制后缀修改」重写已有后缀（留空则去后缀）；备份与回滚口径见 FEATURES.md） |
| 导出的 YOLO 标注还原成 labelme json | `anylabeling/custom/yolo_to_labelme/`（Tool 菜单「YOLO 转 LabelMe」：选数据集目录 + class.txt，扫描后按同名 txt 生成图片旁 json；已有 json 默认跳过；布局 / 格式口径见 FEATURES.md） |
| 增强参数（单图） | `anylabeling/custom/model_validation/app_config.py`（`AugmentParams` / `plan_aug_counts` / `selectable_fields` / `draw_selection`）、`anylabeling/custom/model_validation/augment.py`（`build_transforms` / `augment_sample_with_reason`）、`anylabeling/custom/model_validation/ui/config_page.py`（增强参数网格 9 项：对比度 / 亮度 / 旋转 / 平移 / 缩放 / 两个翻转 / 种子；选中概率 p 与比例 r 同处数量行） |
| 结果页列（增强列）/ 右键预览提示行 | `anylabeling/custom/model_validation/ui/results_page.py`（`COLUMN_AUGMENT` + `AUGMENT_FIELD_LABELS`、`PreviewNoteLabel`；两者只改界面，不改报告与导出） |
| 固定框裁图（数据集逐张裁切） | `anylabeling/custom/crop_tool/`（Tool 菜单「裁图工具」：拖入目录（含子目录）、左侧目录树 + 文件、W×H 固定框、右键裁切后停留在当前图（换图靠 A/D，同尺寸换图保持缩放/视图位置与裁切框）、第二行「保存尺寸」可按指定像素尺寸上下采样（0 = 跟随裁切尺寸）、文件名即记录、裁切全部直接落在输出目录根（不建子目录）、窗口可最大化、Del 经确认删自己的裁切子图；默认输出 = `<程序所在目录>/crop`，输出目录不持久化） |
| 按标签分类过滤文件列表 | `anylabeling/custom/label_filter/`（Tool 菜单「标签过滤」运行时追加，实例级包装 `import_image_folder` 做二道过滤） |
| 图片目录（含子目录）快速预览 / 标注叠加 / 按得分·尺寸·类别筛选 / 扁平拷进输出目录与移入 dsh-trash / 处理后自动跳下一张 | `anylabeling/custom/preview_tool/`（Tool 菜单「预览工具」，QDialog 独立窗口、可最大化、启动空窗口（不自动打开上次目录），左侧目录树 + 文件；同尺寸换图保留缩放/视图位置；过滤语义见 `core.filter_images`，扁平输出、输出==输入守卫与扫描口径见 `pick_core.py`，按图 toggle 与移除口径、输出目录不持久化（默认 `<程序所在目录>/picked`）见 FEATURES.md；**已挑选标记的探测 = `pick_core.output_families()` 一次列目录 + 逐条集合查询（O(N+M)，不要退回每条 entry 一次 `os.listdir`），有自己的作业槽、不阻塞挑选**） |
| 画布显示滤镜（像素值过滤 / 直方图均衡化 / 高斯滤波 / Sobel 梯度增强，按列表顺序） | `anylabeling/custom/filter_tool/`（Tool 菜单「滤镜工具」，QDialog 独立窗口、左侧原图与预览、右侧有序滤镜链；确认后当前图与之后所有图片仅显示层生效，不改原图/标注；可用左侧工具栏「显示原图」或按 H 切换原图与滤镜（Tool 菜单不新增该入口）；可把当前链导出到所选目录下的「原目录名_filtered」并复制边车 json（不改原数据）；paint 期临时替换 Canvas.pixmap，软挂载见 contract.json） |
| 数据集聚类/数据体检（DINOv2） | `anylabeling/custom/cluster_analysis/`（Tool 菜单「聚类分析」运行期追加；固定口径：有目标→逐目标裁剪特征、无目标→整图；支持把目录/图片文件直接拖入窗口作为数据目录；重复/疑似错标/聚类/候选新类 + 报告导出；结果页聚类/重复组缩略图按标注框裁剪目标、问题页选中行预览本样本 + 最近 3 个近邻（自写 FlowLayout，勿回退 QListWidget IconMode）；聚类页网格按图片去重（同簇同图只留一张、保留 bbox 面积最大的目标，详情标注成员数与图片数）；重复组在分析层按图片合并（同图跨组合并、图片数>=2，组内每图一卡，表格「图片数」，报告 members/size 仍按样本）；缩略图右键标记删除（半透明遮罩 +「已标记删除」，大图预览红色角标与详情行标注，仅内存态）+ 工具栏「导出数据...」把图片与同名 json 打包 zip（zip 内两个顶层目录：valid/ 有效数据、deleted/ 已删除数据，保留目录结构；`.part` 成功后才换名、取消/失败移入 dsh-trash、不覆盖已有 zip）；工具栏「拆分数据集...」按重复组优先 + 簇内两边保底拆分训练/验证集并导出 YOLO 检测 zip（目标/下限/上限三个比例参数，超出区间拒绝；data.yaml + class.txt + images/labels 的 train/val（类别文件必填，支持选择/拖拽，固定类别 ID）；已标记删除图片不参与）；聚类/重复组/问题三处右侧大图预览（整图 + 绿/蓝标注框：当前目标绿、同图其它目标蓝；自动聚焦目标居中且占约 1/3（工具栏「自动聚焦目标」可开关），滚轮固定步长缩放（1×~6×）/拖动平移，双击或右键复位到 1× 整图；选中图片自动在主窗口打开）；只读不改数据，模型缓存与特征库在 `<work>/xanylabeling_data/`） |
| 通用目标推理筛选（文件正则 / ONNX 推理 / 闭区间阈值 / 分类筛选 / 图片+LabelMe json 目录输出） | anylabeling/custom/target_inference/（Tool 菜单「目标推理筛选」运行期追加；数据目录只读；先按相对路径正则过滤文件，再推理全部匹配图片；只把得分 >= 阈值且分类勾选的命中图片与生成的 LabelMe json 复制到指定目录；无工程/轮次/审查/DINO/zip） |
| 文件列表右键删除（图片 + 同名 json 移入 dsh-trash，删当前图后跳下一张） | `anylabeling/custom/file_list_delete/`（挂载点 3 处：模块 import、`__init__` 里 install 调用、`pop_file_list_menu` 里 hook 调用；菜单仍由上游构造后追加一项，不弹删除确认；标签文件口径 = 标注目录优先，`keep_prev` 开启拒绝删除；回收站一次操作一个时间戳目录，移动失败不退化为删除；口径见 FEATURES.md） |
| 崩溃 / 运行日志（无控制台取证） | `anylabeling/custom/crash_log/`（挂载 `anylabeling/app.py:23-24`；日志 `~/.xanylabeling/logs/xany-YYYYMMDD.log`，保留 14 份；`XANY_LOG_DIR` 改目录、`XANY_LOG_DISABLE=1` 关闭） |
| 快捷键 | `anylabeling/views/labeling/label_widget.py` 的动作定义（快捷键表取自 `self._config["shortcuts"]`，即 `.xanylabelingrc`） |
| 标注文件读写（json / LabelFile） | `anylabeling/views/labeling/label_file.py`；保存入口是 `label_widget.py` 的 `save_labels` |
| 导入导出格式 | `anylabeling/views/labeling/label_converter.py` 与 `anylabeling/views/labeling/utils/export.py` |
| 设置项 | `anylabeling/views/labeling/settings/dialog.py`（配套 `schema.py` / `controller.py` / `runtime_applier.py`） |
| 自动标注模型下拉与面板 | `anylabeling/views/labeling/widgets/auto_labeling/auto_labeling.py`；模型清单与加载在 `anylabeling/services/auto_labeling/model_manager.py` |
| 远端子服务（HTTP 契约） | `anylabeling/services/auto_labeling/remote_server.py`；服务端在 X-AnyLabeling-Server 仓库（端点契约见其 AGENTS.md） |
| PPOCR 相关 | `anylabeling/views/labeling/ppocr/editors.py`（同目录 `pipeline.py` / `dialogs.py`） |
| 训练 | `anylabeling/services/auto_training/ultralytics/trainer.py` |
| 帮助菜单与动作 | `anylabeling/views/labeling/label_widget.py`（动作统一用 `action(...)` 工厂创建） |
| 图标资源 | 生成物 `anylabeling/resources/resources.py`（**禁扫**）；使用处用 `QIcon(":/images/images/<name>.png")` |
| 主题与样式 | `anylabeling/views/labeling/utils/theme.py` 与 `anylabeling/views/labeling/utils/style.py` |
| 国际化字符串 | 调用点写 `self.tr(...)`（如 `anylabeling/views/labeling/label_widget.py`）；加载在 `anylabeling/app.py`，读 `:/languages/translations/<lang>.qm` |
| 主窗口与菜单栏结构 | `anylabeling/views/mainwindow.py` |
| 应用启动与命令行 | `anylabeling/app.py` |
| 自研功能的挂载点 / 上游依赖符号 | `docs/custom/contract.json`（唯一事实源）与 `docs/custom/FEATURES.md` |

## 禁止与陷阱

- 不要用 `find` / 全树递归扫描定位文件：仓库里有 10 万行的 `anylabeling/resources/resources.py`。
  用 `glob` 的工作区相对模式（如 `**/settings/*.py`）。
- 不要跑全量 pytest：只跑单文件或单个功能目录，并且一律带 `-p no:cacheprovider`
  （例：`python -m pytest -p no:cacheprovider tests/custom/smudge_tool -v`）。
- 桌面测试需要 `QT_QPA_PLATFORM=offscreen`（`tests/custom/*/conftest.py` 已设置）。
- 临时文件写到系统临时目录（`tempfile.gettempdir()`），**不要写进仓库**；
  需要「删除」时移动到 `${TMPDIR:-/tmp}/dsh-trash/<时间戳>-<名字>`，不要用 `rm`。
- 不用 `git clean` / `git checkout --` / `git reset --hard` / `git stash`。
- 契约自检零第三方依赖（不 import PyQt6 / numpy / pytest）：
  `python3 tests/custom/test_fork_contract.py`。
