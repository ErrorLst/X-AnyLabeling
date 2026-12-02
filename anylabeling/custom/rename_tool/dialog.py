"""Rename window: set a folder, back it up, clean it, rename it.

The dialog is deliberately thin: rename_core owns every rule, this
module only drives the core and reports the result. One click runs
three steps in order. rename_core.write_backup mirrors the whole
source folder into one zip next to it, rename_core.delete_orphan_jsons
permanently removes the cleanable json files that carry no same stem
sibling, and rename_core.apply_renames renames the planned pairs
inside the source folder itself and rewrites the imagePath of every
renamed json. The backup is the safety net of both later steps; it is
written and closed before the first file changes, so every deleted
json stays recoverable from the archive. The window is opened from the
Tool menu by install_rename_tool, which is idempotent so a repeated
mount call cannot leave a second menu entry behind.

The source folder comes from the file dialog or from a drag and drop
of one folder; the backup name and its folder are derived from that
folder when the main button is clicked, so there is neither a file
name editor nor an output folder to pick: the zip lands next to the
dataset folder. Picking or dropping a folder parses it right away and
writes the whole result into a read only text display, one line per
fact: the summary counters, the number of ignored json files, the
orphan json files a run would delete, the blockers with the name of
every image that misses its json, or the mapping of every file that
has to be renamed. Nothing else is printed: a file that keeps its
name is only counted in the closing summary, never listed by name.
The lines are written with one setPlainText call and capped to the last
DISPLAY_MAX_BLOCKS lines, so a plan with ten thousand pending lines
does not stall the window.

The window carries one optional text field: a suffix. When it is
not empty, an image/json pair without a suffix block becomes
<label>_<n>_<suffix>_<YYYYMMDDHHMM>sf, so one run can be told apart
from another. The time stamp is the local minute the main button is
pressed, not the minute the folder was parsed: the preview shows the
parse minute, and execute() resolves the plan once more with the
click minute and redraws before it starts. The block is appended even
to a pair whose name is compliant already. A pair that already ends in
_<suffix>_<time>sf keeps that block untouched - its suffix and time
are never rewritten, and a legacy 8 digit date block is kept too -
and only the leading <label>_<n> is recomputed, so a second run over
the same folder finds nothing to rename. A "force suffix" checkbox
overrides that preservation: while it is checked every item takes the
run suffix and the click minute (or loses its block when the suffix
field is blank), so a folder renamed with a wrong suffix can be
rewritten on purpose; the display says which mode is active before
the run. An unusable suffix (an underscore, a character a file name
cannot carry, two dots) is reported in the display and disables the
run instead of being rewritten silently.

A blocked folder disables the main button instead of opening a popup,
and the reason stays visible in the display and the status bar. A
folder without a single file to rename disables the button too, so an
empty backup is never produced and nothing is deleted. One click then
writes the backup, deletes the cleanable orphan json and streams the
renamed files into the same display; the progress counter follows the
files that really change their name. After a successful run the plan
is rebuilt from the finished result - the labels are reused, no json
is read again - so the button state matches the folder without a
second scan of files the run just wrote. A failed run is rescanned
with the progress bar, because its rollback may be partial. Either
way the second click on an already renamed folder finds nothing to do
and is disabled.

No worker owns the window. The scan reads the label files with a
small thread pool (SCAN_WORKERS) and consumes their results on the
main thread in natural order: a first read pays for the antivirus
scan on Windows, so parallel reads turn a minutes long initial parse
into seconds without changing the plan or the progress sequence. The
backup and the rename stay on the main thread with
QCoreApplication.processEvents driving the progress bar, exactly like
the export progress of the model validation dialog; the rename
staging pass and the backup close have their own pump callbacks, so
no pass runs for long without a message. The window is disabled while
that happens, so no reentry is possible, and there is no cancel
button: a cancelled backup would leave a .part file whose state the
user cannot see, and a cancelled rename would leave a half renamed
folder.
"""

from __future__ import annotations

import os.path as osp
import re

from PyQt6 import QtCore, QtGui, QtWidgets

from anylabeling.views.labeling.utils import qt as qt_utils

from . import rename_core

__all__ = [
    "DISPLAY_MAX_BLOCKS",
    "LOG_NAME",
    "PRIMARY_BUTTON_NAME",
    "PRIMARY_BUTTON_TEXT",
    "FORCE_SUFFIX_NAME",
    "SUFFIX_EDIT_NAME",
    "SUFFIX_ERROR_FORMAT",
    "SUFFIX_PLACEHOLDER",
    "RenameDialog",
    "WINDOW_SIZE",
    "WINDOW_TITLE",
    "install_rename_tool",
]

WINDOW_TITLE = "重命名"
WINDOW_SIZE = (960, 620)
PRIMARY_BUTTON_NAME = "primary"
PRIMARY_BUTTON_TEXT = "备份并重命名"
LOG_NAME = "rename_log"
DISPLAY_MAX_BLOCKS = 5000

SUFFIX_EDIT_NAME = "suffix_edit"
SUFFIX_PLACEHOLDER = "可选：后缀（如 春勤；不能包含下划线）"
SUFFIX_TOOLTIP = (
    "输入后文件名为 <主分类>_<序号>_<后缀>_<时间>sf"
    "（时间取点击按钮那一分钟的 YYYYMMDDHHMM）；"
    "没有后缀的文件都会加上；已带后缀的文件只改前面的分类标记"
)
SUFFIX_HINT_FORMAT = (
    "后缀模式：<分类>_<序号>_%s_%s%s"
    "（已带后缀的文件只改前面的分类标记）"
)
SUFFIX_ERROR_FORMAT = "后缀不可用：%s（修正后才能重命名）"

FORCE_SUFFIX_NAME = "force_suffix"
FORCE_SUFFIX_TEXT = "强制后缀修改"
FORCE_SUFFIX_TOOLTIP = (
    "勾选后，已带后缀的文件也改为 <后缀>_<点击时间>；"
    "后缀输入为空则去掉后缀块。不勾选时保留已有后缀与时间"
)
FORCED_SUFFIX_HINT_FORMAT = (
    "强制后缀：<分类>_<序号>_%s_%s%s"
    "（已带后缀的文件也会被改写）"
)
FORCE_CLEAR_HINT_TEXT = (
    "强制清除后缀：目标名 <分类>_<序号>（已带后缀的块会被去掉）"
)

SCAN_WORKERS = 8
SUFFIX_DEBOUNCE_MS = 150

LOG_PLACEHOLDER = "选择或拖入一个数据集目录后开始解析…"
SOURCE_NEEDED_TEXT = "请先选择源目录。"
PLAN_MISSING_TEXT = "目录尚未解析成功，无法重命名。"
NO_PARENT_TEXT = "源目录没有上级目录，无法备份"
NOTHING_TO_RENAME_TEXT = "没有需要改名的文件，未做任何操作。"

SUMMARY_FORMAT = (
    "共 %d 个文件：图片 %d、成对 json %d、其他 %d、忽略 %d（原样镜像 %d）"
)
IGNORED_FORMAT = "忽略 %d 个无同名图片的 json（不重命名、原样留在目录中）"
BLOCKED_FORMAT = "发现 %d 处阻塞，不能重命名，未写入任何文件（含 .part）："
BLOCKED_B1_FORMAT = "图片缺少同名 json（%d 张）："
BLOCKED_OTHER_TEXT = "其他问题："
PENDING_FORMAT = "待改名 %d 个："
PENDING_NONE_TEXT = "没有需要改名的文件（不备份、不修改源目录）"
PENDING_DELETE_FORMAT = (
    "待删除 %d 个无图 json（备份 zip 中留有存档，可恢复）："
)
DELETING_STATUS_FORMAT = "正在删除无图 json：%s（%d/%d）"
DONE_DELETE_FORMAT = (
    "已删除 %d 个无图 json（备份 zip 中留有存档，可恢复）"
)
DELETE_SKIPPED_FORMAT = "跳过 %d 个无图 json：%s"
EMPTY_PLAN_TEXT = "目录为空：没有可重命名的文件"
PARSE_FAIL_FORMAT = "无法解析目录：%s"
RENAME_LINE_FORMAT = "%s -> %s"
PROGRESS_LINE_FORMAT = "%s -> %s    %d/%d"
DONE_BACKUP_FORMAT = "已备份：%s"
DONE_RENAME_FORMAT = "已重命名：%d 个文件（源目录内直接改名）"
DONE_SUMMARY_FORMAT = (
    "共 %d 个文件：改名 %d、保持原名 %d、原样镜像 %d、忽略 %d"
)
DONE_READONLY_FORMAT = "已清除 %d 个文件的只读属性：%s"
FAIL_FORMAT = "重命名失败：%s"
FAIL_PART_FORMAT = "半成品已保留：%s"
FAIL_BACKUP_FORMAT = "已备份：%s（可从该 zip 恢复源目录）"
FAIL_PART_PATTERN = re.compile(r"半成品已保留：(.+?)[）)]")
FAIL_TITLE = "重命名失败"

HINT_TEXT = (
    "先备份到数据集同级目录：<源目录名>%s.zip"
    "（重名自动加 _2、_3…），随后在源目录内直接重命名，"
    "并删除没有对应图像文件的 json（备份 zip 可恢复）"
)
NAME_HINT_TEXT = HINT_TEXT % rename_core.BACKUP_DEFAULT_SUFFIX
DROP_ONLY_FOLDERS = "仅支持文件夹，未做任何改动"
DROP_FILE_REASON = "仅支持文件夹"
DROP_EXTRA_FOLDER_REASON = "仅取第一个文件夹"
DROP_IGNORED_PREFIX = "已忽略: "
BACKUP_NAME_FORMAT = "%s%s.zip"


def install_rename_tool(widget):
    """Attach the rename action to the Tool menu of a widget.

    Installing twice is a no op, so the mount point can be called
    again without adding a second entry to the menu.

    Args:
        widget: The labeling widget to extend. It has to expose
            menus.tool.

    Returns:
        The installed QAction, or None when the widget has no Tool
        menu.
    """

    menus = getattr(widget, "menus", None)
    menu = getattr(menus, "tool", None)
    if menu is None:
        return None
    existing = getattr(widget, "_rename_tool_action", None)
    if existing is not None:
        return existing
    action = qt_utils.new_action(
        menu,
        "重命名",
        lambda _checked=False: launch_rename_tool(widget),
        icon="convert",
        tip=(
            "按标注主分类批量重命名图片与 json：先打包备份 zip，"
            "再删除没有对应图像文件的 json，最后在源目录内直接改名；"
            "可选后缀，生成 <分类>_<序号>_<后缀>_<日期>sf"
        ),
    )
    menu.addAction(action)
    widget._rename_tool_action = action
    return action


def launch_rename_tool(parent=None):
    """Lazy wrapper around the launcher, keeping imports acyclic."""

    from .launcher import launch_rename_tool as _launch

    return _launch(parent)


class RenameDialog(QtWidgets.QDialog):
    """One click window: backup next to the folder, clean, rename inside.

    The text display is the whole report. It is read only and capped
    at DISPLAY_MAX_BLOCKS lines; because Qt clears the widget memory
    under that cap, the lines are kept in self._lines as well and read
    back through plain_text() / log_lines().
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._plan = None
        self._busy = False
        self._lines = []
        self._suffix_error = ""
        self._suffix_value = ""
        self._time_stamp = ""
        self._check_plan = None
        self._name_problems = []
        self._rename_total = 0
        self._rename_done = 0
        self._suffix_timer = QtCore.QTimer(self)
        self._suffix_timer.setSingleShot(True)
        self._suffix_timer.setInterval(SUFFIX_DEBOUNCE_MS)
        self._suffix_timer.timeout.connect(self._apply_suffix)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(*WINDOW_SIZE)
        self.setAcceptDrops(True)
        self._build_ui()
        self._refresh_actions()

    # ---------------------------------------------------------------- UI

    def _build_ui(self):
        """Build the source row, the display, the bar and the status."""

        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(6)

        source_row = QtWidgets.QHBoxLayout()
        source_row.addWidget(QtWidgets.QLabel("源目录："))
        self.source_button = QtWidgets.QToolButton()
        self.source_button.setText("选择源目录")
        self.source_button.clicked.connect(self.pick_source_dir)
        source_row.addWidget(self.source_button)
        self.source_label = QtWidgets.QLabel("未选择")
        source_row.addWidget(self.source_label, stretch=1)
        root.addLayout(source_row)

        suffix_row = QtWidgets.QHBoxLayout()
        suffix_row.addWidget(QtWidgets.QLabel("后缀："))
        self.suffix_edit = QtWidgets.QLineEdit()
        self.suffix_edit.setObjectName(SUFFIX_EDIT_NAME)
        self.suffix_edit.setPlaceholderText(SUFFIX_PLACEHOLDER)
        self.suffix_edit.setToolTip(SUFFIX_TOOLTIP)
        self.suffix_edit.textChanged.connect(self._on_suffix_changed)
        suffix_row.addWidget(self.suffix_edit, stretch=1)
        self.force_suffix_check = QtWidgets.QCheckBox(FORCE_SUFFIX_TEXT)
        self.force_suffix_check.setObjectName(FORCE_SUFFIX_NAME)
        self.force_suffix_check.setToolTip(FORCE_SUFFIX_TOOLTIP)
        self.force_suffix_check.toggled.connect(self._on_suffix_changed)
        suffix_row.addWidget(self.force_suffix_check)
        root.addLayout(suffix_row)

        self.hint_label = QtWidgets.QLabel(NAME_HINT_TEXT)
        root.addWidget(self.hint_label)

        button_row = QtWidgets.QHBoxLayout()
        self.execute_button = QtWidgets.QPushButton(PRIMARY_BUTTON_TEXT)
        self.execute_button.setObjectName(PRIMARY_BUTTON_NAME)
        self.execute_button.setEnabled(False)
        self.execute_button.clicked.connect(self.execute)
        button_row.addWidget(self.execute_button)
        button_row.addStretch(1)
        root.addLayout(button_row)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setObjectName(LOG_NAME)
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(
            QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap
        )
        self.log.setMaximumBlockCount(DISPLAY_MAX_BLOCKS)
        self.log.setPlaceholderText(LOG_PLACEHOLDER)
        self.log.setFont(
            QtGui.QFontDatabase.systemFont(
                QtGui.QFontDatabase.SystemFont.FixedFont
            )
        )
        root.addWidget(self.log, stretch=1)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        root.addWidget(self.progress)

        self.status_bar = QtWidgets.QStatusBar()
        root.addWidget(self.status_bar)

    # ------------------------------------------------------- 拖拽目录

    def dragEnterEvent(self, event):
        """Accept a drag as soon as it carries at least one folder."""

        self.accept_folders(event)

    def dragMoveEvent(self, event):
        """Keep the same answer while the drag moves over the window.

        Qt only delivers the drop once the move event is accepted, so
        this repeats the folder test of dragEnterEvent through the
        same helper instead of leaving the event to the default
        handler, which would ignore it and cancel the drop.

        Args:
            event: The drag move event delivered by Qt.
        """

        self.accept_folders(event)

    def accept_folders(self, event):
        """Accept a drag event exactly when it carries a folder.

        Args:
            event: A drag enter/move event exposing mimeData plus
                the two answer methods of the Qt event API.
        """

        folders, _ignored = self.drop_entries(event.mimeData())
        if folders:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        """Take the first dropped folder as the source directory.

        Only folders are accepted: a dropped file is reported in the
        status bar and the current source directory is kept. Dropping
        never renames anything, it only parses the folder; the user
        still clicks the main button.
        """

        folders, ignored = self.drop_entries(event.mimeData())
        if not folders:
            self.status_bar.showMessage(DROP_ONLY_FOLDERS)
            event.ignore()
            return
        self.set_source_dir(folders[0])
        if ignored:
            self.status_bar.showMessage(self.ignored_text(ignored))
        event.acceptProposedAction()

    def drop_entries(self, mime):
        """Split a drop into its source folders and its ignored items.

        Args:
            mime: The QMimeData of the drop, or None.

        Returns:
            A (folders, ignored) pair. folders holds the absolute
            paths of the dropped folders in drop order; ignored holds
            one (name, reason) pair per entry that was not used, with
            the reasons already localized.
        """

        if mime is None or not mime.hasUrls():
            return [], []
        urls = list(mime.urls())
        folders = []
        ignored = []
        for url in urls:
            path = url.toLocalFile()
            if not path:
                continue
            if not osp.isdir(path):
                ignored.append((osp.basename(path), DROP_FILE_REASON))
                continue
            full = osp.abspath(path)
            if folders:
                ignored.append(
                    (osp.basename(full), DROP_EXTRA_FOLDER_REASON)
                )
            else:
                folders.append(full)
        return folders, ignored

    def ignored_text(self, ignored):
        """Return the status line that lists the ignored drop items."""

        parts = ["%s（%s）" % (name, reason) for name, reason in ignored]
        return DROP_IGNORED_PREFIX + "、".join(parts)

    # ------------------------------------------------------------ 选择

    def pick_source_dir(self):
        """Ask for the source folder and parse it right away."""

        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择源目录", self.source_dir() or ""
        )
        if not chosen:
            return
        self.set_source_dir(chosen)

    def source_dir(self) -> str:
        """Return the source folder currently held by the label."""

        text = self.source_label.text()
        return "" if text in ("", "未选择") else text

    def export_dir(self, directory: str) -> str:
        """Return the folder the backup of directory is written into.

        The zip always lands next to the dataset folder, that is in
        the parent folder of the source directory. A source without a
        usable parent - a filesystem root - has no such folder and
        yields an empty string, which aborts the backup.

        Args:
            directory: The source folder, absolute or not.

        Returns:
            The parent folder of directory, or "" when directory is a
            root or has no parent at all.
        """

        source = osp.normpath(osp.abspath(directory))
        parent = osp.dirname(source)
        if not parent or parent == source:
            return ""
        return parent

    def set_source_dir(self, directory: str):
        """Remember the source folder, clear the display and parse it.

        This is the single entry of both the picker and the drop: the
        display is emptied, the folder is remembered and the folder is
        parsed immediately, so the user sees the summary and the
        blockers without a second click.
        """

        directory = (directory or "").strip()
        if not directory:
            return
        self._clear_display()
        self.source_label.setText(directory)
        self.parse_source()
        self._refresh_actions()

    def _clear_display(self):
        """Drop the previous plan, the text display and the counters."""

        self._plan = None
        self._lines = []
        self._suffix_error = ""
        self._suffix_value = ""
        self._time_stamp = ""
        self._check_plan = None
        self._name_problems = []
        self._rename_total = 0
        self._rename_done = 0
        self._suffix_timer.stop()
        self.log.clear()
        self.progress.hide()
        self.status_bar.clearMessage()

    # ------------------------------------------------------------ 后缀

    def suffix_text(self) -> str:
        """Return the raw suffix text of the input field."""

        return self.suffix_edit.text()

    def force_suffix(self) -> bool:
        """Return True when the force suffix checkbox is checked."""

        return self.force_suffix_check.isChecked()

    def _resolve_plan(self, plan, time_stamp=None):
        """Resolve the targets of plan with the current suffix input.

        The suffix is validated first. An unusable value is kept in
        self._suffix_error: it disables the run and is printed by the
        display, while no target is computed at all - a stale target
        would name a file the run cannot produce. A valid value goes
        to resolve_targets together with one minute stamp: a normal
        call takes the current minute, execute() passes the minute
        the button was pressed in, so the run and the redrawn preview
        name the same files.
        """

        suffix, error = rename_core.normalize_suffix(self.suffix_text())
        self._suffix_error = error
        self._suffix_value = suffix
        self._time_stamp = (
            rename_core.now_stamp() if time_stamp is None else time_stamp
        )
        if error:
            return plan
        if not plan.blocked():
            rename_core.resolve_targets(
                plan,
                suffix=suffix,
                time_stamp=self._time_stamp,
                force_suffix=self.force_suffix(),
            )
        problems = rename_core.check_entry_names(plan)
        if plan is self._check_plan:
            for problem in self._name_problems:
                if problem in plan.blockers:
                    plan.blockers.remove(problem)
        self._check_plan = plan
        self._name_problems = problems
        plan.blockers.extend(problems)
        return plan

    def _on_suffix_changed(self, _text=""):
        """Schedule the suffix edit while the user is still typing.

        Re-resolving and redrawing the whole pending list is cheap in
        absolute terms but not free on a folder with ten thousand
        files; typing a suffix with an input method would otherwise
        pay for it once per composition step. The timer coalesces
        those steps into one redraw.
        """

        if self._busy:
            return None
        if self._plan is None:
            self._refresh_actions()
            return None
        self._suffix_timer.start()
        return None

    def flush_suffix(self):
        """Apply the pending suffix edit right now.

        execute() calls this before it reads the plan, so a suffix
        typed just before the click can never be missed. The tests use
        it too, because they do not run an event loop.
        """

        if self._suffix_timer.isActive():
            self._suffix_timer.stop()
            self._apply_suffix()

    def _apply_suffix(self):
        """Re-resolve the current plan and redraw the display.

        Nothing is read from disk again: the labels of the current
        plan are reused, only the target names change. The display is
        rebuilt because its pending lines name those targets.
        """

        if self._busy:
            return None
        plan = self._plan
        if plan is None:
            self._refresh_actions()
            return None
        self._resolve_plan(plan)
        self._render_plan(plan)
        self._refresh_actions()
        return plan

    def _refresh_actions(self):
        """Enable the main button exactly when a run is possible.

        The five conditions are: a source folder, a backup folder
        derived from it, a parsed plan that is not blocked, at least
        one planned rename (nothing to do otherwise), and no running
        scan, backup or rename.
        """

        source = self.source_dir()
        ready = bool(source) and bool(self.export_dir(source))
        ready = ready and self._plan is not None
        ready = ready and not self._plan.blocked()
        ready = ready and bool(self._plan.valid_items())
        ready = ready and not self._suffix_error
        self.execute_button.setEnabled(bool(ready) and not self._busy)

    # ------------------------------------------------------------ 解析

    def parse_source(self):
        """Parse the current source folder into a plan and render it.

        The scan runs on the main thread while the window is disabled
        and the progress bar reports it. A folder that cannot be read
        is reported in the display instead of raising; in both cases
        the button is refreshed from the new plan.
        """

        directory = self.source_dir()
        if not directory:
            return None
        self._busy = True
        self._refresh_actions()
        self.setEnabled(False)
        try:
            plan = rename_core.plan_directory(
                directory,
                progress=self._scan_progress,
                workers=SCAN_WORKERS,
            )
            self._resolve_plan(plan)
        except rename_core.RenameError as error:
            self._fail_parse(error)
            return None
        finally:
            self.progress.hide()
            self._busy = False
            self.setEnabled(True)
            self._refresh_actions()
        self._apply_plan(plan)
        return plan

    def _refresh_after_run(self, plan, result):
        """Rebuild the plan of a successful run, keeping the display.

        The labels of plan are reused instead of reading every json a
        second time: apply_renames only moves files and rewrites
        imagePath, so the dominant labels cannot have changed. The
        rebuilt plan carries the names the run left on disk, which is
        all the button and a later suffix edit need. Skipping that
        read is what keeps the very end of a large run responsive:
        the scan cost would be paid again on files the run just
        wrote. check_entry_names still lists the folder once, so a
        file that appeared during the run blocks the next click.

        The text display keeps the lines of the finished run; only the
        in memory plan is replaced.
        """

        fresh = rename_core.result_plan(plan, result)
        self._resolve_plan(fresh, time_stamp=self._time_stamp)
        self._plan = fresh
        self._refresh_actions()
        return fresh

    def _refresh_plan(self):
        """Parse the folder again after a failed run, keeping display.

        A failed run may leave a mixed folder - the rollback of
        apply_renames is best effort - so the files are really read
        again. The scan reports through the progress bar and pumps
        events, so the window stays alive while it runs; the dialog is
        still disabled, because the failure is reported right after.
        A folder that cannot be read again leaves the dialog without a
        plan and the button disabled.
        """

        directory = self.source_dir()
        if not directory:
            return None
        try:
            plan = rename_core.plan_directory(
                directory,
                progress=self._scan_progress,
                workers=SCAN_WORKERS,
            )
            self._resolve_plan(plan)
        except rename_core.RenameError:
            self._plan = None
            self._refresh_actions()
            return None
        self._plan = plan
        self._refresh_actions()
        return plan

    def _fail_parse(self, error):
        """Report a folder that cannot be parsed at all."""

        self._plan = None
        self._append_line(PARSE_FAIL_FORMAT % error)
        self.status_bar.showMessage(PARSE_FAIL_FORMAT % error)
        return self._lines

    def _apply_plan(self, plan):
        """Store a parsed plan and render its lines."""

        self._plan = plan
        lines = self._render_plan(plan)
        self._refresh_actions()
        return lines

    def _scan_progress(self, done: int, total: int, message: str):
        """Drive the busy bar from a plan_directory callback."""

        self.progress.show()
        self.progress.setRange(0, max(int(total), 1))
        self.progress.setValue(int(done))
        if message and message != "Done":
            self.status_bar.showMessage("正在解析：%s" % message)
        QtCore.QCoreApplication.processEvents()

    def _render_plan(self, plan):
        """Print every line of one parsed plan into the display."""

        lines = self._plan_lines(plan)
        self._lines = list(lines)
        visible = lines
        if len(visible) > DISPLAY_MAX_BLOCKS:
            visible = visible[-DISPLAY_MAX_BLOCKS:]
        self.log.setPlainText("\n".join(visible))
        self.log.moveCursor(QtGui.QTextCursor.MoveOperation.Start)
        if self._suffix_error:
            self.status_bar.showMessage(
                SUFFIX_ERROR_FORMAT % self._suffix_error
            )
        elif not self._lines:
            self.status_bar.showMessage(LOG_PLACEHOLDER)
        else:
            self.status_bar.showMessage(self._lines[0])
        return list(self._lines)

    def _plan_lines(self, plan):
        """Return the display lines of a parsed plan.

        The order is fixed: the summary counters, the ignored json
        count, then either the blockers or the pending renames plus
        the orphan json a run would delete. Only the files that really
        change their name are listed by name, an ignored json and a
        mirrored file are just counted; the cleanable orphan json are
        listed too, because the run removes them for good.
        """

        stats = plan.stats()
        mirrored = len(plan.mirrored)
        other = (
            stats["total"]
            - stats["images"]
            - stats["json"]
            - stats["ignored"]
        )
        lines = [
            SUMMARY_FORMAT % (
                stats["total"],
                stats["images"],
                stats["json"],
                other,
                stats["ignored"],
                mirrored,
            ),
            IGNORED_FORMAT % stats["ignored"],
        ]
        if self._suffix_error:
            lines.append(SUFFIX_ERROR_FORMAT % self._suffix_error)
            if not plan.blocked():
                return lines
        elif self.force_suffix():
            if self._suffix_value:
                lines.append(
                    FORCED_SUFFIX_HINT_FORMAT % (
                        self._suffix_value,
                        self._time_stamp,
                        rename_core.SUFFIX_MARKER,
                    )
                )
            else:
                lines.append(FORCE_CLEAR_HINT_TEXT)
        elif self._suffix_value:
            lines.append(
                SUFFIX_HINT_FORMAT % (
                    self._suffix_value,
                    self._time_stamp,
                    rename_core.SUFFIX_MARKER,
                )
            )
        if plan.blocked():
            lines.append(BLOCKED_FORMAT % self._blocker_count(plan))
            b1 = self._b1_names(plan)
            if b1:
                lines.append(BLOCKED_B1_FORMAT % len(b1))
                lines.extend(b1)
            rest = [
                text for text in plan.blockers
                if "图片缺少同名 json" not in text
            ]
            if rest:
                lines.append(BLOCKED_OTHER_TEXT)
                lines.extend(rest)
            return lines
        pairs = self._rename_pairs(plan)
        if not pairs:
            if not plan.entries():
                lines.append(EMPTY_PLAN_TEXT)
            else:
                lines.append(PENDING_NONE_TEXT)
            return lines
        lines.append(PENDING_FORMAT % len(pairs))
        for source, target in pairs:
            lines.append(RENAME_LINE_FORMAT % (source, target))
        lines.extend(self._pending_delete_lines(plan))
        return lines

    def _pending_delete_lines(self, plan):
        """Return the lines that announce the orphan json deletion.

        The block only shows up when a run can really happen: the main
        button refuses a blocked folder and a folder without a single
        rename, and such a run would not delete anything. The names are
        listed because the deletion is permanent; the backup zip
        written by the same run keeps a copy of every one of them.
        """

        if plan.blocked() or not plan.valid_items():
            return []
        if not plan.cleanable:
            return []
        lines = [PENDING_DELETE_FORMAT % len(plan.cleanable)]
        lines.extend(plan.cleanable)
        return lines

    def _b1_names(self, plan):
        """Return the file names of the images that miss their json."""

        names = []
        for item in plan.items:
            if item.error != "缺少同名 json":
                continue
            names.append(item.image_name)
        return names

    def _blocker_count(self, plan):
        """Return the number of problems shown in the blocker block.

        One blocker text may name several files: the B1 blocker counts
        once per missing image, every other blocker counts once. An
        image listed twice - two images sharing a stem - is counted
        once, because the B5 blocker already covers the double name.
        """

        count = len(self._b1_names(plan))
        for text in plan.blockers:
            if "图片缺少同名 json" not in text:
                count += 1
        return count

    def _rename_pairs(self, plan):
        """Return the (source name, target name) pairs that change name.

        One pair per file that really gets a new name: the image of a
        renamed item plus its json when that json exists. The json of
        an item whose json is missing (the B1 blocker) is never part of
        the plan and never part of this list.
        """

        pairs = []
        for item in plan.valid_items():
            pairs.append((item.image_name, item.target_image_name()))
            pairs.append((item.json_name, item.target_json_name()))
        return pairs

    # ------------------------------------------------------------ 执行

    def execute(self):
        """Back the folder up, then rename it in place.

        The plan comes from the parse that ran when the source folder
        was set, but the minute stamp is taken when this button is
        pressed: the plan is resolved once more with the click minute
        and the display is redrawn, so every file of one run carries
        the same stamp even when the folder was parsed minutes before.
        A blocked plan keeps the button disabled, and this method
        refuses such a plan defensively as well. A plan without a
        single rename is refused too: there is nothing to do and an
        empty backup would only be noise.

        Returns:
            The merged backup/rename result dictionary, or None when
            nothing was done (no source, no parent folder, a blocked
            or missing plan, nothing to rename, or an error).
        """

        directory = self.source_dir()
        if not directory:
            self._warn(SOURCE_NEEDED_TEXT)
            return None
        out_dir = self.export_dir(directory)
        if not out_dir:
            self._warn(NO_PARENT_TEXT)
            return None
        self.flush_suffix()
        if self._plan is None:
            self._warn(PLAN_MISSING_TEXT)
            return None
        plan = self._plan
        if not self._suffix_error and not plan.blocked():
            self._resolve_plan(
                plan, time_stamp=rename_core.now_stamp()
            )
            self._render_plan(plan)
            self._refresh_actions()
        if self._suffix_error:
            self._warn(self._suffix_error)
            return None
        if plan.blocked():
            self._report_blocked(plan)
            return None
        if not plan.valid_items():
            self._warn(NOTHING_TO_RENAME_TEXT)
            return None
        name = osp.basename(osp.normpath(directory))
        target = rename_core.resolve_output_path(
            out_dir,
            BACKUP_NAME_FORMAT % (
                name, rename_core.BACKUP_DEFAULT_SUFFIX
            ),
        )
        return self._run(plan, target)

    def _run(self, plan, path: str):
        """Back the folder up, delete orphan json, then rename in place.

        The steps are ordered: write the backup, delete the cleanable
        orphan json, rename the planned pairs. The backup is written
        and closed first, so every deleted json is kept in the archive
        and stays recoverable. The display gets one progress line per
        renamed file and the closing lines; a failure appends its
        reason instead of a success line, keeps the progress lines that
        were already printed and names the backup and the deletion when
        they already happened. The success path rebuilds the plan from
        the result instead of reading the folder again, which is what
        keeps the tail of a large run responsive.
        """

        pairs = self._rename_pairs(plan)
        self._begin_write_log(len(pairs))
        self._busy = True
        self._refresh_actions()
        self.setEnabled(False)
        backup = None
        deleted = None
        try:
            backup = rename_core.write_backup(
                plan,
                path,
                progress=self._backup_progress,
            )
            if plan.cleanable:
                self.progress.setRange(
                    0, max(len(plan.cleanable), 1)
                )
                self.progress.setValue(0)
                self.status_bar.showMessage(
                    "正在删除无图 json：%s" % plan.directory
                )
                deleted = rename_core.delete_orphan_jsons(
                    plan, progress=self._delete_progress
                )
            self.progress.setRange(0, max(self._rename_total, 1))
            self.progress.setValue(0)
            self.status_bar.showMessage("正在重命名：%s" % plan.directory)
            result = rename_core.apply_renames(
                plan,
                progress=self._rename_progress,
                stage_progress=self._stage_progress,
            )
        except Exception as error:  # noqa: BLE001
            self._finish_write_log(
                plan, error, backup=backup, deleted=deleted
            )
            self._refresh_plan()
            self._report_failure(error)
            return None
        finally:
            self.progress.hide()
            self._busy = False
            self.setEnabled(True)
            self._refresh_actions()
        merged = dict(backup)
        merged.update(result)
        merged["backup_path"] = backup["backup_path"]
        merged["deleted"] = 0
        merged["deleted_names"] = []
        merged["delete_skipped"] = []
        if deleted is not None:
            merged["deleted"] = deleted["deleted"]
            merged["deleted_names"] = deleted["deleted_names"]
            merged["delete_skipped"] = deleted["skipped"]
        self._finish_write_log(plan, None, result=merged, deleted=deleted)
        self._refresh_after_run(plan, merged)
        self._report_success(merged)
        return merged

    def _begin_write_log(self, total: int):
        """Reset the progress counter of the rename phase."""

        self._rename_total = max(int(total), 0)
        self._rename_done = 0
        self.progress.show()
        self.progress.setRange(0, max(self._rename_total, 1))
        self.progress.setValue(0)
        QtCore.QCoreApplication.processEvents()
        return self._rename_total

    def _backup_progress(self, done: int, total: int, message: str):
        """Drive the progress bar while the backup is written."""

        if message == "Done":
            self.status_bar.showMessage("正在关闭备份…")
            QtCore.QCoreApplication.processEvents()
            return None
        self.progress.show()
        self.progress.setRange(0, max(int(total), 1))
        self.progress.setValue(int(done))
        self.status_bar.showMessage(
            "正在备份：%s（%d/%d）" % (message, done, total)
        )
        QtCore.QCoreApplication.processEvents()
        return None

    def _stage_progress(self, done: int, total: int):
        """Drive the bar while every file is moved to its staging name.

        apply_renames stages the whole folder before the first rename
        callback fires, so without this pump a large folder would
        freeze the window right after the backup finished.
        """

        self.progress.show()
        self.progress.setRange(0, max(int(total), 1))
        self.progress.setValue(int(done))
        self.status_bar.showMessage("正在暂存：%d/%d" % (done, total))
        QtCore.QCoreApplication.processEvents()

    def _delete_progress(self, done: int, total: int, message: str):
        """Drive the bar while the cleanable orphan json files go."""

        if message == "Done":
            return None
        self.progress.show()
        self.progress.setRange(0, max(int(total), 1))
        self.progress.setValue(int(done))
        self.status_bar.showMessage(
            DELETING_STATUS_FORMAT % (message, done, total)
        )
        QtCore.QCoreApplication.processEvents()
        return None

    def _rename_progress(
        self, done: int, total: int, source_name: str, target_name: str
    ):
        """Print one line per renamed file of the folder.

        The apply_renames callback counts the files it moves; the
        display reports exactly those files: i is "the i-th renamed
        file" and N was set by _begin_write_log to the number of files
        the plan renames.
        """

        if source_name == "Done":
            return None
        self._rename_done += 1
        line = PROGRESS_LINE_FORMAT % (
            source_name,
            target_name,
            self._rename_done,
            self._rename_total,
        )
        self._append_line(line)
        self.progress.setValue(self._rename_done)
        self.status_bar.showMessage("正在重命名：%s" % target_name)
        QtCore.QCoreApplication.processEvents()
        return line

    def _finish_write_log(
        self, plan, error=None, result=None, backup=None, deleted=None
    ):
        """Print the closing lines of the run.

        A failed run keeps the progress lines, names the reason and -
        when they already happened - the backup and the orphan json
        deletion, because both are the way back. A successful run
        prints the backup path, the deletion and its skipped files, the
        rename count, the files it had to make writable and the four
        bucket summary.
        """

        if error is not None:
            text = FAIL_FORMAT % error
            self._append_line(text)
            match = FAIL_PART_PATTERN.search(str(error))
            if match is not None:
                self._append_line(FAIL_PART_FORMAT % match.group(1))
            self._append_delete_lines(plan, deleted)
            if backup is not None:
                self._append_line(
                    FAIL_BACKUP_FORMAT % backup["backup_path"]
                )
            self.status_bar.showMessage(text)
            return list(self._lines)
        result = result or {}
        backup_path = result.get("backup_path", "")
        files = result.get("files", 0)
        renamed = result.get("renamed", 0)
        kept = result.get("kept", 0)
        mirrored = result.get("mirrored", len(plan.mirrored))
        ignored = result.get("ignored", len(plan.ignored))
        self._append_line(DONE_BACKUP_FORMAT % backup_path)
        self._append_delete_lines(plan, deleted)
        self._append_line(DONE_RENAME_FORMAT % renamed)
        cleared = result.get("read_only_cleared") or []
        if cleared:
            self._append_line(
                DONE_READONLY_FORMAT
                % (len(cleared), "、".join(cleared))
            )
        summary = DONE_SUMMARY_FORMAT % (
            files,
            renamed,
            kept,
            mirrored,
            ignored,
        )
        self._append_line(summary)
        self.status_bar.showMessage(DONE_BACKUP_FORMAT % backup_path)
        return list(self._lines)

    def _append_delete_lines(self, plan, deleted):
        """Print the orphan json deletion of a run, when there was one.

        Nothing is printed for a folder without a single cleanable
        json: the run then never touched an ignored file. Skipped
        candidates are named together with their reason, because they
        are the files the user might still want to remove by hand.
        """

        if deleted is None or not plan.cleanable:
            return []
        lines = [DONE_DELETE_FORMAT % deleted["deleted"]]
        skipped = deleted.get("skipped") or []
        if skipped:
            parts = [
                "%s（%s）" % (name, reason)
                for name, reason in skipped
            ]
            lines.append(
                DELETE_SKIPPED_FORMAT % (len(parts), "、".join(parts))
            )
        for line in lines:
            self._append_line(line)
        return lines

    # ------------------------------------------------------------ 报告

    def _report_blocked(self, plan):
        """Keep the folder untouched and report the blockers again."""

        text = BLOCKED_FORMAT % self._blocker_count(plan)
        self.status_bar.showMessage(text)
        return text

    def _report_success(self, result):
        """Tell the user where the backup is and how many files moved."""

        text = "%s\n%s" % (
            DONE_BACKUP_FORMAT % result["backup_path"],
            DONE_RENAME_FORMAT % result["renamed"],
        )
        if result.get("deleted"):
            text = "%s\n%s" % (
                text,
                DONE_DELETE_FORMAT % result["deleted"],
            )
        self.status_bar.showMessage(text.replace("\n", "；"))
        QtWidgets.QMessageBox.information(self, WINDOW_TITLE, text)
        return text

    def _report_failure(self, error):
        """Show the failure, half finished archive path included."""

        text = FAIL_FORMAT % error
        self.status_bar.showMessage(text)
        QtWidgets.QMessageBox.warning(self, FAIL_TITLE, text)
        return text

    def _warn(self, text: str):
        """Show one warning popup and mirror it in the status bar."""

        self.status_bar.showMessage(text)
        QtWidgets.QMessageBox.warning(self, WINDOW_TITLE, text)
        return text

    # ------------------------------------------------------------ 显示器

    def _append_line(self, text: str):
        """Append one line to the display and to the in memory log.

        The widget is capped at DISPLAY_MAX_BLOCKS lines, so its own
        text may be dropped; the log list keeps the whole run.
        """

        text = str(text)
        self.log.appendPlainText(text)
        self._lines.append(text)
        return text

    def plain_text(self) -> str:
        """Return the whole display as one newline joined string."""

        return "\n".join(self._lines)

    def log_lines(self):
        """Return the display lines as a list of strings."""

        return list(self._lines)
