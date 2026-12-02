"""Batch rename a flat dataset folder by dominant label, in place.

The tool is a project specific addition upstream does not offer, so it
lives inside anylabeling/custom and is attached to the labeling widget
from two mount lines in LabelingWidget.__init__, one import and one
call to install_rename_tool. The Tool menu entry it adds opens a dialog
that backs the dataset folder up first and then renames the files
inside the folder itself: one click writes <source>_backup.zip next to
the dataset, and only after that archive is closed does the tool delete
the orphan json files, rename the image/json pairs in place and
rewrite the imagePath of every renamed json. The backup is the safety
net; the source folder is the result. The dialog shows a read only
text display: picking or dropping a folder parses it at once and
prints the counters, the ignored json count, the orphan json a run
would delete, the blockers or the <source> -> <target> lines of the
files that have to be renamed; a blocked folder - or a folder without
a single rename - disables the main button instead of opening a popup.

The window carries one optional suffix field. A non empty suffix
turns a pair without a suffix block into
<label>_<n>_<suffix>_<YYYYMMDDHHMM>sf - even when the pair is named
compliant already - while a pair that already carries that block
keeps its suffix and its time and has only the leading <label>_<n>
recomputed. The time stamp is the local minute the main button is
pressed, so one run shares one stamp; a legacy 8 digit date block is
preserved the same way. A "force suffix" checkbox overrides that
preservation: every pair then takes the suffix field and the click
minute, or loses its block when the field is blank. An unusable
suffix (an underscore, an illegal file name character, two dots) is
reported in the display and disables the run.

Modules:

* rename_core - the rules, the plan, the backup writer, the orphan
  json cleanup and the in place rename, no Qt;
* launcher - lazy import of the dialog, one instance per widget;
* dialog - the window, the text display and the progress report.

Target name rule: the image and the json of a renamed pair become
<label>_<n><ext>, or <label>_<n>_<suffix>_<YYYYMMDDHHMM>sf<ext> when
the suffix field is filled or the pair already carries that block.
The run suffix is appended even to a pair whose name is compliant
already; an existing block keeps its suffix and its time untouched.
A name must be non empty, slash free, free of two dots and relative;
the target of a renamed file may not equal the name of a file that is
kept as is. The backup keeps the current names of every top level
file, ignored json included, because it mirrors the folder as it was
before the run.

Blocking conditions: an image without its json, an unparsable json, a
sub directory, two files sharing a stem, and a target name colliding
with a kept name. A json without its image is not a blocker: the
rename rules ignore it and only its count is reported; the same run
deletes it permanently after the backup was written, so the archive
keeps every one of them and the deletion stays recoverable. A json
whose stem carries another top level item of any other extension
(.tif, .gif, .txt, a directory ...) is protected and never deleted. A
blocked plan writes nothing at all - not even the .part file of the
backup.

The scan reads label files with a small thread pool and builds the
plan on the main thread in natural order; the backup and the rename
run on the main thread with QCoreApplication.processEvents driving
the progress bar (the staging pass and the backup close pump too),
while the dialog is disabled so no reentry is possible; there is no
cancel button either, which keeps the folder and the backup
consistent.
"""

from .dialog import RenameDialog, install_rename_tool
from .launcher import launch_rename_tool

__all__ = [
    "RenameDialog",
    "install_rename_tool",
    "launch_rename_tool",
]
