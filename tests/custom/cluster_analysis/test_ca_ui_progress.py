"""Tests of the progress page of the cluster analysis window."""

from anylabeling.custom.cluster_analysis.ui import progress_page


def _make_page(qapp):
    return progress_page.ProgressPage()


def test_page_has_every_stage(qapp):
    page = _make_page(qapp)
    assert set(page.stage_labels) == set(progress_page.STAGE_ORDER)
    assert page.cancel_button.isEnabled()
    page.deleteLater()


def test_set_progress_updates_bar_and_message(qapp):
    page = _make_page(qapp)
    page.set_progress("extract", 3, 10, "处理中")
    assert page.bar.maximum() == 10
    assert page.bar.value() == 3
    assert page.message_label.text() == "处理中"
    assert "处理中" in page.log.toPlainText()
    page.deleteLater()


def test_mark_stage_done_ticks_the_label(qapp):
    page = _make_page(qapp)
    page.mark_stage_done("scan", 7)
    label = page.stage_labels["scan"]
    assert label.text().startswith("✓")
    assert "(7)" in label.text()
    page.deleteLater()


def test_reset_clears_the_page(qapp):
    page = _make_page(qapp)
    page.set_progress("extract", 3, 10, "处理中")
    page.set_eta("剩余 1 分钟")
    page.mark_stage_done("scan", 7)
    page.reset()
    assert page.bar.value() == 0
    assert page.message_label.text() == ""
    assert page.eta_label.text() == ""
    assert page.log.toPlainText() == ""
    assert page.cancel_button.isEnabled()
    page.deleteLater()


def test_show_ending_disables_the_cancel_button(qapp):
    page = _make_page(qapp)
    page.show_ending()
    assert page.cancel_button.isEnabled() is False
    assert page.message_label.text() == progress_page.CANCEL_MESSAGE
    page.deleteLater()


def test_cancel_button_emits_the_signal(qapp):
    page = _make_page(qapp)
    calls = []
    page.cancel_requested.connect(lambda: calls.append(True))
    page.cancel_button.click()
    assert calls == [True]
    page.deleteLater()


def test_set_eta_shows_text(qapp):
    page = _make_page(qapp)
    page.set_eta("预计剩余 2 分钟")
    assert page.eta_label.text() == "预计剩余 2 分钟"
    page.deleteLater()
