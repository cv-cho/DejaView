from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel,
                             QListWidget, QPushButton, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from .editing import plane, plane_axes
from .propagation import prepare_volume, solve_volume
from .schema import BY_ID
from .settings import RW_BETA, RW3D_MARGIN_MM


class VolumeSignals(QObject):
    finished = pyqtSignal(int, object, str)


class VolumeWorker(QRunnable):
    def __init__(self, generation, problem):
        super().__init__()
        self.generation, self.problem = generation, problem
        self.signals = VolumeSignals()

    def run(self):
        try:
            self.signals.finished.emit(self.generation, solve_volume(self.problem), "")
        except Exception as error:
            self.signals.finished.emit(self.generation, None, str(error))


@dataclass
class VolumeContext:
    panel: object
    session: object
    edit_generation: int
    view: str
    selected: int


class VolumePropagation(QGroupBox):
    def __init__(self, owner):
        super().__init__("3D Random Walker · Propagate anchors")
        self.owner = owner
        self.context = self.result = self.job = None
        self.generation = 0
        self.display_key = None
        self.anchor_indices = []
        self._refreshing = False
        self.error_key, self.error_text = None, ""
        self.preview_changed, self.changed_slices = 0, {}
        self.inspect_cursor = 0
        self.phases = {}
        self.workflow_statuses = {}
        self.draft_undo, self.draft_redo = [], []
        self.initial_candidate = None
        self.queued_compute = None
        self.stage = QLabel()
        self.stage.setWordWrap(True)
        self.stage.setStyleSheet("color:#ffe08b;font-weight:600")
        self.range_summary = QLabel()
        self.range_summary.setWordWrap(True)
        self.mark = QPushButton("Add anchor Shift+Q")
        self.mark.setToolTip("Use the complete contour of this label on the current slice as an anchor.")
        self.unmark = QPushButton("Remove anchor")
        self.mark.clicked.connect(lambda: self.mark_current(False))
        self.unmark.clicked.connect(lambda: self.mark_current(True))
        self.anchor_list = QListWidget()
        self.anchor_list.setFixedHeight(66)
        self.anchor_list.setToolTip("Double-click to visit an anchor. Refresh it after edits.")
        self.anchor_list.itemDoubleClicked.connect(self.jump_anchor)
        self.start, self.stop = QSpinBox(), QSpinBox()
        self.start.setPrefix("Start ")
        self.stop.setPrefix("End ")
        self.start.setMinimum(1)
        self.stop.setMinimum(1)
        bounds = QHBoxLayout()
        bounds.addWidget(self.start)
        bounds.addWidget(self.stop)
        self.auto_range = QPushButton("Anchor range plus 2 slices on each side")
        self.auto_range.clicked.connect(self.use_anchor_span)
        self.margin = QDoubleSpinBox()
        self.margin.setRange(RW3D_MARGIN_MM, RW3D_MARGIN_MM)
        self.margin.setValue(RW3D_MARGIN_MM)
        self.margin.setEnabled(False)
        self.beta = QDoubleSpinBox()
        self.beta.setRange(RW_BETA, RW_BETA)
        self.beta.setValue(RW_BETA)
        self.beta.setEnabled(False)
        self.compute = QPushButton("Compute and save W" if owner.auto_apply else "Compute 3D W")
        self.compute.clicked.connect(self.start_preview)
        self.apply = QPushButton("Save 3D result Enter")
        self.apply.clicked.connect(self.apply_preview)
        self.cancel = QPushButton("Cancel Esc")
        self.cancel.clicked.connect(self.cancel_preview)
        self.visible = QCheckBox("Show preview on slice")
        self.visible.setChecked(True)
        self.visible.toggled.connect(owner.render_all)
        self.inspect = QPushButton("Inspect interpolated slice")
        self.inspect.clicked.connect(self.inspect_preview)
        self.note = QLabel("Anchors will appear here.")
        self.note.setWordWrap(True)
        self.note.setFixedHeight(100)
        layout = QVBoxLayout(self)
        layout.addWidget(self.stage)
        tabs = QHBoxLayout()
        self.step_buttons = []
        titles = ("1 Range", "2 Edit", "3 Fill and save", "4 Done") if owner.auto_apply else ("1 Range", "2 Edit", "3 Compute", "4 Save")
        for index, title in enumerate(titles):
            button = QPushButton(title)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, i=index: self.go_step(i))
            tabs.addWidget(button)
            self.step_buttons.append(button)
        layout.addLayout(tabs)
        layout.addWidget(self.range_summary)
        self.pages = QStackedWidget()
        page_layouts = []
        for _ in range(4):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            self.pages.addWidget(page)
            page_layouts.append(page_layout)
        range_page, annotate_page, compute_page, review_page = page_layouts
        range_page.addWidget(QLabel("Set the first and last slices for this structure."))
        range_page.addLayout(bounds)
        range_page.addWidget(self.auto_range)
        self.confirm = QPushButton("Confirm range and edit")
        self.confirm.clicked.connect(self.confirm_range)
        range_page.addWidget(self.confirm)
        range_page.addStretch()
        annotate_page.addWidget(owner.selection_widget)
        anchors = QHBoxLayout()
        anchors.addWidget(self.mark)
        anchors.addWidget(self.unmark)
        annotate_page.addLayout(anchors)
        annotate_page.addWidget(self.anchor_list)
        self.to_compute = QPushButton("Finish anchors and compute")
        self.to_compute.clicked.connect(lambda: self.start_preview() if owner.auto_apply else self.go_step(2))
        annotate_page.addWidget(self.to_compute)
        annotate_page.addStretch()
        fixed = QLabel(f"Sensitivity {RW_BETA:g} · margin {RW3D_MARGIN_MM:g} mm (fixed)")
        fixed.setWordWrap(True)
        compute_page.addWidget(fixed)
        compute_page.addWidget(self.compute)
        self.stop_compute = QPushButton("Cancel compute (Esc); keep 2D edits")
        self.stop_compute.clicked.connect(owner.cancel_polygon)
        compute_page.addWidget(self.stop_compute)
        self.stop_compute.setVisible(owner.auto_apply)
        compute_page.addStretch()
        review_page.addWidget(self.visible)
        review_page.addWidget(self.inspect)
        approval = QHBoxLayout()
        approval.addWidget(self.apply)
        approval.addWidget(self.cancel)
        review_page.addLayout(approval)
        self.again = QPushButton("Edit this label again")
        self.again.clicked.connect(lambda: self.go_step(1))
        review_page.addWidget(self.again)
        review_page.addStretch()
        if owner.auto_apply:
            self.mark.hide()
            self.apply.hide()
            self.visible.hide()
            self.inspect.hide()
            self.cancel.hide()
            self.confirm.setText("Range set: edit slices")
            self.to_compute.setText("Finish edits, fill and save")
        layout.addWidget(self.pages)
        layout.addWidget(self.note)
        self.apply.setEnabled(False)
        self.cancel.setEnabled(False)
        self.inspect.setEnabled(False)
        for control in (self.start, self.stop):
            control.valueChanged.connect(self.parameters_changed)
        if owner.auto_apply:
            # A single persistent work surface replaces the four navigation pages.
            for button in self.step_buttons:
                button.hide()
            self.pages.hide()
            compact = QWidget()
            work = QVBoxLayout(compact)
            work.setContentsMargins(0, 0, 0, 0)
            range_row = QHBoxLayout()
            range_row.addWidget(self.start)
            range_row.addWidget(self.stop)
            work.addLayout(range_row)
            work.addWidget(owner.selection_widget)
            work.addWidget(self.anchor_list)
            self.anchor_list.setFixedHeight(52)
            self.anchor_list.setToolTip("Edited slices become anchors. Double-click to revisit.")
            work.addWidget(self.compute)
            work.addWidget(self.stop_compute)
            work.addWidget(self.inspect)
            work.addWidget(self.apply)
            work.addWidget(self.cancel)
            layout.insertWidget(2, compact)
            self.note.setMinimumHeight(34)
            self.note.setMaximumHeight(53)
            self.compute.setText("W   Fill in 3D and save")
            self.apply.setText("Approve preview and save")
            self.cancel.setText("Cancel preview; retain edits (Esc)")

    def workflow(self, panel=None):
        panel = panel or self.owner.panels[self.owner.active]
        if panel.session is None:
            return {}
        return panel.session.workflows.get(f"{panel.view()}:{self.owner.selected}", {})

    def go_step(self, index):
        panel = self.owner.panels[self.owner.active]
        if panel.session is None:
            return
        if self.busy:
            self.fail("Save the 3D preview or press Esc first.")
            return
        record = self.workflow(panel)
        if self.owner.auto_apply and index in (1, 2):
            self.save_current_range(panel)
            record = self.workflow(panel)
        if index in (1, 2) and (not record.get("confirmed") or
                (record.get("start"), record.get("stop")) != (self.start.value()-1, self.stop.value()-1)):
            self.fail("Confirm the range in step 1.")
            return
        if index == 2 and not self.compute.isEnabled():
            self.fail("Edit at least two different slices in range. Anchors are added automatically." if self.owner.auto_apply else
                      "Add at least two valid anchors in range. Press Enter to apply any pending draft.")
            return
        self.phases[self.scope(panel)] = index
        self.refresh()

    def confirm_range(self):
        if not self.owner.finish_interactions():
            return
        panel = self.owner.panels[self.owner.active]
        if panel.session is None:
            return
        try:
            if panel.session.set_range(panel.view(), self.owner.selected, self.start.value()-1, self.stop.value()-1):
                self.owner.changed(panel)
            self.error_text = ""
            self.phases[self.scope(panel)] = 1
            self.owner.save_all()
            self.refresh()
            panel.render()
        except Exception as error:
            self.fail(str(error))

    @property
    def busy(self):
        return self.context is not None

    def refresh(self):
        if not hasattr(self.owner, "panels") or self._refreshing:
            return
        self._refreshing = True
        try:
            self.refresh_state()
        finally:
            self._refreshing = False

    def scope(self, panel):
        return id(panel.session), panel.view(), self.owner.selected

    def clear_label_state(self, panel, selected):
        session_id = id(panel.session)
        for cache in (self.phases, self.workflow_statuses):
            for key in tuple(cache):
                if key[0] == session_id and key[2] == selected:
                    del cache[key]
        if self.error_key and self.error_key[0] == session_id and self.error_key[2] == selected:
            self.error_key, self.error_text = None, ""
        self.display_key = None

    def parameters_changed(self, *unused):
        if not self._refreshing and not self.busy:
            self.error_text = ""
            if self.owner.auto_apply:
                self.save_current_range(self.owner.panels[self.owner.active])
            self.refresh()

    def save_current_range(self, panel):
        if panel.session is None or self.start.value() > self.stop.value():
            return False
        if panel.session.set_range(panel.view(), self.owner.selected, self.start.value()-1, self.stop.value()-1):
            self.owner.changed(panel)
        return True

    def set_bound_from_slider(self, start):
        if self.busy:
            self.fail("Wait for the 3D calculation before changing the range.")
            return
        name = self.owner.active
        panel = self.owner.panels[name]
        if panel.session is None or not self.owner.finish_interactions() or not self.owner.activate(name):
            return
        self.refresh()
        value = panel.index()+1
        self._refreshing = True
        try:
            if start:
                self.start.setValue(value)
                self.stop.setValue(max(value, self.stop.value()))
            else:
                self.stop.setValue(value)
                self.start.setValue(min(value, self.start.value()))
        finally:
            self._refreshing = False
        self.save_current_range(panel)
        self.phases[self.scope(panel)] = 0
        self.refresh()
        panel.render()
        self.owner.statusBar().showMessage(f"{name} / {panel.view()} {value} · {'Start Z' if start else 'End X'} saved")

    def cancel_queued_compute(self, panel, error):
        if self.queued_compute is not None and self.queued_compute[0] is panel:
            self.queued_compute = None
            self.fail("3D fill stopped: could not apply the latest 2D selection: " + error)

    def resume_queued_compute(self):
        if self.queued_compute is None:
            return
        panel, session, view, selected = self.queued_compute
        if panel.session is not session or panel.view() != view or self.owner.selected != selected or self.owner.active != panel.modality:
            self.queued_compute = None
            return
        if any(p.selection_pending() for p in self.owner.panels.values()):
            return
        self.queued_compute = None
        self.start_preview()

    def fail(self, message):
        panel = self.owner.panels[self.owner.active]
        self.error_key, self.error_text = self.scope(panel), message
        self.note.setToolTip(message)
        self.owner.report_error(message, modal=False)
        self.refresh()

    def refresh_state(self):
        panel = self.context.panel if self.busy else self.owner.panels[self.owner.active]
        session = panel.session
        available = session is not None
        view = self.context.view if self.busy else panel.view()
        selected = self.context.selected if self.busy else self.owner.selected
        self.setTitle(f"3D RW · {panel.modality} / {view} / {BY_ID[selected].title}")
        ready = False
        pending_2d = any(p.selection_pending() if self.owner.auto_apply else p.selection_context is not None
                         for p in self.owner.panels.values())
        if available:
            key = (id(session), view, selected)
            if self.display_key != key:
                self.display_key = key
                maximum = session.labels.shape[plane_axes(view)[0]]
                for control in (self.start, self.stop):
                    control.setMaximum(maximum)
                self.set_anchor_range(panel, view, selected)
            states = session.anchor_slices(view, selected)
            workflow = session.workflows.get(f"{view}:{selected}", {})
            confirmed = bool(workflow.get("confirmed"))
            bounds_match = (workflow.get("start"), workflow.get("stop")) == (self.start.value()-1, self.stop.value()-1)
            within = {i: valid for i, valid in states.items() if self.start.value()-1 <= i <= self.stop.value()-1}
            valid = sum(bool((ok or self.owner.auto_apply) and np.any(plane(session.labels, view, i) == selected)) for i, ok in within.items())
            stale = any(not ok for ok in within.values())
            ready = confirmed and bounds_match and valid >= 2 and (not stale or self.owner.auto_apply) and not pending_2d
            self.anchor_indices = sorted(states)
            self.anchor_list.clear()
            for index in self.anchor_indices:
                voxels = np.count_nonzero(plane(session.labels, view, index) == selected)
                status = "valid" if states[index] else "changed; refresh"
                outside = " · outside range" if index not in within else ""
                self.anchor_list.addItem(f"{index+1} · {voxels:,} voxels · {status}{outside}")
            if not self.busy:
                reason = ("Confirm the range in step 1 first." if not confirmed or not bounds_match else
                          ("2D selection will be applied and saved when ready." if self.owner.auto_apply else
                           "Press Enter to apply the 2D selection, refine it, then press Shift+Q.") if pending_2d else
                          "Refresh or remove edited anchors." if stale and not self.owner.auto_apply else
                          "Start must not exceed end." if self.start.value() > self.stop.value() else
                          (f"Edit {2-valid} more slices to add anchors." if self.owner.auto_apply else
                           f"Include {2-valid} more anchors in range or add them with Shift+Q.") if valid < 2 else
                          ("W: fill from the latest edits, replace and save." if self.owner.auto_apply else
                           "Press W to compute. Anchor slices are preserved."))
                phase = self.phases.setdefault(self.scope(panel), 3 if workflow.get("status") == "saved" else 1 if confirmed else 0)
                status = workflow.get("status")
                if self.owner.auto_apply and status == "saved" and self.workflow_statuses.get(self.scope(panel)) != "saved":
                    phase = self.phases[self.scope(panel)] = 3
                self.workflow_statuses[self.scope(panel)] = status
                if workflow.get("status") != "saved" and phase == 3:
                    phase = self.phases[self.scope(panel)] = 1 if confirmed else 0
                self.pages.setCurrentIndex(phase)
                self.stage.setText(("1/4 · Select a range", "2/4 · Edit and anchor with Shift+Q",
                                    "3/4 · Fill from anchors", "4/4 · Saved")[phase])
                if self.owner.auto_apply and phase == 1:
                    self.stage.setText("2/4 · Click vertices, then the first point or Enter" if
                                       self.owner.tool == "polygon" and self.owner.default_label_tool() == "polygon" else
                                       "2/4 · Edits are applied and anchored")
                if self.owner.auto_apply and phase == 2:
                    self.stage.setText("3/4 · Fill from latest edits and save")
                self.note.setText(f"Valid anchors: {valid} · spacing "
                                  f"{session.spacing_xyz[::-1][plane_axes(view)[0]]:.2f} mm\n" + reason)
                history = session.volume_history.get(str(selected))
                if history:
                    bounds = history["range_one_based"]
                    if phase == 3:
                        saved_title = "Applied and saved" if history.get("application_mode") == "automatic" else "Saved"
                        self.stage.setText(f"4/4 · {saved_title} · {history['view']} {bounds[0]} to {bounds[1]}")
                    self.note.setText("To recompute in this view:\n" + self.note.text()
                                      + f"\nLast approved: {history['view']} {bounds[0]} to {bounds[1]}, "
                                      f"{history['changed_voxels']:,} voxels changed; further edits allowed")
                if self.job is not None:
                    self.stage.setText("Cancelling")
                    self.note.setText("Discarding the pending result. Retry when finished.")
                elif self.error_key == self.scope(panel) and self.error_text:
                    self.stage.setText("Cannot proceed. See below.")
                    self.note.setText(self.error_text)
                if self.queued_compute is not None:
                    self.stage.setText("Waiting for 2D edits before 3D fill")
            elif self.result is None:
                self.pages.setCurrentIndex(2)
                self.stage.setText("3/4 · Computing 3D; will apply and save" if self.owner.auto_apply else
                                   "3/4 · Computing 3D; no changes yet")
            else:
                self.pages.setCurrentIndex(3)
                self.stage.setText("4/4 · Review preview, then press Enter")
            if self.busy and self.error_key == self.scope(panel) and self.error_text:
                self.stage.setText("Cannot proceed. See below.")
                self.note.setText(self.error_text)
        else:
            self.anchor_list.clear()
            self.stage.setText("No editable MRI.")
            self.note.setText("")
        editable = available and not self.busy
        for widget in (self.mark, self.unmark, self.start, self.stop, self.auto_range, self.confirm):
            widget.setEnabled(editable)
        self.mark.setEnabled(editable and confirmed and bounds_match and not pending_2d if available else False)
        self.compute.setEnabled(editable and self.job is None and (ready or self.owner.auto_apply and pending_2d))
        self.stop_compute.setEnabled(self.busy or self.queued_compute is not None)
        self.to_compute.setEnabled(self.compute.isEnabled())
        self.apply.setEnabled(self.busy and self.result is not None and self.job is None)
        self.cancel.setEnabled(self.busy)
        self.inspect.setEnabled(self.busy and self.result is not None and self.job is None
                                and self.result.stop-self.result.start+1 > len(self.result.anchors))
        self.again.setEnabled(editable)
        self.range_summary.setText(f"Range {self.start.value()} to {self.stop.value()} · anchors: {valid if available else 0}")
        for i, button in enumerate(self.step_buttons):
            button.setChecked(i == self.pages.currentIndex())
            button.setEnabled(not self.busy)
        # QStackedWidget otherwise reserves the largest step even for a short page.
        page_layout = self.pages.currentWidget().layout()
        height = page_layout.totalHeightForWidth(max(300, self.pages.width()))
        self.pages.setFixedHeight(max(page_layout.minimumSize().height(), height, page_layout.sizeHint().height()))
        for other in self.owner.panels.values():
            other.canvas.update_cursor()
        if self.owner.auto_apply and available:
            # Status is derived from work, never from a page the user must navigate to.
            self.setTitle("3D propagation")
            self.range_summary.setText(f"Anchors: {valid}  ·  Z start / X end")
            if self.busy:
                self.stage.setText("3/3 · Computing" if self.result is None else "3/3 · Review")
            elif self.job is None and not (self.error_key == self.scope(panel) and self.error_text):
                status = self.workflow(panel).get("status")
                self.stage.setText("3/3 · 3D saved" if status == "saved" else
                                   "2/3 · Edit anchors" if confirmed and bounds_match else "1/3 · Set range")
                self.note.setText("Ready. Press W to fill." if ready else
                                  "Selecting..." if pending_2d else
                                  "Edit at least two slices in range." if confirmed and bounds_match else
                                  "Use Z and X to set the range.")
                self.note.setToolTip("")
                history = session.volume_history.get(str(selected))
                if status == "saved" and history:
                    warnings = history.get("quality_notes", [])
                    self.note.setText("Check the slices between anchors.")
                    self.note.setToolTip("\n".join(warnings))
                elif len(within) >= 2:
                    gap = max(np.diff(sorted(within)))*session.spacing_xyz[::-1][plane_axes(view)[0]]
                    self.note.setToolTip(f"Largest gap: {gap:.1f} mm. Add anchors where contours change.")
            preview = self.busy and self.result is not None
            self.compute.setVisible(not preview)
            self.apply.setVisible(preview)
            self.inspect.setVisible(preview)
            self.cancel.setVisible(preview)
            self.stop_compute.setVisible(self.job is not None or self.queued_compute is not None)

    def set_anchor_range(self, panel, view, selected, prefer_saved=True):
        record = panel.session.workflows.get(f"{view}:{selected}", {})
        if prefer_saved and record.get("confirmed"):
            self.start.setValue(record["start"]+1)
            self.stop.setValue(record["stop"]+1)
            return
        anchors = [i for i, valid in panel.session.anchor_slices(view, selected).items() if valid]
        first, last = (min(anchors), max(anchors)) if anchors else (panel.index(), panel.index())
        self.start.setValue(max(1, first-2+1))
        self.stop.setValue(min(self.stop.maximum(), last+2+1))

    def use_anchor_span(self):
        if not self.busy:
            panel = self.owner.panels[self.owner.active]
            if panel.session is not None:
                self.set_anchor_range(panel, panel.view(), self.owner.selected, prefer_saved=False)

    def mark_current(self, remove=False):
        if self.owner.auto_apply and not self.owner.finish_live_selections():
            return
        if any(p.selection_context is not None for p in self.owner.panels.values()):
            self.fail("Press Enter, finish brush edits and anchor with Shift+Q.")
            return
        if not self.owner.finish_interactions():
            return
        panel = self.owner.panels[self.owner.active]
        if panel.session is None:
            return
        workflow = self.workflow(panel)
        if not workflow.get("confirmed") or (workflow.get("start"), workflow.get("stop")) != (self.start.value()-1, self.stop.value()-1):
            self.fail("Confirm the range before editing and adding anchors.")
            return
        if not workflow["start"] <= panel.index() <= workflow["stop"]:
            self.fail("Outside the confirmed range. Move inside or change the range.")
            return
        self.error_text = ""
        if panel.session.mark_anchor(panel.view(), panel.index(), self.owner.selected, remove):
            self.owner.changed(panel)
        self.phases[self.scope(panel)] = 1
        self.refresh()
        panel.render()

    def jump_anchor(self, item):
        panel = self.context.panel if self.busy else self.owner.panels[self.owner.active]
        row = self.anchor_list.row(item)
        if 0 <= row < len(self.anchor_indices):
            if self.busy:
                panel.view_combo.setCurrentText(self.context.view)
            self.owner.step_slice(self.anchor_indices[row] - panel.index(), panel.modality)

    def start_preview(self):
        panel = self.owner.panels[self.owner.active]
        if self.owner.auto_apply and any(p.selection_pending() for p in self.owner.panels.values()):
            self.queued_compute = (panel, panel.session, panel.view(), self.owner.selected)
            self.refresh()
            return
        if self.owner.auto_apply:
            self.owner.finish_live_selections()
        if any(p.selection_context is not None for p in self.owner.panels.values()):
            self.fail("Only a 2D preview. Apply with Enter, refine, anchor with Shift+Q and press W.")
            return
        if self.job is not None or not self.owner.finish_interactions():
            return
        panel = self.owner.panels[self.owner.active]
        if panel.session is None:
            return
        self.error_text = ""
        if self.owner.auto_apply:
            self.save_current_range(panel)
            if panel.session.refresh_latest_anchors(panel.view(), self.owner.selected, self.start.value()-1, self.stop.value()-1):
                self.owner.changed(panel)
            if not self.owner.save_all():
                self.fail("Save failed. 3D fill not started; check the warning.")
                return
        workflow = self.workflow(panel)
        if not workflow.get("confirmed") or (workflow["start"], workflow["stop"]) != (self.start.value()-1, self.stop.value()-1):
            self.fail("Confirm the updated range first.")
            return
        try:
            problem = prepare_volume(panel.array, panel.session, panel.view(), self.owner.selected,
                                     self.start.value()-1, self.stop.value()-1, RW3D_MARGIN_MM, RW_BETA)
        except Exception as error:
            self.fail(str(error))
            return
        self.generation += 1
        self.context = VolumeContext(panel, panel.session, panel.session.generation, panel.view(), self.owner.selected)
        self.result = None
        self.preview_changed, self.changed_slices = 0, {}
        self.inspect_cursor = 0
        self.draft_undo.clear()
        self.draft_redo.clear()
        self.job = VolumeWorker(self.generation, problem)
        self.job.signals.finished.connect(self.ready)
        self.note.setText(f"Computing 3D · {problem.image.size:,} voxels\n"
                          "Navigate between slices and views. Apply or cancel before editing.")
        self.refresh()
        if hasattr(self.owner, "volume_scroll"):
            self.owner.volume_scroll.ensureWidgetVisible(self)
        QThreadPool.globalInstance().start(self.job)

    def ready(self, generation, result, error):
        self.job = None
        if generation == self.generation and self.context is not None:
            if not self.is_current():
                self.cancel_preview()
                self.fail("Anchors changed. Discarded 3D draft.")
            elif error:
                self.context = None
                self.fail(error)
            else:
                self.result = result
                self.initial_candidate = result.mask.copy()
                self.update_preview_note()
                if self.owner.auto_apply and not result.requires_review:
                    self.result.auto_applied = True
                    self.apply_preview()
        self.refresh()
        self.owner.render_all()

    def update_preview_note(self):
        if self.result is None:
            return
        result = self.result
        self.preview_changed, self.changed_slices = result.change_summary(self.context.session.labels)
        result.manual_edited = not np.array_equal(result.mask, self.initial_candidate)
        self.note.setText(f"{result.start+1} to {result.stop+1} · {len(self.changed_slices)} slices / "
                          f"{self.preview_changed:,} voxels to change\nE to erase, B to add, Enter to save\n"
                          "Yellow: draft / red hatching: removal")
        self.note.setToolTip("Sensitivity 130 / margin 4 mm. Refine anchors near the search boundary.")
        if result.touches_boundary:
            self.note.setText(self.note.text() + "\nNear search boundary: refine or add anchors.")
        if result.extrapolated_slices:
            self.note.setText(self.note.text() + f"\nExtrapolated slices outside anchors: {result.extrapolated_slices}.")
        if result.quality_notes:
            self.note.setText("\n".join(result.quality_notes) + "\nReview and approve the preview or cancel with Esc.")
        if result.discarded_initial_indices is not None and len(result.discarded_initial_indices):
            self.note.setText(self.note.text() + f"\nDiscarding {len(result.discarded_initial_indices):,} untouched draft voxels outside the range.")

    def is_current(self):
        context = self.context
        return (context is not None and context.panel.session is context.session
                and context.session.generation == context.edit_generation
                and self.owner.selected == context.selected and self.owner.active == context.panel.modality)

    def apply_preview(self):
        if self.result is None or self.job is not None:
            return
        if not self.is_current():
            self.cancel_preview()
            self.fail("Mask changed. Draft discarded; please recompute.")
            return
        panel = self.context.panel
        panel.canvas.finish_draft()
        try:
            changed = panel.session.replace_volume(self.result)
            self.cancel_preview()
            self.phases[self.scope(panel)] = 3
            panel.selection_reference = None
            self.owner.set_tool(self.owner.default_label_tool() if self.owner.auto_apply else "brush")
            if changed:
                self.owner.changed(panel)
            saved = self.owner.save_all()
            if not saved:
                self.fail("Result applied but not saved. Check the warning and retry. Undo is available.")
            self.refresh()
            self.owner.render_all()
        except Exception as error:
            self.fail(str(error))

    def cancel_preview(self):
        self.queued_compute = None
        source_panel, source_view = (self.context.panel, self.context.view) if self.context is not None else (None, None)
        if self.context is not None:
            source_panel.canvas.finish_draft(cancel=True)
            self.phases[(id(source_panel.session), source_view, self.context.selected)] = 1
        self.generation += 1
        self.context = self.result = None
        self.initial_candidate = None
        self.error_text = ""
        self.preview_changed, self.changed_slices = 0, {}
        self.draft_undo.clear()
        self.draft_redo.clear()
        if source_panel is not None:
            source_panel.view_combo.setCurrentText(source_view)
        self.refresh()
        self.owner.render_all()

    def inspect_preview(self):
        if self.result is None or not self.is_current():
            return
        result, panel = self.result, self.context.panel
        targets = [i for i in range(result.start, result.stop+1) if i not in result.anchors]
        targets.sort(key=lambda i: (not min(result.anchors) < i < max(result.anchors),
                                    -self.changed_slices.get(i, 0), abs(i-(result.start+result.stop)/2), i))
        if targets:
            index = targets[self.inspect_cursor % len(targets)]
            self.inspect_cursor += 1
            panel.view_combo.setCurrentText(result.view)
            self.owner.step_slice(index-panel.index(), panel.modality)

    def frame_status(self, panel):
        if panel.session is None:
            return ""
        if self.owner.auto_apply:
            if self.busy:
                return "Computing 3D" if self.result is None else "3D preview · not yet saved"
            if panel.selection_pending():
                return "Computing 2D"
            status = panel.session.anchor_slices(panel.view(), self.owner.selected).get(panel.index())
            if status is not None:
                return "Anchor" if status else "Anchor · changed"
            return ""
        if self.busy:
            if panel is not self.context.panel:
                return "Apply or cancel the 3D preview on the other MRI first."
            if self.result is None:
                return "Computing 3D. This structure will be replaced and saved." if self.owner.auto_apply else "Computing 3D. Mask unchanged."
            result = self.result
            if panel.view() != result.view:
                return f"Unsaved 3D preview · cross-section of {result.view}"
            if not result.start <= panel.index() <= result.stop:
                return "Outside range. Only untouched drafts are discarded; MRI edits are preserved."
            if panel.index() in result.anchors:
                return "Anchor slice: unchanged by design. Cancel with Esc, edit and re-anchor with Shift+Q."
            return (f"Unsaved 3D draft · {self.changed_slices.get(panel.index(), 0):,} voxels will change · "
                    "Check, then press Enter")
        if panel.selection_context is not None:
            if self.owner.auto_apply:
                return "Computing 2D selection" if panel.selection_pending() else "Applied and anchored · Q add / E erase / B restore · Autosave on"
            return "2D preview · E erase / B brush · Enter to apply, Shift+Q to anchor"
        status = panel.session.anchor_slices(panel.view(), self.owner.selected).get(panel.index())
        if status is True:
            return "Anchored. This contour will be retained."
        if status is False:
            if self.owner.auto_apply:
                return "Anchor edited in another view. The latest contour will be used."
            return "Contour changed after anchoring. Check it and press Shift+Q."
        history = panel.session.volume_history.get(str(self.owner.selected))
        if history:
            bounds = history["range_one_based"]
            return (f"Last fill: {history['view']} {bounds[0]} to {bounds[1]} · "
                    f"{history['changed_voxels']:,} voxels changed · not an anchor")
        return "2D edits are applied, anchored and saved automatically." if self.owner.auto_apply else "Not anchored. Apply the 2D edit and press Shift+Q."

    def overlays(self, panel):
        if not self.visible.isChecked() or self.result is None or self.context.panel is not panel:
            return None
        shape, view, index = panel.session.labels.shape, panel.view(), panel.index()
        result = self.result
        candidate = result.plane_mask(shape, view, index)
        affected = np.zeros(candidate.shape, bool)
        axis = plane_axes(result.view)[0]
        fixed, row, col = plane_axes(view)
        if axis == fixed:
            affected[:] = result.start <= index <= result.stop
        elif axis == row:
            bounds = slice(result.start, result.stop+1)
            if view != "Axial":
                bounds = slice(shape[row]-result.stop-1, shape[row]-result.start)
            affected[bounds, :] = True
        else:
            affected[:, result.start:result.stop+1] = True
        removed = affected & (plane(panel.session.labels, view, index) == result.selected) & ~candidate
        removed |= result.discarded_initial_plane(shape, view, index)
        return candidate, removed
