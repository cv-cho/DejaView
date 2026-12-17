from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import sys

import numpy as np
from scipy.ndimage import binary_erosion
import SimpleITK as sitk
from PyQt6.QtCore import QObject, QPointF, QRectF, QRunnable, QSignalBlocker, Qt, QThreadPool, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QFont, QFontDatabase, QImage, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSplitter, QStackedWidget, QTextEdit, QVBoxLayout, QWidget,
)

from .data import load_case
from .dixon_reference import PHASE_LABELS, read_reference, reference_entry
from .display import display_limits, orbit_display_limits
from .assisted import effective_prompts, pixel_segment, select_region
from .editing import EditSession, PolygonConflict, move_destinations, optic_side_reference, plane, plane_axes, plane_spacing, plane_to_zyx, zyx_to_plane
from .schema import BY_ID, MUSCLES, VIEWS, T1_SIX_PROFILE, T1_SIX_IDS
from .bundle import MANIFEST
from .store import CorrectionStore
from .result_archive import NoEdits, export_saved
from . import APP_VERSION
from .qt_propagation import VolumePropagation
from .settings import RW_BETA
from .preview_editing import paint_preview
from .progress import RESOLVED, TRACKED, saved_label_status, worked_slice_labels


STATE_NAMES = {"draft": "Draft", "in_progress": "In progress", "reviewed": "Reviewed",
               "uncertain": "Uncertain", "outside_fov": "Outside FOV"}
TOOLS = (("brush", "Brush B"), ("erase", "Eraser E"), ("polygon", "Polygon G"),
         ("move", "Move label V"), ("pan", "Pan H"),
         ("walker", "Random Walker Q"))
ASSIST_TOOLS = ("walker",)
PALETTE = np.asarray([(0, 0, 0)] + [m.color for m in MUSCLES], dtype=np.float32)
BADGES = {
    "draft": ("Not started", "#282C2E", "#B8C0C0"),
    "edited": ("2D saved", "#4C3A20", "#FADB92"),
    "volume": ("3D saved", "#234638", "#C0F1D5"),
    "reviewed": ("Reviewed", "#286047", "#E0FFF0"),
    "uncertain": ("Uncertain", "#503746", "#FFD2E7"),
    "outside_fov": ("Out of range", "#393E40", "#D0D9D8"),
}


def badge_style(state, selected=False):
    _, background, foreground = BADGES[state]
    border = "#FFDA7E" if selected else "#505757"
    return (f"QPushButton{{background:{background};color:{foreground};border:2px solid {border};"
            "border-radius:5px;padding:3px 6px;} QPushButton:hover{border-color:#D5DFDF;}"
            "QPushButton:disabled{color:#777F7F;}")


@dataclass
class MaskMove:
    selected: int
    overwrite: bool
    points: np.ndarray
    original_plane: np.ndarray
    pixels: np.ndarray
    seed_zyx: tuple[int, int, int] | None
    scope_title: str
    slice_count: int


@dataclass
class SelectionContext:
    view: str
    index: int
    selected: int
    prompts: list
    base_mask: np.ndarray | None = None
    prompt_groups: list[tuple[int, bool]] = field(default_factory=list)


class SelectionDrag:
    def __init__(self, allowed):
        self.allowed = allowed
        self.overlay = np.zeros((*allowed.shape, 4), np.uint8)
        self.last_pixel = None
        self.visited = {}
        self.prompts = []
        self.requested = 0

    def extend(self, position):
        pixel = None if position is None else tuple(int(v) for v in np.rint(position))
        previous, self.last_pixel = self.last_pixel, pixel
        if pixel is None or previous == pixel:
            return False
        added = False
        for point in (pixel_segment(previous, pixel) if previous is not None else [pixel]):
            if point in self.visited:
                continue
            self.visited[point] = None
            if self.allowed[point]:
                self.prompts.append((*point, True))
                self.overlay[point] = (255, 221, 84, 230)
                added = True
        return added


class SelectionSignals(QObject):
    finished = pyqtSignal(int, object, str)


class SelectionWorker(QRunnable):
    def __init__(self, generation, arguments):
        super().__init__()
        self.generation, self.arguments = generation, arguments
        self.signals = SelectionSignals()

    def run(self):
        try:
            result = select_region(**self.arguments)
            self.signals.finished.emit(self.generation, result, "")
        except Exception as error:
            self.signals.finished.emit(self.generation, None, str(error))


class CursorLoupe(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.panel = self.position = None
        self.field_mm = 16.
        self.setMinimumSize(250, 250)
        self.setMaximumHeight(540)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def follow(self, panel, position):
        self.panel, self.position = panel, position
        self.update()

    def clear(self):
        self.panel = self.position = None
        self.update()

    def eraser_radii(self, rect, shape, spacing):
        h, w = shape
        sr, sc = spacing
        radius = self.owner.diameter.value() / 2
        return radius * rect.width() / (w * sc), radius * rect.height() / (h * sr)

    def paintEvent(self, event):
        painter = QPainter(self)
        panel = self.panel
        if panel is None or panel.case is None or panel.canvas.rgb is None or self.position is None:
            side = min(self.width(), self.height() - 25)
            empty = QRectF((self.width() - side) / 2, 0, side, side)
            painter.fillRect(empty, QColor("#080909"))
            painter.setPen(QColor("#cccccc"))
            painter.drawText(empty, Qt.AlignmentFlag.AlignCenter, "Hover over a slice")
            return
        sr, sc = panel.spacing()
        h, w = max(3, int(np.ceil(self.field_mm / sr))), max(3, int(np.ceil(self.field_mm / sc)))
        row, col = self.position
        r0, c0 = int(np.floor(row)) - h // 2, int(np.floor(col)) - w // 2
        source = panel.loupe_image if panel.loupe_image is not None else panel.loupe_rgb()
        r1, c1 = max(0, r0), max(0, c0)
        r2, c2 = min(source.shape[0], r0 + h), min(source.shape[1], c0 + w)
        crop = np.zeros((h, w, 3), dtype=np.uint8)
        if r1 < r2 and c1 < c2:
            target = crop[r1-r0:r2-r0, c1-c0:c2-c0]
            target[:] = source[r1:r2, c1:c2]
            drag = panel.canvas.selection_drag
            if drag is not None:
                painted = drag.overlay[r1:r2, c1:c2, 3] > 0
                target[painted] = (255, 221, 84)
        image = QImage(crop.data, w, h, crop.strides[0], QImage.Format.Format_RGB888)
        scale = min(self.width() / (w*sc), (self.height()-25) / (h*sr))
        rect = QRectF((self.width()-w*sc*scale)/2, 0, w*sc*scale, h*sr*scale)
        painter.drawImage(rect, image)
        p = QPointF(rect.left()+(col-c0+.5)/w*rect.width(), rect.top()+(row-r0+.5)/h*rect.height())
        if self.owner.tool == "erase":
            rx, ry = self.eraser_radii(rect, (h, w), (sr, sc))
            painter.save()
            painter.setClipRect(rect)
            painter.setPen(QPen(QColor("#171A1A"), 4))
            painter.drawEllipse(p, rx, ry)
            painter.setPen(QPen(QColor("#FFFFFF"), 2))
            painter.drawEllipse(p, rx, ry)
            painter.restore()
        painter.setPen(QPen(QColor("#8affb4"), 1))
        painter.drawLine(p + QPointF(-9, 0), p + QPointF(9, 0))
        painter.drawLine(p + QPointF(0, -9), p + QPointF(0, 9))
        painter.setPen(QColor("#dddddd"))
        painter.drawText(QRectF(0, rect.bottom()+2, self.width(), 23), Qt.AlignmentFlag.AlignCenter,
                         f"{panel.modality} · {panel.view()} {panel.index()+1} · {BY_ID[self.owner.selected].title}")


class SliceCanvas(QWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.zoom = 1.
        self.center = None
        self.hover = None
        self.stroke = None
        self.selection_drag = None
        self.draft_stroke = None
        self.previous = None
        self.pan_previous = None
        self.scroll_remainder = 0.
        self.move_anchor = None
        self.move_rect = None
        self.move_context = None
        self.move_preview = None
        self.move_offset = None
        self.move_error = ""
        self.vertices = []
        self.polygon_conflict_overlay = None
        self.rgb = None
        self.setMinimumSize(240, 300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    @property
    def window(self):
        return self.panel.owner

    def reset(self):
        if (self.vertices or self.stroke is not None or self.selection_drag is not None or self.draft_stroke is not None
                or self.move_anchor is not None or self.panel.selection_context is not None):
            self.window.report_error("Finish the edit or press Esc to cancel.", modal=False)
            return
        self.zoom = 1.
        self.center = None
        self.vertices.clear()
        self.rgb = None
        self.update()

    def image_rect(self):
        if self.rgb is None or self.panel.case is None:
            return QRectF()
        if self.move_rect is not None:
            return QRectF(self.move_rect)
        h, w = self.rgb.shape[:2]
        sr, sc = self.panel.spacing()
        scale = self.fit_scale(self.panel.view()) * self.zoom
        row, col = self.center if self.center is not None else ((h - 1) / 2, (w - 1) / 2)
        return QRectF(self.width() / 2 - (col + .5) * sc * scale,
                      self.height() / 2 - (row + .5) * sr * scale, w * sc * scale, h * sr * scale)

    def fit_scale(self, view):
        _, row, col = plane_axes(view)
        shape = self.panel.array.shape
        sr, sc = plane_spacing(self.panel.case.working_image.GetSpacing(), view)
        return min(max(1, self.width()) / (shape[col] * sc), max(1, self.height()) / (shape[row] * sr))

    def pixel_position(self, position):
        rect = self.image_rect()
        if self.rgb is None or not rect.contains(position):
            return None
        h, w = self.rgb.shape[:2]
        return (float(np.clip((position.y() - rect.top()) * h / rect.height() - .5, 0, h - 1)),
                float(np.clip((position.x() - rect.left()) * w / rect.width() - .5, 0, w - 1)))

    def widget_position(self, row, col):
        rect = self.image_rect()
        h, w = self.rgb.shape[:2]
        return QPointF(rect.left() + (col + .5) / w * rect.width(), rect.top() + (row + .5) / h * rect.height())

    def pick_label(self, position):
        if (position is None or self.panel.session is None
                or not self.window.show_labels.isChecked() or self.window.opacity.value() == 0):
            return 0
        row, col = np.rint(position).astype(int)
        selected = int(plane(self.panel.session.labels, self.panel.view(), self.panel.index())[row, col])
        if not self.window.show_worked.isChecked() and self.panel.worked_labels[row, col]:
            return 0
        if self.window.only_selected.isChecked() and selected != self.window.selected:
            return 0
        return selected

    def move_delta_zyx(self, offset):
        _, row_axis, col_axis = plane_axes(self.panel.view())
        movement = np.zeros(3, dtype=int)
        movement[row_axis] = -offset[0] if self.panel.view() != "Axial" else offset[0]
        movement[col_axis] = offset[1]
        return movement

    def preview_move(self, position):
        offset = tuple(np.rint(np.asarray(position) - self.move_anchor).astype(int))
        if offset == self.move_offset:
            return
        self.move_offset = offset
        context = self.move_context
        try:
            move_destinations(self.panel.session.labels, context.points, self.move_delta_zyx(offset),
                              context.selected, context.overwrite)
            preview = context.original_plane.copy()
            preview[tuple(context.pixels.T)] = 0
            preview[tuple((context.pixels + offset).T)] = context.selected
            self.move_preview = preview
            self.move_error = ""
            self.window.statusBar().showMessage(
                f"{BY_ID[context.selected].title} · {context.scope_title} · {len(context.points):,} voxels / "
                f"{context.slice_count} slices · row {offset[0]:+d}, col {offset[1]:+d} · Release to apply or Esc to cancel")
        except ValueError as error:
            self.move_preview = None
            self.move_error = str(error)
            self.window.statusBar().showMessage(self.move_error)
        self.panel.render()

    def cancel_move(self):
        self.move_anchor = self.move_context = self.move_preview = self.move_offset = None
        self.move_rect = None
        self.move_error = ""
        self.window.move_scope.setEnabled(True)
        self.panel.lock_plane(False)
        self.panel.render()
        self.update_cursor()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#080909"))
        if self.rgb is None:
            painter.setPen(QColor("#cccccc"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No volume available")
            return
        h, w = self.rgb.shape[:2]
        image = QImage(self.rgb.data, w, h, self.rgb.strides[0], QImage.Format.Format_RGB888)
        painter.drawImage(self.image_rect(), image)
        painter.setPen(QPen(QColor("#fafafa"), 1))
        labels = ("A", "P") if self.panel.view() == "Sagittal" else ("R", "L")
        painter.drawText(12, 23, labels[0])
        painter.drawText(self.width() - 24, 23, labels[1])
        painter.drawText(12, self.height() - 12, "A ↑" if self.panel.view() == "Axial" else "S ↑")
        if self.vertices:
            if self.polygon_conflict_overlay is not None:
                overlay = self.polygon_conflict_overlay
                painter.drawImage(self.image_rect(), QImage(overlay.data, w, h, overlay.strides[0], QImage.Format.Format_RGBA8888))
            painter.setPen(QPen(QColor("#ffffff"), 2))
            points = self.vertices + ([self.hover] if self.hover is not None else [])
            for first, last in zip(points, points[1:]):
                painter.drawLine(self.widget_position(*first), self.widget_position(*last))
            for position in self.vertices:
                painter.drawEllipse(self.widget_position(*position), 3, 3)
            painter.setPen(QPen(QColor("#ffda72"), 1))
            painter.drawEllipse(self.widget_position(*self.vertices[0]), 5, 5)
        if self.hover is not None and self.window.tool in ("brush", "erase") and (
                not self.window.propagation.busy or self.window.propagation.result is not None):
            point = self.widget_position(*self.hover)
            sr, sc = self.panel.spacing()
            rect = self.image_rect()
            radius = self.window.diameter.value() / 2
            color = QColor("#ffffff") if self.window.tool == "erase" else QColor(*BY_ID[self.window.selected].color)
            painter.setPen(QPen(color, 1))
            painter.drawEllipse(point, radius / sc / w * rect.width(), radius / sr / h * rect.height())
        if self.move_anchor is not None and self.hover is not None:
            painter.setPen(QPen(QColor("#ff7474" if self.move_error else "#ffffff"), 2))
            painter.drawLine(self.widget_position(*self.move_anchor), self.widget_position(*self.hover))
        context = self.panel.selection_context
        if context is not None:
            prompts = effective_prompts(context.prompts)
            positives = [(r, c) for r, c, include in prompts if include]
            if positives:
                sr, sc = self.panel.spacing()
                rect = self.image_rect()
                radius = self.window.selection_radius.value()
                painter.setPen(QPen(QColor("#ffd95a"), 1, Qt.PenStyle.DashLine))
                painter.drawEllipse(self.widget_position(*positives[0]),
                                    radius / sc / w * rect.width(), radius / sr / h * rect.height())
            for row, col, include in prompts:
                p = self.widget_position(row, col)
                painter.setPen(QPen(QColor("#63ff8a" if include else "#ff6363"), 2))
                painter.drawEllipse(p, 5, 5)
                painter.drawLine(p + QPointF(-4, 0), p + QPointF(4, 0))
                if include:
                    painter.drawLine(p + QPointF(0, -4), p + QPointF(0, 4))
        if self.selection_drag is not None:
            overlay = self.selection_drag.overlay
            image = QImage(overlay.data, w, h, overlay.strides[0], QImage.Format.Format_RGBA8888)
            painter.drawImage(self.image_rect(), image)

    def mousePressEvent(self, event):
        if (self.panel.session is None or self.move_anchor is not None or self.draft_stroke is not None
                or self.selection_drag is not None):
            return
        self.setFocus()
        if not self.window.activate(self.panel.modality):
            return
        position = self.pixel_position(event.position())
        self.hover = position
        self.window.follow_cursor(self.panel, position)
        if event.button() == Qt.MouseButton.MiddleButton or self.window.tool == "pan":
            self.pan_previous = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if position is None:
            return
        if self.window.tool in ("brush", "erase") and self.panel.preview_target() is not None:
            self.draft_stroke = (self.panel.preview_target(), self.panel.view(), self.panel.index(),
                                 self.window.tool == "erase" or event.button() == Qt.MouseButton.RightButton)
            self.draft_before = self.draft_stroke[0]["mask"].copy()
            self.previous = position
            self.panel.lock_plane(True)
            self.apply_draft(position)
            return
        if self.window.propagation.busy:
            self.window.statusBar().showMessage("3D preview: navigate only. Apply or press Esc before editing.")
            return
        if self.window.tool in ASSIST_TOOLS and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            if event.button() == Qt.MouseButton.LeftButton:
                self.panel.begin_selection_drag(position)
            else:
                self.panel.add_selection_prompt(position, False)
            return
        if self.window.tool == "polygon":
            self.polygon_conflict_overlay = None
            if event.button() == Qt.MouseButton.RightButton:
                if self.vertices:
                    self.vertices.pop()
            elif event.button() == Qt.MouseButton.LeftButton:
                if len(self.vertices) >= 3 and self.near_polygon_start(event.position()):
                    self.commit_polygon()
                    return
                self.vertices.append(position)
            self.panel.lock_plane(bool(self.vertices))
            self.update()
            return
        if event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return
        if self.window.tool == "move" and event.button() == Qt.MouseButton.LeftButton:
            selected = self.pick_label(position)
            if not selected:
                self.window.statusBar().showMessage("Drag a colored mask. Reference contours stay fixed.")
                return
            if not self.window.select_label(selected, reset_tool=False):
                return
            seed = None
            if self.window.move_scope.currentData() == "connected":
                row, col = np.rint(position).astype(int)
                seed = tuple(int(v) for v in plane_to_zyx(
                    self.panel.view(), self.panel.index(), np.asarray(row), np.asarray(col), self.panel.session.labels.shape))
            points = self.panel.session.move_points(selected, seed)
            fixed_axis, row_axis, col_axis = plane_axes(self.panel.view())
            in_plane = points[points[:, fixed_axis] == self.panel.index()]
            pixels = in_plane[:, [row_axis, col_axis]].copy()
            if self.panel.view() != "Axial":
                pixels[:, 0] = self.panel.session.labels.shape[0] - 1 - pixels[:, 0]
            self.move_rect = self.image_rect()
            self.move_anchor = position
            self.move_context = MaskMove(
                selected, self.window.overwrite.isChecked(), points,
                plane(self.panel.session.labels, self.panel.view(), self.panel.index()).copy(), pixels, seed,
                "3D component" if seed is not None else "Entire 3D label",
                len(np.unique(points[:, fixed_axis])))
            self.panel.lock_plane(True)
            self.window.move_scope.setEnabled(False)
            self.preview_move(position)
            self.update_cursor()
            return
        erase = event.button() == Qt.MouseButton.RightButton or self.window.tool == "erase"
        self.stroke = (self.panel.view(), self.panel.index(), self.window.selected, erase,
                       self.window.diameter.value() / 2, self.window.overwrite.isChecked())
        self.panel.session.begin()
        self.panel.lock_plane(True)
        self.previous = position
        self.apply_brush(position)

    def apply_brush(self, position):
        view, index, selected, erase, radius, overwrite = self.stroke
        self.panel.session.segment(view, index, self.previous, position, radius, selected, erase, overwrite,
                                   track_constraints=self.window.auto_apply)
        self.previous = position
        self.panel.render()

    def apply_draft(self, position):
        target, view, index, erase = self.draft_stroke
        paint_preview(target["mask"], view, index, self.panel.session.labels.shape,
                      self.panel.session.spacing_xyz, self.previous, position,
                      self.window.diameter.value()/2, erase, target["region"], target["protected"])
        self.previous = position
        self.panel.render()

    def finish_draft(self, cancel=False):
        if self.draft_stroke is None:
            return
        target = self.draft_stroke[0]
        if cancel:
            target["mask"][:] = self.draft_before
        elif not np.array_equal(target["mask"], self.draft_before):
            target["undo"].append((self.draft_before, target["mask"].copy()))
            del target["undo"][:-20]
            target["redo"].clear()
        self.draft_stroke = None
        self.panel.lock_plane(self.panel.selection_context is not None)
        self.panel.preview_changed()

    def mouseMoveEvent(self, event):
        position = self.pixel_position(event.position())
        self.hover = position
        if self.pan_previous is not None and self.rgb is not None:
            rect = self.image_rect()
            h, w = self.rgb.shape[:2]
            row, col = self.center if self.center is not None else ((h - 1) / 2, (w - 1) / 2)
            delta = event.position() - self.pan_previous
            self.center = (row - delta.y() * h / rect.height(), col - delta.x() * w / rect.width())
            self.pan_previous = event.position()
            self.hover = position = self.pixel_position(event.position())
        elif self.selection_drag is not None:
            self.panel.extend_selection_drag(position)
        elif self.draft_stroke is not None and position is not None:
            self.apply_draft(position)
        elif self.stroke is not None and position is not None:
            self.apply_brush(position)
        elif self.move_anchor is not None and position is not None:
            self.preview_move(position)
        self.window.follow_cursor(self.panel, position)
        if self.pan_previous is None:
            self.update_cursor()
        self.update()

    def mouseReleaseEvent(self, event):
        if self.selection_drag is not None:
            if event.button() == Qt.MouseButton.LeftButton:
                self.panel.end_selection_drag(self.pixel_position(event.position()))
            return
        if self.move_anchor is not None and event.button() != Qt.MouseButton.LeftButton:
            return
        self.finish_stroke()
        self.finish_draft()
        if self.move_anchor is not None:
            last = self.pixel_position(event.position())
            changed = False
            error_message = ""
            if last is not None:
                offset = np.rint(np.asarray(last) - self.move_anchor).astype(int)
                try:
                    context = self.move_context
                    changed = self.panel.session.move(context.selected, self.move_delta_zyx(offset), context.overwrite,
                                                      seed_zyx=context.seed_zyx)
                except Exception as error:
                    error_message = str(error)
            self.cancel_move()
            if changed:
                self.window.changed(self.panel)
            elif error_message:
                self.window.report_error(error_message, modal=False)
            else:
                self.window.statusBar().showMessage("Move cancelled. No changes.")
        self.pan_previous = None
        self.update_cursor()
        self.update()

    def finish_stroke(self):
        if self.stroke is not None:
            if self.window.auto_apply and self.panel.session._pending:
                view, index, selected = self.stroke[:3]
                self.panel.session.record_authored(view, index, selected, register=True)
            changed = self.panel.session.finish()
            self.stroke = None
            self.panel.lock_plane(False)
            if changed:
                self.window.changed(self.panel)

    def mouseDoubleClickEvent(self, event):
        if self.window.tool == "polygon" and self.vertices and event.button() == Qt.MouseButton.LeftButton:
            position = self.pixel_position(event.position())
            if position is None:
                return
            if position != self.vertices[-1] and not self.near_polygon_start(event.position()):
                self.vertices.append(position)
            self.commit_polygon()

    def near_polygon_start(self, click):
        first = self.widget_position(*self.vertices[0])
        def distance(point):
            offset = point - first
            return np.hypot(offset.x(), offset.y())
        span = max(distance(self.widget_position(*p)) for p in self.vertices)
        return distance(click) <= min(6., .2 * span)

    def commit_polygon(self):
        if self.window.propagation.busy:
            return
        if len(self.vertices) >= 3 and self.panel.session is not None:
            try:
                replace = self.window.default_label_tool() == "polygon"
                changed = self.panel.session.polygon(
                    self.panel.view(), self.panel.index(), self.vertices, self.window.selected,
                    self.window.overwrite.isChecked() and not replace,
                    register=self.window.auto_apply, replace=replace, side_reference=self.panel.nerve_side_ref)
            except PolygonConflict as error:
                self.polygon_conflict_overlay = np.zeros((*error.mask.shape, 4), dtype=np.uint8)
                self.polygon_conflict_overlay[error.mask] = (255, 60, 60, 185)
                self.update()
                self.window.statusBar().showMessage(str(error))
                if self.window.interactive:
                    QMessageBox.warning(self.window, "Optic nerve contour not applied", str(error))
                return
            except ValueError as error:
                self.window.statusBar().showMessage(str(error))
                return
            self.vertices.clear()
            self.panel.lock_plane(False)
            if changed:
                self.window.changed(self.panel)
        self.update()

    def wheelEvent(self, event):
        if (self.stroke is not None or self.selection_drag is not None or self.draft_stroke is not None
                or self.move_anchor is not None or self.vertices):
            return
        steps = event.angleDelta().y() / 120
        if sys.platform == "darwin" and event.pixelDelta().y():
            steps = event.pixelDelta().y() / 36
        if not steps:
            if event.phase() in (Qt.ScrollPhase.ScrollBegin, Qt.ScrollPhase.ScrollEnd):
                self.scroll_remainder = 0.
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            before = self.pixel_position(event.position())
            self.zoom = float(np.clip(self.zoom * 1.2**steps, min(1., self.zoom), max(20., self.zoom)))
            if before is not None:
                after = self.pixel_position(event.position())
                if after is not None:
                    h, w = self.rgb.shape[:2]
                    center = self.center if self.center is not None else ((h - 1) / 2, (w - 1) / 2)
                    self.center = tuple(np.asarray(center) + np.asarray(before) - after)
            self.update()
        else:
            if sys.platform != "darwin":
                self.window.step_slice(1 if steps > 0 else -1, self.panel.modality)
            else:
                if self.scroll_remainder * steps < 0:
                    self.scroll_remainder = 0.
                self.scroll_remainder += steps
                advance = int(self.scroll_remainder)
                self.scroll_remainder -= advance
                advance = min(self.panel.slider.maximum() - self.panel.index(), max(-self.panel.index(), advance))
                if advance:
                    self.window.step_slice(advance, self.panel.modality)

    def enterEvent(self, event):
        self.window.hover_modality = self.panel.modality
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.hover = None
        if self.selection_drag is not None:
            self.panel.extend_selection_drag(None)
        if self.window.hover_modality == self.panel.modality:
            self.window.hover_modality = None
        # Keep the last valid crop visible while accessing the tool controls.
        self.update_cursor()
        self.update()

    def update_cursor(self):
        if self.move_anchor is not None:
            cursor = Qt.CursorShape.ForbiddenCursor if self.move_error else Qt.CursorShape.ClosedHandCursor
        elif self.window.tool == "pan":
            cursor = Qt.CursorShape.OpenHandCursor
        elif self.window.propagation.busy and not (
                self.window.propagation.result is not None and self.window.tool in ("brush", "erase")):
            cursor = Qt.CursorShape.ArrowCursor
        elif self.window.tool == "move":
            cursor = Qt.CursorShape.OpenHandCursor if self.pick_label(self.hover) else Qt.CursorShape.ArrowCursor
        else:
            cursor = Qt.CursorShape.CrossCursor
        self.setCursor(cursor)


class ImagePanel(QWidget):
    def __init__(self, owner, modality):
        super().__init__()
        self.owner, self.modality = owner, modality
        self.case = self.session = None
        self.ct_source_ids = ()
        self.revision = 0
        self.saved_status = {}
        self.worked_labels = None
        self.array = None
        self.dixon_entry = self.dixon_array = self.dixon_limits = None
        self.dixon_active = False
        self.orbit_limits = None
        self.linked_camera_center = None
        self.displayed_view = None
        self.loupe_image = None
        self.limits = (0., 1.)
        self.selection_context = None
        self.selection_result = None
        self.selection_reference = None
        self.initial_candidate = None
        self.draft_undo, self.draft_redo = [], []
        self.last_slice_index = None
        self.selection_generation = 0
        self.selection_job = None
        self.selection_queued = False
        self.drag_preview = None
        self.drag_generation = 0
        self.drag_job = None
        self.drag_timer = QTimer(self)
        self.drag_timer.setSingleShot(True)
        self.drag_timer.setInterval(35)
        self.drag_timer.timeout.connect(self.start_drag_preview)
        self.selection_message = "Click or drag to include; right-click to exclude"
        self.selection_timer = QTimer(self)
        self.selection_timer.setSingleShot(True)
        self.selection_timer.setInterval(120)
        self.selection_timer.timeout.connect(self.start_selection)
        self.title = QLabel(modality)
        self.title.setStyleSheet("font-size:16px; font-weight:600")
        self.view_combo = QComboBox()
        self.view_combo.addItems(VIEWS)
        self.view_combo.setCurrentText("Axial" if modality == "T1" else "Coronal")
        self.view_combo.setFixedWidth(100)
        self.contrast = QDoubleSpinBox()
        self.contrast.setRange(.3, 4)
        self.contrast.setSingleStep(.1)
        self.contrast.setValue(1)
        self.contrast.setPrefix("Contrast ")
        fit = QPushButton("Fit")
        orbit = QPushButton("Orbit zoom")
        header = QHBoxLayout()
        for widget in (self.title, self.view_combo, self.contrast, fit, orbit):
            header.addWidget(widget)
        self.dixon_button = None
        self.orbit_button = None
        if modality == "T2":
            self.dixon_button = QPushButton("IN")
            self.dixon_button.setFixedWidth(126)
            self.dixon_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.dixon_button.setEnabled(False)
            self.dixon_button.clicked.connect(self.toggle_dixon)
            header.insertWidget(1, self.dixon_button)
        else:
            self.orbit_button = QPushButton("Orbit contrast O")
            self.orbit_button.setCheckable(True)
            self.orbit_button.setEnabled(False)
            self.orbit_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.orbit_button.setToolTip("Lock the intensity range near the cursor across slices.")
            self.orbit_button.clicked.connect(self.toggle_orbit_window)
            header.insertWidget(1, self.orbit_button)
            self.view_combo.setToolTip("Shift+V: switch axial / coronal at the same point")
        self.workflow_note = QLabel()
        self.workflow_note.setMinimumHeight(22)
        self.workflow_note.setStyleSheet("color:#ffe08b")
        self.canvas = SliceCanvas(self)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_text = QLabel("--")
        self.slice_text.setMinimumWidth(100)
        self.worked_names = QLabel()
        self.worked_names.setWordWrap(True)
        footer = QHBoxLayout()
        footer.addWidget(self.slider, 1)
        footer.addWidget(self.slice_text)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addLayout(header)
        layout.addWidget(self.workflow_note)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(footer)
        layout.addWidget(self.worked_names)
        self.view_combo.currentTextChanged.connect(self.view_changed)
        self.slider.valueChanged.connect(self.slice_changed)
        self.contrast.valueChanged.connect(self.render)
        fit.clicked.connect(self.fit_image)
        orbit.clicked.connect(self.zoom_orbits)

    def view(self):
        return self.view_combo.currentText()

    def fit_image(self):
        self.canvas.reset()
        self.linked_camera_center = None
        self.render()

    def lock_plane(self, locked):
        locked = locked or self.canvas.selection_drag is not None
        self.view_combo.setEnabled(not locked)
        self.slider.setEnabled(self.case is not None and not locked)

    def index(self):
        return self.slider.value()

    def spacing(self):
        return plane_spacing(self.case.working_image.GetSpacing(), self.view())

    def set_case(self, case, session=None, revision=0):
        self.nerve_side_ref = optic_side_reference(case.original, case.working_image) if case is not None and self.modality == "T1" else None
        self.cancel_selection(render=False)
        self.selection_reference = None
        self.case, self.session, self.revision = case, session, revision
        self.saved_status = saved_label_status(session, revision) if session is not None else {}
        self.ct_source_ids = (tuple(int(v) for v in np.unique(case.original)
                                    if 1 <= v <= 12 and v in self.owner.editable)
                              if case is not None and self.owner.presentation else ())
        self.dixon_active = False
        self.dixon_array = self.dixon_limits = None
        self.dixon_entry = reference_entry(self.owner.project, case.spec) if case is not None and self.dixon_button else None
        self.update_dixon_button()
        self.orbit_limits = self.linked_camera_center = self.displayed_view = None
        if self.orbit_button is not None:
            self.orbit_button.setChecked(False)
            self.orbit_button.setEnabled(case is not None)
        self.canvas.reset()
        if case is None:
            self.title.setText(self.modality + " unavailable")
            self.workflow_note.clear()
            self.worked_names.clear()
            self.worked_labels = None
            self.loupe_image = self.array = None
            self.slider.setRange(0, 0)
            self.slider.setEnabled(False)
            return
        self.title.setText(self.modality)
        self.array = sitk.GetArrayFromImage(case.working_image)
        self.limits = display_limits(self.array)
        self.slider.setEnabled(True)
        self.reset_view()
        self.zoom_orbits()

    def update_dixon_button(self):
        if self.dixon_button is None:
            return
        phase = self.dixon_entry[0] if self.dixon_entry else None
        self.dixon_button.setEnabled(phase is not None)
        self.dixon_button.setText(PHASE_LABELS[phase] + " · I" if self.dixon_active else
                                  f"IN / {phase} · I" if phase else "IN")
        self.dixon_button.setToolTip(
            f"IN / {PHASE_LABELS[phase]}. Display only. Selection uses IN."
            if phase else "No W/F reference for this case.")

    def toggle_dixon(self):
        if self.case is None or self.dixon_entry is None:
            return
        if self.dixon_array is None:
            try:
                self.dixon_array = read_reference(self.dixon_entry, self.case)
                self.dixon_limits = display_limits(self.dixon_array)
            except (ValueError, OSError, TypeError, KeyError, RuntimeError) as error:
                self.dixon_entry = self.dixon_array = self.dixon_limits = None
                self.update_dixon_button()
                self.owner.report_error(f"Cannot load T2 contrast: {error}", modal=False)
                return
        self.dixon_active = not self.dixon_active
        self.update_dixon_button()
        self.render()

    def loupe_position(self):
        return self.owner.loupe.position if self.owner.loupe.panel is self else None

    def camera_position(self, view):
        if self.canvas.center is not None:
            return self.canvas.center
        _, row, col = plane_axes(view)
        return (self.array.shape[row] - 1) / 2, (self.array.shape[col] - 1) / 2

    def toggle_orbit_window(self):
        if self.case is None or self.orbit_button is None:
            return
        if self.orbit_limits is not None:
            self.orbit_limits = None
        else:
            view, index = self.view(), self.index()
            target = self.loupe_position()
            if target is None:
                pixels = np.argwhere(plane(self.session.labels, view, index) == self.owner.selected)
                target = np.median(pixels, axis=0) if pixels.size else self.camera_position(view)
            center = plane_to_zyx(view, index, *target, self.array.shape)
            self.orbit_limits = orbit_display_limits(self.array, self.case.working_image.GetSpacing(), view, center)
            if self.orbit_limits is None:
                self.owner.statusBar().showMessage("Move the cursor inside an orbit and try again.", 4500)
        self.orbit_button.setChecked(self.orbit_limits is not None)
        self.render()

    def display_gray(self):
        array, limits = ((self.dixon_array, self.dixon_limits) if self.dixon_active
                         else (self.array, self.orbit_limits or self.limits))
        image = plane(array, self.view(), self.index())
        low, high = limits
        return np.clip(((image - low) / max(high - low, 1e-6) - .5) * self.contrast.value() + .5, 0, 1)

    def add_selection_prompt(self, position, include):
        row, col = (int(v) for v in np.rint(position))
        self.add_selection_prompts([(row, col, include)])

    def selection_drag_allowed(self):
        view, index, selected = self.view(), self.index(), self.owner.selected
        current = plane(self.session.labels, view, index)
        image = plane(self.array, view, index)
        erased = self.session.erased_plane(view, index, selected)
        # An explicit click may reopen erasures; interpolated seeds cannot.
        allowed = np.isfinite(image) & (~erased | (current == selected))
        if not self.owner.overwrite.isChecked():
            allowed &= (current == 0) | (current == selected)
        return allowed

    def begin_selection_drag(self, position):
        self.drag_generation += 1
        self.drag_preview = None
        self.canvas.selection_drag = SelectionDrag(self.selection_drag_allowed())
        self.lock_plane(True)
        self.extend_selection_drag(position)

    def extend_selection_drag(self, position):
        if self.canvas.selection_drag.extend(position):
            self.canvas.update()
            self.owner.loupe.update()
            self.schedule_drag_preview()

    def schedule_drag_preview(self):
        drag = self.canvas.selection_drag
        if drag is not None and len(drag.prompts) > drag.requested and self.drag_job is None and not self.drag_timer.isActive():
            self.drag_timer.start()

    def start_drag_preview(self):
        drag = self.canvas.selection_drag
        if drag is None or self.drag_job is not None or len(drag.prompts) <= drag.requested:
            return
        context = self.selection_context or self.make_selection_context()
        arguments = self.selection_arguments(context, [*context.prompts, *drag.prompts], multi_roi=True)
        drag.requested = len(drag.prompts)
        job = SelectionWorker(self.drag_generation, arguments)
        self.drag_job = job
        job.signals.finished.connect(self.drag_preview_ready)
        QThreadPool.globalInstance().start(job)

    def drag_preview_ready(self, generation, result, error):
        self.drag_job = None
        if generation == self.drag_generation and self.canvas.selection_drag is not None and result is not None:
            self.drag_preview = result.mask
            self.render()
        self.schedule_drag_preview()

    def end_selection_drag(self, position):
        drag = self.canvas.selection_drag
        drag.extend(position)
        self.drag_generation += 1
        self.drag_timer.stop()
        self.canvas.selection_drag = None
        if len(drag.visited) == 1:
            self.add_selection_prompt(next(iter(drag.visited)), True)
            return
        allowed = self.selection_drag_allowed()
        points = [(r, c, True) for r, c, _ in drag.prompts if allowed[r, c]]
        if not points:
            self.drag_preview = None
            self.lock_plane(self.selection_pending() or (not self.owner.auto_apply and self.selection_context is not None))
            self.owner.propagation.cancel_queued_compute(self, "Ignored input in a protected area.")
            self.owner.statusBar().showMessage("Ignored input in a protected area.")
            self.render()
            self.owner.refresh_selection_controls()
            return
        self.add_selection_prompts(points, multi_roi=True)

    def make_selection_context(self):
        base = self.new_yellow_mask(include_drag=False).copy() if self.owner.auto_apply else None
        return SelectionContext(self.view(), self.index(), self.owner.selected, [], base)

    def add_selection_prompts(self, points, *, multi_roi=False):
        if self.selection_context is None:
            self.selection_context = self.make_selection_context()
        self.lock_plane(True)
        context = self.selection_context
        context.prompts.extend(points)
        context.prompt_groups.append((len(points), multi_roi))
        self.request_selection()

    def request_selection(self):
        self.draft_undo.clear()
        self.draft_redo.clear()
        self.selection_generation += 1
        self.selection_result = None
        self.initial_candidate = None
        if self.selection_context is not None:
            self.selection_message = "Waiting for prompt"
            self.selection_timer.start(120)
        self.render()
        self.owner.refresh_selection_controls()

    def start_selection(self):
        context = self.selection_context
        if context is None:
            return
        if not any(include for _, _, include in effective_prompts(context.prompts)) and not (
                context.base_mask is not None and np.any(context.base_mask)):
            self.selection_message = "Click inside the structure."
            self.owner.refresh_selection_controls()
            return
        if self.selection_job is not None:
            self.selection_queued = True
            return
        self.selection_queued = False
        arguments = self.selection_arguments(context, list(context.prompts), multi_roi=any(multi for _, multi in context.prompt_groups))
        job = SelectionWorker(self.selection_generation, arguments)
        self.selection_job = job
        job.signals.finished.connect(self.selection_ready)
        self.selection_message = "Selecting..."
        self.owner.refresh_selection_controls()
        QThreadPool.globalInstance().start(job)

    def selection_arguments(self, context, prompts, multi_roi=False):
        labels = plane(self.session.labels, context.view, context.index)
        blocked = ((labels != 0) & (labels != context.selected)) if not self.owner.overwrite.isChecked() else np.zeros(labels.shape, dtype=bool)
        arguments = dict(image=plane(self.array, context.view, context.index).copy(), spacing_rc=self.spacing(),
                         prompts=prompts, method="walker",
                         radius_mm=self.owner.selection_radius.value(),
                         beta=RW_BETA, blocked=blocked)
        if context.base_mask is not None or multi_roi:
            base = context.base_mask.copy() if context.base_mask is not None else np.zeros(labels.shape, dtype=bool)
            arguments.update(base_mask=base,
                excluded=self.session.erased_plane(context.view, context.index, context.selected) & (labels != context.selected))
        return arguments

    def selection_ready(self, generation, result, error):
        self.selection_job = None
        if generation == self.selection_generation and self.selection_context is not None:
            if self.canvas.selection_drag is None:
                self.drag_preview = None
            self.selection_result = result
            self.initial_candidate = None if result is None else result.mask.copy()
            self.selection_message = error or f"{np.count_nonzero(result.mask):,} voxels · {result.notes}"
            if self.owner.auto_apply:
                if error:
                    self.owner.propagation.cancel_queued_compute(self, error)
                    self.cancel_selection(render=False)
                    self.selection_message = "Selection failed. Mask unchanged.\n" + error
                else:
                    self.apply_live_selection()
            self.render()
        if self.selection_queued and self.selection_context is not None:
            self.selection_timer.start(0)
        self.owner.refresh_selection_controls()
        if self.owner.auto_apply:
            QTimer.singleShot(0, self.owner.propagation.resume_queued_compute)

    def apply_live_selection(self):
        context, result = self.selection_context, self.selection_result
        if context is None or result is None:
            return False
        if (context.view, context.index, context.selected) != (self.view(), self.index(), self.owner.selected):
            return False
        try:
            changed = self.session.replace_selection(context.view, context.index, result.mask, context.selected,
                self.owner.overwrite.isChecked(), allow_empty=result.manual_edited, register=True)
            self.selection_reference = (context.view, context.index, context.selected, result.mask.copy())
            self.lock_plane(False)
            self.selection_message = "Applied and anchored"
            if result.touches_boundary:
                self.selection_message = "Check search limits · " + self.selection_message
            if changed:
                self.owner.changed(self)
            return True
        except Exception as error:
            self.selection_message = str(error)
            self.owner.report_error(str(error), modal=False)
            self.owner.propagation.cancel_queued_compute(self, str(error))
            self.cancel_selection(render=False)
            self.selection_message = "Could not apply. Mask unchanged.\n" + str(error)
            return False

    def selection_pending(self):
        return self.canvas.selection_drag is not None or (
            self.selection_context is not None and (self.selection_job is not None or self.selection_timer.isActive()))

    def finish_live_selection(self):
        if self.selection_pending():
            return False
        if self.selection_context is not None:
            self.cancel_selection()
        return True

    def cancel_selection(self, render=True):
        self.canvas.finish_draft(cancel=True)
        self.canvas.selection_drag = None
        self.drag_timer.stop()
        self.drag_generation += 1
        self.drag_preview = None
        self.draft_undo.clear()
        self.draft_redo.clear()
        self.selection_generation += 1
        self.selection_timer.stop()
        self.selection_queued = False
        self.selection_context = self.selection_result = None
        self.selection_message = "Click or drag to include; right-click to exclude"
        self.lock_plane(False)
        if render:
            self.render()
            self.owner.refresh_selection_controls()

    def undo_selection_prompt(self):
        if self.selection_context is None or self.canvas.selection_drag is not None:
            return
        context = self.selection_context
        count = context.prompt_groups.pop()[0] if context.prompt_groups else 1
        del context.prompts[-count:]
        if not self.selection_context.prompts:
            self.cancel_selection()
        else:
            self.request_selection()

    def view_changed(self, view):
        if self.case is None:
            return
        previous = self.displayed_view
        if not self.view_combo.isEnabled():
            with QSignalBlocker(self.view_combo):
                self.view_combo.setCurrentText(previous)
            return
        if self.modality == "T1" and previous is not None:
            self.link_view(previous, view)
        else:
            self.reset_view()

    def toggle_linked_view(self):
        if self.case is not None and self.view_combo.isEnabled():
            self.view_combo.setCurrentText("Coronal" if self.view() == "Axial" else "Axial")

    def link_view(self, previous, view):
        shape = self.array.shape
        old_index = self.index()
        old_axis = plane_axes(previous)[0]
        # Keep the camera pivot and the cursor's slice anchor independent.
        camera_index = old_index if self.linked_camera_center is None else self.linked_camera_center[old_axis]
        center = self.camera_position(previous)
        camera = plane_to_zyx(previous, camera_index, *center, shape)
        self.linked_camera_center = camera
        cursor = self.loupe_position()
        focus = plane_to_zyx(previous, old_index, *(center if cursor is None else cursor), shape)
        index, row, col = zyx_to_plane(view, np.clip(focus, 0, np.asarray(shape) - 1), shape)
        _, center_row, center_col = zyx_to_plane(view, camera, shape)
        scale = self.canvas.zoom * self.canvas.fit_scale(previous)
        self.canvas.zoom = scale / self.canvas.fit_scale(view)
        self.canvas.center = (float(center_row), float(center_col))
        self.canvas.hover = None
        self.set_view_index(int(np.rint(index)))
        if self.owner.active == self.modality:
            self.owner.loupe.follow(self, (float(row), float(col)))
        self.render()
        self.owner.propagation.refresh()

    def set_view_index(self, index):
        self.displayed_view = self.view()
        axis = plane_axes(self.displayed_view)[0]
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, self.array.shape[axis] - 1)
            self.slider.setValue(index)
        self.last_slice_index = self.index()

    def reset_view(self):
        self.canvas.vertices.clear()
        axis = plane_axes(self.view())[0]
        coordinates = np.where(self.session.labels > 0)[axis]
        self.set_view_index(int(np.median(coordinates)) if len(coordinates) else (self.array.shape[axis] - 1) // 2)
        self.canvas.reset()
        if hasattr(self.owner, "loupe") and self.owner.loupe.panel is self:
            self.owner.loupe.clear()
        self.render()
        if not self.owner.loading and self.owner.active == self.modality and not self.owner.propagation.busy:
            self.owner.set_tool(self.owner.default_label_tool())
        self.owner.propagation.refresh()

    def slice_changed(self, value):
        if self.case is None:
            return
        if self.selection_context is not None:
            self.cancel_selection(render=False)
        changed = self.last_slice_index != value
        self.last_slice_index = value
        if changed:
            self.linked_camera_center = None
        if changed and not self.owner.loading and not self.owner.propagation.busy:
            if self.owner.auto_apply:
                self.owner.finish_live_selections()
                self.owner.activate(self.modality)
        if changed and not self.owner.loading and self.owner.active == self.modality and not self.owner.propagation.busy:
            self.owner.set_tool(self.owner.default_label_tool())
        self.render()
        self.owner.propagation.refresh()

    def ct_draft_ids(self):
        return tuple(v for v in self.ct_source_ids if self.saved_status.get(v, "draft") == "draft"
                     and self.session.states[str(v)] == "draft")

    def render(self, *unused):
        if self.case is None:
            self.workflow_note.setText("")
            self.worked_names.clear()
            return
        self.workflow_note.setText(self.owner.propagation.frame_status(self))
        view, index = self.view(), self.index()
        scaled = self.display_gray()
        rgb = np.repeat(scaled[..., None], 3, axis=-1).astype(np.float32) * 255
        labels = self.canvas.move_preview if self.canvas.move_preview is not None else plane(self.session.labels, view, index)
        self.worked_labels = worked = worked_slice_labels(self.session, view, index)
        show_work = self.owner.show_worked.isChecked()
        visible_ids = (self.owner.selected,) if self.owner.only_selected.isChecked() else self.owner.editable
        ids = [v for v in visible_ids if np.any(worked == v)] if show_work else []
        names = ", ".join(BY_ID[v].title for v in ids) or "None"
        self.worked_names.setText(f"Edited: {names}" if show_work else "")
        alpha = self.owner.opacity.value() / 100
        t1_nerve_alpha = min(.05, alpha * .125)
        if self.owner.show_labels.isChecked():
            visible = labels > 0
            ct_ids = self.ct_draft_ids() if self.canvas.move_preview is None else ()
            if ct_ids:
                visible &= ~np.isin(labels, ct_ids)
            if not show_work:
                visible &= worked == 0
            if self.owner.restricted:
                visible &= np.isin(labels, self.owner.editable)
            if self.owner.only_selected.isChecked():
                visible &= labels == self.owner.selected
            highlight = self.owner.highlight_selected.isChecked()
            if self.modality == "T1":
                opacity = np.full(len(PALETTE), min(.10, alpha * .25), dtype=np.float32)
                opacity[13:] = t1_nerve_alpha
            else:
                opacity = np.full(len(PALETTE), alpha * (.25 if highlight else 1.), dtype=np.float32)
                opacity[self.owner.selected] = alpha
                if self.owner.selected <= 12:
                    opacity[13:] = alpha * .25
            values = labels[visible]
            weight = opacity[values, None]
            rgb[visible] = rgb[visible] * (1 - weight) + PALETTE[values] * weight
            if ct_ids and alpha > 0:
                original = plane(self.case.original, view, index)
                clean = (worked == 0) & (plane(self.session.edited, view, index) == 0)
                for value in ct_ids:
                    if value not in visible_ids:
                        continue
                    mask = (original == value) & (labels == value) & clean
                    if not mask.any():
                        continue
                    tint = alpha * .55
                    rgb[mask] = rgb[mask] * (1 - tint) + PALETTE[value] * tint
                    r, c = np.where(mask & ~binary_erosion(mask))
                    dash = (r + 2*c) % 10 < 7
                    r, c = r[dash], c[dash]
                    rgb[r,c] = rgb[r,c] * .14 + PALETTE[value] * .86
            if highlight and self.modality != "T1":
                selected = visible & (labels == self.owner.selected)
                edge = selected & ~binary_erosion(selected)
                rgb[edge] = rgb[edge] * .15 + PALETTE[self.owner.selected] * .85
            if self.canvas.move_preview is None and alpha > 0:
                for value in ids:
                    mask = worked == value
                    edge = mask & ~binary_erosion(mask)
                    weight = min(.75, 1.8 * alpha)
                    rgb[edge] = rgb[edge] * (1 - weight) + PALETTE[value] * weight
        if self.owner.show_original.isChecked():
            original = plane(self.case.original, view, index)
            edge = np.zeros(original.shape, dtype=bool)
            for value in (self.owner.selected,) if self.owner.only_selected.isChecked() else self.owner.editable:
                mask = original == value
                edge |= mask & ~binary_erosion(mask)
            rgb[edge] = (235, 235, 235)
        if self.owner.show_nerve.isChecked() and not self.owner.only_selected.isChecked():
            nerve = plane(self.case.nerve, view, index) & (labels < 13)
            if self.modality == "T1" and self.owner.show_labels.isChecked():
                nerve &= labels == 0  # Don't tint visible muscle masks a second time.
            if self.owner.selected <= 12:
                weight = t1_nerve_alpha if self.modality == "T1" else .08
                rgb[nerve] = rgb[nerve] * (1 - weight) + np.asarray([0, 235, 250]) * weight
        if self.owner.show_coverage.isChecked():
            outside = ~plane(self.case.valid, view, index)
            rgb[outside] = rgb[outside] * .7 + np.asarray([100, 65, 130]) * .3
        candidate = self.reference_mask() if show_work else None
        if self.selection_result is not None and (show_work or not self.owner.auto_apply):
            candidate = self.selection_result.mask
        if self.drag_preview is not None:
            candidate = self.drag_preview
        volume_overlay = self.owner.propagation.overlays(self)
        if volume_overlay is not None:
            candidate, removed = volume_overlay
            rr, cc = np.indices(removed.shape)
            hatch = removed & ((rr + cc) % 6 < 2)
            rgb[removed] = rgb[removed] * .75 + np.asarray([255, 75, 85]) * .25
            rgb[hatch] = rgb[hatch] * .15 + np.asarray([255, 160, 170]) * .85
        if candidate is not None and (volume_overlay is not None or self.owner.show_rw_reference.isChecked()):
            rgb[candidate] = rgb[candidate] * .78 + np.asarray([255, 215, 60]) * .22
            edge = candidate & ~binary_erosion(candidate)
            rgb[edge] = rgb[edge] * .45 + np.asarray([255, 245, 165]) * .55
        self.canvas.rgb = np.ascontiguousarray(rgb.clip(0, 255), dtype=np.uint8)
        self.loupe_image = self.loupe_rgb()
        self.slice_text.setText(f"{index + 1} / {self.slider.maximum() + 1}")
        self.canvas.update()
        if hasattr(self.owner, "loupe") and self.owner.loupe.panel is self:
            self.owner.loupe.update()

    def reference_mask(self):
        if self.selection_reference is not None:
            view, index, selected, mask = self.selection_reference
            if (view, index, selected) == (self.view(), self.index(), self.owner.selected):
                if self.owner.auto_apply:
                    return plane(self.session.labels, view, index) == selected
                return mask
        return None

    def preview_target(self):
        volume = self.owner.propagation
        if volume.busy:
            if volume.result is None or volume.context.panel is not self or volume.job is not None:
                return None
            result = volume.result
            labels = self.session.labels[result.region]
            blocked = ((labels != 0) & (labels != result.selected)) | ~np.isfinite(self.array[result.region])
            if result.hard_constraints is not None:
                blocked |= result.hard_constraints
            for index in result.anchors:
                plane(blocked, result.view, index-result.start)[:] = True
            return dict(mask=result.mask, region=result.region, protected=blocked,
                        undo=volume.draft_undo, redo=volume.draft_redo)
        if self.owner.auto_apply:
            return None
        if (self.selection_context is None or self.selection_result is None or self.selection_job is not None
                or self.selection_timer.isActive()):
            return None
        labels = plane(self.session.labels, self.view(), self.index())
        blocked = ~np.isfinite(plane(self.array, self.view(), self.index()))
        if not self.owner.overwrite.isChecked():
            blocked |= (labels != 0) & (labels != self.owner.selected)
        return dict(mask=self.selection_result.mask, region=None, protected=blocked,
                    undo=self.draft_undo, redo=self.draft_redo)

    def preview_changed(self):
        if self.owner.propagation.result is not None:
            self.owner.propagation.update_preview_note()
        elif self.selection_result is not None:
            self.selection_result.manual_edited = not np.array_equal(self.selection_result.mask, self.initial_candidate)
            self.selection_message = f"2D draft: {int(self.selection_result.mask.sum()):,} voxels · Enter to apply / Esc to cancel"
        self.owner.refresh_selection_controls()
        self.render()

    def undo_preview(self, redo=False):
        target = self.preview_target()
        if target is None:
            return False
        source, destination = (target["redo"], target["undo"]) if redo else (target["undo"], target["redo"])
        if source:
            before, after = source.pop()
            target["mask"][:] = after if redo else before
            destination.append((before, after))
            self.preview_changed()
        return True

    def new_yellow_mask(self, *, include_drag=True):
        volume = self.owner.propagation
        if volume.busy and volume.context.panel is self:
            return (volume.result.plane_mask(self.session.labels.shape, self.view(), self.index()) if volume.result is not None
                    else np.zeros(plane(self.session.labels, self.view(), self.index()).shape, bool))
        if include_drag and self.drag_preview is not None:
            return self.drag_preview
        if self.selection_context is not None and self.selection_result is not None:
            return self.selection_result.mask
        labels = plane(self.session.labels, self.view(), self.index()) == self.owner.selected
        record = self.session.workflows.get(f"{self.view()}:{self.owner.selected}", {})
        if self.index() in record.get("authored", []) or self.session.anchor_slices(self.view(), self.owner.selected).get(self.index()) is True:
            return labels
        history = self.session.volume_history.get(str(self.owner.selected))
        if history:
            source_axis = plane_axes(history["view"])[0]
            fixed, row, col = plane_axes(self.view())
            start, stop = history["range_one_based"][0]-1, history["range_one_based"][1]
            valid = np.zeros(labels.shape, bool)
            if source_axis == fixed:
                valid[:] = start <= self.index() < stop
            elif source_axis == row:
                first, last = (self.session.labels.shape[row]-stop, self.session.labels.shape[row]-start) if self.view() != "Axial" else (start, stop)
                valid[first:last, :] = True
            else:
                valid[:, start:stop] = True
            return labels & valid
        return labels & (plane(self.session.edited, self.view(), self.index()) > 0)

    def loupe_rgb(self):
        gray = self.display_gray() * 255
        rgb = np.repeat(gray[..., None], 3, axis=-1)
        if (not self.owner.show_worked.isChecked() and self.drag_preview is None
                and not (self.selection_result is not None and not self.owner.auto_apply)
                and not (self.owner.propagation.busy and self.owner.propagation.context.panel is self)):
            return rgb.clip(0, 255).astype(np.uint8)
        yellow = self.new_yellow_mask()
        rgb[yellow] = rgb[yellow]*.78 + np.asarray([255, 215, 60])*.22
        edge = yellow & ~binary_erosion(yellow)
        rgb[edge] = rgb[edge]*.55 + np.asarray([255, 235, 130])*.45
        return rgb.clip(0, 255).astype(np.uint8)

    def zoom_orbits(self):
        if self.case is None:
            return
        mask = (plane(self.session.labels, self.view(), self.index()) > 0) | plane(self.case.nerve, self.view(), self.index())
        rr, cc = np.where(mask)
        if rr.size:
            sr, sc = self.spacing()
            self.linked_camera_center = None
            self.canvas.center = ((rr.min() + rr.max()) / 2, (cc.min() + cc.max()) / 2)
            h, w = mask.shape
            full_fit = min(max(1, self.canvas.width()) / (w * sc), max(1, self.canvas.height()) / (h * sr))
            orbit_fit = min(max(1, self.canvas.width()) / ((cc.max() - cc.min() + 1) * sc + 18),
                            max(1, self.canvas.height()) / ((rr.max() - rr.min() + 1) * sr + 18))
            self.canvas.zoom = float(np.clip(orbit_fit / full_fit, 1, 20))
            self.canvas.update()

class EOMWindow(QMainWindow):
    def __init__(self, project, queue, output_root, patient_id=None, annotator="default", interactive=True, auto_apply=True,
                 presentation=False):
        super().__init__()
        if not QFontDatabase.families():
            font_path = Path("C:/Windows/Fonts/malgun.ttf")
            if font_path.exists():
                QFontDatabase.addApplicationFont(str(font_path))
        ui_font = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"
        QApplication.instance().setFont(QFont(ui_font, 10))
        self.project, self.queue = Path(project), queue
        self.presentation = presentation
        manifest = self.project / MANIFEST
        profile = json.loads(manifest.read_text(encoding="utf-8")).get("task_profile") if manifest.is_file() else None
        if profile not in (None, T1_SIX_PROFILE):
            raise ValueError("Unknown annotation task profile")
        self.restricted = profile == T1_SIX_PROFILE
        self.editable = T1_SIX_IDS if self.restricted else tuple(BY_ID)
        self.tracked = self.editable if self.restricted else TRACKED
        self.store = CorrectionStore(output_root)
        self.annotator, self.interactive = annotator, interactive
        self.auto_apply = bool(auto_apply)
        self.errors = []
        self.patient_id = None
        self.preferred_modality = self.store.get_ui("active_modality", "T1")
        offered = {mode for modes in queue.values() for mode in modes}
        if self.preferred_modality not in offered:
            self.preferred_modality = "T1" if "T1" in offered else "T2"
        self.active = self.preferred_modality
        self.hover_modality = None
        self.selected = 1
        self.tool = "walker"
        self.loading = False
        self.save_failed = False
        self.shortcuts = []
        self.arrow_shortcuts = []
        self.letter_shortcuts = []
        self.setWindowTitle(f"DejaView | Orbital MRI segmentation v{APP_VERSION}")
        # Reserve feedback space so the first message cannot shift the images.
        self.statusBar().setFixedHeight(26)
        self.resize(1600, 950)
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(700)
        self.save_timer.timeout.connect(self.save_all)
        self.checkpoint_timer = QTimer(self)
        self.checkpoint_timer.setInterval(5000)
        self.checkpoint_timer.timeout.connect(self.periodic_save)
        self.checkpoint_timer.start()
        self.patient_combo = QComboBox()
        self.patient_combo.setEditable(True)
        self.patient_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.patient_combo.addItems(list(queue))
        self.patient_combo.setMinimumWidth(150)
        self.patient_combo.activated.connect(lambda _: self.open_patient(self.patient_combo.currentText()))
        self.patient_combo.lineEdit().returnPressed.connect(lambda: self.open_patient(self.patient_combo.currentText()))
        previous, following = QPushButton("Previous P"), QPushButton("Next N")
        previous.clicked.connect(lambda: self.navigate(-1))
        following.clicked.connect(lambda: self.navigate(1))
        self.progress = QLabel()
        header = QHBoxLayout()
        from landmark_workbench.branding import logo
        header.addWidget(logo())
        if presentation:
            self.setWindowTitle("DejaView | Orbital MRI segmentation")
            title = QLabel("Orbital MRI segmentation")
            title.setStyleSheet("font-size:18px;font-weight:bold;")
            header.addWidget(title)
        for widget in (QLabel("Case"), self.patient_combo, previous, following, self.progress):
            header.addWidget(widget)
            widget.setHidden(presentation)
        header.addStretch()
        if presentation:
            header.addWidget(QLabel("Solid: MRI edits     Dashed: CT transfer"))
        self.export_button = QPushButton("Export ZIP")
        self.export_button.setToolTip("Export the latest saved revisions for edited cases.")
        self.export_button.clicked.connect(self.export_results)
        header.addWidget(self.export_button)
        if presentation:
            self.export_button.hide()
            self.statusBar().hide()
        self.modality_buttons = {}
        for name in ("T1", "T2"):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setFixedSize(142, 34)
            button.clicked.connect(lambda checked=False, modality=name: self.choose_modality(modality))
            self.modality_buttons[name] = button
            header.addWidget(button)
        self.active_label = QLabel()
        self.active_label.setStyleSheet("font-size:15px; font-weight:600; color:#ffdf77")
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(.3, 15)
        self.diameter.setValue(3)
        self.diameter.setSingleStep(.5)
        self.diameter.setSuffix(" mm diameter")
        self.tool_combo = QComboBox()
        self.tool_combo.setToolTip("Drag a mask to move its connected component across slices.")
        for key, text in TOOLS:
            self.tool_combo.addItem(text, key)
        self.tool_combo.setCurrentIndex(self.tool_combo.findData("walker"))
        self.tool_combo.currentIndexChanged.connect(self.tool_changed)
        self.move_scope = QComboBox()
        self.move_scope.addItem("Connected component (3D)", "connected")
        self.move_scope.addItem("Entire label (3D)", "label")
        self.move_scope.setToolTip("Connected: move the clicked 3D component across adjacent slices.\n"
                                   "Diagonal contacts count; empty slices break connectivity.\n"
                                   "Entire label: move all fragments of this label.")
        self.overwrite = QCheckBox("Allow overwriting other labels")
        if self.restricted:
            self.overwrite.setEnabled(False)
        self.overwrite.setToolTip("Other labels are protected by default. Undo includes overwritten labels.")
        self.selection_radius = QDoubleSpinBox()
        self.selection_radius.setRange(2, 25)
        self.selection_radius.setValue(10)
        self.selection_radius.setSuffix(" mm search radius")
        self.selection_beta = QDoubleSpinBox()
        self.selection_beta.setRange(RW_BETA, RW_BETA)
        self.selection_beta.setValue(RW_BETA)
        self.selection_beta.setEnabled(False)
        self.selection_beta.setSuffix(" edge sensitivity")
        self.selection_note = QLabel("Click or drag to include; right-click to exclude")
        self.selection_note.setWordWrap(True)
        self.selection_note.setMaximumHeight(34)
        self.selection_apply = QPushButton("Apply 2D draft (Enter)")
        self.selection_apply.setToolTip("Replace this label on this slice only with the Random Walker selection.")
        self.selection_apply.clicked.connect(self.apply_selection)
        self.selection_back = QPushButton("Undo click (Backspace)")
        self.selection_back.clicked.connect(self.undo_selection_prompt)
        self.selection_cancel = QPushButton("Cancel (Esc)")
        self.selection_cancel.clicked.connect(self.cancel_polygon)
        self.selection_widget = QWidget()
        selection_layout = QVBoxLayout(self.selection_widget)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        for widget in (self.selection_note, self.selection_apply):
            selection_layout.addWidget(widget)
        cancel_row = QHBoxLayout()
        cancel_row.addWidget(self.selection_back)
        cancel_row.addWidget(self.selection_cancel)
        selection_layout.addLayout(cancel_row)
        if self.auto_apply:
            self.selection_apply.hide()
            self.selection_back.hide()
            self.selection_cancel.hide()
        self.show_labels = QCheckBox("Show edited masks")
        self.show_worked = QCheckBox("Show edited labels on this slice")
        self.show_worked.setChecked(self.store.get_ui("show_worked_slice_labels", True))
        self.show_worked.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.show_worked.setToolTip("Outline and name the labels edited manually or confirmed in 3D.")
        self.show_nerve = QCheckBox("Optic nerve reference")
        self.show_nerve.setToolTip("Show the read-only reference at low opacity.")
        self.show_original = QCheckBox("Initial outlines (white)")
        self.show_coverage = QCheckBox("Outside CT coverage (purple)")
        self.only_selected = QCheckBox("Selected label only")
        self.highlight_selected = QCheckBox("Highlight selected label")
        self.show_rw_reference = QCheckBox("Show selection preview")
        for item in (self.show_labels, self.show_nerve, self.highlight_selected, self.show_rw_reference):
            item.setChecked(True)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 85)
        self.opacity.setValue(40)
        self.review_combo = QComboBox()
        for key, text in STATE_NAMES.items():
            self.review_combo.addItem(text, key)
        self.review_combo.currentIndexChanged.connect(self.review_changed)
        self.notes = QTextEdit()
        self.notes.setPlaceholderText("Note uncertain boundaries or missing regions")
        self.notes.setFixedHeight(65)
        self.notes.textChanged.connect(self.notes_changed)
        self.save_label = QLabel("Ready")
        self.save_label.setWordWrap(True)
        self.save_label.setMinimumHeight(25)
        save_button = QPushButton("Save Cmd+S" if sys.platform == "darwin" else "Save Ctrl+S")
        save_button.clicked.connect(self.save_all)
        undo_button, redo_button = QPushButton("Undo"), QPushButton("Redo")
        undo_button.clicked.connect(lambda: self.undo(False))
        redo_button.clicked.connect(lambda: self.undo(True))
        history = QHBoxLayout()
        history.addWidget(undo_button)
        history.addWidget(redo_button)
        fill = QPushButton("Fill holes on this slice")
        fill.clicked.connect(lambda: self.local_edit("fill_holes"))
        clear = QPushButton("Clear label on this slice")
        clear.clicked.connect(lambda: self.local_edit("clear_slice", confirm=True))
        focus = QPushButton("Focus label")
        focus.clicked.connect(self.focus_selected)
        approve = QPushButton("Confirm MRI review")
        if self.restricted:
            approve.hide()
        approve.clicked.connect(self.approve)
        folder = QPushButton("Open corrections folder")
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.store.root / (self.patient_id or "")))))
        refresh_nerve = QPushButton("Reload nerve reference")
        refresh_nerve.clicked.connect(self.refresh_nerve)
        sidebar_widget = QWidget()
        side = QVBoxLayout(sidebar_widget)
        self.propagation = VolumePropagation(self)
        side.addWidget(self.propagation)
        advanced_button = QPushButton("More tools and review")
        side.addWidget(advanced_button)
        self.advanced_widget = QWidget()
        advanced = QVBoxLayout(self.advanced_widget)
        advanced.setContentsMargins(0, 0, 0, 0)
        for widget in (self.tool_combo, self.selection_radius, QLabel("Move scope"),
                       self.move_scope, self.overwrite,
                       QLabel("Review status"), self.review_combo, focus, fill, clear, self.propagation.unmark):
            advanced.addWidget(widget)
        for widget in (self.show_labels, self.highlight_selected, self.show_rw_reference, self.only_selected, self.show_original, self.show_nerve,
                       self.show_coverage, QLabel("Mask opacity"), self.opacity, self.notes,
                       refresh_nerve, approve, save_button, folder):
            advanced.addWidget(widget)
        self.advanced_widget.hide()
        advanced_button.clicked.connect(lambda: self.advanced_widget.setVisible(not self.advanced_widget.isVisible()))
        side.addWidget(self.advanced_widget)
        side.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(sidebar_widget)
        scroll.setMinimumWidth(310)
        self.volume_scroll = scroll
        self.loupe = CursorLoupe(self)
        self.loupe_span = QDoubleSpinBox()
        self.loupe_span.setRange(6, 40)
        self.loupe_span.setValue(16)
        self.loupe_span.setSuffix(" mm")
        self.loupe_span.setToolTip("Physical field of view of the magnifier")
        self.loupe_span.valueChanged.connect(self.loupe_span_changed)
        side_container = QWidget()
        side_container.setMinimumWidth(330)
        side_container.setMaximumWidth(372)
        fixed_side = QVBoxLayout(side_container)
        fixed_side.setContentsMargins(0, 0, 0, 0)
        fixed_side.addWidget(self.active_label)
        self.label_buttons = {}
        grid = QGridLayout()
        grid.setSpacing(4)
        for index, value in enumerate(self.editable):
            muscle = BY_ID[value]
            button = QPushButton(muscle.title)
            button.setCheckable(True)
            button.setFixedHeight(38)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda checked=False, value=muscle.value: self.choose_label(value))
            self.label_buttons[muscle.value] = button
            grid.addWidget(button, index // 2, index % 2)
        fixed_side.addLayout(grid)
        fixed_side.addWidget(self.show_worked)
        tools = QHBoxLayout()
        self.quick_tools = {}
        for name, title in (("walker", "Q Select"), ("polygon", "G Polygon"), ("brush", "B Brush"), ("erase", "E Erase")):
            button = QPushButton(title)
            button.setCheckable(True)
            button.setChecked(name == self.tool)
            button.clicked.connect(lambda checked=False, value=name: self.set_tool(value))
            self.quick_tools[name] = button
            tools.addWidget(button)
        self.quick_tools["polygon"].setToolTip("Click to add vertices; click the first point or press Enter to close. Right-click to undo; Esc to cancel.\nT1 nerve contours replace this side on the current slice.")
        fixed_side.addLayout(tools)
        brush_row = QHBoxLayout()
        brush_row.addWidget(self.diameter)
        brush_row.addLayout(history)
        fixed_side.addLayout(brush_row)
        self.reset_label_button = QPushButton("Reset label on all slices")
        self.reset_label_button.setEnabled(False)
        self.reset_label_button.setToolTip("Restore the initial draft of this label on every slice.")
        self.reset_label_button.clicked.connect(self.reset_selected_label)
        fixed_side.addWidget(self.reset_label_button)
        fixed_side.addWidget(scroll, 1)
        fixed_side.addWidget(self.save_label)
        self.panels = {modality: ImagePanel(self, modality) for modality in ("T1", "T2")}
        self.image_stack = QStackedWidget()
        for panel in self.panels.values():
            self.image_stack.addWidget(panel)
        loupe_panel = QWidget()
        loupe_panel.setMinimumWidth(270)
        loupe_panel.setMaximumWidth(490)
        loupe_layout = QVBoxLayout(loupe_panel)
        loupe_layout.setContentsMargins(8, 8, 8, 8)
        loupe_header = QHBoxLayout()
        loupe_header.addWidget(QLabel("Magnifier"), 1)
        loupe_header.addWidget(self.loupe_span)
        loupe_layout.addLayout(loupe_header)
        loupe_layout.addWidget(self.loupe, 1)
        loupe_layout.addStretch()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.image_stack)
        splitter.addWidget(loupe_panel)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([830, 400])
        body = QHBoxLayout()
        body.addWidget(side_container)
        body.addWidget(splitter, 1)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(header)
        layout.addLayout(body, 1)
        self.setCentralWidget(central)
        self.setStyleSheet("QMainWindow,QWidget{background:#191b1c;color:#e8eeee;font-family:'" + ui_font + "';font-size:12px;} QPushButton,QComboBox,QDoubleSpinBox,QTextEdit{border:1px solid #555b5e;border-radius:4px;padding:5px;background:#272b2d;} QPushButton:hover{background:#3a4445;} QPushButton:checked{border-color:#ffda7e;} QSlider{min-height:18px;}")
        self.show_worked.toggled.connect(lambda checked: self.store.set_ui("show_worked_slice_labels", checked))
        for control in (self.show_worked, self.show_labels, self.highlight_selected, self.show_rw_reference,
                        self.only_selected, self.show_original, self.show_nerve, self.show_coverage):
            control.toggled.connect(self.render_all)
        self.opacity.valueChanged.connect(self.render_all)
        self.diameter.valueChanged.connect(self.update_brush_cursor)
        for control in (self.selection_radius, self.selection_beta):
            control.valueChanged.connect(self.selection_parameters_changed)
        self.overwrite.toggled.connect(self.selection_parameters_changed)
        self.bind("Ctrl+S", self.save_all)
        self.bind("Ctrl+Z", lambda: self.undo(False))
        self.bind("Ctrl+Shift+Z", lambda: self.undo(True))
        self.bind("Ctrl+Y", lambda: self.undo(True))
        for key, tool in (("B", "brush"), ("E", "erase"), ("G", "polygon"), ("V", "move"), ("H", "pan"),
                          ("Q", "walker")):
            self.bind(key, lambda value=tool: self.set_tool(value))
            if key == "Q":
                self.letter_shortcuts.append(self.shortcuts[-1])
        for number, left in enumerate(self.editable[::2], 1):
            self.bind(str(number), lambda value=left: self.select_label(value + int(self.selected % 2 == 0)))
        self.bind("L", lambda: self.select_label(self.selected if self.selected % 2 else self.selected - 1))
        self.bind("R", lambda: self.select_label(self.selected + 1 if self.selected % 2 else self.selected))
        self.bind("N", lambda: self.navigate(1))
        self.bind("P", lambda: self.navigate(-1))
        self.bind("T", lambda: self.choose_modality("T1" if self.active == "T2" else "T2"))
        self.bind("I", lambda: self.panels["T2"].toggle_dixon() if self.active == "T2" else None)
        self.letter_shortcuts.append(self.shortcuts[-1])
        self.bind("O", lambda: self.panels["T1"].toggle_orbit_window() if self.active == "T1" else None)
        self.letter_shortcuts.append(self.shortcuts[-1])
        self.bind("Shift+V", lambda: self.panels["T1"].toggle_linked_view() if self.active == "T1" else None)
        self.letter_shortcuts.append(self.shortcuts[-1])
        self.bind("Return", self.confirm_current_tool)
        self.bind("Shift+Q", self.propagation.mark_current)
        self.letter_shortcuts.append(self.shortcuts[-1])
        self.bind("W", self.propagation.start_preview)
        self.range_shortcuts = []
        for key, first in (("Z", True), ("X", False)):
            self.bind(key, lambda start=first: self.propagation.set_bound_from_slider(start))
            self.range_shortcuts.append(self.shortcuts[-1])
        self.structure_shortcuts = []
        for key, callback in ((",", lambda: self.step_label(-1)), (".", lambda: self.step_label(1))):
            self.bind(key, callback)
            self.structure_shortcuts.append(self.shortcuts[-1])
        for key, callback in (("A", lambda: self.step_slice_key(-1)), ("S", lambda: self.step_slice_key(1))):
            self.bind(key, callback)
            self.letter_shortcuts.append(self.shortcuts[-1])
        for key, callback in (("Left", lambda: self.step_slice_key(-1)), ("Right", lambda: self.step_slice_key(1))):
            self.bind(key, callback)
            self.arrow_shortcuts.append(self.shortcuts[-1])
        QApplication.instance().focusChanged.connect(self.update_arrow_shortcuts)
        self.update_arrow_shortcuts()
        self.bind("Backspace", self.undo_selection_prompt)
        self.bind("Escape", self.cancel_polygon)
        self.start_patient = patient_id or self.store.get_ui("last_patient") or next(iter(queue))
        if self.start_patient not in queue:
            self.start_patient = next(iter(queue))

    def bind(self, key, callback):
        shortcut = QShortcut(QKeySequence(key), self)
        def invoke():
            focus = QApplication.focusWidget()
            patient_entry = focus in (self.patient_combo, self.patient_combo.lineEdit())
            if key == "Return" and patient_entry:
                self.open_patient(self.patient_combo.lineEdit().text().strip())
                return
            if key not in ("Ctrl+S", "Ctrl+Z", "Ctrl+Shift+Z", "Ctrl+Y") and (isinstance(focus, QTextEdit) or patient_entry):
                return
            callback()
        shortcut.activated.connect(invoke)
        self.shortcuts.append(shortcut)

    def update_arrow_shortcuts(self, *unused):
        focus = QApplication.focusWidget()
        editing_field = isinstance(focus, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit, QSlider))
        for shortcut in self.arrow_shortcuts:
            shortcut.setEnabled(not editing_field)
        for shortcut in self.structure_shortcuts + self.range_shortcuts + self.letter_shortcuts:
            shortcut.setEnabled(not isinstance(focus, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit)))

    def follow_cursor(self, panel, position):
        if panel.modality != self.active:
            return
        self.hover_modality = panel.modality
        if position is not None:
            self.loupe.follow(panel, position)

    def update_brush_cursor(self, *unused):
        self.panels[self.active].canvas.update()
        self.loupe.update()

    def loupe_span_changed(self, value):
        self.loupe.field_mm = value
        self.loupe.update()

    def navigation_panel(self, modality=None):
        if self.auto_apply and not self.finish_live_selections():
            return None
        name = modality or self.hover_modality or self.active
        panel = self.panels[name]
        if panel.session is None or not self.activate(name):
            return None
        if any(p.canvas.stroke is not None or p.canvas.selection_drag is not None or p.canvas.draft_stroke is not None or p.canvas.move_anchor is not None or p.canvas.vertices
               for p in self.panels.values()):
            self.report_error("Finish the current stroke, move or contour first.", modal=False)
            return None
        if panel.selection_context is not None:
            panel.cancel_selection()
            self.statusBar().showMessage("Pending selection cancelled. Mask unchanged.")
        return panel

    def step_slice_key(self, step):
        focus = QApplication.focusWidget()
        modality = next((name for name, panel in self.panels.items() if focus is panel.slider), None)
        self.step_slice(step, modality)

    def step_slice(self, step, modality=None):
        name = modality or self.hover_modality or self.active
        target = self.panels[name]
        if target.session is None or not 0 <= target.index() + step <= target.slider.maximum():
            return
        panel = self.navigation_panel(name)
        if panel is not None:
            panel.slider.setValue(panel.index() + step)

    def step_label(self, step):
        if self.propagation.busy:
            self.report_error("Apply or cancel the 3D preview before changing labels.", modal=False)
            return
        panel = self.navigation_panel()
        if panel is not None:
            self.show_labels.setChecked(True)
            self.highlight_selected.setChecked(True)
            self.select_label(self.editable[(self.editable.index(self.selected) + step) % len(self.editable)])

    def report_error(self, message, modal=True):
        self.errors.append(message)
        self.save_label.setText("Warning: " + message)
        self.statusBar().showMessage("Warning: " + message)
        self.save_label.setStyleSheet("color:#ff9e90")
        if modal and self.interactive:
            QMessageBox.critical(self, "Protect corrections", message)

    def finish_interactions(self):
        if self.propagation.busy:
            self.report_error("Apply the 3D preview or press Esc.", modal=False)
            return False
        for panel in self.panels.values():
            panel.canvas.finish_stroke()
            panel.canvas.finish_draft()
        if self.auto_apply and not self.finish_live_selections():
            return False
        for panel in self.panels.values():
            if (panel.canvas.vertices or panel.canvas.move_anchor is not None or panel.canvas.selection_drag is not None
                    or panel.selection_context is not None):
                self.report_error("Apply the contour, move or selection first, or press Esc.", modal=False)
                return False
        return True

    def finish_live_selections(self):
        if any(panel.selection_pending() for panel in self.panels.values()):
            self.statusBar().showMessage("Waiting for the latest 2D selection before navigation.")
            return False
        for panel in self.panels.values():
            panel.finish_live_selection()
        return True

    def open_patient(self, patient):
        if patient not in self.queue or self.loading:
            self.report_error("Only cases in this queue can be opened.", modal=False)
            return False
        if not self.finish_interactions() or not self.save_all():
            self.patient_combo.setCurrentText(self.patient_id or "")
            return False
        loaded = {}
        self.loading = True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for modality, spec in self.queue[patient].items():
                case = load_case(self.project, spec)
                session = EditSession(case.original, case.working_image.GetSpacing())
                revision = self.store.restore(case, session)
                session.dirty = revision == 0 or session.dirty
                loaded[modality] = (case, session, revision)
            self.patient_id = patient
            self.hover_modality = None
            self.loupe.clear()
            for modality, panel in self.panels.items():
                panel.set_case(*loaded[modality]) if modality in loaded else panel.set_case(None)
            self.patient_combo.setCurrentText(patient)
            self.store.set_ui("last_patient", patient)
            self.activate(self.preferred_modality if self.preferred_modality in loaded else next(iter(loaded)))
            self.set_tool(self.default_label_tool())
            if any(panel.session.dirty for panel in self.panels.values() if panel.session is not None):
                self.save_label.setText("Save pending")
                self.save_label.setStyleSheet("color:#ffdf77")
                self.save_timer.start()
            else:
                self.show_saved_status([f"{m} r{r}" for m, (_, _, r) in loaded.items()])
            return True
        except Exception as error:
            self.report_error(str(error))
            self.patient_combo.setCurrentText(self.patient_id or "")
            return False
        finally:
            self.loading = False
            QApplication.restoreOverrideCursor()

    def navigate(self, step):
        if self.patient_id is None:
            return
        patients = list(self.queue)
        index = patients.index(self.patient_id) + step
        while 0 <= index < len(patients):
            if self.preferred_modality in self.queue[patients[index]]:
                self.open_patient(patients[index])
                return
            index += step
        self.statusBar().showMessage(f"No more {self.preferred_modality} cases in this direction.")

    def choose_modality(self, modality):
        if self.panels[modality].session is None or (
                modality != self.active and not self.finish_interactions()) or not self.activate(modality):
            self.refresh_table()
            return False
        changed = modality != self.preferred_modality
        self.preferred_modality = modality
        if changed:
            try:
                self.store.set_ui("active_modality", modality)
            except Exception as error:
                self.report_error("Could not save modality: " + str(error), modal=False)
        self.update_patient_progress()
        return True

    def update_patient_progress(self):
        patients = [patient for patient, cases in self.queue.items() if self.preferred_modality in cases]
        if self.patient_id in patients:
            self.progress.setText(f"{self.preferred_modality} {patients.index(self.patient_id) + 1} / {len(patients)}")
        else:
            self.progress.setText(f"No {self.preferred_modality} · navigating {self.preferred_modality} only")

    def activate(self, modality):
        if self.panels[modality].session is None:
            return False
        if self.propagation.busy and modality != self.propagation.context.panel.modality:
            self.report_error("Apply or cancel the 3D preview before switching MRI.", modal=False)
            return False
        if self.auto_apply:
            for name, panel in self.panels.items():
                if name != modality and not panel.finish_live_selection():
                    self.statusBar().showMessage("Wait for selection to finish on the other MRI.")
                    return False
        if any(name != modality and panel.selection_context is not None for name, panel in self.panels.items()):
            self.report_error("Apply the selection or press Esc before switching views.", modal=False)
            return False
        panel = self.panels[modality]
        if self.image_stack.currentWidget() is not panel:
            self.loupe.clear()
            self.hover_modality = None
            for other in self.panels.values():
                other.canvas.hover = None
            self.image_stack.setCurrentWidget(panel)
        switched_nerve = self.active != modality and self.selected >= 13
        self.active = modality
        if switched_nerve:
            self.set_tool(self.default_label_tool())
        self.active_label.setText(f"{modality} · {BY_ID[self.selected].title}")
        self.notes.blockSignals(True)
        self.notes.setPlainText(self.panels[modality].session.notes)
        self.notes.blockSignals(False)
        self.refresh_table()
        self.refresh_selection_controls()
        self.update_patient_progress()
        panel.render()
        return True

    def choose_label(self, value):
        if not self.select_label(value):
            self.refresh_table()
            return
        panel = self.panels[self.active]
        session = panel.session
        if not np.any(plane(session.labels, panel.view(), panel.index()) == value):
            axis = plane_axes(panel.view())[0]
            coords = np.nonzero(session.labels == value)[axis]
            if coords.size:
                panel.slider.setValue(int(np.median(coords)))

    def select_label(self, value, reset_tool=True):
        if value not in self.editable:
            return False
        if self.panels[self.active].session is None:
            return False
        if self.propagation.busy:
            self.report_error("Apply or cancel the 3D preview before changing labels.", modal=False)
            return False
        if self.auto_apply and not self.finish_live_selections():
            return False
        if any(panel.canvas.vertices or panel.canvas.move_anchor is not None or panel.canvas.stroke is not None
               or panel.canvas.selection_drag is not None or panel.canvas.draft_stroke is not None
               or panel.selection_context is not None
               for panel in self.panels.values()):
            self.report_error("Finish the edit or press Esc before changing labels.", modal=False)
            self.refresh_table()
            return False
        self.selected = value
        self.activate(self.active)
        if reset_tool:
            self.set_tool(self.default_label_tool())
        self.render_all()
        return True

    def refresh_table(self):
        panel = self.panels[self.active]
        session = panel.session
        self.reset_label_button.setEnabled(session is not None)
        for value in self.editable:
            muscle = BY_ID[value]
            button = self.label_buttons[muscle.value]
            state = panel.saved_status.get(muscle.value, "draft")
            description = "CT transfer" if value in panel.ct_draft_ids() else BADGES[state][0]
            self.update_badge(button, f"{muscle.title}\n{description}", state, muscle.value == self.selected,
                              session is not None)
        for name, button in self.modality_buttons.items():
            p = self.panels[name]
            status = p.saved_status
            done = sum(status.get(label) in RESOLVED for label in self.tracked)
            caption = f"{name} · {done}/{len(self.tracked)}" if p.session else f"{name} · absent"
            if p.session is not None and p.session.dirty:
                caption += " *"
            complete = done == len(self.tracked)
            state = "volume" if complete else "edited" if any(s != "draft" for s in status.values()) else "draft"
            self.update_badge(button, caption, state, self.active == name, p.session is not None)
            button.setToolTip("Tracks 10 muscles and 2 nerves: 3D saved, reviewed or outside FOV. Inferior obliques optional. * pending save")
            if self.restricted:
                button.setToolTip("Tracks bilateral medial and lateral recti and optic nerves: 3D saved, reviewed or outside FOV.")
        if session is None:
            return
        self.review_combo.blockSignals(True)
        self.review_combo.setCurrentIndex(self.review_combo.findData(session.states[str(self.selected)]))
        self.review_combo.blockSignals(False)

    @staticmethod
    def update_badge(button, caption, state, selected, enabled):
        button.setChecked(selected)
        button.setEnabled(enabled)
        if button.text() != caption:
            button.setText(caption)
        style = badge_style(state, selected)
        if button.styleSheet() != style:
            button.setStyleSheet(style)

    def tool_changed(self):
        if hasattr(self, "panels") and self.auto_apply and self.tool_combo.currentData() != "walker":
            if not self.finish_live_selections():
                self.tool_combo.blockSignals(True)
                self.tool_combo.setCurrentIndex(self.tool_combo.findData(self.tool))
                self.tool_combo.blockSignals(False)
                return
        if hasattr(self, "panels") and any(
                panel.canvas.vertices or panel.canvas.move_anchor is not None or panel.canvas.stroke is not None
                or panel.canvas.selection_drag is not None or panel.canvas.draft_stroke is not None
                for panel in self.panels.values()):
            self.tool_combo.blockSignals(True)
            self.tool_combo.setCurrentIndex(self.tool_combo.findData(self.tool))
            self.tool_combo.blockSignals(False)
            self.report_error("Finish the edit or press Esc.", modal=False)
            return
        if hasattr(self, "panels") and any(panel.selection_context is not None for panel in self.panels.values()):
            ready = self.panels[self.active].preview_target() is not None
            if self.tool_combo.currentData() not in ("walker", "pan") and not (ready and self.tool_combo.currentData() in ("brush", "erase")):
                self.tool_combo.blockSignals(True)
                self.tool_combo.setCurrentIndex(self.tool_combo.findData(self.tool))
                self.tool_combo.blockSignals(False)
                self.report_error("Apply the selection first or press Esc.", modal=False)
                return
        self.tool = self.tool_combo.currentData()
        if self.tool == "polygon":
            self.statusBar().showMessage("Click to add vertices · first point or Enter to close · right-click to undo · Esc to cancel")
        self.selection_widget.setVisible(self.tool in ASSIST_TOOLS or any(p.selection_context is not None for p in self.panels.values()))
        for name, button in self.quick_tools.items():
            button.setChecked(name == self.tool)
        for panel in self.panels.values():
            panel.canvas.update_cursor()
        self.update_brush_cursor()
        self.refresh_selection_controls()

    def selection_parameters_changed(self, *unused):
        if not hasattr(self, "panels"):
            return
        for panel in self.panels.values():
            if panel.selection_context is not None:
                panel.request_selection()
        self.refresh_selection_controls()

    def refresh_selection_controls(self):
        if not hasattr(self, "panels"):
            return
        panel = self.panels[self.active]
        pending = panel.selection_context is not None
        ready = (pending and panel.selection_result is not None and panel.selection_job is None
                 and not panel.selection_timer.isActive())
        self.selection_note.setText(panel.selection_message)
        self.selection_note.setToolTip(panel.selection_message + ("\n" + panel.selection_result.notes
                                      if panel.selection_result is not None else ""))
        self.selection_apply.setEnabled(bool(ready and (np.any(panel.selection_result.mask) or panel.selection_result.manual_edited)))
        self.selection_back.setEnabled(pending)
        self.selection_cancel.setEnabled(pending)
        self.selection_beta.setEnabled(False)
        self.propagation.refresh()

    def undo_selection_prompt(self):
        if self.panels[self.active].selection_context is not None:
            self.panels[self.active].undo_selection_prompt()

    def confirm_current_tool(self):
        self.panels[self.active].canvas.finish_draft()
        if self.propagation.busy:
            self.propagation.apply_preview()
            return
        if self.panels[self.active].selection_context is not None or self.tool in ASSIST_TOOLS:
            self.apply_selection()
        else:
            self.panels[self.active].canvas.commit_polygon()

    def apply_selection(self):
        panel = self.panels[self.active]
        if self.auto_apply:
            if not panel.selection_pending():
                panel.finish_live_selection()
            return
        context, result = panel.selection_context, panel.selection_result
        if context is None or result is None or panel.selection_pending():
            self.statusBar().showMessage("Add an inclusion point and wait for selection before applying.")
            return
        if (context.view, context.index, context.selected) != (panel.view(), panel.index(), self.selected):
            panel.cancel_selection()
            self.report_error("Selection cancelled: slice or label changed.", modal=False)
            return
        try:
            changed = panel.session.replace_selection(context.view, context.index, result.mask, context.selected,
                                                      self.overwrite.isChecked(), allow_empty=result.manual_edited)
            panel.selection_reference = (context.view, context.index, context.selected, result.mask.copy())
            panel.cancel_selection()
            self.set_tool("brush")
            if changed:
                self.changed(panel)
            else:
                self.statusBar().showMessage("Selection matches the current mask. Use the brush to refine.")
        except Exception as error:
            self.report_error(str(error), modal=False)

    def default_label_tool(self):
        return "polygon" if self.active == "T1" and self.selected >= 13 else "walker"

    def set_tool(self, tool):
        index = self.tool_combo.findData(tool)
        if index >= 0:
            self.tool_combo.setCurrentIndex(index)
        for name, button in self.quick_tools.items():
            button.setChecked(name == self.tool)

    def changed(self, panel):
        panel.render()
        self.propagation.refresh()
        self.refresh_table()
        self.save_label.setText(f"{panel.modality} save pending")
        self.statusBar().showMessage(f"{self.patient_id} / {panel.modality}: autosave pending")
        self.save_label.setStyleSheet("color:#ffdf77")
        self.save_timer.start()

    def save_all(self):
        self.save_timer.stop()
        try:
            revisions = []
            for panel in self.panels.values():
                if panel.session is None:
                    continue
                if panel.session._pending is not None:
                    self.save_timer.start()
                    return False
                if panel.session.dirty:
                    panel.revision = self.store.save(panel.case, panel.session, panel.revision, self.annotator)
                    panel.saved_status = saved_label_status(panel.session, panel.revision)
                revisions.append(f"{panel.modality} r{panel.revision}")
            if revisions:
                self.show_saved_status(revisions)
            self.save_failed = False
            return True
        except Exception as error:
            self.save_failed = True
            self.report_error("Save failed: " + str(error))
            return False
        finally:
            self.refresh_table()

    def show_saved_status(self, revisions):
        self.save_label.setText("Saved · " + " / ".join(revisions))
        self.save_label.setStyleSheet("color:#a8e3b8")

    def export_results(self):
        if self.loading or not self.finish_interactions() or not self.save_all():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.export_button.setEnabled(False)
        try:
            path, records = export_saved(self.project, self.store.root, local_queue=self.queue)
        except NoEdits as error:
            self.statusBar().showMessage(str(error))
            if self.interactive:
                QMessageBox.information(self, "Export", str(error))
            return
        except Exception as error:
            self.report_error("ZIP export failed: " + str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.export_button.setEnabled(True)
        count = len({record["patient_id"] for record in records})
        self.statusBar().showMessage(f"ZIP saved: {count} cases · {path.name}")
        if self.interactive:
            box = QMessageBox(self)
            box.setWindowTitle("Export ZIP")
            box.setText(f"Latest revisions saved for {count} cases, {len(records)} volumes.")
            box.setInformativeText(f"Keep the matching .sha256 file with the archive.\n{path}")
            folder = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Close)
            box.exec()
            if box.clickedButton() == folder:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
        return path

    def periodic_save(self):
        if not self.loading and not self.save_failed and any(
            panel.session is not None and panel.session.dirty for panel in self.panels.values()
        ):
            self.save_all()

    def render_all(self, *unused):
        for panel in self.panels.values():
            panel.render()

    def refresh_nerve(self):
        if not self.finish_interactions():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for panel in self.panels.values():
                if panel.case is None:
                    continue
                fresh = load_case(self.project, panel.case.spec)
                if fresh.fingerprint != panel.case.fingerprint:
                    raise ValueError("Source changed. Save corrections and reopen the window.")
                panel.case.nerve = fresh.nerve
                panel.case.provenance["nerve_note"] = fresh.provenance["nerve_note"]
                panel.case.provenance["nerve_source"] = fresh.provenance["nerve_source"]
                panel.session.dirty = True
                panel.render()
            self.save_timer.start()
        except Exception as error:
            self.report_error(str(error))
        finally:
            QApplication.restoreOverrideCursor()

    def review_changed(self):
        if self.loading:
            return
        panel = self.panels[self.active]
        if panel.session is None:
            return
        state = self.review_combo.currentData()
        if state == "reviewed" and not np.any(panel.session.labels == self.selected):
            self.report_error("An empty label cannot be reviewed. Choose uncertain or outside FOV.", modal=False)
            self.refresh_table()
            return
        panel.session.states[str(self.selected)] = state
        panel.session.approved = False
        panel.session.dirty = True
        self.changed(panel)

    def notes_changed(self):
        panel = self.panels[self.active]
        if panel.session is not None and not self.loading:
            panel.session.notes = self.notes.toPlainText()
            panel.session.dirty = True
            self.save_timer.start()

    def undo(self, redo):
        panel = self.panels[self.active]
        if panel.canvas.vertices:
            if not redo:
                panel.canvas.polygon_conflict_overlay = None
                panel.canvas.vertices.pop()
                panel.lock_plane(bool(panel.canvas.vertices))
                panel.canvas.update()
            return
        if self.auto_apply and not self.finish_live_selections():
            return
        if panel.canvas.draft_stroke is not None:
            return
        if panel.undo_preview(redo):
            return
        if self.propagation.busy or any(p.canvas.move_anchor is not None or p.selection_context is not None for p in self.panels.values()):
            self.report_error("Apply the move or selection first, or press Esc.", modal=False)
            return
        if panel.session is not None and panel.canvas.stroke is None and panel.canvas.selection_drag is None:
            if (panel.session.redo() if redo else panel.session.undo()):
                self.propagation.display_key = None
                self.changed(panel)

    def reset_selected_label(self):
        panel = self.panels[self.active]
        if panel.session is None or not self.finish_interactions():
            return False
        selected = self.selected
        title = BY_ID[selected].title
        if self.interactive and QMessageBox.question(
                self, "Reset label on all slices",
                f"{self.patient_id} / {panel.modality} / {title}\n\n"
                "Restore the original draft and reset the history of this label on all slices?\n"
                "Other labels and MRI sequences will not change.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return False
        try:
            if not panel.session.reset_label(selected):
                self.statusBar().showMessage("No edits to reset.")
                return False
        except Exception as error:
            self.report_error(str(error))
            return False
        panel.selection_reference = None
        self.propagation.clear_label_state(panel, selected)
        self.changed(panel)
        if not self.save_all():
            return False
        overlap = ((panel.session.initial_labels == selected) & (panel.session.labels != 0)
                   & (panel.session.labels != selected)).sum()
        detail = f" · Preserved {overlap:,} overlapping voxels in other labels" if overlap else ""
        self.statusBar().showMessage(f"Reset {panel.modality} / {title}{detail} · Undo with Ctrl+Z")
        return True

    def local_edit(self, operation, confirm=False):
        panel = self.panels[self.active]
        if self.auto_apply and not self.finish_live_selections():
            return
        if self.propagation.busy or any(p.canvas.move_anchor is not None or p.selection_context is not None for p in self.panels.values()):
            self.report_error("Apply the move or selection first, or press Esc.", modal=False)
            return
        if panel.session is None or panel.canvas.stroke is not None or panel.canvas.selection_drag is not None:
            return
        if confirm and self.interactive and QMessageBox.question(self, "Edit slice", "Clear the selected label on this slice in the correction only?") != QMessageBox.StandardButton.Yes:
            return
        if getattr(panel.session, operation)(panel.view(), panel.index(), self.selected, register=self.auto_apply):
            self.changed(panel)

    def focus_selected(self):
        panel = self.panels[self.active]
        if not self.finish_interactions():
            return
        if panel.session is not None:
            coordinates = np.where(panel.session.labels == self.selected)
            if coordinates[0].size:
                panel.slider.setValue(int(np.median(coordinates[plane_axes(panel.view())[0]])))
                panel.zoom_orbits()

    def approve(self):
        if self.restricted:
            return  # A six-structure task cannot certify a whole-MRI review.
        panel = self.panels[self.active]
        if not self.finish_interactions():
            return
        if panel.session is None:
            return
        missing = [m.title for m in MUSCLES if m.required and panel.session.states[str(m.value)] != "reviewed"]
        if missing:
            self.report_error("Review the required muscles first: " + ", ".join(missing), modal=False)
            return
        if not self.interactive:
            return
        answer = QMessageBox.question(self, "Review MRI", "Have you checked the required muscles and background on every slice?\nAutosave does not count as review.\nInferior obliques retain separate review states.")
        if answer == QMessageBox.StandardButton.Yes:
            panel.session.approved = True
            panel.session.dirty = True
            self.changed(panel)
            self.save_all()

    def cancel_polygon(self):
        self.propagation.queued_compute = None
        for panel in self.panels.values():
            panel.canvas.finish_draft(cancel=True)
        if self.propagation.busy:
            self.propagation.cancel_preview()
        for panel in self.panels.values():
            panel.canvas.vertices.clear()
            if panel.canvas.move_anchor is not None:
                panel.canvas.cancel_move()
            if panel.selection_context is not None or panel.canvas.selection_drag is not None:
                panel.cancel_selection()
            panel.lock_plane(False)
            panel.canvas.update()
        self.statusBar().showMessage("Computation cancelled. Applied edits retained; undo with Ctrl+Z." if self.auto_apply else
                                     "Cancelled pending contour, move or selection")

    def closeEvent(self, event):
        if self.finish_interactions() and self.save_all():
            event.accept()
        else:
            event.ignore()
