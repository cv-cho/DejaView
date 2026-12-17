"""Read-only cursor magnifier for the displayed 2D slice, never a new image grid."""
from __future__ import annotations

from typing import Any


class CursorDetailPanel:
    def __init__(self):
        from qtpy.QtCore import QPointF, QRectF, Qt
        from qtpy.QtGui import QColor, QImage, QPainter, QPen
        from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

        self.widget = QWidget()
        self.widget.setMinimumWidth(220)
        self.source_canvas = None
        self.position = None
        self.context_label = QLabel("Move over a CT/MRI slice")
        self.context_label.setWordWrap(True)
        self.coordinate_label = QLabel("LPS mm: --")
        self.coordinate_label.setWordWrap(True)
        self.zoom_combo = QComboBox()
        for factor in (2, 3, 4, 6, 8):
            self.zoom_combo.addItem(f"{factor}x", factor)
        self.zoom_combo.setCurrentIndex(2)
        self.zoom_combo.setToolTip("Magnification relative to the source slice on screen. Display only.")
        self.title_label = QLabel("Cursor detail")
        controls = QHBoxLayout()
        controls.addWidget(self.title_label)
        controls.addStretch()
        controls.addWidget(self.zoom_combo)

        class _DetailCanvas(QWidget):
            def __init__(canvas_self):
                super().__init__()
                canvas_self.setMinimumSize(160, 120)
                canvas_self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                canvas_self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                canvas_self.source_rect = None
                canvas_self.display_scale = None

            def paintEvent(canvas_self, event):
                painter = QPainter(canvas_self)
                painter.fillRect(canvas_self.rect(), QColor(12, 12, 12))
                canvas_self.source_rect = None
                canvas_self.display_scale = None
                source = self.source_canvas
                if source is None or source.rgb is None or self.position is None:
                    painter.setPen(QColor("#bbbbbb"))
                    painter.drawText(canvas_self.rect(), Qt.AlignmentFlag.AlignCenter, "Hover over CT or MRI")
                    return
                row, col = self.position
                scale = max(source._current_image_scale() * self.zoom_factor(), 1e-6)
                cx, cy = canvas_self.width() / 2.0, canvas_self.height() / 2.0
                region = QRectF(col - cx / scale, row - cy / scale,
                                canvas_self.width() / scale, canvas_self.height() / scale)
                canvas_self.source_rect = region
                canvas_self.display_scale = scale
                rgb = source.rgb
                h, w, _ = rgb.shape
                qimage = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
                # Clip the source, not the cursor center: image edges stay padded with black.
                clipped = region.intersected(QRectF(0, 0, w, h))
                if not clipped.isEmpty():
                    target = QRectF((clipped.left() - region.left()) * scale,
                                    (clipped.top() - region.top()) * scale,
                                    clipped.width() * scale, clipped.height() * scale)
                    painter.drawImage(target, qimage, clipped)

                def mapped(r, c):
                    return QPointF(cx + (c - col) * scale, cy + (r - row) * scale)

                lines = list(source.lines)
                if source.preview_line is not None:
                    lines.append(source.preview_line)
                for line in lines:
                    r1, c1, r2, c2 = source._line_to_image(line)
                    painter.setPen(QPen(QColor(line.color), 2))
                    painter.drawLine(mapped(r1, c1), mapped(r2, c2))
                for point in source.points:
                    center = mapped(point.row, point.col)
                    if not canvas_self.rect().adjusted(-12, -12, 12, 12).contains(center.toPoint()):
                        continue
                    painter.setPen(QPen(QColor(point.color), 2))
                    painter.drawEllipse(center, 7, 7)
                painter.setPen(QPen(QColor("#ffe066"), 1))
                for a, b in [((-14, 0), (-4, 0)), ((4, 0), (14, 0)),
                             ((0, -14), (0, -4)), ((0, 4), (0, 14))]:
                    painter.drawLine(QPointF(cx + a[0], cy + a[1]), QPointF(cx + b[0], cy + b[1]))

        self.canvas = _DetailCanvas()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addLayout(controls)
        layout.addWidget(self.context_label)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.coordinate_label)
        self.zoom_combo.currentIndexChanged.connect(lambda _: self.canvas.update())

    def zoom_factor(self) -> float:
        return float(self.zoom_combo.currentData())

    def show_position(self, canvas: Any, row: float, col: float, context: str,
                      physical_lps: tuple[float, float, float] | None = None) -> None:
        self.source_canvas = canvas
        self.position = (float(row), float(col))
        self.context_label.setText(context)
        text = "LPS mm: --" if physical_lps is None else "LPS mm: " + ", ".join(f"{v:.1f}" for v in physical_lps)
        self.coordinate_label.setText(text)
        self.canvas.update()

    def clear(self, source_canvas: Any = None) -> None:
        if source_canvas is not None and self.source_canvas is not source_canvas:
            return
        self.source_canvas = None
        self.position = None
        self.context_label.setText("Move over a CT/MRI slice")
        self.coordinate_label.setText("LPS mm: --")
        self.canvas.update()
