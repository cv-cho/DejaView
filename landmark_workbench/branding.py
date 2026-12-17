from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap, QRegion
from PyQt6.QtWidgets import QLabel


def logo():
    mark = QLabel()
    mark.setAccessibleName("DejaView")
    mark.setFixedSize(142, 38)
    mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
    mark.setStyleSheet("background:#f6faf9;color:#122a2a;border-radius:4px;font-weight:bold")
    pix = QPixmap(str(Path(__file__).with_name("DejaView-logo.png")))
    if pix.isNull():
        mark.setText("DejaView")
    else:
        # Trim the clear margin from the original transparent lockup.
        bounds = QRegion(pix.mask()).boundingRect()
        if bounds.isValid():
            pix = pix.copy(bounds)
        dpr = max(2.0, mark.devicePixelRatioF())
        pix = pix.scaled(round(124*dpr), round(27*dpr), Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
        pix.setDevicePixelRatio(dpr)
        mark.setPixmap(pix)
    return mark
