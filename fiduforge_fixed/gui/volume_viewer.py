"""
FiduForge – Volume Viewer Widget (fixed)
==========================================
Fixes applied:
  • Auto‑contrast: uses percentile 0.5–99.5 of actual data range
  • QImage buffer: keeps np array reference alive to prevent GC
  • Proper bytes_per_line for QImage construction
"""

from __future__ import annotations
import numpy as np
from typing import Optional, List, Tuple

try:
    from PySide6.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QSlider, QLabel,
        QSplitter, QMenu, QFileDialog, QSizePolicy,
    )
    from PySide6.QtCore import Qt, Signal, QPoint
    from PySide6.QtGui import (
        QImage, QPixmap, QPainter, QPen, QColor, QWheelEvent,
        QMouseEvent, QAction,
    )
    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False


if HAS_PYSIDE6:

    class ImageCanvas(QWidget):
        """Single‑plane image with zoom, pan, and marker overlay."""
        marker_clicked = Signal(float, float)

        def __init__(self, parent=None):
            super().__init__(parent)
            self._pixmap: Optional[QPixmap] = None
            self._img_buf: Optional[np.ndarray] = None   # prevent GC
            self._zoom = 1.0
            self._pan_offset = QPoint(0, 0)
            self._dragging = False
            self._drag_start = QPoint(0, 0)
            # Each marker: (x, y, QColor, half_arm_px)
            self._markers: List[Tuple[float, float, QColor, float]] = []
            self._contrast_min = 0.0
            self._contrast_max = 65535.0
            self._auto_contrast = True
            self.setMinimumSize(200, 200)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.setMouseTracking(True)
            self.setFocusPolicy(Qt.StrongFocus)

        def set_image(self, data_2d: np.ndarray):
            if data_2d is None or data_2d.size == 0:
                return
            img = data_2d.astype(np.float64)

            if self._auto_contrast:
                vmin = float(np.percentile(img, 0.5))
                vmax = float(np.percentile(img, 99.5))
            else:
                vmin = self._contrast_min
                vmax = self._contrast_max

            rng = max(vmax - vmin, 1.0)
            img = (img - vmin) / rng
            img = np.clip(img * 255, 0, 255).astype(np.uint8)

            # Must be contiguous and kept alive
            self._img_buf = np.ascontiguousarray(img)
            h, w = self._img_buf.shape
            qimg = QImage(self._img_buf.data, w, h, w, QImage.Format_Grayscale8)
            self._pixmap = QPixmap.fromImage(qimg.copy())
            self.update()

        def set_contrast(self, vmin: float, vmax: float):
            self._contrast_min = vmin
            self._contrast_max = vmax
            self._auto_contrast = False

        def set_auto_contrast(self, enabled: bool = True):
            self._auto_contrast = enabled

        def set_markers(self, markers):
            """Accept (x, y, color) or (x, y, color, half_arm_px) tuples."""
            normalised = []
            for m in markers:
                if len(m) == 4:
                    normalised.append((m[0], m[1], m[2], float(m[3])))
                else:
                    normalised.append((m[0], m[1], m[2], 4.0))  # fallback size
            self._markers = normalised
            self.update()

        def clear_markers(self):
            self._markers = []
            self.update()

        def paintEvent(self, event):
            if self._pixmap is None:
                return
            painter = QPainter(self)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.translate(self._pan_offset)
            painter.scale(self._zoom, self._zoom)
            painter.drawPixmap(0, 0, self._pixmap)
            for mx, my, color, half_arm in self._markers:
                pen = QPen(color, max(1.0, 1.5 / self._zoom))
                painter.setPen(pen)
                # half_arm is in data-pixel units; honour it exactly (bead-sized)
                s = half_arm
                painter.drawLine(int(mx - s), int(my), int(mx + s), int(my))
                painter.drawLine(int(mx), int(my - s), int(mx), int(my + s))
            painter.end()

        def wheelEvent(self, event: QWheelEvent):
            if event.modifiers() & Qt.ShiftModifier:
                delta = event.angleDelta().y()
                factor = 1.1 if delta > 0 else 0.9
                self._zoom = max(0.1, min(20.0, self._zoom * factor))
                self.update()
            else:
                event.ignore()

        def mousePressEvent(self, event: QMouseEvent):
            if event.button() == Qt.LeftButton:
                self._dragging = True
                self._drag_start = event.pos()
            elif event.button() == Qt.RightButton:
                self._show_context_menu(event.pos())
            elif event.button() == Qt.MiddleButton:
                pos = self._screen_to_data(event.pos())
                self.marker_clicked.emit(pos[0], pos[1])

        def mouseMoveEvent(self, event: QMouseEvent):
            if self._dragging:
                delta = event.pos() - self._drag_start
                self._pan_offset += delta
                self._drag_start = event.pos()
                self.update()

        def mouseReleaseEvent(self, event: QMouseEvent):
            if event.button() == Qt.LeftButton:
                self._dragging = False

        def _screen_to_data(self, screen_pos: QPoint) -> Tuple[float, float]:
            x = (screen_pos.x() - self._pan_offset.x()) / self._zoom
            y = (screen_pos.y() - self._pan_offset.y()) / self._zoom
            return (x, y)

        def _show_context_menu(self, pos):
            menu = QMenu(self)
            save_action = QAction("Save as JPG", self)
            save_action.triggered.connect(self._save_as_jpg)
            menu.addAction(save_action)
            reset_action = QAction("Reset View", self)
            reset_action.triggered.connect(self._reset_view)
            menu.addAction(reset_action)
            menu.exec(self.mapToGlobal(pos))

        def _save_as_jpg(self):
            if self._pixmap is None:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Image", "", "JPEG (*.jpg);;PNG (*.png)")
            if path:
                self._pixmap.save(path)

        def _reset_view(self):
            self._zoom = 1.0
            self._pan_offset = QPoint(0, 0)
            self.update()


    class VolumeViewer(QWidget):
        """Orthogonal volume viewer with auto‑contrast."""
        centroid_marked = Signal(float, float, float)
        z_changed = Signal(int)   # emitted whenever the Z slice changes

        def __init__(self, parent=None):
            super().__init__(parent)
            self._volume: Optional[np.ndarray] = None
            self._z_index = 0
            self._y_index = 0
            self._x_index = 0
            self._setup_ui()

        def _setup_ui(self):
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            splitter = QSplitter(Qt.Horizontal)

            # XY View (main)
            xy_container = QWidget()
            xy_layout = QVBoxLayout(xy_container)
            xy_layout.setContentsMargins(4, 4, 4, 4)
            self.xy_label = QLabel("XY View")
            self.xy_label.setStyleSheet("color: #bd93f9; font-weight: bold;")
            xy_layout.addWidget(self.xy_label)
            self.xy_canvas = ImageCanvas()
            xy_layout.addWidget(self.xy_canvas, stretch=1)
            z_bar = QHBoxLayout()
            z_bar.addWidget(QLabel("Z:"))
            self.z_slider = QSlider(Qt.Horizontal)
            self.z_slider.setMinimum(0)
            self.z_slider.valueChanged.connect(self._on_z_changed)
            z_bar.addWidget(self.z_slider, stretch=1)
            self.z_value_label = QLabel("0")
            self.z_value_label.setMinimumWidth(30)
            z_bar.addWidget(self.z_value_label)
            xy_layout.addLayout(z_bar)
            splitter.addWidget(xy_container)

            # Side panel: XZ and YZ
            side = QWidget()
            side_layout = QVBoxLayout(side)
            side_layout.setContentsMargins(4, 4, 4, 4)
            self.xz_label = QLabel("XZ View")
            self.xz_label.setStyleSheet("color: #50fa7b; font-weight: bold;")
            side_layout.addWidget(self.xz_label)
            self.xz_canvas = ImageCanvas()
            side_layout.addWidget(self.xz_canvas, stretch=1)
            y_bar = QHBoxLayout()
            y_bar.addWidget(QLabel("Y:"))
            self.y_slider = QSlider(Qt.Horizontal)
            self.y_slider.setMinimum(0)
            self.y_slider.valueChanged.connect(self._on_y_changed)
            y_bar.addWidget(self.y_slider, stretch=1)
            self.y_value_label = QLabel("0")
            self.y_value_label.setMinimumWidth(30)
            y_bar.addWidget(self.y_value_label)
            side_layout.addLayout(y_bar)
            self.yz_label = QLabel("YZ View")
            self.yz_label.setStyleSheet("color: #ff79c6; font-weight: bold;")
            side_layout.addWidget(self.yz_label)
            self.yz_canvas = ImageCanvas()
            side_layout.addWidget(self.yz_canvas, stretch=1)
            x_bar = QHBoxLayout()
            x_bar.addWidget(QLabel("X:"))
            self.x_slider = QSlider(Qt.Horizontal)
            self.x_slider.setMinimum(0)
            self.x_slider.valueChanged.connect(self._on_x_changed)
            x_bar.addWidget(self.x_slider, stretch=1)
            self.x_value_label = QLabel("0")
            self.x_value_label.setMinimumWidth(30)
            x_bar.addWidget(self.x_value_label)
            side_layout.addLayout(x_bar)
            splitter.addWidget(side)
            splitter.setSizes([600, 300])

            layout.addWidget(splitter)
            self.xy_canvas.installEventFilter(self)

        def eventFilter(self, obj, event):
            if obj == self.xy_canvas and isinstance(event, QWheelEvent):
                if not (event.modifiers() & Qt.ShiftModifier):
                    delta = event.angleDelta().y()
                    step = 1 if delta > 0 else -1
                    new_z = max(0, min(self.z_slider.maximum(), self._z_index + step))
                    self.z_slider.setValue(new_z)
                    return True
            return super().eventFilter(obj, event)

        def set_volume(self, volume: np.ndarray):
            self._volume = volume
            nz, ny, nx = volume.shape
            self.z_slider.setMaximum(max(0, nz - 1))
            self.y_slider.setMaximum(max(0, ny - 1))
            self.x_slider.setMaximum(max(0, nx - 1))
            self._z_index = nz // 2
            self._y_index = ny // 2
            self._x_index = nx // 2
            self.z_slider.setValue(self._z_index)
            self.y_slider.setValue(self._y_index)
            self.x_slider.setValue(self._x_index)
            for c in [self.xy_canvas, self.xz_canvas, self.yz_canvas]:
                c.set_auto_contrast(True)
            self._update_all_views()

        def _on_z_changed(self, val):
            self._z_index = val
            self.z_value_label.setText(str(val))
            self._update_xy_view()
            self.z_changed.emit(val)

        def _on_y_changed(self, val):
            self._y_index = val
            self.y_value_label.setText(str(val))
            self._update_xz_view()

        def _on_x_changed(self, val):
            self._x_index = val
            self.x_value_label.setText(str(val))
            self._update_yz_view()

        def _update_all_views(self):
            self._update_xy_view()
            self._update_xz_view()
            self._update_yz_view()

        def _update_xy_view(self):
            if self._volume is not None and 0 <= self._z_index < self._volume.shape[0]:
                self.xy_canvas.set_image(self._volume[self._z_index])
                self.xy_label.setText(f"XY View  (Z = {self._z_index})")

        def _update_xz_view(self):
            if self._volume is not None and 0 <= self._y_index < self._volume.shape[1]:
                self.xz_canvas.set_image(self._volume[:, self._y_index, :])
                self.xz_label.setText(f"XZ View  (Y = {self._y_index})")

        def _update_yz_view(self):
            if self._volume is not None and 0 <= self._x_index < self._volume.shape[2]:
                self.yz_canvas.set_image(self._volume[:, :, self._x_index])
                self.yz_label.setText(f"YZ View  (X = {self._x_index})")

        def set_contrast(self, vmin: float, vmax: float):
            for c in [self.xy_canvas, self.xz_canvas, self.yz_canvas]:
                c.set_contrast(vmin, vmax)
            self._update_all_views()

else:
    class VolumeViewer:
        pass
    class ImageCanvas:
        pass
