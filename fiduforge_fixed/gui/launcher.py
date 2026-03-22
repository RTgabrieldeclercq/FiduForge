"""FiduForge – Main Launcher (v0.2 — Parts 1, 2, 3)"""
from __future__ import annotations
import sys

try:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout,
        QPushButton, QLabel, QFrame,
    )
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False

if HAS_PYSIDE6:
    from .dracula_theme import DRACULA_STYLESHEET
    from .part1_window import SyntheticGeneratorWindow
    from .part2_window import PTVWindow
    from .calibration_window import CalibrationWindow

    class FiduForgeLauncher(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("FiduForge")
            self.setFixedSize(640, 610)
            self._w1 = self._w2 = self._w3 = None
            self._setup_ui()

        def _setup_ui(self):
            cw = QWidget(); self.setCentralWidget(cw)
            lay = QVBoxLayout(cw)
            lay.setAlignment(Qt.AlignCenter)
            lay.setSpacing(14)
            lay.setContentsMargins(40, 26, 40, 26)

            title = QLabel("FiduForge")
            title.setAlignment(Qt.AlignCenter)
            title.setFont(QFont("Segoe UI", 32, QFont.Bold))
            title.setStyleSheet("color: #bd93f9;")
            lay.addWidget(title)

            sub = QLabel("Synthetic Fiducial Marker Generation\n& ML‑based Particle Tracking Velocimetry")
            sub.setAlignment(Qt.AlignCenter)
            sub.setStyleSheet("color: #6272a4; font-size: 13px;")
            lay.addWidget(sub)

            def sep():
                l = QFrame(); l.setFrameShape(QFrame.HLine)
                l.setStyleSheet("background-color: #44475a;"); return l

            # ── Part 1 ──────────────────────────────────────────────────
            lay.addWidget(sep())
            b1 = QPushButton("Part 1 — Synthetic Dataset Generator")
            b1.setMinimumHeight(54)
            b1.setStyleSheet("QPushButton{background:#6272a4;font-size:15px;font-weight:bold;"
                             "border-radius:10px;color:#f8f8f2;}"
                             "QPushButton:hover{background:#bd93f9;}")
            b1.clicked.connect(self._open1); lay.addWidget(b1)
            d1 = QLabel("Generate synthetic confocal bead volumes with physically accurate PSF,\n"
                        "noise & scattering models. Load a Part 3 calibration JSON to\n"
                        "auto-fill all parameters from your real data.")
            d1.setAlignment(Qt.AlignCenter); d1.setStyleSheet("color:#6272a4;font-size:10px;")
            lay.addWidget(d1)

            # ── Part 2 ──────────────────────────────────────────────────
            lay.addWidget(sep())
            b2 = QPushButton("Part 2 — ML Particle Tracking Velocimetry")
            b2.setMinimumHeight(54)
            b2.setStyleSheet("QPushButton{background:#6272a4;font-size:15px;font-weight:bold;"
                             "border-radius:10px;color:#f8f8f2;}"
                             "QPushButton:hover{background:#ff79c6;}")
            b2.clicked.connect(self._open2); lay.addWidget(b2)
            d2 = QLabel("Train ML models for bead detection & tracking\n"
                        "with manual annotation and interactive verification.")
            d2.setAlignment(Qt.AlignCenter); d2.setStyleSheet("color:#6272a4;font-size:10px;")
            lay.addWidget(d2)

            # ── Part 3 ──────────────────────────────────────────────────
            lay.addWidget(sep())
            b3 = QPushButton("Part 3 — PSF & Bead Calibration Studio")
            b3.setMinimumHeight(54)
            b3.setStyleSheet("QPushButton{background:#6272a4;font-size:15px;font-weight:bold;"
                             "border-radius:10px;color:#f8f8f2;}"
                             "QPushButton:hover{background:#50fa7b;color:#1e1e2e;}")
            b3.clicked.connect(self._open3); lay.addWidget(b3)
            d3 = QLabel("Extract PSF σ, depth broadening, bead concentration & signal statistics\n"
                        "from real TIFF stacks. Save calibration JSON → load in Part 1\n"
                        "to generate perfectly matched synthetic training data.")
            d3.setAlignment(Qt.AlignCenter); d3.setStyleSheet("color:#6272a4;font-size:10px;")
            lay.addWidget(d3)

            lay.addStretch()
            ver = QLabel("v0.2.0  •  Nikon Ti‑2 Eclipse  •  AX / NSPARC")
            ver.setAlignment(Qt.AlignCenter); ver.setStyleSheet("color:#44475a;font-size:10px;")
            lay.addWidget(ver)

        def _open1(self):
            if self._w1 is None: self._w1 = SyntheticGeneratorWindow()
            self._w1.show(); self._w1.raise_()

        def _open2(self):
            if self._w2 is None: self._w2 = PTVWindow()
            self._w2.show(); self._w2.raise_()

        def _open3(self):
            if self._w3 is None:
                if self._w1 is None: self._w1 = SyntheticGeneratorWindow()
                self._w3 = CalibrationWindow(part1_window=self._w1)
                self._w3.calibration_ready.connect(self._on_calib_ready)
            self._w3.show(); self._w3.raise_()

        def _on_calib_ready(self, calib):
            if self._w1 is not None:
                self._w1.apply_calibration(calib)

    def main():
        app = QApplication.instance() or QApplication(sys.argv)
        app.setStyleSheet(DRACULA_STYLESHEET)
        launcher = FiduForgeLauncher()
        launcher.show()
        sys.exit(app.exec())

else:
    def main():
        print("ERROR: PySide6 is required.  pip install PySide6")
        sys.exit(1)
