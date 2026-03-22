"""
FiduForge – Part 2: ML‑based PTV GUI (fixed)
==============================================
Fixes:
  • Scroll area prevents stacking/overlapping of buttons
  • TIFF series (folder) loading
  • ND2 loading with TIFF fallback
  • Robust parameter list loading (handles Part 1 JSON)
  • Better widget sizes and spacing
"""

from __future__ import annotations
import numpy as np
from typing import Optional, List

try:
    from PySide6.QtWidgets import (
        QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QTabWidget,
        QGroupBox, QFormLayout, QPushButton, QLabel, QProgressBar,
        QFileDialog, QSplitter, QComboBox, QSpinBox, QDoubleSpinBox,
        QRadioButton, QTextEdit, QStatusBar, QCheckBox,
        QApplication, QMessageBox, QScrollArea, QSizePolicy,
    )
    from PySide6.QtCore import Qt, QThread, Signal
    from PySide6.QtGui import QColor
    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False

if HAS_PYSIDE6:
    from .volume_viewer import VolumeViewer
    from .dracula_theme import DRACULA_STYLESHEET
    from ..ml.ptv_model import (
        BeadTracker, BeadAnnotation, TrainingDataset,
        jaccard_index, localization_rmse,
    )
    from ..core.parameter_list import ParameterList
    from ..utils.file_io import load_tiff_stack, load_tiff_series, load_nd2, load_volume

    class TrainWorker(QThread):
        progress = Signal(float, float)
        finished = Signal()
        error = Signal(str)

        def __init__(self, tracker, epochs, lr, use_simulation=True):
            super().__init__()
            self.tracker = tracker
            self.epochs = epochs
            self.lr = lr
            self.use_simulation = use_simulation

        def run(self):
            try:
                self.tracker.train(
                    epochs=self.epochs, learning_rate=self.lr,
                    use_simulation=self.use_simulation,
                    progress_callback=lambda f, l: self.progress.emit(f, l))
                self.finished.emit()
            except Exception as e:
                self.error.emit(str(e))

    def _scrollable(widget: QWidget) -> QScrollArea:
        """Wrap a widget in a scroll area."""
        sa = QScrollArea()
        sa.setWidget(widget)
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return sa

    class PTVWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("FiduForge – ML Particle Tracking Velocimetry")
            self.setMinimumSize(1400, 900)
            self.tracker = BeadTracker()
            self._volume: Optional[np.ndarray] = None
            self._annotations: List[BeadAnnotation] = []
            self._param_list_name = ""
            self._detected_centroids: List = []
            self._worker = None
            self._setup_ui()

        def _setup_ui(self):
            central = QWidget()
            self.setCentralWidget(central)
            main_layout = QHBoxLayout(central)

            # LEFT: Controls in scroll area
            left_inner = QWidget()
            left_layout = QVBoxLayout(left_inner)
            left_inner.setMinimumWidth(380)

            self.main_tabs = QTabWidget()
            self.main_tabs.addTab(self._build_train_tab(), "Train")
            self.main_tabs.addTab(self._build_track_tab(), "Track")
            left_layout.addWidget(self.main_tabs)

            scroll = _scrollable(left_inner)
            scroll.setMaximumWidth(460)
            scroll.setMinimumWidth(400)
            main_layout.addWidget(scroll)

            # RIGHT: Volume viewer
            self.viewer = VolumeViewer()
            main_layout.addWidget(self.viewer, stretch=1)

            self.viewer.xy_canvas.marker_clicked.connect(self._on_canvas_middle_click)
            self.viewer.z_changed.connect(self._refresh_xy_markers)
            self.statusBar().showMessage("Ready – Load a dataset to begin")

        # ──────────────────────────────────────────────────────────
        # TRAIN TAB
        # ──────────────────────────────────────────────────────────
        def _build_train_tab(self):
            w = QWidget()
            layout = QVBoxLayout(w)
            layout.setSpacing(8)

            # Data loading
            load_grp = QGroupBox("Load Dataset")
            load_layout = QVBoxLayout(load_grp)
            btn_row = QHBoxLayout()
            self.btn_load_tiff = QPushButton("Load TIFF Stack")
            self.btn_load_tiff.clicked.connect(lambda: self._load_data("tiff_stack"))
            btn_row.addWidget(self.btn_load_tiff)
            self.btn_load_folder = QPushButton("Load TIFF Folder")
            self.btn_load_folder.clicked.connect(lambda: self._load_data("tiff_folder"))
            btn_row.addWidget(self.btn_load_folder)
            load_layout.addLayout(btn_row)
            btn_row2 = QHBoxLayout()
            self.btn_load_nd2 = QPushButton("Load ND2 / OME‑TIFF")
            self.btn_load_nd2.clicked.connect(lambda: self._load_data("nd2"))
            btn_row2.addWidget(self.btn_load_nd2)
            load_layout.addLayout(btn_row2)

            param_row = QHBoxLayout()
            self.btn_load_params = QPushButton("Load Params")
            self.btn_load_params.clicked.connect(self._load_param_list)
            param_row.addWidget(self.btn_load_params)
            self.lbl_params = QLabel("None")
            self.lbl_params.setStyleSheet("color: #6272a4;")
            param_row.addWidget(self.lbl_params, stretch=1)
            load_layout.addLayout(param_row)

            self.lbl_data_info = QLabel("No dataset loaded")
            self.lbl_data_info.setStyleSheet("color: #6272a4;")
            self.lbl_data_info.setWordWrap(True)
            load_layout.addWidget(self.lbl_data_info)
            layout.addWidget(load_grp)

            # Training mode
            mode_grp = QGroupBox("Training Mode")
            mode_layout = QVBoxLayout(mode_grp)
            self.rb_user_defined = QRadioButton("User‑Defined Training")
            self.rb_user_defined.setChecked(True)
            mode_layout.addWidget(self.rb_user_defined)
            lbl1 = QLabel("  Middle‑click to mark bead centroids.")
            lbl1.setStyleSheet("color: #6272a4; font-size: 11px;")
            lbl1.setWordWrap(True)
            mode_layout.addWidget(lbl1)
            self.rb_user_verified = QRadioButton("User‑Verified Training")
            mode_layout.addWidget(self.rb_user_verified)
            lbl2 = QLabel("  L‑click=untracked, M‑click=inaccurate, R‑click=false pos.")
            lbl2.setStyleSheet("color: #6272a4; font-size: 11px;")
            lbl2.setWordWrap(True)
            mode_layout.addWidget(lbl2)
            layout.addWidget(mode_grp)

            # Annotations
            annot_grp = QGroupBox("Annotations")
            annot_layout = QHBoxLayout(annot_grp)
            self.lbl_annot_count = QLabel("0")
            annot_layout.addWidget(QLabel("Count:"))
            annot_layout.addWidget(self.lbl_annot_count)
            annot_layout.addStretch()
            self.btn_clear_annots = QPushButton("Clear")
            self.btn_clear_annots.clicked.connect(self._clear_annotations)
            annot_layout.addWidget(self.btn_clear_annots)
            self.btn_finish = QPushButton("✓ Finish")
            self.btn_finish.setProperty("accent", True)
            self.btn_finish.clicked.connect(self._finish_annotations)
            annot_layout.addWidget(self.btn_finish)
            layout.addWidget(annot_grp)

            # ML Training
            train_grp = QGroupBox("ML Training (DeepSTORM3D)")
            train_form = QFormLayout(train_grp)
            self.sp_epochs = QSpinBox(); self.sp_epochs.setRange(1, 1000); self.sp_epochs.setValue(50)
            train_form.addRow("Epochs:", self.sp_epochs)
            self.sp_lr = QDoubleSpinBox(); self.sp_lr.setRange(1e-6, 0.1); self.sp_lr.setValue(1e-3)
            self.sp_lr.setDecimals(6); self.sp_lr.setSingleStep(1e-4)
            train_form.addRow("Learning Rate:", self.sp_lr)
            self.sp_base_filters = QSpinBox(); self.sp_base_filters.setRange(8, 128); self.sp_base_filters.setValue(32)
            train_form.addRow("Base Filters:", self.sp_base_filters)
            self.sp_upsample = QSpinBox(); self.sp_upsample.setRange(1, 4); self.sp_upsample.setValue(2)
            train_form.addRow("Upsample Factor:", self.sp_upsample)

            btn_train_row = QHBoxLayout()
            self.btn_train = QPushButton("🧠 Train (annotations)")
            self.btn_train.clicked.connect(self._on_train)
            self.btn_train.setEnabled(False)
            btn_train_row.addWidget(self.btn_train)
            self.btn_train_sim = QPushButton("⚡ Train (simulations)")
            self.btn_train_sim.setProperty("accent", True)
            self.btn_train_sim.clicked.connect(self._on_train_simulation)
            btn_train_row.addWidget(self.btn_train_sim)
            train_form.addRow(btn_train_row)

            self.progress_bar = QProgressBar(); self.progress_bar.setRange(0, 100)
            train_form.addRow(self.progress_bar)
            self.lbl_loss = QLabel("Loss: –")
            train_form.addRow(self.lbl_loss)
            layout.addWidget(train_grp)

            # Model I/O
            model_grp = QGroupBox("Model I/O")
            model_layout = QHBoxLayout(model_grp)
            self.btn_export_model = QPushButton("Export")
            self.btn_export_model.clicked.connect(self._export_model)
            model_layout.addWidget(self.btn_export_model)
            self.btn_import_model = QPushButton("Import")
            self.btn_import_model.clicked.connect(self._import_model)
            model_layout.addWidget(self.btn_import_model)
            layout.addWidget(model_grp)

            layout.addStretch()
            return w

        # ──────────────────────────────────────────────────────────
        # TRACK TAB
        # ──────────────────────────────────────────────────────────
        def _build_track_tab(self):
            w = QWidget()
            layout = QVBoxLayout(w)
            layout.setSpacing(8)

            grp = QGroupBox("Detection")
            form = QFormLayout(grp)
            self.cb_detect_method = QComboBox()
            self.cb_detect_method.addItems(["ML (trained model)", "Classical (local maxima)"])
            form.addRow("Method:", self.cb_detect_method)
            self.sp_threshold = QDoubleSpinBox()
            self.sp_threshold.setRange(0.0, 1.0); self.sp_threshold.setValue(0.5); self.sp_threshold.setDecimals(2)
            form.addRow("Threshold:", self.sp_threshold)
            self.sp_min_dist = QSpinBox(); self.sp_min_dist.setRange(1, 20); self.sp_min_dist.setValue(3)
            form.addRow("Min Dist (px):", self.sp_min_dist)
            self.btn_detect = QPushButton("🔍  Detect Beads")
            self.btn_detect.clicked.connect(self._on_detect)
            form.addRow(self.btn_detect)
            self.lbl_detect_count = QLabel("Detected: –")
            form.addRow(self.lbl_detect_count)
            layout.addWidget(grp)

            eval_grp = QGroupBox("Evaluation (DeepSTORM3D)")
            eval_form = QFormLayout(eval_grp)
            self.lbl_jaccard = QLabel("Jaccard: –")
            self.lbl_jaccard.setStyleSheet("color: #50fa7b; font-weight: bold;")
            eval_form.addRow(self.lbl_jaccard)
            self.lbl_precision = QLabel("Precision: –")
            eval_form.addRow(self.lbl_precision)
            self.lbl_recall = QLabel("Recall: –")
            eval_form.addRow(self.lbl_recall)
            self.lbl_lat_rmse = QLabel("Lat. RMSE: –")
            eval_form.addRow(self.lbl_lat_rmse)
            self.lbl_ax_rmse = QLabel("Ax. RMSE: –")
            eval_form.addRow(self.lbl_ax_rmse)
            self.btn_evaluate = QPushButton("📊  Evaluate vs Synthetic GT")
            self.btn_evaluate.clicked.connect(self._on_evaluate)
            eval_form.addRow(self.btn_evaluate)
            layout.addWidget(eval_grp)

            log_grp = QGroupBox("Log")
            log_layout = QVBoxLayout(log_grp)
            self.log_text = QTextEdit()
            self.log_text.setReadOnly(True)
            self.log_text.setMaximumHeight(180)
            log_layout.addWidget(self.log_text)
            layout.addWidget(log_grp)

            layout.addStretch()
            return w

        # ──────────────────────────────────────────────────────────
        # Data loading (FIXED: TIFF folder + ND2 + fallback)
        # ──────────────────────────────────────────────────────────
        def _load_data(self, fmt: str):
            try:
                if fmt == "tiff_stack":
                    path, _ = QFileDialog.getOpenFileName(
                        self, "Load TIFF Stack", "",
                        "TIFF (*.tif *.tiff *.ome.tif)")
                    if path:
                        self._volume = load_tiff_stack(path)

                elif fmt == "tiff_folder":
                    folder = QFileDialog.getExistingDirectory(
                        self, "Select TIFF Series Folder")
                    if folder:
                        self._volume = load_tiff_series(folder)

                elif fmt == "nd2":
                    path, _ = QFileDialog.getOpenFileName(
                        self, "Load ND2 / OME‑TIFF", "",
                        "ND2 (*.nd2);;OME‑TIFF (*.ome.tif);;TIFF (*.tif *.tiff);;All (*)")
                    if path:
                        self._volume = load_volume(path)

            except Exception as e:
                QMessageBox.warning(self, "Load Error", str(e))
                return

            if self._volume is not None:
                if self._volume.ndim > 3:
                    self._volume = self._volume[0]
                self.viewer.set_volume(self._volume)
                self.lbl_data_info.setText(
                    f"Shape: {self._volume.shape}  |  "
                    f"dtype: {self._volume.dtype}  |  "
                    f"range: [{self._volume.min()}, {self._volume.max()}]")
                self.statusBar().showMessage("Dataset loaded")

        def _load_param_list(self):
            path, _ = QFileDialog.getOpenFileName(
                self, "Load Parameter List", "", "JSON (*.json)")
            if not path:
                return
            try:
                pl = ParameterList.load(path)
                self._param_list_name = pl.name
                self.lbl_params.setText(pl.name)
                self.statusBar().showMessage(f"Parameters: {pl.name}")
            except Exception as e:
                QMessageBox.warning(self, "Load Error",
                    f"Could not load parameter file:\n{e}")

        # ──────────────────────────────────────────────────────────
        # Marker refresh – called on every Z change and after detect/annotate
        # ──────────────────────────────────────────────────────────
        def _bead_half_arm(self) -> float:
            """Half-arm length in data pixels ≈ bead radius (min-dist setting)."""
            return max(2.0, float(self.sp_min_dist.value()))

        def _refresh_xy_markers(self, z: int | None = None):
            """Re-filter all stored centroids/annotations to the current Z slice."""
            if z is None:
                z = self.viewer._z_index
            arm = self._bead_half_arm()
            markers = []
            # Annotation markers (green) – only on exact Z they were placed
            for a in self._annotations:
                if abs(a.z - z) < 1:
                    markers.append((a.x, a.y, QColor(80, 250, 123), arm))
            # Detection markers (pink) – only on the Z slice they were found in
            for cx, cy, cz in self._detected_centroids:
                if abs(cz - z) < 1:
                    markers.append((cx, cy, QColor(255, 121, 198), arm))
            self.viewer.xy_canvas.set_markers(markers)

        # ──────────────────────────────────────────────────────────
        # Annotations
        # ──────────────────────────────────────────────────────────
        def _on_canvas_middle_click(self, x, y):
            z = self.viewer._z_index
            ann = BeadAnnotation(x=x, y=y, z=float(z), status="confirmed")
            self._annotations.append(ann)
            self.lbl_annot_count.setText(str(len(self._annotations)))
            self._refresh_xy_markers(z)

        def _clear_annotations(self):
            self._annotations.clear()
            self.lbl_annot_count.setText("0")
            self.viewer.xy_canvas.clear_markers()

        def _finish_annotations(self):
            if self._volume is None or len(self._annotations) == 0:
                QMessageBox.warning(self, "Warning", "No data or annotations.")
                return
            self.tracker.training_data.add_sample(
                self._volume, self._annotations.copy())
            n = len(self.tracker.training_data)
            self.btn_train.setEnabled(True)
            self.statusBar().showMessage(
                f"Added {len(self._annotations)} annotations. Total samples: {n}")
            self._annotations.clear()
            self.lbl_annot_count.setText("0 (submitted)")

        # ──────────────────────────────────────────────────────────
        # Training
        # ──────────────────────────────────────────────────────────
        def _on_train(self):
            self.tracker = BeadTracker(
                upsampling_factor=self.sp_upsample.value(),
                base_filters=self.sp_base_filters.value())
            self.btn_train.setEnabled(False)
            self.progress_bar.setValue(0)
            self._worker = TrainWorker(self.tracker, self.sp_epochs.value(),
                                       self.sp_lr.value(), use_simulation=False)
            self._worker.progress.connect(self._on_train_progress)
            self._worker.finished.connect(self._on_train_done)
            self._worker.error.connect(self._on_train_error)
            self._worker.start()

        def _on_train_simulation(self):
            self.tracker = BeadTracker(
                upsampling_factor=self.sp_upsample.value(),
                base_filters=self.sp_base_filters.value())
            self.btn_train_sim.setEnabled(False)
            self.progress_bar.setValue(0)
            self.statusBar().showMessage("Training on simulations (DeepSTORM3D)...")
            self._worker = TrainWorker(self.tracker, self.sp_epochs.value(),
                                       self.sp_lr.value(), use_simulation=True)
            self._worker.progress.connect(self._on_train_progress)
            self._worker.finished.connect(self._on_sim_train_done)
            self._worker.error.connect(self._on_train_error)
            self._worker.start()

        def _on_train_progress(self, frac, loss):
            self.progress_bar.setValue(int(frac * 100))
            self.lbl_loss.setText(f"Loss: {loss:.6f}")

        def _on_train_done(self):
            self.btn_train.setEnabled(True)
            self.statusBar().showMessage("Training complete!")
            self.log_text.append("✓ Annotation-based training completed")

        def _on_sim_train_done(self):
            self.btn_train_sim.setEnabled(True)
            self.statusBar().showMessage("Simulation training complete!")
            self.log_text.append("✓ DeepSTORM3D simulation training completed")

        def _on_train_error(self, msg):
            self.btn_train.setEnabled(True)
            self.btn_train_sim.setEnabled(True)
            self.statusBar().showMessage(f"Error: {msg}")
            self.log_text.append(f"✗ {msg}")
            QMessageBox.critical(self, "Training Error", msg)

        # ──────────────────────────────────────────────────────────
        # Detection
        # ──────────────────────────────────────────────────────────
        def _on_detect(self):
            if self._volume is None:
                QMessageBox.warning(self, "Warning", "Load a dataset first.")
                return
            method = self.cb_detect_method.currentText()
            if "ML" in method:
                centroids = self.tracker.detect_ml(
                    self._volume, threshold=self.sp_threshold.value())
            else:
                # Map slider [0, 1] → percentile [90, 100] for classical detection
                # Default 0.5 → 95th percentile (sensible for bead detection)
                pct = 90.0 + self.sp_threshold.value() * 10.0
                centroids = BeadTracker.detect_classical(
                    self._volume,
                    threshold_percentile=pct,
                    min_distance_px=self.sp_min_dist.value())

            self._detected_centroids = centroids
            self.lbl_detect_count.setText(f"Detected: {len(centroids)}")
            self.log_text.append(f"Detected {len(centroids)} beads ({method})")
            self._refresh_xy_markers()
            self.statusBar().showMessage(f"Detected {len(centroids)} beads")

        def _on_evaluate(self):
            if self._volume is None:
                QMessageBox.warning(self, "Warning", "Load a dataset first.")
                return
            tracker = self.tracker
            # Extract last 3 dimensions as (D, H, W) regardless of ndim
            if self._volume.ndim >= 3:
                shape = self._volume.shape[-3:]
            else:
                shape = (32, 64, 64)
            vols, _, _, gt_pos = tracker.generate_training_batch(
                batch_size=1, volume_shape=shape, n_beads_range=(10, 20))
            test_vol = (vols[0, 0] * 65535).astype(np.uint16)
            self.viewer.set_volume(test_vol)
            metrics = tracker.detect_and_evaluate(
                test_vol, gt_pos[0],
                threshold=self.sp_threshold.value(),
                match_threshold_px=self.sp_min_dist.value())
            self.lbl_jaccard.setText(f"Jaccard: {metrics['jaccard']:.3f}")
            self.lbl_precision.setText(f"Precision: {metrics['precision']:.3f}")
            self.lbl_recall.setText(f"Recall: {metrics['recall']:.3f}")
            self.lbl_lat_rmse.setText(f"Lat. RMSE: {metrics['lateral_rmse']:.2f} px")
            self.lbl_ax_rmse.setText(f"Ax. RMSE: {metrics['axial_rmse']:.2f} px")
            self.log_text.append(
                f"Eval: J={metrics['jaccard']:.3f} "
                f"TP={metrics['n_true_positive']} "
                f"FP={metrics['n_false_positive']} "
                f"FN={metrics['n_false_negative']}")

        # ──────────────────────────────────────────────────────────
        # Model I/O
        # ──────────────────────────────────────────────────────────
        def _export_model(self):
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Model", "fiduforge_ptv_model.pt", "PyTorch (*.pt)")
            if path:
                try:
                    self.tracker.save_model(path)
                    self.statusBar().showMessage(f"Model saved to {path}")
                except Exception as e:
                    QMessageBox.critical(self, "Export Error", str(e))

        def _import_model(self):
            path, _ = QFileDialog.getOpenFileName(
                self, "Import Model", "", "PyTorch (*.pt)")
            if path:
                try:
                    self.tracker.load_model(path)
                    self.statusBar().showMessage("Model loaded")
                    self.log_text.append(f"Model loaded from {path}")
                except Exception as e:
                    QMessageBox.critical(self, "Import Error", str(e))
