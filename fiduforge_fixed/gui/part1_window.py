"""
FiduForge – Part 1: Synthetic Dataset Generation GUI (fixed)
==============================================================
Fixes:
  • Z slices auto‑determined by gel_thickness / z_step (dynamic)
  • ND2 export uses OME‑TIFF (readable by Fiji, NIS‑Elements)
  • Bead visibility via auto‑contrast viewer
  • Spin box arrows visible in Dracula theme
"""

from __future__ import annotations
import sys
import os
import numpy as np
from typing import Optional

try:
    from PySide6.QtWidgets import (
        QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QTabWidget,
        QGroupBox, QFormLayout, QDoubleSpinBox, QSpinBox, QComboBox,
        QPushButton, QLabel, QProgressBar, QSlider, QLineEdit,
        QFileDialog, QSplitter, QCheckBox, QStatusBar, QApplication,
        QMessageBox, QScrollArea,
    )
    from PySide6.QtCore import Qt, QThread, Signal
    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False

if HAS_PYSIDE6:
    from .volume_viewer import VolumeViewer
    from .dracula_theme import DRACULA_STYLESHEET
    from ..core.psf_engine import MicroscopeConfig, ImagingConfig, GelConfig
    from ..core.volume_generator import SyntheticVolumeGenerator, PostProcessor
    from ..core.parameter_list import ParameterList
    from ..utils.file_io import save_tiff_stack, save_tiff_series, save_as_ome_tiff

    class GeneratorWorker(QThread):
        progress = Signal(float)
        finished = Signal(object, object)
        error = Signal(str)

        def __init__(self, generator, **kwargs):
            super().__init__()
            self.generator = generator
            self.kwargs = kwargs

        def run(self):
            try:
                volume, bead_field = self.generator.generate(
                    progress_callback=lambda f: self.progress.emit(f),
                    **self.kwargs)
                self.finished.emit(volume, bead_field)
            except Exception as e:
                self.error.emit(str(e))

    def _make_double_spin(vmin, vmax, default, step=0.01, decimals=3, suffix=""):
        sb = QDoubleSpinBox()
        sb.setRange(vmin, vmax)
        sb.setValue(default)
        sb.setSingleStep(step)
        sb.setDecimals(decimals)
        if suffix:
            sb.setSuffix(f"  {suffix}")
        return sb

    def _make_int_spin(vmin, vmax, default, suffix=""):
        sb = QSpinBox()
        sb.setRange(vmin, vmax)
        sb.setValue(default)
        if suffix:
            sb.setSuffix(f"  {suffix}")
        return sb

    class SyntheticGeneratorWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("FiduForge – Synthetic Dataset Generator")
            self.setMinimumSize(1400, 900)
            self._volume = None
            self._bead_field = None
            self._worker = None
            self._active_calibration = None
            self._setup_ui()

        def _setup_ui(self):
            central = QWidget()
            self.setCentralWidget(central)
            main_layout = QHBoxLayout(central)

            _BTH = 30
            _PBH = 38

            # LEFT: Parameter panel (inside QScrollArea)
            left_panel = QWidget()
            left_layout = QVBoxLayout(left_panel)
            left_layout.setSpacing(6)
            left_layout.setContentsMargins(4,4,4,4)

            self.tabs = QTabWidget()
            self.tabs.addTab(self._build_microscope_tab(), "Microscope")
            self.tabs.addTab(self._build_imaging_tab(), "Imaging")
            self.tabs.addTab(self._build_gel_tab(), "TFM Gel")
            self.tabs.addTab(self._build_post_tab(), "Post‑Analysis")
            left_layout.addWidget(self.tabs)

            # Z info label (auto‑computed)
            self.lbl_z_info = QLabel("")
            self.lbl_z_info.setStyleSheet("color: #50fa7b; font-size: 12px;")
            left_layout.addWidget(self.lbl_z_info)
            self._update_z_info()

            # Parameter list I/O
            param_group = QGroupBox("Parameter List")
            param_layout = QFormLayout(param_group)
            self.param_name_edit = QLineEdit("default_config")
            param_layout.addRow("Name:", self.param_name_edit)
            # Save / Load on one row – equal stretch, no fixed widths
            btn_row = QHBoxLayout(); btn_row.setSpacing(6)
            self.btn_save_params = QPushButton("Save")
            self.btn_save_params.setMinimumHeight(_BTH)
            self.btn_save_params.clicked.connect(self._save_params)
            btn_row.addWidget(self.btn_save_params)
            self.btn_load_params = QPushButton("Load Params")
            self.btn_load_params.setMinimumHeight(_BTH)
            self.btn_load_params.clicked.connect(self._load_params)
            btn_row.addWidget(self.btn_load_params)
            param_layout.addRow(btn_row)
            self.btn_load_calib = QPushButton("📥  Load Calibration JSON")
            self.btn_load_calib.setMinimumHeight(_BTH)
            self.btn_load_calib.setToolTip(
                "Load a PSF calibration file generated by the\n"
                "Calibration tab and apply all measured parameters.")
            self.btn_load_calib.setStyleSheet(
                "background-color: #6272a4; font-weight: bold;")
            self.btn_load_calib.clicked.connect(self._load_calibration)
            param_layout.addRow(self.btn_load_calib)
            self.lbl_calib_loaded = QLabel("")
            self.lbl_calib_loaded.setStyleSheet("color: #50fa7b; font-size: 10px;")
            param_layout.addRow(self.lbl_calib_loaded)
            left_layout.addWidget(param_group)

            # Generate button
            self.btn_generate = QPushButton("⚡  Generate Synthetic Dataset")
            self.btn_generate.setProperty("accent", True)
            self.btn_generate.setMinimumHeight(_PBH)
            self.btn_generate.clicked.connect(self._on_generate)
            left_layout.addWidget(self.btn_generate)

            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            left_layout.addWidget(self.progress_bar)

            # Export button
            self.btn_export = QPushButton("💾  Export Dataset")
            self.btn_export.setMinimumHeight(_BTH)
            self.btn_export.clicked.connect(self._on_export)
            self.btn_export.setEnabled(False)
            left_layout.addWidget(self.btn_export)

            _scroll1 = QScrollArea()
            _scroll1.setWidget(left_panel)
            _scroll1.setWidgetResizable(True)
            _scroll1.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            _scroll1.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            _scroll1.setFixedWidth(450)
            main_layout.addWidget(_scroll1)

            # RIGHT: Volume viewer
            self.viewer = VolumeViewer()
            main_layout.addWidget(self.viewer, stretch=1)

            self.statusBar().showMessage("Ready")

        # ---- Tab builders ----
        def _build_microscope_tab(self):
            w = QWidget()
            layout = QVBoxLayout(w)
            grp = QGroupBox("Objective & Optics")
            form = QFormLayout(grp)
            self.sp_mag = _make_double_spin(1, 150, 60, 1, 0, "×")
            form.addRow("Magnification:", self.sp_mag)
            self.sp_na = _make_double_spin(0.1, 1.7, 1.42, 0.01, 2)
            form.addRow("Numerical Aperture:", self.sp_na)
            self.sp_n_immersion = _make_double_spin(1.0, 2.0, 1.515, 0.001, 3)
            form.addRow("n (immersion):", self.sp_n_immersion)
            self.sp_n_gel = _make_double_spin(1.0, 2.0, 1.34, 0.001, 3)
            form.addRow("n (gel):", self.sp_n_gel)
            self.sp_n_medium = _make_double_spin(1.0, 2.0, 1.337, 0.001, 3)
            form.addRow("n (medium):", self.sp_n_medium)
            self.sp_ex_wl = _make_double_spin(0.3, 1.0, 0.488, 0.001, 3, "µm")
            form.addRow("Excitation λ:", self.sp_ex_wl)
            self.sp_em_wl = _make_double_spin(0.3, 1.2, 0.525, 0.001, 3, "µm")
            form.addRow("Emission λ:", self.sp_em_wl)
            self.sp_pinhole = _make_double_spin(0.1, 5.0, 1.0, 0.1, 1, "AU")
            form.addRow("Pinhole:", self.sp_pinhole)
            self.cb_detector = QComboBox()
            self.cb_detector.addItems(["standard", "nsparc"])
            form.addRow("Detector:", self.cb_detector)
            layout.addWidget(grp)
            layout.addStretch()
            return w

        def _build_imaging_tab(self):
            w = QWidget()
            layout = QVBoxLayout(w)
            grp = QGroupBox("Acquisition Parameters")
            form = QFormLayout(grp)
            self.sp_px_count = _make_int_spin(64, 2048, 512)
            self.sp_px_count.valueChanged.connect(self._update_z_info)
            form.addRow("Pixel Count (XY):", self.sp_px_count)
            self.sp_px_size = _make_double_spin(0.01, 1.0, 0.1, 0.01, 3, "µm")
            self.sp_px_size.valueChanged.connect(self._update_z_info)
            form.addRow("Pixel Size:", self.sp_px_size)
            self.sp_z_step = _make_double_spin(0.05, 5.0, 0.3, 0.05, 2, "µm")
            self.sp_z_step.valueChanged.connect(self._update_z_info)
            form.addRow("Z‑Step:", self.sp_z_step)
            self.cb_scan_mode = QComboBox()
            self.cb_scan_mode.addItems(["galvano", "resonance"])
            form.addRow("Scan Mode:", self.cb_scan_mode)
            self.sp_dwell = _make_double_spin(0.1, 100.0, 2.0, 0.1, 1, "µs")
            form.addRow("Dwell Time:", self.sp_dwell)
            self.sp_line_avg = _make_int_spin(1, 32, 1)
            form.addRow("Line Average:", self.sp_line_avg)
            self.cb_bit_depth = QComboBox()
            self.cb_bit_depth.addItems(["16", "12"])
            form.addRow("Bit Depth:", self.cb_bit_depth)
            layout.addWidget(grp)

            noise_grp = QGroupBox("Signal & Noise Model")
            noise_form = QFormLayout(noise_grp)
            self.sp_photon_gain = _make_double_spin(100, 65000, 5000, 100, 0, "ADU")
            self.sp_photon_gain.setToolTip(
                "Peak signal at the bead centre (z=0, no attenuation).\n"
                "Deeper beads are dimmer due to Beer‑Lambert scattering.\n"
                "Typical range: 3 000–10 000 for clearly visible beads.")
            self.sp_photon_gain.valueChanged.connect(self._update_z_info)
            noise_form.addRow("Peak Signal:", self.sp_photon_gain)
            self.sp_background = _make_double_spin(0, 5000, 200, 10, 0, "ADU")
            self.sp_background.valueChanged.connect(self._update_z_info)
            noise_form.addRow("Background:", self.sp_background)
            self.sp_read_noise = _make_double_spin(0, 200, 10.0, 1.0, 1, "ADU")
            self.sp_read_noise.valueChanged.connect(self._update_z_info)
            noise_form.addRow("Read Noise σ:", self.sp_read_noise)
            self.lbl_snr = QLabel("SNR: –")
            self.lbl_snr.setStyleSheet("color: #8be9fd; font-size: 11px;")
            noise_form.addRow(self.lbl_snr)
            layout.addWidget(noise_grp)
            layout.addStretch()
            return w

        def _build_gel_tab(self):
            w = QWidget()
            layout = QVBoxLayout(w)
            grp = QGroupBox("Gel & Bead Parameters")
            form = QFormLayout(grp)
            self.sp_gel_thick = _make_double_spin(10, 500, 80, 5, 0, "µm")
            self.sp_gel_thick.valueChanged.connect(self._update_z_info)
            form.addRow("Gel Thickness:", self.sp_gel_thick)
            self.sp_bead_diam = _make_double_spin(0.05, 2.0, 0.2, 0.01, 2, "µm")
            self.sp_bead_diam.valueChanged.connect(self._update_z_info)
            form.addRow("Bead Diameter:", self.sp_bead_diam)
            self.sp_bead_conc = _make_double_spin(0.0001, 0.1, 0.0005, 0.0001, 4)
            self.sp_bead_conc.valueChanged.connect(self._update_z_info)
            form.addRow("Volume Fraction:", self.sp_bead_conc)
            self.sp_cluster_frac = _make_double_spin(0.0, 0.3, 0.05, 0.01, 2)
            form.addRow("Cluster Fraction:", self.sp_cluster_frac)
            self.sp_scatter = _make_double_spin(0.0, 5.0, 0.5, 0.1, 2, "µm⁻¹")
            form.addRow("Scattering Coeff:", self.sp_scatter)
            layout.addWidget(grp)

            cap_grp = QGroupBox("Bead Generation Cap")
            cap_form = QFormLayout(cap_grp)
            self.sp_bead_cap = _make_int_spin(100, 500_000, 50_000)
            self.sp_bead_cap.setToolTip(
                "Hard cap on total beads placed in the volume.\n"
                "Raise for very dense gels; lower for faster generation.\n"
                "Warning shown in orange when estimated count exceeds this.")
            self.sp_bead_cap.valueChanged.connect(self._update_z_info)
            cap_form.addRow("Max beads:", self.sp_bead_cap)
            layout.addWidget(cap_grp)
            layout.addStretch()
            return w

        def _build_post_tab(self):
            w = QWidget()
            layout = QVBoxLayout(w)
            grp = QGroupBox("Post‑Processing Pipeline")
            form = QFormLayout(grp)
            self.chk_denoise = QCheckBox("Denoise")
            self.cb_denoise_method = QComboBox()
            self.cb_denoise_method.addItems(["gaussian", "median"])
            self.sp_denoise_sigma = _make_double_spin(0.1, 10, 1.0, 0.1, 1)
            form.addRow(self.chk_denoise, self.cb_denoise_method)
            form.addRow("  Sigma / Size:", self.sp_denoise_sigma)
            self.chk_normalize = QCheckBox("Normalize")
            form.addRow(self.chk_normalize)
            self.chk_bg_sub = QCheckBox("Background Subtraction")
            self.cb_bg_method = QComboBox()
            self.cb_bg_method.addItems(["rolling_ball", "median", "mean"])
            self.sp_bg_radius = _make_int_spin(5, 200, 50)
            form.addRow(self.chk_bg_sub, self.cb_bg_method)
            form.addRow("  Radius:", self.sp_bg_radius)
            self.chk_deconv = QCheckBox("Deconvolve (Richardson‑Lucy)")
            self.sp_deconv_iter = _make_int_spin(1, 100, 10)
            form.addRow(self.chk_deconv)
            form.addRow("  Iterations:", self.sp_deconv_iter)
            self.chk_threshold = QCheckBox("Threshold")
            self.cb_thresh_method = QComboBox()
            self.cb_thresh_method.addItems(["otsu", "manual"])
            form.addRow(self.chk_threshold, self.cb_thresh_method)
            layout.addWidget(grp)
            self.btn_apply_post = QPushButton("Apply Post‑Processing")
            self.btn_apply_post.clicked.connect(self._apply_post_processing)
            self.btn_apply_post.setEnabled(False)
            layout.addWidget(self.btn_apply_post)
            layout.addStretch()
            return w

        # ---- Dynamic Z / bead‑count / SNR info ----
        def _update_z_info(self, _=None):
            from ..core.bead_engine import estimate_bead_count
            from ..core.volume_generator import SyntheticVolumeGenerator
            from ..core.psf_engine import MicroscopeConfig, ImagingConfig, GelConfig

            gel_um = self.sp_gel_thick.value()
            zstep = self.sp_z_step.value()
            n_z = max(1, int(np.ceil(gel_um / zstep)))

            fov_xy = self.sp_px_count.value() * self.sp_px_size.value()
            n_beads = estimate_bead_count(
                fov_xy, fov_xy, gel_um,
                self.sp_bead_diam.value(),
                self.sp_bead_conc.value(),
            )
            cap = self.sp_bead_cap.value() if hasattr(self, 'sp_bead_cap') else 50_000
            capped = min(n_beads, cap)
            warn = n_beads > cap

            # Compute expected SNR using the generator helper
            try:
                micro = MicroscopeConfig(NA=self.sp_na.value(),
                                         excitation_wavelength_um=self.sp_ex_wl.value(),
                                         emission_wavelength_um=self.sp_em_wl.value(),
                                         n_immersion=self.sp_n_immersion.value(),
                                         detector_mode=self.cb_detector.currentText())
                imaging = ImagingConfig(pixel_size_um=self.sp_px_size.value(),
                                        z_step_um=zstep)
                gel = GelConfig(gel_thickness_um=gel_um)
                gen = SyntheticVolumeGenerator(micro, imaging, gel)
                snr = gen.expected_snr(self.sp_photon_gain.value(),
                                       self.sp_background.value(),
                                       self.sp_read_noise.value())
                snr_str = f"  |  SNR ≈ {snr:.1f}"
                if snr < 3:
                    snr_color = "#ff5555"
                elif snr < 8:
                    snr_color = "#ffb86c"
                else:
                    snr_color = "#50fa7b"
            except Exception:
                snr_str = ""
                snr_color = "#50fa7b"

            lines = [
                f"Z slices: {n_z}  (gel {gel_um:.0f} µm ÷ step {zstep:.2f} µm)",
                f"Est. beads: {capped:,}" + (f"  ⚠ capped from {n_beads:,}" if warn else ""),
            ]
            self.lbl_z_info.setText("\n".join(lines))
            if warn:
                self.lbl_z_info.setStyleSheet("color: #ffb86c; font-size: 12px;")
            else:
                self.lbl_z_info.setStyleSheet("color: #50fa7b; font-size: 12px;")

            # Update SNR label if it exists
            if hasattr(self, 'lbl_snr') and snr_str:
                self.lbl_snr.setText(f"SNR ≈ {snr:.1f}{' ⚠ low' if snr < 3 else ''}")
                self.lbl_snr.setStyleSheet(f"color: {snr_color}; font-size: 11px;")

        # ---- Config extraction ----
        def _get_configs(self):
            micro = MicroscopeConfig(
                objective_mag=self.sp_mag.value(),
                NA=self.sp_na.value(),
                n_immersion=self.sp_n_immersion.value(),
                n_gel=self.sp_n_gel.value(),
                n_medium=self.sp_n_medium.value(),
                excitation_wavelength_um=self.sp_ex_wl.value(),
                emission_wavelength_um=self.sp_em_wl.value(),
                pinhole_AU=self.sp_pinhole.value(),
                detector_mode=self.cb_detector.currentText(),
            )
            imaging = ImagingConfig(
                pixel_count_xy=self.sp_px_count.value(),
                pixel_size_um=self.sp_px_size.value(),
                z_step_um=self.sp_z_step.value(),
                n_z_slices=0,  # ignored — auto from gel thickness
                scan_mode=self.cb_scan_mode.currentText(),
                dwell_time_us=self.sp_dwell.value(),
                line_average=self.sp_line_avg.value(),
                bit_depth=int(self.cb_bit_depth.currentText()),
            )
            gel = GelConfig(
                gel_thickness_um=self.sp_gel_thick.value(),
                bead_diameter_um=self.sp_bead_diam.value(),
                bead_concentration=self.sp_bead_conc.value(),
                cluster_fraction=self.sp_cluster_frac.value(),
                scattering_coeff=self.sp_scatter.value(),
            )
            return micro, imaging, gel

        def _on_generate(self):
            micro, imaging, gel = self._get_configs()
            generator = SyntheticVolumeGenerator(micro, imaging, gel)
            # Inject measured calibration if loaded
            if self._active_calibration is not None:
                generator._measured_calibration = self._active_calibration

            self.btn_generate.setEnabled(False)
            n_z = generator.n_z_slices
            snr = generator.expected_snr(
                self.sp_photon_gain.value(),
                self.sp_background.value(),
                self.sp_read_noise.value())
            calib_str = " [calibrated]" if self._active_calibration else ""
            self.statusBar().showMessage(
                f"Generating {n_z} Z‑slices{calib_str} … "
                f"Peak={self.sp_photon_gain.value():.0f} ADU  SNR≈{snr:.1f}")
            self.progress_bar.setValue(0)

            self._worker = GeneratorWorker(
                generator,
                peak_signal_adu=self.sp_photon_gain.value(),
                background_level=self.sp_background.value(),
                read_noise_std=self.sp_read_noise.value(),
                bead_cap=self.sp_bead_cap.value(),
            )
            self._worker.progress.connect(lambda f: self.progress_bar.setValue(int(f * 100)))
            self._worker.finished.connect(self._on_generation_done)
            self._worker.error.connect(self._on_generation_error)
            self._worker.start()

        def _on_generation_done(self, volume, bead_data):
            self._volume = volume
            self._bead_field = bead_data
            self.viewer.set_volume(volume)
            self.btn_generate.setEnabled(True)
            self.btn_export.setEnabled(True)
            self.btn_apply_post.setEnabled(True)
            n = bead_data.n_total if hasattr(bead_data, 'n_total') else '?'
            peak_range = ""
            if hasattr(bead_data, 'peak_adu'):
                peak_range = (f"  Peak ADU [{bead_data.peak_adu.min():.0f}–"
                              f"{bead_data.peak_adu.max():.0f}]")
            self.statusBar().showMessage(
                f"Generated: {volume.shape} (Z×Y×X)  |  "
                f"{n} beads{peak_range}  |  "
                f"img range [{volume.min()}, {volume.max()}]"
            )

        def _on_generation_error(self, msg):
            self.btn_generate.setEnabled(True)
            self.statusBar().showMessage(f"Error: {msg}")
            QMessageBox.critical(self, "Generation Error", msg)

        # ---- Post‑processing ----
        def _apply_post_processing(self):
            if self._volume is None:
                return
            vol = self._volume.copy()
            pp = PostProcessor()
            if self.chk_denoise.isChecked():
                method = self.cb_denoise_method.currentText()
                if method == "gaussian":
                    vol = pp.denoise(vol, "gaussian", sigma=self.sp_denoise_sigma.value())
                else:
                    vol = pp.denoise(vol, "median", size=int(self.sp_denoise_sigma.value()))
            if self.chk_normalize.isChecked():
                vol = pp.normalize(vol)
            if self.chk_bg_sub.isChecked():
                vol = pp.background_subtraction(vol, self.cb_bg_method.currentText(), self.sp_bg_radius.value())
            if self.chk_threshold.isChecked():
                vol = pp.threshold(vol, self.cb_thresh_method.currentText())
            self._volume = vol
            self.viewer.set_volume(vol)
            self.statusBar().showMessage("Post‑processing applied.")

        # ---- Export ----
        def _on_export(self):
            if self._volume is None:
                return
            path, filt = QFileDialog.getSaveFileName(
                self, "Export Dataset",
                self._make_export_name(),
                "TIFF Stack (*.tif);;OME‑TIFF / ND2‑compatible (*.ome.tif);;TIFF Series (folder)",
            )
            if not path:
                return

            micro, imaging, gel = self._get_configs()
            pl = ParameterList(name=self.param_name_edit.text(), micro=micro, imaging=imaging, gel=gel)
            meta = pl.to_dict()

            if "OME" in filt or "ND2" in filt:
                actual_path = save_as_ome_tiff(
                    self._volume, path, metadata=meta,
                    pixel_size_um=imaging.pixel_size_um,
                    z_step_um=imaging.z_step_um,
                )
                self.statusBar().showMessage(f"Exported OME‑TIFF to {actual_path}")
            elif "Series" in filt:
                save_tiff_series(self._volume, path, base_name=pl.name)
                self.statusBar().showMessage(f"Exported TIFF series to {path}/")
            else:
                save_tiff_stack(self._volume, path, metadata=meta)
                self.statusBar().showMessage(f"Exported TIFF stack to {path}")

        def _make_export_name(self):
            name = self.param_name_edit.text().replace(" ", "_")
            return f"FiduForge_{name}.tif"

        # ---- Parameter I/O ----
        def _save_params(self):
            micro, imaging, gel = self._get_configs()
            post = {
                "denoise": self.chk_denoise.isChecked(),
                "denoise_method": self.cb_denoise_method.currentText(),
                "denoise_sigma": self.sp_denoise_sigma.value(),
                "normalize": self.chk_normalize.isChecked(),
                "bg_sub": self.chk_bg_sub.isChecked(),
                "bg_method": self.cb_bg_method.currentText(),
                "bg_radius": self.sp_bg_radius.value(),
                "deconvolve": self.chk_deconv.isChecked(),
                "deconv_iterations": self.sp_deconv_iter.value(),
                "threshold": self.chk_threshold.isChecked(),
                "thresh_method": self.cb_thresh_method.currentText(),
            }
            pl = ParameterList(name=self.param_name_edit.text(),
                               micro=micro, imaging=imaging, gel=gel, post_processing=post)
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Parameters", pl.generate_filename(), "JSON (*.json)")
            if path:
                pl.save(path)
                self.statusBar().showMessage(f"Parameters saved to {path}")

        def _load_params(self):
            path, _ = QFileDialog.getOpenFileName(self, "Load Parameters", "", "JSON (*.json)")
            if not path:
                return
            try:
                pl = ParameterList.load(path)
            except Exception as e:
                QMessageBox.critical(self, "Load Error", f"Failed to load parameters:\n{e}")
                return
            self.param_name_edit.setText(pl.name)
            self.sp_mag.setValue(pl.micro.objective_mag)
            self.sp_na.setValue(pl.micro.NA)
            self.sp_n_immersion.setValue(pl.micro.n_immersion)
            self.sp_n_gel.setValue(pl.micro.n_gel)
            self.sp_n_medium.setValue(pl.micro.n_medium)
            self.sp_ex_wl.setValue(pl.micro.excitation_wavelength_um)
            self.sp_em_wl.setValue(pl.micro.emission_wavelength_um)
            self.sp_pinhole.setValue(pl.micro.pinhole_AU)
            idx = self.cb_detector.findText(pl.micro.detector_mode)
            if idx >= 0:
                self.cb_detector.setCurrentIndex(idx)
            self.sp_px_count.setValue(pl.imaging.pixel_count_xy)
            self.sp_px_size.setValue(pl.imaging.pixel_size_um)
            self.sp_z_step.setValue(pl.imaging.z_step_um)
            idx = self.cb_scan_mode.findText(pl.imaging.scan_mode)
            if idx >= 0:
                self.cb_scan_mode.setCurrentIndex(idx)
            self.sp_dwell.setValue(pl.imaging.dwell_time_us)
            self.sp_line_avg.setValue(pl.imaging.line_average)
            self.sp_gel_thick.setValue(pl.gel.gel_thickness_um)
            self.sp_bead_diam.setValue(pl.gel.bead_diameter_um)
            self.sp_bead_conc.setValue(pl.gel.bead_concentration)
            self.sp_cluster_frac.setValue(pl.gel.cluster_fraction)
            self.sp_scatter.setValue(pl.gel.scattering_coeff)
            post = pl.post_processing or {}
            self.chk_denoise.setChecked(post.get("denoise", False))
            self.chk_normalize.setChecked(post.get("normalize", False))
            self.chk_bg_sub.setChecked(post.get("bg_sub", False))
            self.chk_deconv.setChecked(post.get("deconvolve", False))
            self.chk_threshold.setChecked(post.get("threshold", False))
            self._update_z_info()
            self.statusBar().showMessage(f"Loaded parameters: {pl.name}")

        def _load_calibration(self):
            path, _ = QFileDialog.getOpenFileName(
                self, "Load PSF Calibration", "", "Calibration JSON (*.json)")
            if not path:
                return
            try:
                from ..core.calibration import MeasuredPSFCalibration
                calib = MeasuredPSFCalibration.load(path)
                self.apply_calibration(calib)
                import os
                self.lbl_calib_loaded.setText(
                    f"✓ Calibration: {os.path.basename(path)}")
                self.statusBar().showMessage(
                    f"Calibration loaded: {os.path.basename(path)}")
            except Exception as e:
                QMessageBox.critical(self, "Calibration Load Error",
                                     f"Failed to load calibration:\n{e}")

        def apply_calibration(self, calib):
            """Apply a MeasuredPSFCalibration to all relevant spinboxes."""
            from ..core.calibration import MeasuredPSFCalibration
            # Optics
            self.sp_na.setValue(calib.NA)
            self.sp_ex_wl.setValue(calib.excitation_wl_um)
            self.sp_em_wl.setValue(calib.emission_wl_um)
            idx = self.cb_detector.findText(calib.detector_mode)
            if idx >= 0:
                self.cb_detector.setCurrentIndex(idx)
            idx = self.cb_scan_mode.findText(calib.scan_mode)
            if idx >= 0:
                self.cb_scan_mode.setCurrentIndex(idx)
            # Imaging
            self.sp_px_size.setValue(calib.pixel_size_um)
            self.sp_z_step.setValue(calib.z_step_um)
            # Signal
            self.sp_photon_gain.setValue(calib.bead_peak_p50)
            self.sp_background.setValue(max(0.0, calib.background_mean))
            self.sp_read_noise.setValue(max(0.1, calib.background_std if calib.background_std > 0 else 2.0))
            # Gel / beads
            self.sp_bead_diam.setValue(calib.bead_diameter_um)
            self.sp_bead_conc.setValue(calib.volume_fraction)
            self.sp_scatter.setValue(calib.scattering_coeff)
            # Store calibration for use during generation
            self._active_calibration = calib
            self._update_z_info()
