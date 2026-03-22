"""
FiduForge – Part 3: PSF & Bead Calibration Studio
"""
from __future__ import annotations
import os
import numpy as np

try:
    from PySide6.QtWidgets import (
        QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGroupBox, QFormLayout, QDoubleSpinBox, QSpinBox, QComboBox,
        QPushButton, QLabel, QProgressBar, QListWidget, QListWidgetItem,
        QFileDialog, QMessageBox, QStatusBar, QTabWidget,
        QTextEdit, QCheckBox, QScrollArea,
    )
    from PySide6.QtCore import Qt, QThread, Signal
    from PySide6.QtGui import QFont
    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False

try:
    import matplotlib
    matplotlib.use("QtAgg")
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

_BG="#1e1e2e"; _PNL="#181825"; _BORD="#45475a"; _TXT="#cdd6f4"
_RED="#f38ba8"; _GRN="#a6e3a1"; _BLU="#89b4fa"; _YEL="#f9e2af"
_MAU="#cba6f7"; _TEL="#94e2d5"

if HAS_PYSIDE6:

    def _dspin(vmin,vmax,default,step=0.01,dec=3,suffix=""):
        sb=QDoubleSpinBox(); sb.setRange(vmin,vmax); sb.setValue(default)
        sb.setSingleStep(step); sb.setDecimals(dec)
        if suffix: sb.setSuffix(f"  {suffix}")
        return sb

    def _ispin(vmin,vmax,default,suffix=""):
        sb=QSpinBox(); sb.setRange(vmin,vmax); sb.setValue(default)
        if suffix: sb.setSuffix(f"  {suffix}")
        return sb

    # ── Worker ──────────────────────────────────────────────────────────
    class CalibrationWorker(QThread):
        progress=Signal(float); finished=Signal(object); error=Signal(str)

        def __init__(self,tiff_paths,params):
            super().__init__(); self.tiff_paths=tiff_paths; self.params=params

        def run(self):
            try:
                from ..core.calibration import CalibrationExtractor
                ext=CalibrationExtractor(
                    pixel_size_um        =self.params["pixel_size_um"],
                    z_step_um            =self.params["z_step_um"],
                    NA                   =self.params["NA"],
                    excitation_wl_um     =self.params["excitation_wl_um"],
                    emission_wl_um       =self.params["emission_wl_um"],
                    detector_mode        =self.params["detector_mode"],
                    bead_diameter_um     =self.params["bead_diameter_um"],
                    detection_threshold  =self.params["detection_threshold"],
                    crop_xy_px           =self.params["crop_xy_px"],
                    crop_z_steps         =self.params["crop_z_steps"],
                    max_beads_per_volume =self.params["max_beads_per_volume"],
                    progress_callback    =lambda f:self.progress.emit(f),
                )
                self.finished.emit(ext.run(self.tiff_paths))
            except Exception:
                import traceback; self.error.emit(traceback.format_exc())

    # ── Canvas ───────────────────────────────────────────────────────────
    if HAS_MPL:
        class MplCanvas(FigureCanvas):
            def __init__(self,figsize=(15,8)):
                self.fig=Figure(figsize=figsize,facecolor=_BG)
                super().__init__(self.fig)
    else:
        class MplCanvas(QWidget):
            def __init__(self,figsize=(15,8)):
                super().__init__()

    # ── Main window ──────────────────────────────────────────────────────
    class CalibrationWindow(QMainWindow):
        calibration_ready=Signal(object)

        def __init__(self,part1_window=None):
            super().__init__()
            self.setWindowTitle("FiduForge – Part 3: PSF & Bead Calibration Studio")
            self.setMinimumSize(1500,950)
            self._calib=None; self._worker=None; self._part1=part1_window
            self._setup_ui()

        def _setup_ui(self):
            cw=QWidget(); self.setCentralWidget(cw)
            root=QHBoxLayout(cw); root.setSpacing(6)

            # ── Button-height constants (semi-compact) ─────────────────────
            _BTH = 30   # standard button height
            _PBH = 38   # primary action button height
            self._btn_h = _BTH  # shared with _build_incremental_tab

            # ── Left panel (content widget inside QScrollArea) ──────────
            left=QWidget()
            lv=QVBoxLayout(left); lv.setSpacing(6); lv.setContentsMargins(4,4,4,4)

            # File list
            fg=QGroupBox("Input TIFF Stacks"); fvl=QVBoxLayout(fg)
            self.file_list=QListWidget(); self.file_list.setMinimumHeight(100); self.file_list.setMaximumHeight(160)
            fvl.addWidget(self.file_list)
            fb=QHBoxLayout(); fb.setSpacing(6)
            ba=QPushButton("➕ Add"); ba.setMinimumHeight(_BTH); ba.clicked.connect(self._add_files); fb.addWidget(ba)
            br=QPushButton("✕ Remove"); br.setMinimumHeight(_BTH); br.clicked.connect(self._remove_sel); fb.addWidget(br)
            bc=QPushButton("Clear"); bc.setMinimumHeight(_BTH); bc.clicked.connect(self.file_list.clear); fb.addWidget(bc)
            fvl.addLayout(fb)
            self.lbl_fc=QLabel("No files"); self.lbl_fc.setStyleSheet("color:#6272a4;font-size:10px;")
            fvl.addWidget(self.lbl_fc)
            self.file_list.model().rowsInserted.connect(self._upd_fc)
            self.file_list.model().rowsRemoved.connect(self._upd_fc)
            lv.addWidget(fg)

            # Acquisition
            ag=QGroupBox("Acquisition Parameters"); af=QFormLayout(ag)
            self.sp_px   =_dspin(0.01,2.0,  0.143548,0.001,6,"µm")
            self.sp_dz   =_dspin(0.05,5.0,  0.300,   0.05, 3,"µm")
            self.sp_na   =_dspin(0.1, 1.7,  0.800,   0.01, 2)
            self.sp_exwl =_dspin(0.3, 1.0,  0.640,   0.001,3,"µm")
            self.sp_emwl =_dspin(0.3, 1.2,  0.677,   0.001,3,"µm")
            self.cb_det  =QComboBox(); self.cb_det.addItems(["nsparc","standard","confocal_airy"])
            af.addRow("Pixel Size:",self.sp_px); af.addRow("Z Step:",self.sp_dz)
            af.addRow("NA:",self.sp_na); af.addRow("Excitation λ:",self.sp_exwl)
            af.addRow("Emission λ:",self.sp_emwl); af.addRow("Detector Mode:",self.cb_det)
            lv.addWidget(ag)

            # Bead
            bg_=QGroupBox("Bead Parameters"); bf=QFormLayout(bg_)
            self.sp_bdiam=_dspin(0.02,2.0,0.200,0.01,3,"µm")
            bf.addRow("Bead Diameter:",self.sp_bdiam)
            lv.addWidget(bg_)

            # Detection
            dg=QGroupBox("Detection & Fitting"); df=QFormLayout(dg)
            self.sp_thr   =_ispin(1,10000,20)
            self.sp_thr.setToolTip("Min pixel value for a local maximum to be a bead candidate")
            self.sp_minsep=_ispin(2,20,5)
            self.sp_minsep.setToolTip("Min pixel separation between detected bead centres")
            self.sp_cxy   =_ispin(3,20,7)
            self.sp_cxy.setToolTip("Half-width of 3D crop box in XY (px). Use ≥3× σ_lat")
            self.sp_cz    =_ispin(2,20,6)
            self.sp_cz.setToolTip("Half-width of 3D crop box in Z (steps). Use ≥3× σ_ax")
            self.sp_mbv   =_ispin(10,5000,500)
            self.sp_mbv.setToolTip("Max beads used per volume for PSF fitting (brightness-sorted)")
            df.addRow("Detection Threshold:",self.sp_thr)
            df.addRow("Min. Separation (px):",self.sp_minsep)
            df.addRow("Crop XY half-px:",self.sp_cxy)
            df.addRow("Crop Z half-steps:",self.sp_cz)
            df.addRow("Max Beads/Volume:",self.sp_mbv)
            lv.addWidget(dg)

            # Quality filters
            qg=QGroupBox("Fit Quality Filters"); qf=QFormLayout(qg)
            self.sp_minamp=_dspin(0.1,1.0,0.50,0.05,2)
            self.sp_minamp.setToolTip("Min Gaussian amplitude (normalised). Rejects fragmented or dim beads")
            self.sp_latmin=_dspin(0.01,1.0,0.05,0.01,3,"µm")
            self.sp_latmax=_dspin(0.1, 2.0,0.60,0.05,2,"µm")
            self.sp_axmin =_dspin(0.05,1.0,0.10,0.05,2,"µm")
            self.sp_axmax =_dspin(0.2, 5.0,2.50,0.10,1,"µm")
            qf.addRow("Min Fit Amplitude:",self.sp_minamp)
            qf.addRow("σ_lat min:",self.sp_latmin); qf.addRow("σ_lat max:",self.sp_latmax)
            qf.addRow("σ_ax  min:",self.sp_axmin);  qf.addRow("σ_ax  max:",self.sp_axmax)
            lv.addWidget(qg)

            # Analysis options
            aog=QGroupBox("Analysis Options"); aof=QFormLayout(aog)
            self.sp_dbw=_dspin(1.0,10.0,3.0,0.5,1,"µm")
            self.sp_dbw.setToolTip("Width of depth bins for PSF broadening analysis")
            self.sp_dbn=_ispin(3,200,8)
            self.sp_dbn.setToolTip("Min beads per depth band to include in broadening fit")
            self.chk_savepsf=QCheckBox("Save avg PSF array (.npy)")
            self.chk_savepsf.setChecked(True)
            aof.addRow("Depth Band Width:",self.sp_dbw)
            aof.addRow("Min Beads/Band:",self.sp_dbn)
            aof.addRow(self.chk_savepsf)
            lv.addWidget(aog)

            lv.addStretch()

            # Run
            self.btn_run=QPushButton("▶  Run PSF Calibration")
            self.btn_run.setMinimumHeight(_PBH)
            self.btn_run.setStyleSheet(
                "QPushButton{background:#bd93f9;font-weight:bold;font-size:14px;border-radius:8px;color:#1e1e2e;}"
                "QPushButton:hover{background:#cba6f7;}"
                "QPushButton:disabled{background:#44475a;color:#6272a4;}")
            self.btn_run.clicked.connect(self._on_run)
            lv.addWidget(self.btn_run)
            self.prog=QProgressBar(); self.prog.setRange(0,100); lv.addWidget(self.prog)
            self.lbl_st=QLabel(""); self.lbl_st.setStyleSheet("color:#8be9fd;font-size:10px;")
            lv.addWidget(self.lbl_st)

            # Action bar – row 1: save buttons
            ab=QHBoxLayout(); ab.setSpacing(6)
            self.btn_savej=QPushButton("💾 Save JSON"); self.btn_savej.setEnabled(False)
            self.btn_savej.setMinimumHeight(_BTH)
            self.btn_savej.clicked.connect(self._save_json); ab.addWidget(self.btn_savej)
            self.btn_savep=QPushButton("🖼 Save PNG"); self.btn_savep.setEnabled(False)
            self.btn_savep.setMinimumHeight(_BTH)
            self.btn_savep.clicked.connect(self._save_png); ab.addWidget(self.btn_savep)
            lv.addLayout(ab)
            # Action bar – row 2: send button (full width)
            self.btn_send=QPushButton("➡  Send to Part 1"); self.btn_send.setEnabled(False)
            self.btn_send.setMinimumHeight(_BTH)
            self.btn_send.setStyleSheet(
                "QPushButton{background:#50fa7b;color:#1e1e2e;font-weight:bold;border-radius:6px;}"
                "QPushButton:hover{background:#a6e3a1;}"
                "QPushButton:disabled{background:#44475a;color:#6272a4;}")
            self.btn_send.setToolTip("Apply all measured parameters directly to Part 1 – fills every spinbox")
            self.btn_send.clicked.connect(self._send_part1)
            lv.addWidget(self.btn_send)

            _scroll3 = QScrollArea()
            _scroll3.setWidget(left)
            _scroll3.setWidgetResizable(True)
            _scroll3.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            _scroll3.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            _scroll3.setFixedWidth(450)
            root.addWidget(_scroll3)

            # ── Right: results tabs ──────────────────────────────────────
            self.rt=QTabWidget(); root.addWidget(self.rt,stretch=1)

            # Plots tab
            pw=QWidget(); pv=QVBoxLayout(pw)
            if HAS_MPL:
                self.cv_plots=MplCanvas((15,9)); pv.addWidget(self.cv_plots)
            else:
                pv.addWidget(QLabel("matplotlib required: pip install matplotlib"))
            self.rt.addTab(pw,"📊  Plots")

            # Table tab
            tw=QWidget(); tv=QVBoxLayout(tw)
            if HAS_MPL:
                self.cv_table=MplCanvas((15,6)); tv.addWidget(self.cv_table)
            self.rt.addTab(tw,"📋  Parameter Table")

            # Text tab
            self.txt=QTextEdit(); self.txt.setReadOnly(True)
            self.txt.setFont(QFont("Courier New",9))
            self.txt.setStyleSheet(f"background:{_PNL};color:{_TXT};border:1px solid {_BORD};")
            self.rt.addTab(self.txt,"📄  Text Report")
            # Incremental training tab (build after spinboxes created)
            self._inc_trainer = None
            self._inc_calib   = None
            self.rt.addTab(self._build_incremental_tab(),"🔄  Incremental Training")

            self.statusBar().showMessage("Add TIFF stacks → configure parameters → Run.")

        # ── File helpers ─────────────────────────────────────────────────
        def _add_files(self):
            paths,_=QFileDialog.getOpenFileNames(self,"Add TIFF Stacks","",
                "TIFF Files (*.tif *.tiff *.ome.tif);;All (*)")
            first_meta={}
            for p in paths:
                it=QListWidgetItem(os.path.basename(p)); it.setData(Qt.UserRole,p); it.setToolTip(p)
                self.file_list.addItem(it)
                if not first_meta:
                    first_meta=self._read_tiff_metadata(p)
            if first_meta:
                self._apply_tiff_metadata(first_meta)

        def _read_tiff_metadata(self,path):
            """Extract acquisition metadata from a TIFF file's embedded tags.
            Returns a dict with any of: pixel_size_um, z_step_um, NA,
            excitation_wl_um, emission_wl_um."""
            meta={}
            try:
                import tifffile
                with tifffile.TiffFile(path) as tif:
                    # 1. ImageJ / OME fields stored in imagej_metadata dict
                    ij=tif.imagej_metadata or {}
                    for src,dst in [('PhysicalSizeX','pixel_size_um'),
                                    ('pixel_size_um','pixel_size_um'),
                                    ('PhysicalSizeZ','z_step_um'),
                                    ('z_step_um','z_step_um'),
                                    ('spacing','z_step_um'),
                                    ('NA','NA'),
                                    ('excitation_wl_um','excitation_wl_um'),
                                    ('emission_wl_um','emission_wl_um')]:
                        val=ij.get(src)
                        if val is not None and dst not in meta:
                            try: meta[dst]=float(val)
                            except (TypeError,ValueError): pass

                    # 2. Resolution tags → pixel size
                    if 'pixel_size_um' not in meta and tif.pages:
                        pg=tif.pages[0]
                        xr=pg.tags.get('XResolution')
                        if xr is not None:
                            v=xr.value
                            res=(v[0]/v[1]) if (isinstance(v,tuple) and len(v)==2 and v[1]!=0) else float(v)
                            if res>0:
                                unit=ij.get('unit','')
                                if unit in ('um','µm','micron','micrometer'):
                                    meta['pixel_size_um']=1.0/res
                                elif unit=='nm':
                                    meta['pixel_size_um']=1000.0/res

                    # 3. OME-XML in ImageDescription (standard microscopy format)
                    if tif.is_ome and tif.pages:
                        desc_tag=tif.pages[0].tags.get('ImageDescription')
                        if desc_tag:
                            try:
                                import xml.etree.ElementTree as ET
                                root=ET.fromstring(desc_tag.value)
                                # OME namespace varies by version — search generically
                                px_el=next((e for e in root.iter()
                                            if e.tag.endswith('}Pixels') or e.tag=='Pixels'),None)
                                if px_el is not None:
                                    psx=px_el.get('PhysicalSizeX')
                                    psz=px_el.get('PhysicalSizeZ')
                                    if psx and 'pixel_size_um' not in meta:
                                        meta['pixel_size_um']=float(psx)
                                    if psz and 'z_step_um' not in meta:
                                        meta['z_step_um']=float(psz)
                                ch_el=next((e for e in root.iter()
                                            if e.tag.endswith('}Channel') or e.tag=='Channel'),None)
                                if ch_el is not None:
                                    exwl=ch_el.get('ExcitationWavelength')
                                    emwl=ch_el.get('EmissionWavelength')
                                    if exwl and 'excitation_wl_um' not in meta:
                                        meta['excitation_wl_um']=float(exwl)/1000.0
                                    if emwl and 'emission_wl_um' not in meta:
                                        meta['emission_wl_um']=float(emwl)/1000.0
                            except Exception:
                                pass

                    # 4. ImageDescription JSON (e.g. saved by this software or others)
                    if tif.pages and not tif.is_ome:
                        desc_tag=tif.pages[0].tags.get('ImageDescription')
                        if desc_tag:
                            try:
                                import json
                                data=json.loads(desc_tag.value)
                                if isinstance(data,dict):
                                    for key in ('pixel_size_um','z_step_um','NA',
                                                'excitation_wl_um','emission_wl_um'):
                                        if key in data and key not in meta:
                                            try: meta[key]=float(data[key])
                                            except (TypeError,ValueError): pass
                            except Exception:
                                pass
            except Exception:
                pass
            return meta

        def _apply_tiff_metadata(self,meta):
            """Push extracted metadata values into parameter spinboxes."""
            applied=[]
            if 'pixel_size_um' in meta:
                v=meta['pixel_size_um']
                if self.sp_px.minimum()<=v<=self.sp_px.maximum():
                    self.sp_px.setValue(v); applied.append(f"px={v:.4f}µm")
            if 'z_step_um' in meta:
                v=meta['z_step_um']
                if self.sp_dz.minimum()<=v<=self.sp_dz.maximum():
                    self.sp_dz.setValue(v); applied.append(f"dz={v:.3f}µm")
            if 'NA' in meta:
                v=meta['NA']
                if self.sp_na.minimum()<=v<=self.sp_na.maximum():
                    self.sp_na.setValue(v); applied.append(f"NA={v:.2f}")
            if 'excitation_wl_um' in meta:
                v=meta['excitation_wl_um']
                if self.sp_exwl.minimum()<=v<=self.sp_exwl.maximum():
                    self.sp_exwl.setValue(v); applied.append(f"λex={v*1000:.0f}nm")
            if 'emission_wl_um' in meta:
                v=meta['emission_wl_um']
                if self.sp_emwl.minimum()<=v<=self.sp_emwl.maximum():
                    self.sp_emwl.setValue(v); applied.append(f"λem={v*1000:.0f}nm")
            if applied:
                self.statusBar().showMessage(f"Metadata applied from TIFF: {', '.join(applied)}")
            else:
                self.statusBar().showMessage("No acquisition metadata found in TIFF — using current parameters.")

        def _remove_sel(self):
            for it in self.file_list.selectedItems():
                self.file_list.takeItem(self.file_list.row(it))

        def _upd_fc(self):
            n=self.file_list.count()
            self.lbl_fc.setText(f"{n} file{'s' if n!=1 else ''} loaded" if n else "No files")

        def _paths(self):
            return [self.file_list.item(i).data(Qt.UserRole) for i in range(self.file_list.count())]

        # ── Run ──────────────────────────────────────────────────────────
        def _on_run(self):
            paths=self._paths()
            if not paths:
                QMessageBox.warning(self,"No files","Add at least one TIFF stack."); return
            params=dict(
                pixel_size_um       =self.sp_px.value(),
                z_step_um           =self.sp_dz.value(),
                NA                  =self.sp_na.value(),
                excitation_wl_um    =self.sp_exwl.value(),
                emission_wl_um      =self.sp_emwl.value(),
                detector_mode       =self.cb_det.currentText(),
                bead_diameter_um    =self.sp_bdiam.value(),
                detection_threshold =self.sp_thr.value(),
                crop_xy_px          =self.sp_cxy.value(),
                crop_z_steps        =self.sp_cz.value(),
                max_beads_per_volume=self.sp_mbv.value(),
                min_sep             =self.sp_minsep.value(),
                min_amp             =self.sp_minamp.value(),
                lat_sigma_min       =self.sp_latmin.value(),
                lat_sigma_max       =self.sp_latmax.value(),
                ax_sigma_min        =self.sp_axmin.value(),
                ax_sigma_max        =self.sp_axmax.value(),
                depth_band_width    =self.sp_dbw.value(),
                depth_band_min_n    =self.sp_dbn.value(),
            )
            self.btn_run.setEnabled(False); self.prog.setValue(0)
            self.lbl_st.setText("Extracting PSF…")
            self._worker=CalibrationWorker(paths,params)
            self._worker.progress.connect(lambda f:self.prog.setValue(int(f*100)))
            self._worker.finished.connect(self._on_done)
            self._worker.error.connect(self._on_err)
            self._worker.start()

        def _on_done(self,calib):
            self._calib=calib; self.btn_run.setEnabled(True)
            self.btn_savej.setEnabled(True); self.btn_savep.setEnabled(True)
            self.btn_send.setEnabled(True)
            self.lbl_st.setText(f"✓ Done — {calib.n_psf_patches} beads from {len(calib.source_files)} FOVs")
            self.statusBar().showMessage("Calibration complete.")
            self._draw_plots(calib); self._draw_table(calib); self._draw_text(calib)
            self.rt.setCurrentIndex(0)  # switch to Plots tab so fresh results are visible

        def _on_err(self,tb):
            self.btn_run.setEnabled(True); self.lbl_st.setText("⚠ Error")
            self.txt.setPlainText(tb)
            QMessageBox.critical(self,"Calibration Error",tb[:700]+("…" if len(tb)>700 else ""))

        # ── Plots ────────────────────────────────────────────────────────
        def _draw_plots(self,calib):
            if not HAS_MPL: return
            from scipy.optimize import curve_fit
            import warnings; warnings.filterwarnings("ignore")
            gauss1d=lambda x,a,m,s,b: a*np.exp(-0.5*((x-m)/s)**2)+b
            PX=calib.pixel_size_um; DZ=calib.z_step_um
            CXY=min(self.sp_cxy.value(),7); CZ=min(self.sp_cz.value(),6)
            xl=(np.arange(2*CXY+1)-CXY)*PX; za=(np.arange(2*CZ+1)-CZ)*DZ

            self.cv_plots.fig.clf()
            gs=gridspec.GridSpec(2,4,self.cv_plots.fig,hspace=0.50,wspace=0.36,
                                 left=0.05,right=0.97,top=0.91,bottom=0.07)

            def ax_(r,c,title):
                a=self.cv_plots.fig.add_subplot(gs[r,c]); a.set_facecolor(_PNL)
                a.spines[:].set_color(_BORD); a.tick_params(colors=_TXT,labelsize=7)
                a.set_title(title,color=_TXT,fontsize=8,fontweight='bold')
                a.xaxis.label.set_color(_TXT); a.yaxis.label.set_color(_TXT)
                return a

            psf=getattr(calib,'avg_psf',None)
            if psf is None:
                for r in range(2):
                    for c in range(4):
                        a=ax_(r,c,"")
                        a.text(0.5,0.5,"avg_psf not stored",ha='center',va='center',
                               color=_TXT,transform=a.transAxes,fontsize=8)
                self.cv_plots.draw(); return

            # 1 PSF XY
            a=ax_(0,0,"Avg PSF — XY (focal plane)")
            im=a.imshow(psf[CZ],cmap='inferno',origin='lower',
                        extent=[-CXY*PX,CXY*PX,-CXY*PX,CXY*PX])
            self.cv_plots.fig.colorbar(im,ax=a,fraction=0.046,pad=0.04).ax.tick_params(colors=_TXT,labelsize=6)
            a.set_xlabel("x (µm)",fontsize=7); a.set_ylabel("y (µm)",fontsize=7)

            # 2 PSF XZ
            a=ax_(0,1,"Avg PSF — XZ (axial)")
            a.imshow(psf[:,CXY,:],cmap='inferno',origin='lower',aspect='auto',
                     extent=[-CXY*PX,CXY*PX,-CZ*DZ,CZ*DZ])
            a.set_xlabel("x (µm)",fontsize=7); a.set_ylabel("z (µm)",fontsize=7)

            # 3 Lateral
            a=ax_(0,2,"Lateral PSF Profile")
            lx=psf[CZ,CXY,:]; ly=psf[CZ,:,CXY]
            a.plot(xl,lx,_BLU,lw=1.5,label='X'); a.plot(xl,ly,_GRN,lw=1.5,ls='--',label='Y')
            for y_,col,lbl_ in [(lx,_RED,'X'),(ly,_YEL,'Y')]:
                try:
                    p_=curve_fit(gauss1d,xl,y_,[1.,0.,calib.lat_sigma_um,0.],maxfev=3000)[0]
                    xf=np.linspace(xl[0],xl[-1],300)
                    a.plot(xf,gauss1d(xf,*p_),col,lw=1,ls=':',label=f'{lbl_} σ={abs(p_[2]):.3f}µm')
                except Exception: pass
            a.axhline(0.5,color=_BORD,lw=0.8,ls='--'); a.set_ylim(-0.05,1.1)
            a.set_xlabel("µm",fontsize=7); a.set_ylabel("Norm.",fontsize=7)
            a.legend(fontsize=6,facecolor=_PNL,edgecolor=_BORD,labelcolor=_TXT)

            # 4 Axial
            a=ax_(0,3,"Axial PSF Profile")
            axp=psf[:,CXY,CXY]; a.plot(za,axp,_MAU,lw=1.5)
            try:
                p_=curve_fit(gauss1d,za,axp,[1.,0.,calib.ax_sigma_um,0.],maxfev=3000)[0]
                zf=np.linspace(za[0],za[-1],300)
                a.plot(zf,gauss1d(zf,*p_),_RED,lw=1,ls=':',
                       label=f"σ={abs(p_[2]):.3f}  FWHM={abs(p_[2])*2.355:.3f}µm")
            except Exception: pass
            a.axhline(0.5,color=_BORD,lw=0.8,ls='--'); a.set_ylim(-0.05,1.1)
            a.set_xlabel("z (µm)",fontsize=7); a.set_ylabel("Norm.",fontsize=7)
            a.legend(fontsize=6,facecolor=_PNL,edgecolor=_BORD,labelcolor=_TXT)

            # 5 Depth broadening
            a=ax_(1,0,"PSF FWHM vs Depth")
            bz=np.array(calib.band_z_um); bs=np.array(calib.band_slat_um); ba_=np.array(calib.band_sax_um)
            if len(bz)>1:
                a.plot(bz,bs*2.355,_BLU,'o-',ms=4,label='Lat FWHM')
                a.plot(bz,ba_*2.355,_MAU,'s-',ms=4,label='Ax FWHM')
                if len(bz)>=3:
                    zf2=np.linspace(0,max(bz)*1.1,100)
                    ml,bl=np.polyfit(bz,bs*2.355,1); ma2,ba2=np.polyfit(bz,ba_*2.355,1)
                    a.plot(zf2,ml*zf2+bl,_BLU,lw=1,ls='--',alpha=0.7)
                    a.plot(zf2,ma2*zf2+ba2,_MAU,lw=1,ls='--',alpha=0.7)
            a.set_xlabel("Depth (µm)",fontsize=7); a.set_ylabel("FWHM (µm)",fontsize=7)
            a.legend(fontsize=6,facecolor=_PNL,edgecolor=_BORD,labelcolor=_TXT)

            # 6 Bead counts per FOV
            a=ax_(1,1,f"Detected Beads / FOV  (thr={self.sp_thr.value()})")
            try:
                from scipy.ndimage import maximum_filter
                import tifffile
                counts=[]
                thr=self.sp_thr.value()
                for f in calib.source_files:
                    v=tifffile.imread(f).astype(np.float32)
                    counts.append(int(((maximum_filter(v,5)==v)&(v>=thr)).sum()))
                lbls=[f"FOV{i+1}" for i in range(len(counts))]
                bars=a.bar(lbls,counts,color=_TEL,edgecolor='#313244')
                mn=np.mean(counts)
                a.axhline(mn,color=_YEL,lw=1.5,ls='--',label=f'Mean={mn:.0f}')
                for bar,n in zip(bars,counts):
                    a.text(bar.get_x()+bar.get_width()/2,n+max(counts)*0.01,
                           f'{n/1000:.1f}k' if n>=1000 else str(n),
                           ha='center',fontsize=6,color=_TXT)
                a.legend(fontsize=6,facecolor=_PNL,edgecolor=_BORD,labelcolor=_TXT)
            except Exception: a.text(0.5,0.5,"N/A",ha='center',va='center',color=_TXT,transform=a.transAxes)
            a.set_ylabel("Count",fontsize=7)

            # 7 Peak intensity histogram
            a=ax_(1,2,"Bead Peak Intensity")
            p25=calib.bead_peak_p25; p50=calib.bead_peak_p50; p75=calib.bead_peak_p75
            try:
                from scipy.ndimage import maximum_filter
                import tifffile
                all_pk=[]
                thr2=self.sp_thr.value()
                for f in calib.source_files[:3]:
                    v=tifffile.imread(f).astype(np.float32)
                    lm=(maximum_filter(v,5)==v)&(v>=thr2)
                    all_pk.append(v[lm])
                all_pk=np.concatenate(all_pk)
                vmax_h=min(all_pk.max(),np.percentile(all_pk,99.5)*1.5)
                a.hist(all_pk,bins=80,range=(0,vmax_h),color=_GRN,edgecolor='#313244',alpha=0.85)
                for q,col,lbl_ in [(p25,_YEL,'p25'),(p50,_RED,'p50'),(p75,_MAU,'p75')]:
                    a.axvline(q,color=col,lw=1.5,ls='--',label=f'{lbl_}={q:.0f}')
            except Exception:
                for q,col,lbl_ in [(p25,_YEL,'p25'),(p50,_RED,'p50'),(p75,_MAU,'p75')]:
                    a.axvline(q,color=col,lw=1.5,ls='--',label=f'{lbl_}={q:.0f}')
            a.legend(fontsize=6,facecolor=_PNL,edgecolor=_BORD,labelcolor=_TXT)
            a.set_xlabel("Peak ADU",fontsize=7); a.set_ylabel("Count",fontsize=7)

            # 8 Brightness vs depth
            a=ax_(1,3,"Bead Brightness vs Depth")
            try:
                from scipy.ndimage import maximum_filter
                import tifffile
                DZ_=calib.z_step_um; z_a=[]; pk_a=[]; thr3=self.sp_thr.value()
                for f in calib.source_files[:2]:
                    v=tifffile.imread(f).astype(np.float32)
                    lm=(maximum_filter(v,5)==v)&(v>=thr3)
                    c=np.argwhere(lm); p=v[lm]
                    mg=8; nz_,ny_,nx_=v.shape
                    ok=((c[:,0]>mg)&(c[:,0]<nz_-mg)&(c[:,1]>mg)&(c[:,1]<ny_-mg)&(c[:,2]>mg)&(c[:,2]<nx_-mg))
                    z_a.extend(c[ok,0]*DZ_); pk_a.extend(p[ok])
                z_a=np.array(z_a); pk_a=np.array(pk_a)
                a.scatter(z_a[::10],pk_a[::10],alpha=0.15,s=2,color=_BLU)
                zb=np.linspace(z_a.min(),z_a.max(),15)
                bm=[]; bz_=[]; 
                for z0_,z1_ in zip(zb[:-1],zb[1:]):
                    m=(z_a>=z0_)&(z_a<z1_)
                    if m.sum()>20: bm.append(np.median(pk_a[m])); bz_.append((z0_+z1_)/2)
                a.plot(bz_,bm,_RED,lw=2,label='Median')
                a.legend(fontsize=6,facecolor=_PNL,edgecolor=_BORD,labelcolor=_TXT)
            except Exception: a.text(0.5,0.5,"N/A",ha='center',va='center',color=_TXT,transform=a.transAxes)
            a.set_xlabel("Depth (µm)",fontsize=7); a.set_ylabel("Peak ADU",fontsize=7)

            det_=calib.detector_mode.upper()
            self.cv_plots.fig.suptitle(
                f"FiduForge PSF Calibration  ·  {det_}  NA={calib.NA}  "
                f"λ_em={calib.emission_wl_um*1000:.0f}nm  ·  "
                f"n={calib.n_psf_patches} beads  from {len(calib.source_files)} FOVs",
                color=_TXT,fontsize=10,fontweight='bold')
            self.cv_plots.draw(); self.cv_plots.repaint()

        # ── Parameter table ──────────────────────────────────────────────
        def _draw_table(self,calib):
            if not HAS_MPL: return
            self.cv_table.fig.clf()
            gs=gridspec.GridSpec(1,1,self.cv_table.fig,left=0.01,right=0.99,top=0.88,bottom=0.02)
            a=self.cv_table.fig.add_subplot(gs[0]); a.set_facecolor(_PNL); a.axis('off')
            PX=calib.pixel_size_um; NA=calib.NA; EM=calib.emission_wl_um
            fac=1.3 if "nsparc" in calib.detector_mode.lower() else 1.0
            th_lat=0.21*EM/NA/fac; th_ax=2.0*EM*1.515/NA**2
            rows=[
                ["Parameter","Measured","Theoretical","Notes"],
                ["σ_lat (avg)",
                 f"{calib.lat_sigma_um:.4f} µm  ({calib.lat_sigma_um/PX:.2f} px)",
                 f"{th_lat:.4f} µm",f"FWHM={calib.lat_sigma_um*2.355:.4f} µm"],
                ["σ_lat X / Y",
                 f"{calib.lat_sigma_x_um:.4f} / {calib.lat_sigma_y_um:.4f} µm",
                 "isotropic","Astigmatism if X≠Y"],
                ["σ_axial",
                 f"{calib.ax_sigma_um:.4f} µm  ({calib.ax_sigma_um/calib.z_step_um:.2f} Z-steps)",
                 f"{th_ax/2.355:.4f} µm (raw)",f"FWHM={calib.ax_sigma_um*2.355:.4f} µm"],
                ["σ_ax / σ_lat",
                 f"{calib.ax_sigma_um/calib.lat_sigma_um:.2f}×",
                 f"{(th_ax/2.355)/th_lat:.2f}× (raw)","Post-deconv if <3×"],
                ["Depth broadening (lat)",
                 f"+{calib.aberr_slope_lat_per_um*1e3:.3f}e-3 µm/µm  "
                 f"({calib.aberr_slope_lat_per_um/calib.lat_sigma_um*100:.2f}%/µm)",
                 "—","Linear fit vs depth"],
                ["Depth broadening (ax)",
                 f"+{calib.aberr_slope_ax_per_um*1e3:.3f}e-3 µm/µm  "
                 f"({calib.aberr_slope_ax_per_um/calib.ax_sigma_um*100:.2f}%/µm)",
                 "—",""],
                ["Bead peak p25/p50/p75",
                 f"{calib.bead_peak_p25:.0f} / {calib.bead_peak_p50:.0f} / {calib.bead_peak_p75:.0f} ADU",
                 "—","Post-deconv / denoised"],
                ["Background",
                 f"{calib.background_mean:.2f} ADU  (σ={calib.background_std:.2f})",
                 "—",""],
                ["Volume fraction",
                 f"{calib.volume_fraction:.6f}  ({calib.volume_fraction*100:.4f}%)",
                 "—",f"Mean of {len(calib.source_files)} FOVs"],
                ["Scattering µ_s",
                 f"{calib.scattering_coeff:.5f} µm⁻¹","—","Beer-Lambert fit"],
                ["Bead diameter",
                 f"{calib.bead_diameter_um:.3f} µm","—","Nominal"],
                ["PSF patches (n)",str(calib.n_psf_patches),"—","Individually fitted"],
            ]
            t=a.table(cellText=rows,loc='center',cellLoc='left',bbox=[0,0,1,1])
            t.auto_set_font_size(False); t.set_fontsize(9)
            for (ri,ci),cell in t.get_celld().items():
                cell.set_facecolor('#313244' if ri==0 else _PNL); cell.set_edgecolor(_BORD)
                cell.set_text_props(
                    color=_BLU if ri==0 else (_YEL if ci==0 and ri>0 else _TXT),
                    fontweight='bold' if ri==0 else 'normal')
            self.cv_table.fig.suptitle(
                f"PSF Calibration Summary  ·  {calib.detector_mode.upper()}  "
                f"NA={NA}  λ_em={EM*1000:.0f}nm",
                color=_TXT,fontsize=11,fontweight='bold')
            self.cv_table.draw(); self.cv_table.repaint()

        # ── Text report ──────────────────────────────────────────────────
        def _draw_text(self,calib):
            PX=calib.pixel_size_um; DZ=calib.z_step_um
            lines=["="*68,"  FiduForge PSF & Bead Calibration Report","="*68,"",
                   f"  Detector:      {calib.detector_mode.upper()}",
                   f"  NA:            {calib.NA}",
                   f"  λ_ex / λ_em:  {calib.excitation_wl_um*1000:.0f} nm  /  {calib.emission_wl_um*1000:.0f} nm",
                   f"  Pixel size:    {PX:.6f} µm     Z step: {DZ:.3f} µm",
                   f"  Bead Ø:        {calib.bead_diameter_um:.3f} µm (nominal)",
                   f"  Source files:  {len(calib.source_files)}  ({calib.n_psf_patches} fitted beads)","",
                   "  PSF (median of per-bead Gaussian fits)","  "+"-"*48,
                   f"  σ_lat_x   {calib.lat_sigma_x_um:.4f} µm  ({calib.lat_sigma_x_um/PX:.3f} px)  FWHM={calib.lat_sigma_x_um*2.355:.4f} µm",
                   f"  σ_lat_y   {calib.lat_sigma_y_um:.4f} µm  ({calib.lat_sigma_y_um/PX:.3f} px)  FWHM={calib.lat_sigma_y_um*2.355:.4f} µm",
                   f"  σ_lat avg {calib.lat_sigma_um:.4f} µm",
                   f"  σ_ax      {calib.ax_sigma_um:.4f} µm  ({calib.ax_sigma_um/DZ:.3f} Z-steps)  FWHM={calib.ax_sigma_um*2.355:.4f} µm",
                   f"  Anisotropy  {calib.ax_sigma_um/calib.lat_sigma_um:.2f}×  (σ_ax/σ_lat)","",
                   "  Depth broadening","  "+"-"*48,
                   f"  σ_lat(z) = {calib.aberr_base_lat_um:.4f} + {calib.aberr_slope_lat_per_um:.6f}·z  µm",
                   f"  σ_ax(z)  = {calib.aberr_base_ax_um:.4f} + {calib.aberr_slope_ax_per_um:.6f}·z  µm","",
                   "  Signal statistics","  "+"-"*48,
                   f"  Bead peak  p25={calib.bead_peak_p25:.0f}  p50={calib.bead_peak_p50:.0f}  p75={calib.bead_peak_p75:.0f} ADU",
                   f"  Background {calib.background_mean:.2f} ADU  (σ={calib.background_std:.2f})","",
                   "  Bead concentration","  "+"-"*48,
                   f"  Volume fraction: {calib.volume_fraction:.6f}  ({calib.volume_fraction*100:.4f}%)",
                   f"  Scattering µ_s:  {calib.scattering_coeff:.5f} µm⁻¹","",
                   "  Depth-band lookup","  "+"-"*48]
            for z,sl,sa in zip(calib.band_z_um,calib.band_slat_um,calib.band_sax_um):
                lines.append(f"  z={z:5.1f}µm   σ_lat={sl:.4f}µm  σ_ax={sa:.4f}µm")
            lines+=["","  Source files:"]
            for f in calib.source_files: lines.append(f"    {f}")
            lines.append("="*68)
            self.txt.setPlainText("\n".join(lines))

        # ── Save / send ──────────────────────────────────────────────────
        def _save_json(self):
            if not self._calib: return
            path,_=QFileDialog.getSaveFileName(self,"Save Calibration JSON","psf_calibration.json","JSON (*.json)")
            if not path: return
            self._calib.save(path)
            if self.chk_savepsf.isChecked() and getattr(self._calib,'avg_psf',None) is not None:
                npy=path.replace(".json","_avg_psf.npy")
                np.save(npy,self._calib.avg_psf)
                self.statusBar().showMessage(f"Saved {path}  +  {npy}")
            else:
                self.statusBar().showMessage(f"Saved {path}")

        def _save_png(self):
            if not self._calib or not HAS_MPL: return
            path,_=QFileDialog.getSaveFileName(self,"Save Report PNG","psf_calibration_report.png","PNG (*.png);;PDF (*.pdf)")
            if path:
                self.cv_plots.fig.savefig(path,dpi=150,bbox_inches='tight',
                                          facecolor=self.cv_plots.fig.get_facecolor())
                self.statusBar().showMessage(f"Report saved: {path}")

        def _send_part1(self):
            if not self._calib: return
            self.calibration_ready.emit(self._calib)
            if self._part1 is not None:
                self._part1.apply_calibration(self._calib)
                self._part1.show(); self._part1.raise_()
                self.statusBar().showMessage("✓ All parameters applied to Part 1.")
                QMessageBox.information(self,"Sent to Part 1",
                    "All measured PSF and bead parameters have been applied\n"
                    "to the Part 1 Synthetic Dataset Generator.\n\n"
                    f"Peak signal set to p50 = {self._calib.bead_peak_p50:.0f} ADU\n"
                    f"Volume fraction = {self._calib.volume_fraction:.5f}\n"
                    f"Bead diameter = {self._calib.bead_diameter_um:.3f} µm")
            else:
                QMessageBox.information(self,"Calibration Ready",
                    "Save the calibration JSON and load it in Part 1 via\n"
                    "'Parameter List → Load Calibration JSON'.")

    # ────────────────────────────────────────────────────────────────────────
    # Incremental Training Tab
    # ────────────────────────────────────────────────────────────────────────
        def _build_incremental_tab(self):
            """
            Build the Incremental Training tab that allows streaming calibration
            from any number of TIFF volumes, with live convergence monitoring and
            checkpoint save/resume.
            """
            if not HAS_PYSIDE6:
                return QWidget()
    
            from PySide6.QtWidgets import (
                QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout,
                QPushButton, QLabel, QProgressBar, QListWidget, QListWidgetItem,
                QFileDialog, QCheckBox, QSplitter, QScrollArea,
            )
            from PySide6.QtCore import Qt
    
            tab = QWidget()
            root = QHBoxLayout(tab)
    
            # ── Left: controls ───────────────────────────────────────────────
            _bh  = getattr(self, "_btn_h", 30)
            _pbh = 38
            left = QWidget()
            lv = QVBoxLayout(left); lv.setSpacing(6); lv.setContentsMargins(4,4,4,4)
    
            # State management
            sg = QGroupBox("Training State"); sf = QFormLayout(sg)
            self.lbl_state_file = QLabel("No state loaded (fresh session)")
            self.lbl_state_file.setStyleSheet("color:#6272a4;font-size:10px;")
            sf.addRow("State:", self.lbl_state_file)
            state_btns = QHBoxLayout(); state_btns.setSpacing(6)
            self.btn_new_state   = QPushButton("New Session")
            self.btn_new_state.setMinimumHeight(_bh)
            self.btn_new_state.clicked.connect(self._inc_new_session)
            self.btn_load_state  = QPushButton("📂 Load State")
            self.btn_load_state.setMinimumHeight(_bh)
            self.btn_load_state.clicked.connect(self._inc_load_state)
            self.btn_save_state  = QPushButton("💾 Save State")
            self.btn_save_state.setMinimumHeight(_bh)
            self.btn_save_state.setEnabled(False)
            self.btn_save_state.clicked.connect(self._inc_save_state)
            state_btns.addWidget(self.btn_new_state)
            state_btns.addWidget(self.btn_load_state)
            state_btns.addWidget(self.btn_save_state)
            sf.addRow(state_btns)
            lv.addWidget(sg)
    
            # Queue
            qg = QGroupBox("Volume Queue"); qvl = QVBoxLayout(qg)
            self.inc_file_list = QListWidget()
            self.inc_file_list.setMaximumHeight(130)
            qvl.addWidget(self.inc_file_list)
            qfb = QHBoxLayout(); qfb.setSpacing(6)
            ba2 = QPushButton("➕ Add Files"); ba2.setMinimumHeight(_bh); ba2.clicked.connect(self._inc_add_files)
            br2 = QPushButton("✕ Remove");    br2.setMinimumHeight(_bh); br2.clicked.connect(self._inc_remove)
            qfb.addWidget(ba2); qfb.addWidget(br2); qfb.addStretch()
            qvl.addLayout(qfb)
            self.chk_stop_on_conv = QCheckBox("Stop automatically when converged")
            self.chk_stop_on_conv.setChecked(True)
            qvl.addWidget(self.chk_stop_on_conv)
            self.chk_skip_seen = QCheckBox("Skip files already processed in this session")
            self.chk_skip_seen.setChecked(True)
            qvl.addWidget(self.chk_skip_seen)
            lv.addWidget(qg)
    
            # Convergence thresholds
            cg = QGroupBox("Convergence Thresholds"); cf = QFormLayout(cg)
            self.sp_lat_cv_thr   = _dspin(0.001, 0.20, 0.020, 0.002, 3)
            self.sp_ax_cv_thr    = _dspin(0.001, 0.20, 0.030, 0.002, 3)
            self.sp_peak_cv_thr  = _dspin(0.001, 0.50, 0.050, 0.005, 3)
            self.sp_min_stable   = _ispin(1, 20, 3)
            self.sp_min_beads_cv = _ispin(50, 5000, 200)
            cf.addRow("CV(σ_lat) target:", self.sp_lat_cv_thr)
            cf.addRow("CV(σ_ax) target:",  self.sp_ax_cv_thr)
            cf.addRow("CV(peak) target:",  self.sp_peak_cv_thr)
            cf.addRow("Min stable volumes:", self.sp_min_stable)
            cf.addRow("Min beads before check:", self.sp_min_beads_cv)
            lv.addWidget(cg)
    
            lv.addStretch()
    
            # Run
            self.inc_btn_run = QPushButton("▶  Start / Continue Training")
            self.inc_btn_run.setMinimumHeight(_pbh)
            self.inc_btn_run.setStyleSheet(
                "QPushButton{background:#50fa7b;color:#1e1e2e;font-weight:bold;"
                "font-size:13px;border-radius:8px;}"
                "QPushButton:hover{background:#a6e3a1;}"
                "QPushButton:disabled{background:#44475a;color:#6272a4;}")
            self.inc_btn_run.clicked.connect(self._inc_run)
            lv.addWidget(self.inc_btn_run)
    
            self.inc_prog = QProgressBar(); self.inc_prog.setRange(0, 100)
            lv.addWidget(self.inc_prog)
            self.inc_lbl_st = QLabel("")
            self.inc_lbl_st.setStyleSheet("color:#8be9fd;font-size:10px;")
            self.inc_lbl_st.setWordWrap(True)
            lv.addWidget(self.inc_lbl_st)
    
            # Bottom actions – row 1: promote button (full width)
            self.inc_btn_use  = QPushButton("✓ Use This Calibration")
            self.inc_btn_use.setEnabled(False)
            self.inc_btn_use.setMinimumHeight(_bh)
            self.inc_btn_use.setStyleSheet(
                "QPushButton{background:#bd93f9;color:#1e1e2e;font-weight:bold;border-radius:6px;}"
                "QPushButton:hover{background:#cba6f7;}"
                "QPushButton:disabled{background:#44475a;color:#6272a4;}")
            self.inc_btn_use.clicked.connect(self._inc_use_calibration)
            lv.addWidget(self.inc_btn_use)
            # Bottom actions – row 2: save
            self.inc_btn_save_json = QPushButton("💾 Save Incremental JSON")
            self.inc_btn_save_json.setMinimumHeight(_bh)
            self.inc_btn_save_json.setEnabled(False)
            self.inc_btn_save_json.clicked.connect(self._inc_save_json)
            lv.addWidget(self.inc_btn_save_json)
    
            _scroll_inc = QScrollArea()
            _scroll_inc.setWidget(left)
            _scroll_inc.setWidgetResizable(True)
            _scroll_inc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            _scroll_inc.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            _scroll_inc.setFixedWidth(450)
            root.addWidget(_scroll_inc)

            # ── Right: convergence plots ─────────────────────────────────────
            if HAS_MPL:
                self.cv_conv = MplCanvas((11, 7))
                root.addWidget(self.cv_conv, stretch=1)
            else:
                root.addWidget(QLabel("matplotlib required"), stretch=1)
    
            return tab
    
        # ── Incremental state helpers ────────────────────────────────────────
        def _inc_new_session(self):
            """Discard accumulated state and start fresh (using current acquisition params)."""
            self._inc_trainer = None
            self._inc_calib   = None
            self.lbl_state_file.setText("New session (no state loaded)")
            self.inc_lbl_st.setText("Ready. Add files and click Run.")
            self.inc_btn_use.setEnabled(False)
            self.inc_btn_save_json.setEnabled(False)
            self.btn_save_state.setEnabled(False)
            self._draw_conv_plots(None)
    
        def _inc_load_state(self):
            path, _ = QFileDialog.getOpenFileName(
                self, "Load Calibration State", "", "JSON State (*.json)")
            if not path:
                return
            try:
                from ..core.calibration import IncrementalCalibrationTrainer
                self._inc_trainer = IncrementalCalibrationTrainer.load_state(
                    path,
                    lat_cv_threshold          = self.sp_lat_cv_thr.value(),
                    ax_cv_threshold           = self.sp_ax_cv_thr.value(),
                    peak_cv_threshold         = self.sp_peak_cv_thr.value(),
                    min_consecutive_stable    = self.sp_min_stable.value(),
                    min_beads_to_converge     = self.sp_min_beads_cv.value(),
                )
                rep = self._inc_trainer.convergence_report()
                self.lbl_state_file.setText(
                    f"Loaded: {os.path.basename(path)}\n"
                    f"  {rep['n_beads_total']} beads / {rep['n_volumes']} volumes")
                self.inc_lbl_st.setText(rep["status_message"])
                self.btn_save_state.setEnabled(True)
                self.inc_btn_use.setEnabled(rep["n_beads_total"] > 0)
                self.inc_btn_save_json.setEnabled(rep["n_beads_total"] > 0)
                self._inc_calib = self._inc_trainer.current_calibration()
                self._draw_conv_plots(self._inc_trainer.convergence_report())
                self.statusBar().showMessage(f"State loaded: {os.path.basename(path)}")
            except Exception as e:
                QMessageBox.critical(self, "Load Error", str(e))
    
        def _inc_save_state(self):
            if not hasattr(self, "_inc_trainer") or self._inc_trainer is None:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Training State", "calib_state.json", "JSON State (*.json)")
            if path:
                self._inc_trainer.save_state(path)
                self.statusBar().showMessage(f"State saved: {path}")
    
        def _inc_add_files(self):
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Add TIFF Stacks", "",
                "TIFF Files (*.tif *.tiff *.ome.tif);;All (*)")
            for p in paths:
                it = QListWidgetItem(os.path.basename(p))
                it.setData(Qt.UserRole, p); it.setToolTip(p)
                self.inc_file_list.addItem(it)
    
        def _inc_remove(self):
            for it in self.inc_file_list.selectedItems():
                self.inc_file_list.takeItem(self.inc_file_list.row(it))
    
        def _inc_paths(self):
            return [self.inc_file_list.item(i).data(Qt.UserRole)
                    for i in range(self.inc_file_list.count())]
    
        # ── Incremental run ──────────────────────────────────────────────────
        def _inc_run(self):
            paths = self._inc_paths()
            if not paths:
                QMessageBox.warning(self, "No files", "Add at least one TIFF stack."); return
    
            # Build or reuse trainer
            if not hasattr(self, "_inc_trainer") or self._inc_trainer is None:
                from ..core.calibration import IncrementalCalibrationTrainer
                # Use acquisition params from main tab
                params = dict(
                    pixel_size_um        = self.sp_px.value(),
                    z_step_um            = self.sp_dz.value(),
                    NA                   = self.sp_na.value(),
                    excitation_wl_um     = self.sp_exwl.value(),
                    emission_wl_um       = self.sp_emwl.value(),
                    detector_mode        = self.cb_det.currentText(),
                    bead_diameter_um     = self.sp_bdiam.value(),
                    detection_threshold  = self.sp_thr.value(),
                    crop_xy_px           = self.sp_cxy.value(),
                    crop_z_steps         = self.sp_cz.value(),
                    max_beads_per_volume = self.sp_mbv.value(),
                    min_amp              = self.sp_minamp.value(),
                    lat_sigma_min        = self.sp_latmin.value(),
                    lat_sigma_max        = self.sp_latmax.value(),
                    ax_sigma_min         = self.sp_axmin.value(),
                    ax_sigma_max         = self.sp_axmax.value(),
                    depth_band_width     = self.sp_dbw.value(),
                    depth_band_min_n     = self.sp_dbn.value(),
                )
                self._inc_trainer = IncrementalCalibrationTrainer.new(
                    params,
                    lat_cv_threshold       = self.sp_lat_cv_thr.value(),
                    ax_cv_threshold        = self.sp_ax_cv_thr.value(),
                    peak_cv_threshold      = self.sp_peak_cv_thr.value(),
                    min_consecutive_stable = self.sp_min_stable.value(),
                    min_beads_to_converge  = self.sp_min_beads_cv.value(),
                )
    
            self.inc_btn_run.setEnabled(False)
            self.inc_prog.setValue(0)
            self.inc_lbl_st.setText("Processing volumes…")
    
            stop_on_conv  = self.chk_stop_on_conv.isChecked()
            skip_seen     = self.chk_skip_seen.isChecked()
            trainer_ref   = self._inc_trainer
    
            self._inc_worker = IncrementalWorker(trainer_ref, paths, stop_on_conv, skip_seen)
            self._inc_worker.progress.connect(lambda f, m: (
                self.inc_prog.setValue(int(f * 100)),
                self.inc_lbl_st.setText(m),
            ))
            self._inc_worker.volume_done.connect(self._inc_on_volume_done)
            self._inc_worker.finished.connect(self._inc_on_finished)
            self._inc_worker.error.connect(self._inc_on_error)
            self._inc_worker.start()
    
        def _inc_on_volume_done(self, rep: dict):
            """Called after each volume — update convergence plot live."""
            self._draw_conv_plots(rep)
    
        def _inc_on_finished(self, calib):
            self._inc_calib = calib
            self.inc_btn_run.setEnabled(True)
            self.inc_btn_use.setEnabled(True)
            self.inc_btn_save_json.setEnabled(True)
            self.btn_save_state.setEnabled(True)
            rep = self._inc_trainer.convergence_report()
            self.inc_lbl_st.setText(rep["status_message"])
            self._draw_conv_plots(rep)
            self.statusBar().showMessage(
                f"Training {'converged' if calib.converged else 'paused'} — "
                f"{calib.n_psf_patches} beads / {calib.n_volumes} volumes")
    
        def _inc_on_error(self, tb):
            self.inc_btn_run.setEnabled(True)
            self.inc_lbl_st.setText("⚠ Error — see Text Report tab")
            self.txt.setPlainText(tb)
            QMessageBox.critical(self, "Incremental Training Error",
                                 tb[:700] + ("…" if len(tb) > 700 else ""))
    
        def _inc_use_calibration(self):
            """Promote incremental calibration to the main result and send to Part 1."""
            if not hasattr(self, "_inc_calib") or self._inc_calib is None:
                return
            self._calib = self._inc_calib
            self.btn_savej.setEnabled(True)
            self.btn_savep.setEnabled(True)
            self.btn_send.setEnabled(True)
            self._draw_plots(self._calib)
            self._draw_table(self._calib)
            self._draw_text(self._calib)
            self.rt.setCurrentIndex(0)   # switch to Plots tab
            self.statusBar().showMessage(
                "Incremental calibration promoted — ready to send to Part 1.")
    
        def _inc_save_json(self):
            if not hasattr(self, "_inc_calib") or self._inc_calib is None:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Incremental Calibration", "psf_calibration_incremental.json",
                "JSON (*.json)")
            if path:
                self._inc_calib.save(path)
                if self.chk_savepsf.isChecked() and \
                        getattr(self._inc_calib, "avg_psf", None) is not None:
                    npy = path.replace(".json", "_avg_psf.npy")
                    import numpy as np
                    np.save(npy, self._inc_calib.avg_psf)
                    self.statusBar().showMessage(f"Saved {path} + {npy}")
                else:
                    self.statusBar().showMessage(f"Saved {path}")
    
        # ── Convergence plots ────────────────────────────────────────────────
        def _draw_conv_plots(self, rep):
            if not HAS_MPL or not hasattr(self, "cv_conv"):
                return
            self.cv_conv.fig.clf()
    
            if rep is None:
                ax = self.cv_conv.fig.add_subplot(1, 1, 1)
                ax.set_facecolor(_PNL)
                ax.text(0.5, 0.5, "No data yet.\nAdd files and click Run.",
                        ha="center", va="center", color=_TXT,
                        transform=ax.transAxes, fontsize=12)
                self.cv_conv.fig.set_facecolor(_BG)
                self.cv_conv.draw()
                return
    
            gs = gridspec.GridSpec(2, 3, self.cv_conv.fig,
                                   hspace=0.50, wspace=0.35,
                                   left=0.07, right=0.97, top=0.91, bottom=0.08)
    
            def ap(r, c, title):
                a = self.cv_conv.fig.add_subplot(gs[r, c])
                a.set_facecolor(_PNL); a.spines[:].set_color(_BORD)
                a.tick_params(colors=_TXT, labelsize=7)
                a.set_title(title, color=_TXT, fontsize=8, fontweight="bold")
                a.xaxis.label.set_color(_TXT); a.yaxis.label.set_color(_TXT)
                return a
    
            vols = list(range(1, len(rep["lat_cv_history"]) + 1))
    
            # 1 σ_lat mean history
            a = ap(0, 0, "σ_lat mean per volume")
            if rep["lat_mean_history"]:
                a.plot(vols, rep["lat_mean_history"], _BLU, "o-", ms=4, lw=1.5)
                a.axhline(rep["lat_mean_history"][-1], color=_BLU, lw=0.6, ls="--", alpha=0.4)
            a.set_xlabel("Volumes added", fontsize=7); a.set_ylabel("σ_lat (µm)", fontsize=7)
    
            # 2 σ_ax mean history
            a = ap(0, 1, "σ_ax mean per volume")
            if rep["ax_mean_history"]:
                a.plot(vols, rep["ax_mean_history"], _MAU, "o-", ms=4, lw=1.5)
                a.axhline(rep["ax_mean_history"][-1], color=_MAU, lw=0.6, ls="--", alpha=0.4)
            a.set_xlabel("Volumes added", fontsize=7); a.set_ylabel("σ_ax (µm)", fontsize=7)
    
            # 3 Peak mean
            a = ap(0, 2, "Bead peak median per volume")
            if rep["peak_mean_history"]:
                a.plot(vols, rep["peak_mean_history"], _GRN, "o-", ms=4, lw=1.5)
            a.set_xlabel("Volumes added", fontsize=7); a.set_ylabel("Median ADU", fontsize=7)
    
            # 4 CV(σ_lat)
            a = ap(1, 0, "CV(σ_lat) — convergence")
            if rep["lat_cv_history"]:
                cv_pct = [v * 100 for v in rep["lat_cv_history"]]
                a.plot(vols, cv_pct, _BLU, "o-", ms=4, lw=1.5, label="CV%")
                a.axhline(rep["lat_target_cv"] * 100, color=_RED, lw=1.2, ls="--",
                          label=f"Target {rep['lat_target_cv']*100:.1f}%")
                if rep.get("convergence_at_vol", -1) > 0:
                    a.axvline(rep["convergence_at_vol"], color=_GRN, lw=1.2, ls=":",
                              label="Converged")
            a.set_xlabel("Volumes added", fontsize=7); a.set_ylabel("CV % (σ_lat)", fontsize=7)
            a.legend(fontsize=6, facecolor=_PNL, edgecolor=_BORD, labelcolor=_TXT)
    
            # 5 CV(σ_ax)
            a = ap(1, 1, "CV(σ_ax) — convergence")
            if rep["ax_cv_history"]:
                cv_pct = [v * 100 for v in rep["ax_cv_history"]]
                a.plot(vols, cv_pct, _MAU, "o-", ms=4, lw=1.5, label="CV%")
                a.axhline(rep["ax_target_cv"] * 100, color=_RED, lw=1.2, ls="--",
                          label=f"Target {rep['ax_target_cv']*100:.1f}%")
                if rep.get("convergence_at_vol", -1) > 0:
                    a.axvline(rep["convergence_at_vol"], color=_GRN, lw=1.2, ls=":",
                              label="Converged")
            a.set_xlabel("Volumes added", fontsize=7); a.set_ylabel("CV % (σ_ax)", fontsize=7)
            a.legend(fontsize=6, facecolor=_PNL, edgecolor=_BORD, labelcolor=_TXT)
    
            # 6 Status summary
            a = ap(1, 2, "Training Status")
            a.axis("off")
            conv_col = _GRN if rep["converged"] else _YEL
            lines = [
                f"Converged: {'YES ✓' if rep['converged'] else 'NO'}",
                f"Beads:     {rep['n_beads_total']}",
                f"Volumes:   {rep['n_volumes']}",
                f"CV σ_lat:  {rep['lat_cv_current']*100:.2f}%",
                f"CV σ_ax:   {rep['ax_cv_current']*100:.2f}%",
            ]
            if rep.get("convergence_at_vol", -1) > 0:
                lines.append(f"Conv at:   vol {rep['convergence_at_vol']}")
            a.text(0.08, 0.90, "\n".join(lines),
                   transform=a.transAxes, color=_TXT, fontsize=9,
                   va="top", fontfamily="monospace",
                   bbox=dict(boxstyle="round,pad=0.4", facecolor="#313244",
                             edgecolor=conv_col, linewidth=1.5))
    
            status_txt = rep.get("status_message", "")
            self.cv_conv.fig.suptitle(
                f"Incremental PSF Calibration — {status_txt}",
                color=_TXT, fontsize=9, fontweight="bold")
            self.cv_conv.draw()
    

    # ──────────────────────────────────────────────────────────────────────
    # Incremental Worker (QThread)
    # ──────────────────────────────────────────────────────────────────────

if HAS_PYSIDE6:
    from PySide6.QtCore import QThread, Signal as _Sig

    class IncrementalWorker(QThread):
        progress   = _Sig(float, str)
        volume_done = _Sig(dict)        # convergence_report() after each volume
        finished   = _Sig(object)       # MeasuredPSFCalibration
        error      = _Sig(str)

        def __init__(self, trainer, paths, stop_on_conv, skip_seen):
            super().__init__()
            self.trainer       = trainer
            self.paths         = paths
            self.stop_on_conv  = stop_on_conv
            self.skip_seen     = skip_seen

        def run(self):
            try:
                n = max(1, len(self.paths))
                for i, path in enumerate(self.paths):
                    frac_base = i / n
                    self.trainer._progress = lambda f, m="", _b=frac_base, _n=n: \
                        self.progress.emit(_b + f / _n, m)
                    result = self.trainer.add_volume(
                        path, skip_if_already_seen=self.skip_seen)
                    rep = self.trainer.convergence_report()
                    self.volume_done.emit(rep)
                    if self.stop_on_conv and self.trainer.state.converged:
                        break
                calib = self.trainer.current_calibration()
                self.finished.emit(calib)
            except Exception:
                import traceback
                self.error.emit(traceback.format_exc())
