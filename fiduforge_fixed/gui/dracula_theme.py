"""
FiduForge – Dracula Theme for PySide6 (fixed)
===============================================
Fixes: spin box up/down arrows now visible with proper styling.
"""

DRACULA_STYLESHEET = """
/* ===== Global ===== */
QWidget {
    background-color: #282a36;
    color: #f8f8f2;
    font-family: "Segoe UI", "Roboto", "Helvetica Neue", sans-serif;
    font-size: 13px;
}

QMainWindow {
    background-color: #282a36;
}

/* ===== Menu Bar ===== */
QMenuBar {
    background-color: #21222c;
    color: #f8f8f2;
    border-bottom: 1px solid #44475a;
}
QMenuBar::item:selected { background-color: #44475a; }
QMenu {
    background-color: #21222c;
    color: #f8f8f2;
    border: 1px solid #44475a;
}
QMenu::item:selected { background-color: #6272a4; }

/* ===== Tab Widget ===== */
QTabWidget::pane {
    border: 1px solid #44475a;
    background-color: #282a36;
}
QTabBar::tab {
    background-color: #21222c;
    color: #6272a4;
    padding: 8px 20px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid #44475a;
    border-bottom: none;
}
QTabBar::tab:selected {
    background-color: #282a36;
    color: #bd93f9;
    border-bottom: 2px solid #bd93f9;
}
QTabBar::tab:hover { background-color: #44475a; color: #f8f8f2; }

/* ===== Group Box ===== */
QGroupBox {
    border: 1px solid #44475a;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: bold;
    color: #bd93f9;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 8px;
}

/* ===== Sliders ===== */
QSlider::groove:horizontal {
    height: 6px; background: #44475a; border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #bd93f9; width: 16px; height: 16px;
    margin: -5px 0; border-radius: 8px;
}
QSlider::handle:horizontal:hover { background: #ff79c6; }
QSlider::sub-page:horizontal { background: #6272a4; border-radius: 3px; }

/* ===== Spin Boxes – WITH VISIBLE ARROWS ===== */
QSpinBox, QDoubleSpinBox {
    background-color: #21222c;
    color: #f8f8f2;
    border: 1px solid #44475a;
    border-radius: 4px;
    padding: 4px 8px;
    padding-right: 24px;
    min-height: 24px;
    min-width: 80px;
}
QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #bd93f9;
}
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    border-left: 1px solid #44475a;
    border-bottom: 1px solid #44475a;
    border-top-right-radius: 4px;
    background-color: #44475a;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover {
    background-color: #6272a4;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    width: 0; height: 0;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-bottom: 6px solid #f8f8f2;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 22px;
    border-left: 1px solid #44475a;
    border-top: 1px solid #44475a;
    border-bottom-right-radius: 4px;
    background-color: #44475a;
}
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #6272a4;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    width: 0; height: 0;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #f8f8f2;
}

/* ===== Combo Box ===== */
QComboBox {
    background-color: #21222c;
    color: #f8f8f2;
    border: 1px solid #44475a;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 24px;
}
QComboBox:focus { border-color: #bd93f9; }
QComboBox::drop-down {
    border: none;
    background: #44475a;
    width: 24px;
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}
QComboBox::down-arrow {
    width: 0; height: 0;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #f8f8f2;
}
QComboBox QAbstractItemView {
    background-color: #21222c;
    color: #f8f8f2;
    selection-background-color: #6272a4;
}

/* ===== Push Buttons ===== */
QPushButton {
    background-color: #6272a4;
    color: #f8f8f2;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: bold;
    min-height: 28px;
}
QPushButton:hover { background-color: #bd93f9; }
QPushButton:pressed { background-color: #ff79c6; }
QPushButton:disabled { background-color: #44475a; color: #6272a4; }
QPushButton[accent="true"] { background-color: #50fa7b; color: #282a36; }
QPushButton[accent="true"]:hover { background-color: #69ff94; }
QPushButton[danger="true"] { background-color: #ff5555; color: #f8f8f2; }

/* ===== Line Edit ===== */
QLineEdit {
    background-color: #21222c;
    color: #f8f8f2;
    border: 1px solid #44475a;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 24px;
}
QLineEdit:focus { border-color: #bd93f9; }

/* ===== Progress Bar ===== */
QProgressBar {
    background-color: #44475a;
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk { background-color: #bd93f9; border-radius: 4px; }

/* ===== Scroll Bars ===== */
QScrollBar:vertical {
    background: #21222c; width: 10px; border: none;
}
QScrollBar::handle:vertical {
    background: #44475a; border-radius: 5px; min-height: 30px;
}
QScrollBar::handle:vertical:hover { background: #6272a4; }
QScrollBar:horizontal {
    background: #21222c; height: 10px; border: none;
}
QScrollBar::handle:horizontal {
    background: #44475a; border-radius: 5px; min-width: 30px;
}
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }

/* ===== Scroll Area ===== */
QScrollArea { border: none; background: transparent; }

/* ===== Status Bar ===== */
QStatusBar {
    background-color: #21222c;
    color: #6272a4;
    border-top: 1px solid #44475a;
}

/* ===== Splitter ===== */
QSplitter::handle { background-color: #44475a; }
QSplitter::handle:horizontal { width: 3px; }
QSplitter::handle:vertical { height: 3px; }

/* ===== Tool Tip ===== */
QToolTip {
    background-color: #21222c;
    color: #f8f8f2;
    border: 1px solid #bd93f9;
    border-radius: 4px;
    padding: 4px;
}

/* ===== Check Box ===== */
QCheckBox { spacing: 8px; color: #f8f8f2; }
QCheckBox::indicator {
    width: 18px; height: 18px;
    border: 2px solid #44475a;
    border-radius: 3px;
    background: #21222c;
}
QCheckBox::indicator:checked {
    background: #bd93f9; border-color: #bd93f9;
}

/* ===== Radio Button ===== */
QRadioButton { spacing: 8px; color: #f8f8f2; }
QRadioButton::indicator {
    width: 18px; height: 18px;
    border: 2px solid #44475a;
    border-radius: 9px;
    background: #21222c;
}
QRadioButton::indicator:checked {
    background: #bd93f9; border-color: #bd93f9;
}

/* ===== Text Edit ===== */
QTextEdit, QPlainTextEdit {
    background-color: #21222c;
    color: #f8f8f2;
    border: 1px solid #44475a;
    border-radius: 4px;
}
"""
