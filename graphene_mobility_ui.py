#!/usr/bin/env python3
"""PyQt + PyQtGraph UI for graphene FET R(Vg) / Sigma(Vg) plotting and mobility extraction."""
from __future__ import annotations

import sys
from pathlib import Path

try:
    from PyQt6.QtWidgets import (
        QApplication,
        QMainWindow,
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QComboBox,
        QDoubleSpinBox,
        QSpinBox,
        QCheckBox,
        QPushButton,
        QLabel,
        QFileDialog,
        QMessageBox,
        QMenuBar,
        QMenu,
        QGroupBox,
        QGridLayout,
        QHeaderView,
        QAbstractItemView,
        QScrollArea,
        QFrame,
    )
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFont
    from PyQt6.QtGui import QAction
    QT6 = True
except ImportError:
    from PyQt5.QtWidgets import (
        QApplication,
        QMainWindow,
        QWidget,
        QVBoxLayout,
        QHBoxLayout,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QComboBox,
        QDoubleSpinBox,
        QSpinBox,
        QCheckBox,
        QPushButton,
        QLabel,
        QFileDialog,
        QMessageBox,
        QMenuBar,
        QMenu,
        QGroupBox,
        QGridLayout,
        QHeaderView,
        QAbstractItemView,
        QAction,
        QScrollArea,
        QFrame,
    )
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont
    QT6 = False

import pyqtgraph as pg
import numpy as np

from graphene_fet_backend import (
    read_fet_data,
    default_label,
    compute_r_g_sigma,
    dirac_v,
    linear_fit_vg_range,
    mobility_cm2_vs,
    fit_range_branch,
)

# Default color palette (paper-friendly)
DEFAULT_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def _pen(color: str, width: float) -> pg.mkPen:
    return pg.mkPen(color=color, width=width)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Graphene Mobility Plotting")
        self.resize(1100, 750)
        self._files: list[tuple[Path, str, float, float]] = []  # (path, label, L_um, W_um)
        self._build_ui()
        self._apply_plotting_defaults()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # Left: compact tab panel
        tabs = QTabWidget()
        tabs.setMaximumWidth(300)
        scroll_proc = QScrollArea()
        scroll_proc.setWidgetResizable(True)
        frame_none = QFrame.Shape.NoFrame if QT6 else QFrame.NoFrame
        scroll_proc.setFrameShape(frame_none)
        scroll_policy = Qt.ScrollBarPolicy.ScrollBarAlwaysOff if QT6 else Qt.ScrollBarAlwaysOff
        scroll_proc.setHorizontalScrollBarPolicy(scroll_policy)
        scroll_proc.setWidget(self._build_processing_tab())
        tabs.addTab(scroll_proc, "Processing")
        scroll_plot = QScrollArea()
        scroll_plot.setWidgetResizable(True)
        scroll_plot.setFrameShape(frame_none)
        scroll_plot.setHorizontalScrollBarPolicy(scroll_policy)
        scroll_plot.setWidget(self._build_plotting_tab())
        tabs.addTab(scroll_plot, "Plotting")
        main_layout.addWidget(tabs)

        # Right: persistent plot
        self._plot_widget = pg.PlotWidget()
        self._plot_widget.setBackground("w")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        main_layout.addWidget(self._plot_widget, stretch=1)

        self._create_menu()

    def _build_processing_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # File list: path (short), editable label
        file_group = QGroupBox("Files")
        file_layout = QVBoxLayout(file_group)
        file_layout.setSpacing(2)
        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Path", "Label", "L µm", "W µm"])
        stretch = QHeaderView.ResizeMode.Stretch if QT6 else QHeaderView.Stretch
        for c in range(4):
            self._table.horizontalHeader().setSectionResizeMode(c, stretch)
        sel_rows = QAbstractItemView.SelectionBehavior.SelectRows if QT6 else QAbstractItemView.SelectRows
        self._table.setSelectionBehavior(sel_rows)
        self._table.setMaximumHeight(120)
        file_layout.addWidget(self._table)
        btn_layout = QHBoxLayout()
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._add_files)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_selected)
        btn_layout.addWidget(add_btn)
        btn_layout.addWidget(remove_btn)
        file_layout.addLayout(btn_layout)
        layout.addWidget(file_group)

        # Plot type
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Plot:"))
        self._plot_type = QComboBox()
        self._plot_type.addItems(["R(Vg)", "Sigma(Vg)"])
        type_layout.addWidget(self._plot_type)
        layout.addLayout(type_layout)

        # Fit direction
        dir_layout = QHBoxLayout()
        dir_layout.addWidget(QLabel("Fit dir:"))
        self._fit_direction = QComboBox()
        self._fit_direction.addItems(["Forward", "Backward", "Both"])
        dir_layout.addWidget(self._fit_direction)
        layout.addLayout(dir_layout)

        # Fit range (compact)
        fit_group = QGroupBox("Fit Vg")
        fit_layout = QGridLayout(fit_group)
        fit_layout.setSpacing(2)
        fit_layout.addWidget(QLabel("Min:"), 0, 0)
        self._vg_min = QDoubleSpinBox()
        self._vg_min.setRange(-500, 500)
        self._vg_min.setValue(-40)
        self._vg_min.setDecimals(2)
        fit_layout.addWidget(self._vg_min, 0, 1)
        fit_layout.addWidget(QLabel("Max:"), 1, 0)
        self._vg_max = QDoubleSpinBox()
        self._vg_max.setRange(-500, 500)
        self._vg_max.setValue(40)
        self._vg_max.setDecimals(2)
        fit_layout.addWidget(self._vg_max, 1, 1)
        layout.addWidget(fit_group)

        # Geometry (compact)
        geom_group = QGroupBox("Default L,W (new files); tox, εr")
        geom_layout = QGridLayout(geom_group)
        geom_layout.setSpacing(2)
        geom_layout.addWidget(QLabel("L µm:"), 0, 0)
        self._L_um = QDoubleSpinBox()
        self._L_um.setRange(0.1, 1000)
        self._L_um.setValue(30)
        geom_layout.addWidget(self._L_um, 0, 1)
        geom_layout.addWidget(QLabel("W µm:"), 1, 0)
        self._W_um = QDoubleSpinBox()
        self._W_um.setRange(0.1, 1000)
        self._W_um.setValue(5)
        geom_layout.addWidget(self._W_um, 1, 1)
        geom_layout.addWidget(QLabel("tox nm:"), 2, 0)
        self._tox_nm = QDoubleSpinBox()
        self._tox_nm.setRange(1, 2000)
        self._tox_nm.setValue(300)
        geom_layout.addWidget(self._tox_nm, 2, 1)
        geom_layout.addWidget(QLabel("εr:"), 3, 0)
        self._eps_r = QDoubleSpinBox()
        self._eps_r.setRange(1, 20)
        self._eps_r.setValue(3.9)
        self._eps_r.setDecimals(2)
        geom_layout.addWidget(self._eps_r, 3, 1)
        layout.addWidget(geom_group)

        # Mobility + Update
        mob_layout = QHBoxLayout()
        self._show_hole = QCheckBox("Hole")
        self._show_hole.setChecked(True)
        self._show_electron = QCheckBox("Electron")
        self._show_electron.setChecked(True)
        mob_layout.addWidget(self._show_hole)
        mob_layout.addWidget(self._show_electron)
        layout.addLayout(mob_layout)
        update_btn = QPushButton("Update plot")
        update_btn.clicked.connect(self._update_plot)
        layout.addWidget(update_btn)

        self._result_label = QLabel("μ: —")
        self._result_label.setStyleSheet("font-weight: bold; font-size: 9pt;")
        self._result_label.setWordWrap(True)
        layout.addWidget(self._result_label)

        layout.addStretch()
        return w

    def _build_plotting_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Line width
        lw_layout = QHBoxLayout()
        lw_layout.addWidget(QLabel("Line pt:"))
        self._line_width = QDoubleSpinBox()
        self._line_width.setRange(0.5, 5)
        self._line_width.setValue(1.8)
        self._line_width.setSingleStep(0.2)
        lw_layout.addWidget(self._line_width)
        layout.addLayout(lw_layout)

        # Points (scatter)
        points_group = QGroupBox("Points")
        points_layout = QGridLayout(points_group)
        points_layout.setSpacing(2)
        self._show_points = QCheckBox("Show points")
        self._show_points.setChecked(True)
        points_layout.addWidget(self._show_points, 0, 0)
        points_layout.addWidget(QLabel("Size:"), 1, 0)
        self._symbol_size = QDoubleSpinBox()
        self._symbol_size.setRange(0, 20)
        self._symbol_size.setValue(4)
        self._symbol_size.setSingleStep(0.5)
        points_layout.addWidget(self._symbol_size, 1, 1)
        layout.addWidget(points_group)

        # Font sizes (compact)
        font_group = QGroupBox("Font pt")
        font_layout = QGridLayout(font_group)
        font_layout.setSpacing(2)
        font_layout.addWidget(QLabel("Title:"), 0, 0)
        self._font_title = QSpinBox()
        self._font_title.setRange(8, 24)
        self._font_title.setValue(12)
        font_layout.addWidget(self._font_title, 0, 1)
        font_layout.addWidget(QLabel("Axes:"), 1, 0)
        self._font_axes = QSpinBox()
        self._font_axes.setRange(8, 24)
        self._font_axes.setValue(11)
        font_layout.addWidget(self._font_axes, 1, 1)
        font_layout.addWidget(QLabel("Legend:"), 2, 0)
        self._font_legend = QSpinBox()
        self._font_legend.setRange(8, 24)
        self._font_legend.setValue(10)
        font_layout.addWidget(self._font_legend, 2, 1)
        layout.addWidget(font_group)

        # Color palette
        palette_layout = QHBoxLayout()
        palette_layout.addWidget(QLabel("Palette:"))
        self._palette_combo = QComboBox()
        self._palette_combo.addItems(["Default", "Dark", "Pastel", "High contrast"])
        palette_layout.addWidget(self._palette_combo)
        layout.addLayout(palette_layout)

        # Y axis unit (scale)
        yunit_layout = QHBoxLayout()
        yunit_layout.addWidget(QLabel("Y unit:"))
        self._y_unit_combo = QComboBox()
        self._y_unit_combo.addItems(["Auto", "Ω", "kΩ", "MΩ", "mΩ", "S", "mS", "µS", "nS"])
        yunit_layout.addWidget(self._y_unit_combo)
        layout.addLayout(yunit_layout)

        self._grid_check = QCheckBox("Grid")
        self._grid_check.setChecked(True)
        layout.addWidget(self._grid_check)
        self._grid_check.toggled.connect(lambda v: self._plot_widget.showGrid(x=v, y=v, alpha=0.3))

        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self._apply_plotting_and_redraw)
        layout.addWidget(apply_btn)

        layout.addStretch()
        return w

    def _create_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("File")
        open_act = QAction("Add files...", self)
        open_act.triggered.connect(self._add_files)
        file_menu.addAction(open_act)
        export_act = QAction("Export plot (PNG)...", self)
        export_act.triggered.connect(self._export_plot)
        file_menu.addAction(export_act)
        file_menu.addSeparator()
        exit_act = QAction("Exit", self)
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

    def _apply_plotting_defaults(self) -> None:
        self._plot_widget.setLabel("left", "R (Ω)")
        self._plot_widget.setLabel("bottom", "Gate voltage Vg (V)")
        self._plot_widget.getPlotItem().getViewBox().invertY(False)

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select FourProbeFET .data files",
            str(Path.home()),
            "Data (*.data);;All (*)",
        )
        for p in paths:
            path = Path(p)
            if not path.exists():
                continue
            label = default_label(path)
            if any(f[0] == path for f in self._files):
                continue
            self._files.append((path, label, self._L_um.value(), self._W_um.value()))
        self._sync_table()

    def _remove_selected(self) -> None:
        rows = set(i.row() for i in self._table.selectedIndexes())
        self._files = [f for i, f in enumerate(self._files) if i not in rows]
        self._sync_table()

    def _sync_table(self) -> None:
        # Normalize to 4-tuple (path, label, L_um, W_um)
        for i in range(len(self._files)):
            row = self._files[i]
            if len(row) == 2:
                self._files[i] = (row[0], row[1], self._L_um.value(), self._W_um.value())
        self._table.setRowCount(len(self._files))
        for i, row in enumerate(self._files):
            path, label, L, W = row[0], row[1], row[2], row[3]
            self._table.setItem(i, 0, QTableWidgetItem(path.name))
            self._table.setItem(i, 1, QTableWidgetItem(label))
            self._table.setItem(i, 2, QTableWidgetItem(str(L)))
            self._table.setItem(i, 3, QTableWidgetItem(str(W)))
        self._table.resizeColumnsToContents()

    def _get_table_row(self, i: int) -> tuple[str, float, float]:
        """Return (label, L_um, W_um) for row i."""
        it1 = self._table.item(i, 1)
        it2 = self._table.item(i, 2)
        it3 = self._table.item(i, 3)
        label = (it1.text().strip() if it1 else "") or (self._files[i][1] if i < len(self._files) else "")
        try:
            L = float(it2.text().strip()) if it2 and it2.text().strip() else (self._files[i][2] if i < len(self._files) else self._L_um.value())
        except ValueError:
            L = self._L_um.value()
        try:
            W = float(it3.text().strip()) if it3 and it3.text().strip() else (self._files[i][3] if i < len(self._files) else self._W_um.value())
        except ValueError:
            W = self._W_um.value()
        return label, L, W

    def _update_from_table(self) -> None:
        """Sync _files from table (labels and per-trace L, W)."""
        for i in range(min(self._table.rowCount(), len(self._files))):
            label, L, W = self._get_table_row(i)
            path = self._files[i][0]
            self._files[i] = (path, label or self._files[i][1], L, W)

    def _get_palette_colors(self) -> list[str]:
        name = self._palette_combo.currentText()
        if "Dark" in name:
            return ["#2c3e50", "#e74c3c", "#27ae60", "#3498db", "#9b59b6", "#f39c12"]
        if "Pastel" in name:
            return ["#3498db", "#e67e22", "#1abc9c", "#e91e63", "#9c27b0", "#00bcd4"]
        if "High contrast" in name:
            return ["#000000", "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
        return DEFAULT_PALETTE.copy()

    def _apply_plotting_and_redraw(self) -> None:
        self._apply_plot_styling()
        self._update_plot()

    def _apply_plot_styling(self) -> None:
        black = pg.mkColor(0, 0, 0)
        title_font = QFont()
        title_font.setPointSize(self._font_title.value())
        axis_font = QFont()
        axis_font.setPointSize(self._font_axes.value())
        for ax in ("left", "bottom"):
            a = self._plot_widget.getAxis(ax)
            if a:
                a.tickFont = axis_font
                a.setTextPen(black)
                if a.label and hasattr(a.label, "setDefaultTextColor"):
                    a.label.setFont(axis_font)
                    a.label.setDefaultTextColor(black)
        pi = self._plot_widget.getPlotItem()
        if pi and pi.titleLabel and pi.titleLabel.item:
            pi.titleLabel.item.setFont(title_font)
            pi.titleLabel.item.setDefaultTextColor(black)
        self._plot_widget.showGrid(
            x=self._grid_check.isChecked(),
            y=self._grid_check.isChecked(),
            alpha=0.3,
        )

    def _y_scale_and_label(self, plot_r: bool) -> tuple[float, str]:
        """Return (scale factor for y values, unit label) from Y unit combo."""
        u = self._y_unit_combo.currentText().strip()
        if plot_r:
            if u in ("Ω", "kΩ", "MΩ", "mΩ"):
                scale = {"Ω": 1.0, "kΩ": 1e-3, "MΩ": 1e-6, "mΩ": 1e3}[u]
                return scale, u
            return 1.0, "Ω"
        if u in ("S", "mS", "µS", "nS"):
            scale = {"S": 1.0, "mS": 1e3, "µS": 1e6, "nS": 1e9}[u]
            return scale, u
        return 1.0, "S"

    def _update_plot(self) -> None:
        self._update_from_table()
        self._plot_widget.clear()
        self._apply_plot_styling()

        plot_r = self._plot_type.currentIndex() == 0
        vg_min = self._vg_min.value()
        vg_max = self._vg_max.value()
        tox = self._tox_nm.value()
        eps_r = self._eps_r.value()
        show_hole = self._show_hole.isChecked()
        show_electron = self._show_electron.isChecked()
        lw = self._line_width.value()
        colors = self._get_palette_colors()
        fit_dir_choice = self._fit_direction.currentIndex()  # 0=Forward, 1=Backward, 2=Both
        fit_direction_value = None if fit_dir_choice == 2 else (1 if fit_dir_choice == 0 else -1)
        show_pts = self._show_points.isChecked()
        sym_size = self._symbol_size.value()
        y_scale, y_unit_label = self._y_scale_and_label(plot_r)

        label_style = {"color": "#000000"}
        y_axis_label = f"R ({y_unit_label})" if plot_r else f"Σ ({y_unit_label})"
        self._plot_widget.setLabel("left", y_axis_label, **label_style)
        self._plot_widget.setLogMode(False, True if plot_r else False)
        self._plot_widget.setLabel("bottom", "Gate voltage Vg (V)", **label_style)

        color_idx = 0
        results: list[str] = []

        for file_idx, file_row in enumerate(self._files):
            path, label, L_i, W_i = file_row[0], file_row[1], file_row[2], file_row[3]
            try:
                rows = read_fet_data(path)
            except Exception as e:
                results.append(f"{label}: load error — {e}")
                continue
            if not rows:
                continue
            dir_data = compute_r_g_sigma(rows)
            dirac = dirac_v(rows)

            for direction in sorted(dir_data.keys()):
                d = dir_data[direction]
                vg, r_arr, g_arr = d["Vg"], d["R"], d["G"]
                if not vg:
                    continue
                color = colors[color_idx % len(colors)]
                color_idx += 1
                suf = " (fwd)" if direction == 1 else " (bwd)" if direction == -1 else f" (d{direction})"
                curve_label = f"{label}{suf}"

                x = np.array(vg)
                y_raw = np.array(r_arr) if plot_r else np.array(g_arr)
                y = y_raw * y_scale
                self._plot_widget.plot(
                    x, y,
                    pen=_pen(color, lw),
                    symbol="o" if show_pts else None,
                    symbolSize=sym_size if show_pts else 0,
                    name=curve_label,
                )

                # Fit in range only for selected direction (Forward=1, Backward=-1, Both=any)
                if fit_direction_value is not None and direction != fit_direction_value:
                    continue
                fit = linear_fit_vg_range(vg, g_arr, vg_min, vg_max)
                if fit:
                    slope, intercept, r2, vg_fit, g_fit = fit
                    branch = fit_range_branch(dirac, vg_min, vg_max)
                    if (branch == "hole" and not show_hole) or (branch == "electron" and not show_electron):
                        continue
                    mu = mobility_cm2_vs(slope, L_i, W_i, tox, eps_r)
                    dash_style = Qt.PenStyle.DashLine if hasattr(Qt, "PenStyle") else Qt.DashLine
                    legend_fit = f"{curve_label} fit μ={mu:.1f} cm²/Vs"
                    if plot_r:
                        r_fit = [1.0 / gg if gg > 0 else np.nan for gg in g_fit]
                        r_fit_scaled = [r * y_scale for r in r_fit]
                        self._plot_widget.plot(
                            vg_fit, r_fit_scaled,
                            pen=pg.mkPen(color=color, width=lw, style=dash_style),
                            name=legend_fit,
                        )
                    else:
                        g_fit_scaled = [g * y_scale for g in g_fit]
                        self._plot_widget.plot(
                            vg_fit, g_fit_scaled,
                            pen=pg.mkPen(color=color, width=lw, style=dash_style),
                            name=legend_fit,
                        )
                    results.append(f"{label} ({branch}): μ = {mu:.1f} cm²/Vs, R² = {r2:.3f}")

        if results:
            self._result_label.setText("Mobility:\n" + "\n".join(results))
        else:
            self._result_label.setText("Mobility: — (load data and set fit range)")

        black = pg.mkColor(0, 0, 0)
        legend = self._plot_widget.addLegend(
            offset=(10, 10),
            labelTextSize=f"{self._font_legend.value()}pt",
            labelTextColor=black,
        )

    def _export_plot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export plot", "", "PNG (*.png);;All (*)"
        )
        if path:
            self._plot_widget.grab().save(path)
            QMessageBox.information(self, "Export", f"Saved to {path}")


def main() -> int:
    pg.setConfigOptions(antialias=True)
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
