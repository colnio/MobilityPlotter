# MobilityPlotter

PyQt + PyQtGraph desktop app for graphene FET mobility: plot R(Vg) or Σ(Vg) from FourProbeFET `.data` files, fit G(Vg) in a chosen Vg range, and compute hole/electron mobility from channel geometry.

## Run

```bash
pip install -r requirements.txt
python graphene_mobility_ui.py
```

If you prefer PyQt5, install `PyQt5` instead of `PyQt6`; the app will use it as fallback.

## Input data

CSV files with columns: `SourceDrainVoltage`, `SourceDrainCurrent`, `GateVoltage`, `GateCurrent`, `ProbeVoltage`, `Direction`, `Timestamp` (e.g. `FourProbeFET_*.data` from a probe-station export).

## Usage

1. **Add files** — File → Add files (or "Add" in the Processing tab). Each file gets a default **label** from the folder name; you can edit **Label**, **L µm**, and **W µm** per trace in the table.
2. **Plot type** — **R(Vg)** (resistance, log Y) or **Sigma(Vg)** (sheet conductance G = 1/R).
3. **Fit dir** — Fit **Forward**, **Backward**, or **Both** sweep directions.
4. **Fit Vg** — **Min** / **Max** gate voltage for the linear fit G = m·Vg + b. Fit curve and mobility use this range.
5. **Geometry** — Default **L**, **W** (µm) for new files; **tox** (nm), **εr** (SiO₂). Per-trace L, W are set in the file table.
6. **Hole / Electron** — Which branch to show; mobility is labeled by branch (fit range vs Dirac).
7. **Update plot** — Reload data, recompute fits, refresh plot. Mobility (μ, cm²/Vs) and R² are shown in the panel and in the legend.
8. **Plotting tab** — Line width, point visibility/size, font sizes, **Y unit** (Ω, kΩ, MΩ, mΩ or S, mS, µS, nS), color palette, grid. **Apply** to refresh.
9. **Export** — File → Export plot (PNG).

## Formula

- **R(Vg)**: R = |Vds/Id|. **Σ(Vg)**: G = 1/R (sheet conductance).
- **Mobility**: μ = (L / (W · Cox)) · |m| with Cox = ε₀·εr/tox (SI). Result in **cm²/Vs**.
