# cochlear-staircase

DPOAE-driven passive hearing aid insert design via K-K dispersion and Stern-Brocot mediant mapping.

Converts DPOAE (distortion product otoacoustic emission) clinical measurements into 3D-printable hearing aid inserts with passive Helmholtz resonator cavities tuned to surviving mediant frequencies. The passive cavities provide 10-15 dB of gain at zero latency and zero power, preserving interaural time differences that electronic aids destroy.

## How it works

1. **DPOAE import** — load clinical CSV, auto-detect columns
2. **K-K decomposition** — treat DPOAE amplitude as causal response on log-frequency axis; Hilbert transform predicts where the cochlea deviates from passive linear
3. **Stern-Brocot mapping** — map the mediant tree onto cochlear tonotopy; classify nodes as alive (hair cell functional) or dead (loss) from DPOAE SNR
4. **Cavity design** — solve the inverse Helmholtz problem: given target frequencies and gains from dead nodes, find cavity geometry (V, L, d) within SLA print constraints
5. **STL export** — CadQuery assembly of shell + cavity voids, ready for 3D printing

## Install

```bash
pip install -e .            # analysis only
pip install -e ".[cad]"     # + STL generation
pip install -e ".[dev]"     # + tests
```

## Usage

```bash
# Full pipeline
cochlear-staircase pipeline patient.csv --ear right --output insert.stl

# Step by step
cochlear-staircase analyze patient.csv --plot
cochlear-staircase design patient.csv --canal-diameter 7.5 --output design.json
cochlear-staircase export design.json --output insert.stl

# Analysis only (no CadQuery needed)
cochlear-staircase analyze patient.csv --plot --no-save
```

## Examples

```bash
cochlear-staircase analyze examples/mild_high_freq_loss.csv --plot
cochlear-staircase pipeline examples/moderate_noise_induced.csv
```

## Physics

**Helmholtz resonator**: `f = (c/2π) * sqrt(A/(V*L_eff))` where `L_eff = L + 1.7r` (end correction).

**Volume budget**: ~1100 mm³ total canal insert volume. ~300-400 mm³ available for cavities. 4-6 cavities at 50-80 mm³ each. Resonances viable down to ~1500 Hz; below that, cavities are too large → electronic path (openMHA).

**K-K relation**: the Kramers-Kronig dispersion relation connects real (dispersive) and imaginary (dissipative) parts of any causal response function via Hilbert transform. Applied to the cochlear DPOAE spectrum, deviations from K-K closure reveal where nonlinear active processes (surviving outer hair cells) vs passive mechanics dominate.

## License

MIT
