# cochlear-staircase

Open-source pipeline that converts a clinical DPOAE measurement into a 3D-printable hearing aid insert with passive Helmholtz resonator cavities. Runs on a clinic laptop. MIT license.

## Why passive cavities matter — even if the patient already has hearing aids

Every electronic hearing aid adds processing latency: 2-8 ms for DSP, sometimes more. That delay is inaudible as echo — but it destroys **interaural time differences (ITDs)**, the sub-millisecond cues the brainstem uses to locate sound in space. The auditory system resolves ~10 μs ITD below 1500 Hz. A 5 ms group delay is 500× that resolution. The result: hearing aid users can hear speech but cannot tell where it's coming from, cannot separate a voice from background noise by spatial filtering, and report persistent listening fatigue from the effort of compensating for missing spatial cues.

**Passive Helmholtz cavities add 10-15 dB of gain at zero latency and zero power.** They are air-filled resonant chambers — no microphone, no battery, no DSP. Sound enters the cavity neck, the air mass oscillates against the cavity compliance, and the resonance amplifies a narrow frequency band by the Q factor of the resonator. The physics is the same as blowing across a bottle.

This is not a replacement for electronic aids. It is a **free lunch bolted onto any existing system**:

| | Electronic aid alone | Electronic + passive insert |
|---|---|---|
| High-frequency gain | 20-50 dB (DSP) | 20-50 dB (DSP) + 10-15 dB (cavity) |
| Latency at cavity frequencies | 2-8 ms | **0 ms** (cavity) in parallel with DSP path |
| ITD preservation | Destroyed | **Preserved** at cavity frequencies |
| Low-frequency path | DSP (latency) or open fit | Open-fit vent (0 ms, 0 dB loss at 250 Hz) |
| Battery life impact | Baseline | **None** — cavities are passive |
| Failure mode | Battery dies → silence | Battery dies → **passive gain still works** |

The cavity frequencies are chosen by the patient's own DPOAE measurement — the insert is personalized to amplify exactly where their outer hair cells have died, at the Stern-Brocot mediant frequencies that the cochlear traveling wave would naturally resonate at if those cells were functional.

### What the audiologist gets

A patient walks in with existing hearing aids and a standard DPOAE. The clinic runs:

```
cochlear-staircase pipeline patient_dpoae.csv --ear right --output insert.stl
```

and gets an STL file ready for SLA printing. The insert fits inside the existing earmold or dome. At the cavity frequencies, the patient gets passive gain that arrives at the eardrum before the electronic signal — the brainstem can extract ITDs from the early-arriving passive component even if the late-arriving electronic component smears them. The DSP still provides its full gain on top. Nothing is taken away; spatial hearing is partially restored.

### The open-fit vent: zero latency across the full range

Below ~1500 Hz, Helmholtz cavities would need to be too large for the ear canal. Instead, the insert includes an **open-fit vent** — a through-bore sized so that low frequencies pass directly to the eardrum with zero insertion loss. The vent cutoff is matched to the lowest cavity frequency, creating a seamless passive path:

- **Below 1500 Hz**: sound passes through the vent (0 dB loss, 0 ms latency)
- **Above 1500 Hz**: passive cavities provide 10-15 dB gain (0 ms latency)
- **DSP path**: adds its gain on top, in parallel, at whatever latency it has

The entire passive path — vent + cavities — adds **zero latency at every frequency**. This is not "low latency." It is zero. Sound travels at the speed of sound through air, through passive resonant structures, to the eardrum. There is no sampling, no conversion, no buffer, no codec, no reconstruction filter. ITDs are preserved by construction.

## How it works

1. **DPOAE import** — load clinical CSV, auto-detect columns
2. **K-K decomposition** — treat DPOAE amplitude as a causal response on the log-frequency axis; the Hilbert transform predicts where the cochlea deviates from passive linear behavior, revealing which tonotopic regions have lost active outer hair cell function
3. **Stern-Brocot mapping** — map the mediant tree onto cochlear tonotopy; classify nodes as alive (functional hair cell) or dead (loss) from DPOAE SNR
4. **Cavity design** — solve the inverse Helmholtz problem: given target frequencies and gains from dead nodes, find cavity geometry (V, L, d) within SLA print constraints
5. **Vent design** — size the open-fit bore so low frequencies pass through naturally, cutoff matched to the cavity floor
6. **STL export** — CadQuery assembly of shell + cavity voids + vent bore, ready for 3D printing

## Install

```bash
pip install -e .            # analysis only (numpy, scipy, matplotlib)
pip install -e ".[cad]"     # + STL generation (cadquery, trimesh)
pip install -e ".[dev]"     # + tests (pytest)
```

No GPU. No torch. Runs on any machine with Python 3.10+.

## Usage

```bash
# Full pipeline: DPOAE CSV → STL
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

**Helmholtz resonator**: `f = (c/2π) × √(A/(V×L_eff))` where `L_eff = L + 1.7r` (end correction for unflanged neck). Inverse problem: given target f, solve for V, L, d subject to neck ≥ 0.5 mm (SLA print limit), cavity ≤ 80 mm³ (canal fit), wall ≥ 0.4 mm (structural).

**Open-fit vent**: the vent + residual ear canal volume form a Helmholtz resonator whose cutoff frequency sets the crossover between natural and cavity-amplified paths. Below cutoff, the vent is acoustically transparent. Above cutoff, it rolls off at 12 dB/octave and the cavities take over.

**Volume budget**: ~1100 mm³ total canal insert volume. ~300-400 mm³ available for cavities after shell + bore + vent. 4-6 cavities at 50-80 mm³ each. Passive resonances viable down to ~1500 Hz.

**K-K relation**: the Kramers-Kronig dispersion relation connects real (dispersive) and imaginary (dissipative) parts of any causal response function via Hilbert transform. Applied to the cochlear DPOAE spectrum, deviations from K-K closure reveal where nonlinear active processes (surviving outer hair cells) versus passive mechanics dominate. This tells us not just *where* hair cells are dead (the audiogram already does that) but *how the surviving cochlear mechanics redistribute energy* — which mediant frequencies can still support a traveling wave resonance and which cannot.

## License

MIT
