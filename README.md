# 🧠 Your Brain on Rock-Paper-Scissors

### *A hyperscanning EEG study of competitive decision-making, outcome evaluation, and why some people just can't stop throwing rock*

![Python](https://img.shields.io/badge/Python-3.11-blue)
![MNE](https://img.shields.io/badge/MNE--Python-1.10.2-green)
![Subjects](https://img.shields.io/badge/Subjects-22%2F31-orange)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

**Team:** Desi_Boyz — Rustom Bhesania & Aizaz Ali Khan
**Course:** Signal Processing and Analysis of Human Brain Potentials (EEG)
**University:** University of Stuttgart — Institute for Visualization and Interactive Systems
**Supervisor:** Prof. Benedikt Ehinger

---

## What is this?

Two people sit across from each other. They play Rock-Paper-Scissors 480 times. Both of them are wearing EEG caps the entire time.

Why? Because the question isn't *who wins* — it's **what happens in your brain the moment you find out**.

This project analyses a hyperscanning EEG dataset (Moerel et al., 2025) where 31 pairs of participants played competitive RPS while 64-channel EEG was recorded simultaneously from both players. We focused on the **feedback moment** — the instant the outcome (Win / Loss / Draw) is revealed — and asked: what does the brain do differently when you lose?

---

## The Paper's Finding (What We're Replicating)

Moerel et al. found something counterintuitive: **overall match losers were better at remembering what happened last round**, not worse. Their brains kept encoding prior-trial information — their own previous move, their opponent's previous move — long after the round ended. This sounds useful, but in RPS it's actually a liability. Optimal RPS strategy is pure randomness. If you're tracking patterns, you become predictable. You lose more. It's a cognitive trap.

The paper used multivariate LDA decoding to show this. We took a different angle.

---

## Our Approach

Instead of decoding choices, we looked at **outcome evaluation** — the neural response to finding out you won or lost. Specifically:

1. **ERP Analysis** — does the brain produce a Feedback-Related Negativity (FRN) at frontal-central electrode FCz when you lose?
2. **Time-Frequency Analysis** — is that ERP signal driven by an oscillatory burst in the theta (4-8 Hz) or beta (15-20 Hz) band?

---

## The Pipeline

```
Raw BDF (3.2 GB/subject, 2048 Hz, 128 channels)
        ↓
Pick Player 1 channels (64 channels) — before loading into RAM
        ↓
Load into RAM (~1.6 GB)
        ↓
Downsample to 256 Hz — reduces to ~200 MB, justified by 40 Hz filter ceiling
        ↓
Bandpass filter 1–40 Hz (FIR firwin)
        ↓
Average reference
        ↓
ICA artifact removal (20 components, FastICA)
        ↓
Event alignment via BIDS .tsv files
(hardware triggers were corrupted in .bdf — fixed by reading onset_sample directly)
        ↓
Rescale event samples: onset_sample × (256/2048)
        ↓
Epoch: −200ms to +600ms around feedback onset
        ↓
RT-based rejection (0.3s–1.5s) + amplitude rejection (±150 µV)
        ↓
ERP + Morlet wavelet TFR (2–40 Hz, cycles = freq/2)
        ↓
Baseline correction: log-ratio (−200ms to 0ms)
        ↓
Group average + paired t-tests
```

---

## Results

### Finding 1: The FRN Replicates ✅

Across 22 subjects, Loss trials produced a clear **Feedback-Related Negativity** at FCz peaking at approximately **310ms post-feedback**. The Loss condition was consistently more negative than Win across the entire group. Baseline was stable, timing was consistent, and the effect was clean.

![Grand Average ERP](results/grand_average_erp.png)

This confirms that the pipeline is working and that outcome evaluation signals are preserved in this dataset despite the low trial retention.

### Finding 2: No Significant Oscillatory Basis ❌

We hypothesised that the FRN would be driven by a theta burst — a well-documented mechanism in error-monitoring literature. The grand average TFR showed a suggestive pattern (Loss > Win in the 4–8 Hz band around 250–400ms), but a paired t-test across subjects revealed no significant effect:

```
Theta (4-8 Hz, 250-400ms):  t(21) = -0.15, p = 0.882
Beta  (15-20 Hz, 50-250ms): t(21) = -0.10, p = 0.924
```

![TFR Difference](results/tfr_diff_annotated.png)
![Stats Paired Plots](results/stats_paired_plots.png)

We attribute this null result to **low trial retention (~23% average)**. Half of our subjects had fewer than 100 clean epochs, producing noisy TFR estimates that masked any real oscillatory effect. The per-subject paired plots show data going in all directions — classic noise, not effect.

This is an honest null. The grand average looks nice. The statistics say no. We report both.

---

## Dataset

**Moerel et al. (2025) — Neural decoding of competitive decision-making in Rock-Paper-Scissors**
DOI: https://doi.org/10.1101/2025.01.09.632285
OpenNeuro: ds006761

- 62 participants, 31 dyads
- 480 trials per participant
- 64-channel BioSemi ActiveTwo, 2048 Hz
- BIDS format
- ~3.2 GB per subject raw (~100 GB total)

Download via git-annex:
```bash
git clone https://github.com/OpenNeuroDatasets/ds006761.git
cd ds006761
git annex get .
```

---

## Repo Structure

```
Desi_Boyz/
├── eeg_main.py          ← full pipeline: preprocessing + ERP + TFR + stats
├── test_sub01.py        ← single-subject sanity check script
├── results/
│   ├── grand_average_erp.png          ← the FRN
│   ├── tfr_win.png                    ← TFR for Win trials
│   ├── tfr_loss.png                   ← TFR for Loss trials
│   ├── tfr_diff_annotated.png         ← Loss - Win difference map
│   ├── theta_power_win_vs_loss.png    ← theta line plot
│   ├── beta_power_win_vs_loss.png     ← beta line plot
│   ├── stats_paired_plots.png         ← per-subject paired plots
│   ├── stats_results.txt              ← t-test numbers
│   └── quality_report.csv            ← trial retention per subject
└── README.md
```

---

## How to Run

### Environment setup
```bash
conda create -n eeg python=3.11
conda activate eeg
pip install mne numpy pandas matplotlib scipy scikit-learn
```

### Change the base path
At the top of `eeg_main.py`:
```python
base_path = '/your/path/to/ds006761'
output_dir = '/your/path/to/results'
```

### Single subject test (run this first)
```bash
python test_sub01.py
```
Expected output: 282 clean epochs for sub-01. Takes ~2 minutes.

### Full cohort
```bash
python eeg_main.py
```
Runtime: ~60–90 minutes for 22 subjects.
RAM required: ~4 GB free minimum (3.2 GB raw BDF loaded one subject at a time).

> **Note for low-RAM machines:** The script lazily loads each BDF, picks Player 1 channels first (128 → 64), then downsamples 2048 → 256 Hz before pulling into RAM. This keeps peak usage under 2 GB per subject.

---

## Limitations

- **Trial retention (~23% average)** — RT-based rejection combined with amplitude rejection dropped most trials for many subjects. This is the main bottleneck for the TFR analysis.
- **Automatic ICA** — we did not manually inspect and label ICA components. Eye/heartbeat removal was automatic, which may be overly conservative or insufficiently precise depending on the subject.
- **No multiple comparison correction** — the TFR difference maps are uncorrected. A cluster-based permutation test would be needed before making strong claims about any specific time-frequency region.
- **Player 1 only** — the hyperscanning aspect (inter-brain synchrony) was not analysed. That's a future direction.

---

## What We Learned

Running EEG on a 3.2 GB/subject dataset on a 16 GB RAM laptop requires you to think carefully about every byte. Downsampling before filtering. Picking channels before loading. Rescaling event samples after resampling. None of this is in the MNE tutorials.

The bigger lesson: a clean null result reported honestly is better science than a messy positive result reported carelessly. The FRN is real. The theta hypothesis is unconfirmed. Both are worth saying.

---

## References

Moerel, D. et al. (2025). Neural decoding of competitive decision-making in Rock-Paper-Scissors. *bioRxiv*. https://doi.org/10.1101/2025.01.09.632285

Gramfort, A. et al. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.

Gehring, W.J. & Willoughby, A.R. (2002). The medial frontal cortex and the rapid processing of monetary gains and losses. *Science*, 295(5563), 2279–2282.

Cohen, M.X. (2014). *Analyzing Neural Time Series Data.* MIT Press.

---

*Built with MNE-Python, NumPy, SciPy, and a lot of RAM anxiety.*
*Desi_Boyz — Stuttgart, 2026*
