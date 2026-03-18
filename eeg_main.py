import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats
import os

# --- Paths ---
base_path = '/home/rben10/EEG/ds006761'
output_dir = '/home/rben10/EEG/results'
os.makedirs(output_dir, exist_ok=True)

subjects = [f'sub-{i:02d}' for i in range(1, 35)]

# --- Parameters ---
l_freq, h_freq = 1.0, 40.0
rt_min, rt_max = 0.3, 1.5
tmin, tmax = -0.2, 0.6
baseline = (-0.2, 0)
original_sfreq = 2048.0
target_sfreq = 256.0
scale = target_sfreq / original_sfreq

# Time-frequency parameters
freqs = np.arange(2, 41, 1)
n_cycles = freqs / 2.0

# Storage
all_evoked_win = []
all_evoked_loss = []
all_tfr_win = []
all_tfr_loss = []
quality_report = []

# Per-subject theta and beta power values for statistics
# shape will be (n_subjects,) after loop
subj_win_theta = []   # mean theta power 250-400ms per subject
subj_loss_theta = []
subj_win_beta = []    # mean beta power 50-250ms per subject
subj_loss_beta = []

# ==============================================================================
# MAIN LOOP
# ==============================================================================
for sub in subjects:
    sub_path = os.path.join(base_path, sub, 'eeg')
    bdf_file = os.path.join(sub_path, f'{sub}_task-RPS_eeg.bdf')
    tsv_file = os.path.join(sub_path, f'{sub}_task-RPS_events.tsv')

    if not os.path.exists(bdf_file) or not os.path.exists(tsv_file):
        print(f"  Skipping {sub}: files not found")
        continue

    try:
        print(f"\n--- Processing {sub} ---")

        raw = mne.io.read_raw_bdf(bdf_file, preload=False, verbose=False)
        p1_channels = [f'1-A{i}' for i in range(1, 33)] + \
                      [f'1-B{i}' for i in range(1, 33)]
        raw.pick(p1_channels)
        raw.rename_channels({ch: ch.replace('1-', '') for ch in p1_channels})
        raw.load_data(verbose=False)
        raw.resample(target_sfreq, verbose=False)
        raw.filter(l_freq, h_freq, fir_design='firwin', verbose=False)
        raw.set_eeg_reference('average', projection=True, verbose=False)
        raw.apply_proj()

        ica = mne.preprocessing.ICA(n_components=20, random_state=97,
                                     method='fastica')
        ica.fit(raw, verbose=False)
        ica.apply(raw, verbose=False)

        df = pd.read_csv(tsv_file, sep='\t')
        mne_events = []
        rt_rejected = 0

        for idx, row in df.iterrows():
            rt = row['player1_rt']
            outcome = int(row['outcome'])
            sample = int(row['onset_sample'] * scale)
            if rt < rt_min or rt > rt_max:
                rt_rejected += 1
                continue
            if outcome == 2:
                event_id = 1
            elif outcome == 3:
                event_id = 2
            else:
                continue
            mne_events.append([sample, 0, event_id])

        mne_events = np.array(mne_events)
        event_dict = {'Win': 1, 'Loss': 2}
        epochs = mne.Epochs(raw, mne_events, event_dict, tmin, tmax,
                            baseline=baseline, preload=True, verbose=False)
        epochs.drop_bad(reject=dict(eeg=150e-6), verbose=False)
        final_count = len(epochs)

        if final_count < 50:
            print(f"  Skipping {sub}: only {final_count} clean epochs")
            del raw
            continue

        print(f"  Clean epochs: {final_count} "
              f"(Win={len(epochs['Win'])}, Loss={len(epochs['Loss'])})")

        quality_report.append({
            'Subject': sub,
            'Initial_Trials': len(df),
            'RT_Rejected': rt_rejected,
            'Final_Clean_Trials': final_count,
            'Retention_Rate': (final_count / len(df)) * 100
        })

        all_evoked_win.append(epochs['Win'].average())
        all_evoked_loss.append(epochs['Loss'].average())

        print("  Computing TFR...")
        tfr_win = mne.time_frequency.tfr_morlet(
            epochs['Win'], freqs=freqs, n_cycles=n_cycles,
            picks='A19', average=True, return_itc=False, verbose=False)
        tfr_loss = mne.time_frequency.tfr_morlet(
            epochs['Loss'], freqs=freqs, n_cycles=n_cycles,
            picks='A19', average=True, return_itc=False, verbose=False)

        tfr_win.apply_baseline(baseline=(-0.2, 0), mode='logratio',
                               verbose=False)
        tfr_loss.apply_baseline(baseline=(-0.2, 0), mode='logratio',
                                verbose=False)

        all_tfr_win.append(tfr_win)
        all_tfr_loss.append(tfr_loss)

        # ---------------------------------------------------------------
        # Extract per-subject band power for statistics
        # tfr data shape: (1 channel, n_freqs, n_times)
        # ---------------------------------------------------------------
        times_arr = tfr_win.times  # in seconds

        # Theta: 4-8 Hz, 250-400ms
        theta_idx = np.where((freqs >= 4) & (freqs <= 8))[0]
        time_idx_theta = np.where((times_arr >= 0.25) &
                                   (times_arr <= 0.40))[0]
        subj_win_theta.append(
            tfr_win.data[0, theta_idx, :][:, time_idx_theta].mean())
        subj_loss_theta.append(
            tfr_loss.data[0, theta_idx, :][:, time_idx_theta].mean())

        # Beta: 15-20 Hz, 50-250ms
        beta_idx = np.where((freqs >= 15) & (freqs <= 20))[0]
        time_idx_beta = np.where((times_arr >= 0.05) &
                                  (times_arr <= 0.25))[0]
        subj_win_beta.append(
            tfr_win.data[0, beta_idx, :][:, time_idx_beta].mean())
        subj_loss_beta.append(
            tfr_loss.data[0, beta_idx, :][:, time_idx_beta].mean())

        print(f"  TFR done for {sub}")
        del raw, epochs

    except Exception as e:
        print(f"  Failed on {sub}: {str(e)}")
        continue

# ==============================================================================
# GROUP LEVEL
# ==============================================================================
n_subjects = len(all_tfr_win)
print(f"\n\nProcessed {n_subjects} subjects successfully.")

report_df = pd.DataFrame(quality_report)
report_df.to_csv(os.path.join(output_dir, 'quality_report.csv'), index=False)
print(report_df[['Subject', 'Final_Clean_Trials',
                  'Retention_Rate']].to_string())

# --- Grand Average ERP ---
grand_win = mne.combine_evoked(all_evoked_win, weights='equal')
grand_loss = mne.combine_evoked(all_evoked_loss, weights='equal')

fig_erp, ax = plt.subplots(figsize=(10, 4))
times = grand_win.times * 1000
win_data = grand_win.copy().pick('A19').get_data()[0] * 1e6
loss_data = grand_loss.copy().pick('A19').get_data()[0] * 1e6
ax.plot(times, win_data, color='steelblue', linewidth=2, label='Win')
ax.plot(times, loss_data, color='tomato', linewidth=2, label='Loss')
ax.axvline(0, color='black', linestyle='--', linewidth=1,
           label='Feedback onset')
ax.axhline(0, color='black', linewidth=0.5)
ax.axvspan(250, 400, alpha=0.15, color='gray',
           label='FRN window (250-400ms)')
ax.set_xlabel('Time (ms)')
ax.set_ylabel('Amplitude (µV)')
ax.set_title(f'Grand Average ERP at FCz (A19): Win vs Loss\n'
             f'N = {n_subjects} subjects')
ax.legend()
ax.invert_yaxis()
fig_erp.tight_layout()
fig_erp.savefig(os.path.join(output_dir, 'grand_average_erp.png'), dpi=150)
print("\nSaved ERP plot.")

# --- Grand Average TFR ---
grand_tfr_win = mne.combine_evoked(
    [t.copy() for t in all_tfr_win], weights='equal')
grand_tfr_loss = mne.combine_evoked(
    [t.copy() for t in all_tfr_loss], weights='equal')

grand_tfr_diff = grand_tfr_loss.copy()
grand_tfr_diff.data = grand_tfr_loss.data - grand_tfr_win.data

times_tfr = grand_tfr_win.times * 1000

# TFR Win
fig_win, ax_win = plt.subplots(figsize=(10, 5))
grand_tfr_win.plot(picks='A19', axes=ax_win, colorbar=True,
                   title='Grand Average TFR at FCz — Win trials',
                   show=False, verbose=False)
fig_win.savefig(os.path.join(output_dir, 'tfr_win.png'), dpi=150)

# TFR Loss
fig_loss, ax_loss = plt.subplots(figsize=(10, 5))
grand_tfr_loss.plot(picks='A19', axes=ax_loss, colorbar=True,
                    title='Grand Average TFR at FCz — Loss trials',
                    show=False, verbose=False)
fig_loss.savefig(os.path.join(output_dir, 'tfr_loss.png'), dpi=150)

# TFR Difference — annotated with both boxes
fig_diff, ax_diff = plt.subplots(figsize=(10, 5))
grand_tfr_diff.plot(picks='A19', axes=ax_diff, colorbar=True,
                    title=f'TFR Difference (Loss - Win) at FCz | N={n_subjects}\n'
                          'Positive = more power for Loss',
                    show=False, verbose=False)
rect_theta = Rectangle((0.25, 4), 0.15, 4,
                        linewidth=2, edgecolor='white', facecolor='none',
                        linestyle='--', label='Theta (4-8 Hz), 250-400ms')
rect_beta = Rectangle((0.05, 15), 0.20, 5,
                       linewidth=2, edgecolor='yellow', facecolor='none',
                       linestyle='--', label='Beta (15-20 Hz), 50-250ms')
ax_diff.add_patch(rect_theta)
ax_diff.add_patch(rect_beta)
ax_diff.legend(loc='upper right', fontsize=9)
fig_diff.savefig(os.path.join(output_dir,
                               'tfr_diff_annotated.png'), dpi=150)
print("Saved TFR plots.")

# --- Theta line plot ---
theta_idx = np.where((freqs >= 4) & (freqs <= 8))[0]
win_theta_line = grand_tfr_win.data[0, theta_idx, :].mean(axis=0)
loss_theta_line = grand_tfr_loss.data[0, theta_idx, :].mean(axis=0)

fig_theta, ax_theta = plt.subplots(figsize=(10, 4))
ax_theta.plot(times_tfr, win_theta_line, color='steelblue',
              linewidth=2, label='Win')
ax_theta.plot(times_tfr, loss_theta_line, color='tomato',
              linewidth=2, label='Loss')
ax_theta.axvline(0, color='black', linestyle='--', linewidth=1,
                 label='Feedback onset')
ax_theta.axhline(0, color='black', linewidth=0.5)
ax_theta.axvspan(250, 400, alpha=0.15, color='gray',
                 label='FRN window (250-400ms)')
ax_theta.set_xlabel('Time (ms)')
ax_theta.set_ylabel('Log power relative to baseline')
ax_theta.set_title(f'Frontal Midline Theta Power at FCz (4-8 Hz): '
                   f'Win vs Loss | N={n_subjects}')
ax_theta.legend()
fig_theta.tight_layout()
fig_theta.savefig(os.path.join(output_dir,
                                'theta_power_win_vs_loss.png'), dpi=150)

# --- Beta line plot ---
beta_idx = np.where((freqs >= 15) & (freqs <= 20))[0]
win_beta_line = grand_tfr_win.data[0, beta_idx, :].mean(axis=0)
loss_beta_line = grand_tfr_loss.data[0, beta_idx, :].mean(axis=0)

fig_beta, ax_beta = plt.subplots(figsize=(10, 4))
ax_beta.plot(times_tfr, win_beta_line, color='steelblue',
             linewidth=2, label='Win')
ax_beta.plot(times_tfr, loss_beta_line, color='tomato',
             linewidth=2, label='Loss')
ax_beta.axvline(0, color='black', linestyle='--', linewidth=1,
                label='Feedback onset')
ax_beta.axhline(0, color='black', linewidth=0.5)
ax_beta.axvspan(50, 250, alpha=0.15, color='orange',
                label='Beta window (50-250ms)')
ax_beta.set_xlabel('Time (ms)')
ax_beta.set_ylabel('Log power relative to baseline')
ax_beta.set_title(f'Frontal Beta Power at FCz (15-20 Hz): '
                  f'Win vs Loss | N={n_subjects}')
ax_beta.legend()
fig_beta.tight_layout()
fig_beta.savefig(os.path.join(output_dir,
                               'beta_power_win_vs_loss.png'), dpi=150)
print("Saved band power line plots.")

# ==============================================================================
# STATISTICS — paired t-tests across subjects
# ==============================================================================
subj_win_theta = np.array(subj_win_theta)
subj_loss_theta = np.array(subj_loss_theta)
subj_win_beta = np.array(subj_win_beta)
subj_loss_beta = np.array(subj_loss_beta)

# Theta: paired t-test Loss vs Win, 250-400ms
t_theta, p_theta = stats.ttest_rel(subj_loss_theta, subj_win_theta)
theta_diff = subj_loss_theta.mean() - subj_win_theta.mean()

# Beta: paired t-test Loss vs Win, 50-250ms
t_beta, p_beta = stats.ttest_rel(subj_loss_beta, subj_win_beta)
beta_diff = subj_loss_beta.mean() - subj_win_beta.mean()

print("\n" + "="*60)
print("STATISTICAL RESULTS")
print("="*60)
print(f"\nTheta (4-8 Hz), 250-400ms — Loss vs Win:")
print(f"  Mean difference (Loss - Win): {theta_diff:.4f}")
print(f"  t({n_subjects-1}) = {t_theta:.3f}, p = {p_theta:.4f}",
      "***" if p_theta < 0.001 else
      "**" if p_theta < 0.01 else
      "*" if p_theta < 0.05 else
      "(not significant)")

print(f"\nBeta (15-20 Hz), 50-250ms — Loss vs Win:")
print(f"  Mean difference (Loss - Win): {beta_diff:.4f}")
print(f"  t({n_subjects-1}) = {t_beta:.3f}, p = {p_beta:.4f}",
      "***" if p_beta < 0.001 else
      "**" if p_beta < 0.01 else
      "*" if p_beta < 0.05 else
      "(not significant)")

# --- Save stats to file ---
stats_lines = [
    "STATISTICAL RESULTS — Desi_Boyz EEG Project",
    f"N = {n_subjects} subjects",
    "",
    "Theta (4-8 Hz), 250-400ms post-feedback — paired t-test Loss vs Win:",
    f"  Mean difference (Loss - Win): {theta_diff:.4f}",
    f"  t({n_subjects-1}) = {t_theta:.3f}, p = {p_theta:.4f}",
    "",
    "Beta (15-20 Hz), 50-250ms post-feedback — paired t-test Loss vs Win:",
    f"  Mean difference (Loss - Win): {beta_diff:.4f}",
    f"  t({n_subjects-1}) = {t_beta:.3f}, p = {p_beta:.4f}",
]
with open(os.path.join(output_dir, 'stats_results.txt'), 'w') as f:
    f.write('\n'.join(stats_lines))
print("\nSaved stats_results.txt")

# --- Visualise the per-subject data as paired plots ---
fig_stats, axes = plt.subplots(1, 2, figsize=(12, 5))

# Theta paired plot
for i in range(n_subjects):
    axes[0].plot([0, 1],
                 [subj_win_theta[i], subj_loss_theta[i]],
                 color='gray', alpha=0.4, linewidth=1)
axes[0].plot([0, 1],
             [subj_win_theta.mean(), subj_loss_theta.mean()],
             color='black', linewidth=3, marker='o', markersize=8,
             label='Group mean')
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(['Win', 'Loss'])
axes[0].set_ylabel('Mean log power (baseline corrected)')
axes[0].set_title(f'Theta Power (4-8 Hz, 250-400ms)\n'
                  f't({n_subjects-1})={t_theta:.2f}, '
                  f'p={p_theta:.3f}')
axes[0].legend()

# Beta paired plot
for i in range(n_subjects):
    axes[1].plot([0, 1],
                 [subj_win_beta[i], subj_loss_beta[i]],
                 color='gray', alpha=0.4, linewidth=1)
axes[1].plot([0, 1],
             [subj_win_beta.mean(), subj_loss_beta.mean()],
             color='black', linewidth=3, marker='o', markersize=8,
             label='Group mean')
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Win', 'Loss'])
axes[1].set_ylabel('Mean log power (baseline corrected)')
axes[1].set_title(f'Beta Power (15-20 Hz, 50-250ms)\n'
                  f't({n_subjects-1})={t_beta:.2f}, '
                  f'p={p_beta:.3f}')
axes[1].legend()

fig_stats.suptitle(f'Per-Subject Band Power: Win vs Loss | N={n_subjects}',
                   fontsize=13, fontweight='bold')
fig_stats.tight_layout()
fig_stats.savefig(os.path.join(output_dir,
                                'stats_paired_plots.png'), dpi=150)
print("Saved paired statistics plots.")

print(f"\n✓ All done! Results saved to {output_dir}")
print("\nFiles produced:")
print("  - quality_report.csv")
print("  - grand_average_erp.png")
print("  - tfr_win.png")
print("  - tfr_loss.png")
print("  - tfr_diff_annotated.png      ← theta + beta boxes")
print("  - theta_power_win_vs_loss.png")
print("  - beta_power_win_vs_loss.png  ← new")
print("  - stats_paired_plots.png      ← new: per-subject statistics")
print("  - stats_results.txt           ← new: t-test numbers")