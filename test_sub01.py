import mne
import numpy as np
import pandas as pd

# --- Paths ---
base_path = '/home/rben10/EEG/ds006761'
sub = 'sub-01'
sub_path = f'{base_path}/{sub}/eeg'
bdf_file = f'{sub_path}/{sub}_task-RPS_eeg.bdf'
tsv_file = f'{sub_path}/{sub}_task-RPS_events.tsv'

# --- Parameters ---
l_freq, h_freq = 1.0, 40.0
rt_min, rt_max = 0.3, 1.5
tmin, tmax = -0.2, 0.6
baseline = (-0.2, 0)
original_sfreq = 2048.0
target_sfreq = 256.0
scale = target_sfreq / original_sfreq  # 0.125

# --- Step 1: Load WITHOUT pulling into RAM yet ---
print("Loading BDF (lazy)...")
raw = mne.io.read_raw_bdf(bdf_file, preload=False, verbose=False)
print(f"Channels in file: {len(raw.ch_names)}")
print(f"Sampling rate: {raw.info['sfreq']} Hz")

# --- Step 2: Pick Player 1 channels FIRST (cuts 128 -> 64 channels) ---
p1_channels = [f'1-A{i}' for i in range(1, 33)] + \
              [f'1-B{i}' for i in range(1, 33)]
raw.pick(p1_channels)
raw.rename_channels({ch: ch.replace('1-', '') for ch in p1_channels})
print(f"Channels after picking Player 1: {len(raw.ch_names)}")

# --- Step 3: Load into RAM (only 64 channels now) ---
print("Loading data into RAM...")
raw.load_data(verbose=False)
print("Loaded.")

# --- Step 3.5: Downsample to 256 Hz ---
# Original is 2048 Hz, we only need up to 40 Hz
# This reduces memory by 8x before filtering
print("Downsampling to 256 Hz...")
raw.resample(target_sfreq, verbose=False)
print(f"Downsampled. New shape: {raw.get_data().shape}")

# --- Step 4: Filter 1-40 Hz ---
print("Filtering 1-40 Hz...")
raw.filter(l_freq, h_freq, fir_design='firwin', verbose=False)
print("Filter done.")

# --- Step 5: Average reference ---
raw.set_eeg_reference('average', projection=True, verbose=False)
raw.apply_proj()
print("Reference set.")

# --- Step 6: ICA ---
print("Running ICA (~30-60 seconds)...")
ica = mne.preprocessing.ICA(n_components=20, random_state=97, method='fastica')
ica.fit(raw, verbose=False)
ica.apply(raw, verbose=False)
print("ICA done.")

# --- Step 7: Read events ---
df = pd.read_csv(tsv_file, sep='\t')
print(f"\nEvents TSV: {len(df)} total trials")
print(f"Outcome counts:\n{df['outcome'].value_counts()}")

mne_events = []
rt_rejected = 0
for idx, row in df.iterrows():
    rt = row['player1_rt']
    outcome = int(row['outcome'])

    # Rescale sample number from original 2048 Hz to downsampled 256 Hz
    sample = int(row['onset_sample'] * scale)

    if rt < rt_min or rt > rt_max:
        rt_rejected += 1
        continue
    if outcome == 2:
        event_id = 1  # Win
    elif outcome == 3:
        event_id = 2  # Loss
    else:
        continue      # Draw

    mne_events.append([sample, 0, event_id])

mne_events = np.array(mne_events)
print(f"\nRT rejected: {rt_rejected}")
print(f"Events kept: {len(mne_events)}")
print(f"  Wins:   {(mne_events[:,2]==1).sum()}")
print(f"  Losses: {(mne_events[:,2]==2).sum()}")

# --- Step 8: Epoch ---
print("\nEpoching...")
event_dict = {'Win': 1, 'Loss': 2}
epochs = mne.Epochs(raw, mne_events, event_dict, tmin, tmax,
                    baseline=baseline, preload=True, verbose=False)
epochs.drop_bad(reject=dict(eeg=150e-6), verbose=False)
print(f"Clean epochs: {len(epochs)}")
print(f"Epoch shape: {epochs.get_data().shape}")
print(f"A19 (FCz) present: {'A19' in epochs.ch_names}")

# --- Step 9: Free raw from RAM ---
del raw
print("\n✓ Sub-01 test passed! Ready to build full pipeline.")