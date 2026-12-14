

import os
import glob
import time
import librosa
import numpy as np
import pandas as pd
import concurrent.futures


from pitch_extractors import improved_pitch_zcrs
from pitch_extractors import pitch_zcrs
from pitch_extractors import pitch_fft
from pitch_extractors import pitch_acr
from pitch_extractors import pitch_rabiner_acr
from pitch_extractors import adaptive_steep_zcr
from pitch_extractors import pitch_sac
from pitch_extractors import pitch_track
from pitch_evaluation import evaluate_pitch_tracker, print_evaluation_results



import librosa


# Gather all WAV files
vocadito_dir = '/Users/gtzan/datasets/vocadito/'
all_wav_files = sorted(glob.glob(os.path.join(vocadito_dir, '**', '*.wav'), recursive=True))

# Standardized mapping: ID (int) -> File Path (str)
vocadito_dataset = {idx: filepath for idx, filepath in enumerate(all_wav_files)}
srate = 44100


def process_single_file_by_id(file_id):
    try:
        # Load truncated audio using the standardized dataset loader
        if file_id not in vocadito_dataset:
            raise ValueError(f"ID {file_id} not found in the dataset!")
        filepath = vocadito_dataset[file_id]
        srate = 44100
        duration = 10 
        y, sr = librosa.load(filepath, sr=srate, duration=duration)        
        fmin = librosa.note_to_hz('C2')
        fmax = librosa.note_to_hz('C7')
        hopSize = 256
        winSize = 2048

        # Define the estimators to benchmark, now including SAC
        estimators = {
            "Baseline ZCR": pitch_zcrs,
            "Improved ZCR": improved_pitch_zcrs,
            "Basic Autocorrelation": pitch_acr,
            "Rabiner Autocorrelation": pitch_rabiner_acr,
            "Adaptive Steep ZCR": adaptive_steep_zcr,
        }
        # Generate reference
        f0_pyin, _, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hopSize)
        ref_f0 = np.nan_to_num(f0_pyin, nan=0.0)

        file_results = {}
        for name, estimator in estimators.items():
            amp_track, est_f0 = pitch_track(y, srate, hopSize, winSize, estimator)
            eval_metrics = evaluate_pitch_tracker(est_f0, ref_f0, name=name)
            file_results[name] = eval_metrics
        return file_results
        
    except Exception as e:
        return {}



# Protect the script's entry point:
if __name__ == '__main__':
    cell_start_time = time.time()

    # 1. Map subset of dataset file IDs to run the benchmark
    subset_file_ids = list(vocadito_dataset.keys())[:5]
    max_duration = 10.0  # Limit to 10 seconds per file for fast processing

    # Safe wrapper around individual estimators
    def safe_estimator_call(pitch_extractor, frame, srate):
        try:
            res = pitch_extractor(frame, srate)
            if isinstance(res, (tuple, list, np.ndarray)):
                val = res[0]
            else:
                val = res
            if np.isnan(val) or np.isinf(val):
                return 0.0
            return val
        except (ZeroDivisionError, Exception):
            return 0.0


    # Define the estimators to benchmark, now including SAC
    estimators = {
        "Baseline ZCR": pitch_zcrs,
        "Improved ZCR": improved_pitch_zcrs,
        "Basic Autocorrelation": pitch_acr,
        "Rabiner Autocorrelation": pitch_rabiner_acr,
        "Adaptive Steep ZCR": adaptive_steep_zcr,
    }


    # Initialize performance accumulators
    results_accumulator = {name: [] for name in estimators.keys()}

    print(f"Found {len(vocadito_dataset)} audio files mapped in dataset.")
    print(f"Benchmarking estimators in PARALLEL on {len(subset_file_ids)} files...")

    print(subset_file_ids)
    
    # Process files concurrently using ProcessPoolExecutor
    with concurrent.futures.ProcessPoolExecutor() as executor:
        future_to_id = {executor.submit(process_single_file_by_id, fid): fid for fid in subset_file_ids}
        for future in concurrent.futures.as_completed(future_to_id):
            file_id = future_to_id[future]
            file_results = future.result()
        for name, metrics in file_results.items():
            if metrics:
                results_accumulator[name].append(metrics)

    # 3. Aggregate results across files
    final_report = []
    for name in estimators.keys():
        metrics_list = results_accumulator[name]
        if len(metrics_list) == 0:
            continue

        avg_rpa = np.mean([m['rpa'] for m in metrics_list]) * 100
        avg_rca = np.mean([m['rca'] for m in metrics_list]) * 100
        avg_mae = np.mean([m['mae_hz'] for m in metrics_list])
        avg_recall = np.mean([m['voicing_recall'] for m in metrics_list]) * 100
        avg_fa = np.mean([m['voicing_false_alarm'] for m in metrics_list]) * 100

        final_report.append({
            "Algorithm": name,
            "Average RPA (%)": round(avg_rpa, 2),
            "Average RCA (%)": round(avg_rca, 2),
            "Average MAE (Hz)": round(avg_mae, 2),
            "Voicing Recall (%)": round(avg_recall, 2),
            "Voicing False Alarm (%)": round(avg_fa, 2)
        })

    df_vocadito_benchmark = pd.DataFrame(final_report)
    print(df_vocadito_benchmark)
    cell_end_time = time.time()
    print(f"\nParallel benchmark completed in: {cell_end_time - cell_start_time:.2f} seconds")


