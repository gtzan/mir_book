

def evaluate_pitch_tracker(est_f0, ref_f0, name="Pitch Tracker", tolerance_cents=50.0):
    """
    Evaluates an estimated pitch track against a reference pitch track (e.g., pYIN).
    Includes extensive safety checks for empty arrays and empty slices to prevent runtime warnings.
    """
    import numpy as np

    min_len = min(len(ref_f0), len(est_f0))
    if min_len == 0:
        return {
            "name": name,
            "total_voiced_both": 0,
            "rpa": 0.0,
            "rca": 0.0,
            "octave_error": 0.0,
            "mae_hz": 0.0,
            "voicing_recall": 0.0,
            "voicing_false_alarm": 0.0
        }

    ref = ref_f0[:min_len]
    est = est_f0[:min_len]

    # Identify voiced frames
    voiced_ref = ref > 0
    voiced_est = est > 0
    voiced_both = voiced_ref & voiced_est

    total_voiced_ref = np.sum(voiced_ref)
    total_unvoiced_ref = np.sum(~voiced_ref)
    total_voiced_both = np.sum(voiced_both)

    results = {
        "name": name,
        "total_voiced_both": total_voiced_both,
        "rpa": 0.0,
        "rca": 0.0,
        "octave_error": 0.0,
        "mae_hz": 0.0,
        "voicing_recall": 0.0,
        "voicing_false_alarm": 0.0
    }

    # Voicing detection metrics with zero-division safety checks
    if total_voiced_ref > 0:
        results["voicing_recall"] = np.sum(voiced_both) / total_voiced_ref
    else:
        results["voicing_recall"] = 0.0

    if total_unvoiced_ref > 0:
        results["voicing_false_alarm"] = np.sum(~voiced_ref & voiced_est) / total_unvoiced_ref
    else:
        results["voicing_false_alarm"] = 0.0

    if total_voiced_both > 0:
        f_ref = ref[voiced_both]
        f_est = est[voiced_both]

        # Difference in cents
        cents_diff = 1200 * np.log2(f_est / f_ref)
        abs_cents_diff = np.abs(cents_diff)

        # Raw Pitch Accuracy (RPA)
        rpa_mask = abs_cents_diff < tolerance_cents
        results["rpa"] = np.sum(rpa_mask) / total_voiced_both

        # Raw Chroma Accuracy (RCA)
        chroma_diff = np.mod(abs_cents_diff + 600, 1200) - 600
        rca_mask = np.abs(chroma_diff) < tolerance_cents
        results["rca"] = np.sum(rca_mask) / total_voiced_both

        # Octave Errors
        results["octave_error"] = np.sum(rca_mask & ~rpa_mask) / total_voiced_both

        # MAE in Hz (safely checked)
        if len(f_ref) > 0:
            results["mae_hz"] = np.mean(np.abs(f_ref - f_est))
        else:
            results["mae_hz"] = 0.0
    else:
        results["mae_hz"] = 0.0

    return results

def print_evaluation_results(res):
    print(f"=== {res['name']} Evaluation ===")
    print(f"Shared Voiced Frames:      {res['total_voiced_both']}")
    print(f"Raw Pitch Accuracy (RPA):  {res['rpa'] * 100:.2f}%")
    print(f"Raw Chroma Accuracy (RCA): {res['rca'] * 100:.2f}%")
    print(f"Octave Error Rate:         {res['octave_error'] * 100:.2f}%")
    print(f"Mean Absolute Error (MAE): {res['mae_hz']:.2f} Hz")
    print(f"Voicing Recall:            {res['voicing_recall'] * 100:.2f}%")
    print(f"Voicing False Alarm:       {res['voicing_false_alarm'] * 100:.2f}%")
    print("\n")
