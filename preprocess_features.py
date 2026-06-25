from __future__ import annotations
import argparse
import json
import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

# Set the base directory directly to your data drive path
BASE_DIR = Path(r"D:\dataset\d")

# Set up local cache directories inside your specific folder path
os.environ.setdefault("NUMBA_CACHE_DIR", str(BASE_DIR / "outputs" / "cache" / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / "outputs" / "cache" / "matplotlib"))

Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, filtfilt

try:
    import noisereduce as nr
except ImportError:
    nr = None

@dataclass(frozen=True)
class PipelineConfig:
    target_sr: int = 16000
    top_db: int = 40
    min_segment_sec: float = 0.5
    max_segment_sec: float = 12.0
    frame_length: int = 2048
    hop_length: int = 512
    n_mfcc: int = 13
    pre_emphasis: float = 0.97
    bandpass_low_hz: float = 80.0
    bandpass_high_hz: float = 7600.0
    noise_reduce: bool = True
    fast_pitch: bool = True

def safe_stat(values: np.ndarray, fn, default: float = 0.0) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return default
    return float(fn(values))

def load_audio(path: Path, target_sr: int) -> tuple[np.ndarray, int, int]:
    audio, original_sr = librosa.load(path, sr=None, mono=True)
    if original_sr != target_sr:
        audio = librosa.resample(audio, orig_sr=original_sr, target_sr=target_sr)
    return audio.astype(np.float32), target_sr, original_sr

def peak_normalize(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    max_abs = np.max(np.abs(audio)) if audio.size else 0.0
    if max_abs < 1e-8:
        return audio.astype(np.float32)
    return (audio / max_abs * peak).astype(np.float32)

def bandpass_filter(audio: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyquist = sr / 2.0
    high_hz = min(high_hz, nyquist - 1.0)
    if low_hz <= 0 or high_hz <= low_hz:
        return audio
    b, a = butter(4, [low_hz / nyquist, high_hz / nyquist], btype="band")
    return filtfilt(b, a, audio).astype(np.float32)

def reduce_stationary_noise(audio: np.ndarray, sr: int, enabled: bool) -> np.ndarray:
    if not enabled or nr is None:
        return audio
    return nr.reduce_noise(y=audio, sr=sr, stationary=False, prop_decrease=0.75).astype(np.float32)

def preprocess_audio(audio: np.ndarray, sr: int, config: PipelineConfig) -> np.ndarray:
    audio = librosa.util.normalize(audio)
    audio = librosa.effects.preemphasis(audio, coef=config.pre_emphasis)
    audio = bandpass_filter(audio, sr, config.bandpass_low_hz, config.bandpass_high_hz)
    audio = reduce_stationary_noise(audio, sr, config.noise_reduce)
    audio, _ = librosa.effects.trim(audio, top_db=config.top_db)
    return peak_normalize(audio)

def split_long_segment(segment: np.ndarray, sr: int, max_segment_sec: float) -> list[tuple[int, np.ndarray]]:
    max_samples = int(max_segment_sec * sr)
    if len(segment) <= max_samples:
        return [(0, segment)]
    return [(i, segment[i : i + max_samples]) for i in range(0, len(segment), max_samples)]

def segment_audio(audio: np.ndarray, sr: int, config: PipelineConfig) -> list[tuple[int, int, np.ndarray]]:
    intervals = librosa.effects.split(
        audio,
        top_db=config.top_db,
        frame_length=config.frame_length,
        hop_length=config.hop_length,
    )
    min_samples = int(config.min_segment_sec * sr)
    segments: list[tuple[int, int, np.ndarray]] = []
    for start, end in intervals:
        raw_segment = audio[start:end]
        for offset, piece in split_long_segment(raw_segment, sr, config.max_segment_sec):
            if len(piece) >= min_samples:
                piece_start = start + offset
                piece_end = piece_start + len(piece)
                segments.append((piece_start, piece_end, piece.astype(np.float32)))
    return segments

def estimate_snr_db(audio: np.ndarray, frame_length: int, hop_length: int) -> float:
    if len(audio) < frame_length:
        return 0.0
    frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
    energies = np.mean(frames**2, axis=0)
    if energies.size == 0:
        return 0.0
    noise = np.percentile(energies, 10)
    signal = np.mean(energies)
    return float(10.0 * np.log10((signal + 1e-12) / (noise + 1e-12)))

def hnr_autocorr(segment: np.ndarray, sr: int) -> float:
    if len(segment) < sr * 0.05:
        return 0.0
    y = segment - np.mean(segment)
    n = 1 << (2 * len(y) - 1).bit_length()
    spectrum = np.fft.rfft(y, n=n)
    corr = np.fft.irfft(spectrum * np.conj(spectrum), n=n)[: len(y)]
    if corr[0] <= 1e-12:
        return 0.0
    min_lag = max(1, int(sr / 400))
    max_lag = min(len(corr) - 1, int(sr / 60))
    if max_lag <= min_lag:
        return 0.0
    peak = np.max(corr[min_lag:max_lag]) / corr[0]
    peak = float(np.clip(peak, 1e-6, 0.999999))
    return float(10.0 * np.log10(peak / (1.0 - peak)))

def pitch_stats(segment: np.ndarray, sr: int, config: PipelineConfig) -> tuple[np.ndarray, dict[str, float]]:
    fmin = librosa.note_to_hz("C2")
    fmax = librosa.note_to_hz("C7")
    if config.fast_pitch:
        f0 = librosa.yin(
            segment,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=config.frame_length,
            hop_length=config.hop_length,
        )
        rms = librosa.feature.rms(y=segment, frame_length=config.frame_length, hop_length=config.hop_length)[0]
        voiced_mask = np.isfinite(f0) & (rms > np.percentile(rms, 35))
        voiced_f0 = f0[voiced_mask]
        voiced_ratio = float(np.mean(voiced_mask)) if voiced_mask.size else 0.0
        voicing_prob_mean = voiced_ratio
    else:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            segment,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=config.frame_length,
            hop_length=config.hop_length,
        )
        voiced_f0 = f0[np.isfinite(f0)]
        voiced_ratio = safe_stat(voiced_flag.astype(float), np.mean) if voiced_flag is not None else 0.0
        voicing_prob_mean = safe_stat(voiced_prob, np.mean)

    stats = {
        "f0_mean": safe_stat(voiced_f0, np.mean),
        "f0_std": safe_stat(voiced_f0, np.std),
        "f0_min": safe_stat(voiced_f0, np.min),
        "f0_max": safe_stat(voiced_f0, np.max),
        "f0_range": safe_stat(voiced_f0, np.max) - safe_stat(voiced_f0, np.min),
        "voiced_ratio": voiced_ratio,
        "voicing_prob_mean": voicing_prob_mean,
    }
    return voiced_f0, stats

def jitter_from_f0(f0_values: np.ndarray) -> float:
    f0_values = f0_values[np.isfinite(f0_values)]
    if f0_values.size < 3:
        return 0.0
    periods = 1.0 / f0_values
    return float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-12))

def shimmer_from_rms(segment: np.ndarray, frame_length: int, hop_length: int) -> float:
    rms = librosa.feature.rms(y=segment, frame_length=frame_length, hop_length=hop_length)[0]
    rms = rms[rms > 1e-8]
    if rms.size < 3:
        return 0.0
    return float(np.mean(np.abs(np.diff(rms))) / (np.mean(rms) + 1e-12))

def add_summary_features(row: dict[str, float], prefix: str, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=float)
    row[f"{prefix}_mean"] = safe_stat(values, np.mean)
    row[f"{prefix}_std"] = safe_stat(values, np.std)
    row[f"{prefix}_min"] = safe_stat(values, np.min)
    row[f"{prefix}_max"] = safe_stat(values, np.max)
    row[f"{prefix}_median"] = safe_stat(values, np.median)

def extract_segment_features(
    segment: np.ndarray,
    sr: int,
    file_id: str,
    segment_index: int,
    start_sec: float,
    end_sec: float,
    config: PipelineConfig,
) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {
        "file_id": file_id,
        "segment_index": segment_index,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": end_sec - start_sec,
    }
    
    # 1. RMS Energy
    rms = librosa.feature.rms(y=segment, frame_length=config.frame_length, hop_length=config.hop_length)[0]
    add_summary_features(row, "rms", rms)
    
    # 2. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(segment, frame_length=config.frame_length, hop_length=config.hop_length)[0]
    add_summary_features(row, "zcr", zcr)
    
    # 3. Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        y=segment, sr=sr, n_fft=config.frame_length, hop_length=config.hop_length
    )[0]
    add_summary_features(row, "spectral_centroid", centroid)
    
    # 4. Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        y=segment, sr=sr, n_fft=config.frame_length, hop_length=config.hop_length
    )[0]
    add_summary_features(row, "spectral_bandwidth", bandwidth)
    
    # 5. Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=segment, sr=sr, n_fft=config.frame_length, hop_length=config.hop_length
    )[0]
    add_summary_features(row, "spectral_rolloff", rolloff)
    
    # 6. Spectral Flatness
    flatness = librosa.feature.spectral_flatness(y=segment, n_fft=config.frame_length, hop_length=config.hop_length)[0]
    add_summary_features(row, "spectral_flatness", flatness)
    
    # Spectral Contrast
    contrast = librosa.feature.spectral_contrast(
        y=segment, sr=sr, n_fft=config.frame_length, hop_length=config.hop_length
    )
    for idx in range(contrast.shape[0]):
        row[f"spectral_contrast_{idx + 1}_mean"] = safe_stat(contrast[idx], np.mean)

    # Mel-Frequency Cepstral Coefficients (MFCC 1 to 13)
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=sr,
        n_mfcc=config.n_mfcc,
        n_fft=config.frame_length,
        hop_length=config.hop_length,
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    for idx in range(config.n_mfcc):
        row[f"mfcc_{idx + 1}_mean"] = safe_stat(mfcc[idx], np.mean)
        row[f"mfcc_{idx + 1}_std"] = safe_stat(mfcc[idx], np.std)
        row[f"delta_mfcc_{idx + 1}_mean"] = safe_stat(delta[idx], np.mean)
        row[f"delta2_mfcc_{idx + 1}_mean"] = safe_stat(delta2[idx], np.mean)

    # Prosodic Features (Pitch, Jitter, Shimmer, HNR)
    f0_values, f0_row = pitch_stats(segment, sr, config)
    row.update(f0_row)
    row["jitter_rel"] = jitter_from_f0(f0_values)
    row["shimmer_rel"] = shimmer_from_rms(segment, config.frame_length, config.hop_length)
    row["hnr_db"] = hnr_autocorr(segment, sr)
    row["snr_db"] = estimate_snr_db(segment, config.frame_length, config.hop_length)

    return row

def aggregate_recording_features(segment_df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        col
        for col in segment_df.select_dtypes(include=[np.number]).columns
        if col not in {"segment_index", "start_sec", "end_sec"}
    ]
    rows = []
    for file_id, group in segment_df.groupby("file_id", sort=True):
        row: dict[str, float | int | str] = {
            "file_id": file_id,
            "num_segments": int(len(group)),
            "total_speech_sec": float(group["duration_sec"].sum()),
        }
        for col in numeric_cols:
            values = group[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = safe_stat(values, np.mean)
            row[f"{col}_std"] = safe_stat(values, np.std)
            row[f"{col}_min"] = safe_stat(values, np.min)
            row[f"{col}_max"] = safe_stat(values, np.max)
        rows.append(row)
    return pd.DataFrame(rows)

def save_diagnostic_plot(original: np.ndarray, cleaned: np.ndarray, sr: int, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)
    librosa.display.waveshow(original, sr=sr, ax=axes[0])
    axes[0].set_title(f"{title} original")
    librosa.display.waveshow(cleaned, sr=sr, ax=axes[1])
    axes[1].set_title(f"{title} cleaned")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def compute_mfcc(audio: np.ndarray, sr: int, config: PipelineConfig) -> np.ndarray:
    return librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=config.n_mfcc,
        n_fft=config.frame_length,
        hop_length=config.hop_length,
    )

def save_mfcc_comparison_plots(
    original: np.ndarray,
    cleaned: np.ndarray,
    sr: int,
    out_dir: Path,
    title: str,
    config: PipelineConfig,
 ) -> None:
    original_mfcc = compute_mfcc(original, sr, config)
    cleaned_mfcc = compute_mfcc(cleaned, sr, config)
    original_mean = np.mean(original_mfcc, axis=1)
    cleaned_mean = np.mean(cleaned_mfcc, axis=1)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    img0 = librosa.display.specshow(
        original_mfcc, x_axis="time", sr=sr, hop_length=config.hop_length, ax=axes[0]
    )
    axes[0].set_title(f"{title} original MFCC")
    axes[0].set_ylabel("MFCC")
    img1 = librosa.display.specshow(
        cleaned_mfcc, x_axis="time", sr=sr, hop_length=config.hop_length, ax=axes[1]
    )
    axes[1].set_title(f"{title} cleaned MFCC")
    axes[1].set_ylabel("MFCC")
    axes[1].set_xlabel("Time")
    fig.colorbar(img0, ax=axes[0], format="%+2.0f")
    fig.colorbar(img1, ax=axes[1], format="%+2.0f")
    fig.tight_layout()
    fig.savefig(out_dir / f"{title}_mfcc_heatmap_comparison.png", dpi=160)
    plt.close(fig)

    coeffs = np.arange(1, config.n_mfcc + 1)
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(coeffs - width / 2, original_mean, width=width, label="Original")
    ax.bar(coeffs + width / 2, cleaned_mean, width=width, label="Cleaned")
    ax.set_title(f"{title} MFCC mean coefficient comparison")
    ax.set_xlabel("MFCC coefficient")
    ax.set_ylabel("Mean value")
    ax.set_xticks(coeffs)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / f"{title}_mfcc_mean_comparison.png", dpi=160)
    plt.close(fig)

def add_snr_ratio_columns(report_df: pd.DataFrame) -> pd.DataFrame:
    report_df = report_df.copy()
    report_df["snr_improvement_db"] = report_df["cleaned_snr_db"] - report_df["original_snr_db"]
    report_df["snr_linear_ratio"] = 10 ** (report_df["snr_improvement_db"] / 10.0)
    report_df["snr_improvement_percent"] = (report_df["snr_linear_ratio"] - 1.0) * 100.0
    return report_df

def save_snr_comparison_plot(report_df: pd.DataFrame, out_path: Path) -> None:
    labels = report_df["file_id"].astype(str).to_numpy()
    x = np.arange(len(labels))
    width = 0.34

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].bar(x - width / 2, report_df["original_snr_db"], width=width, label="Original SNR")
    axes[0].bar(x + width / 2, report_df["cleaned_snr_db"], width=width, label="Cleaned SNR")
    axes[0].set_ylabel("SNR (dB)")
    axes[0].set_title("Original vs cleaned SNR")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, report_df["snr_linear_ratio"], color="#2f7d6d")
    axes[1].axhline(1.0, color="black", linewidth=1)
    axes[1].set_ylabel("Cleaned/original SNR ratio")
    axes[1].set_xlabel("Recording")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def process_dataset(
    input_dir: Path,
    output_dir: Path,
    config: PipelineConfig,
    save_cleaned_audio: bool,
    save_segments: bool,
    save_plots: bool,
) -> None:
    cleaned_dir = output_dir / "cleaned_audio"
    segment_dir = output_dir / "segments"
    feature_dir = output_dir / "features"
    plot_dir = output_dir / "plots"
    for directory in [cleaned_dir, segment_dir, feature_dir, plot_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    segment_rows = []
    report_rows = []
    wav_files = sorted(input_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files found in target folder: {input_dir.resolve()}")

    for audio_path in wav_files:
        print(f"Processing {audio_path.name}", flush=True)
        original, sr, original_sr = load_audio(audio_path, config.target_sr)
        cleaned = preprocess_audio(original, sr, config)
        segments = segment_audio(cleaned, sr, config)

        file_id = audio_path.stem
        if save_cleaned_audio:
            sf.write(cleaned_dir / f"{file_id}_cleaned.wav", cleaned, sr)

        if save_plots:
            save_diagnostic_plot(original, cleaned, sr, plot_dir / f"{file_id}_waveform.png", file_id)
            save_mfcc_comparison_plots(original, cleaned, sr, plot_dir, file_id, config)

        for index, (start, end, segment) in enumerate(segments, start=1):
            start_sec = start / sr
            end_sec = end / sr
            if save_segments:
                sf.write(segment_dir / f"{file_id}_segment_{index:03d}.wav", segment, sr)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                segment_rows.append(
                    extract_segment_features(
                        segment=segment,
                        sr=sr,
                        file_id=file_id,
                        segment_index=index,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        config=config,
                    )
                )

        report_rows.append(
            {
                "file_id": file_id,
                "original_sr": original_sr,
                "target_sr": sr,
                "original_duration_sec": len(original) / sr,
                "cleaned_duration_sec": len(cleaned) / sr,
                "num_segments": len(segments),
                "speech_duration_sec": sum((end - start) / sr for start, end, _ in segments),
                "original_snr_db": estimate_snr_db(original, config.frame_length, config.hop_length),
                "cleaned_snr_db": estimate_snr_db(cleaned, config.frame_length, config.hop_length),
            }
        )

    segment_df = pd.DataFrame(segment_rows)
    if segment_df.empty:
        raise RuntimeError("No valid speech segments found. Try adjusting preprocessing parameters.")

    recording_df = aggregate_recording_features(segment_df)
    report_df = add_snr_ratio_columns(pd.DataFrame(report_rows))

    segment_df.to_csv(feature_dir / "segment_level_features.csv", index=False)
    recording_df.to_csv(feature_dir / "recording_level_features.csv", index=False)
    report_df.to_csv(feature_dir / "preprocessing_report.csv", index=False)
    report_df[
        [
            "file_id",
            "original_snr_db",
            "cleaned_snr_db",
            "snr_improvement_db",
            "snr_linear_ratio",
            "snr_improvement_percent",
        ]
    ].to_csv(feature_dir / "snr_ratios.csv", index=False)
    
    (feature_dir / "pipeline_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    if save_plots:
        save_snr_comparison_plot(report_df, plot_dir / "snr_comparison_and_ratios.png")

    print(f"\nSuccessfully completed feature extraction!")
    print(f"-> All outputs saved explicitly to subfolders inside: {output_dir.resolve()}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess speech audio and extract acoustic features.")
    # Dynamically map the targets directly inside our hardcoded D:\dataset\d location
    parser.add_argument("--input-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs")
    parser.add_argument("--target-sr", type=int, default=16000)
    parser.add_argument("--top-db", type=int, default=40)
    parser.add_argument("--min-segment-sec", type=float, default=0.5)
    parser.add_argument("--max-segment-sec", type=float, default=12.0)
    parser.add_argument("--no-noise-reduce", action="store_true")
    parser.add_argument("--slow-pitch", action="store_true")
    parser.add_argument("--no-save-audio", action="store_true")
    parser.add_argument("--no-save-cleaned-audio", action="store_true")
    parser.add_argument("--save-segments", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        target_sr=args.target_sr,
        top_db=args.top_db,
        min_segment_sec=args.min_segment_sec,
        max_segment_sec=args.max_segment_sec,
        noise_reduce=not args.no_noise_reduce,
        fast_pitch=not args.slow_pitch,
    )
    process_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        config=config,
        save_cleaned_audio=not args.no_save_audio and not args.no_save_cleaned_audio,
        save_segments=not args.no_save_audio and args.save_segments,
        save_plots=not args.no_plots,
    )

if __name__ == "__main__":
    main()