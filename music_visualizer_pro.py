# music_visualizer_pro_fast.py
import os
import math
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import librosa
import torch
import dnnlib
import legacy
from PIL import Image
from tqdm import tqdm

# vectorized HSV conversion
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb


# ------------------------------
# Helpers (vectorized color shift)
# ------------------------------
def shift_colors_vec(img_batch, amount_batch):
    """
    img_batch: uint8 numpy array shape (B,H,W,3) in [0..255]
    amount_batch: array-like length B, hue shift in [0..1]
    Returns uint8 array same shape.
    """
    # convert to 0..1 float
    imgs = img_batch.astype(np.float32) / 255.0  # (B,H,W,3)
    # reshape into (B, H*W, 3) for rgb_to_hsv which supports (...,3)
    shape = imgs.shape
    flat = imgs.reshape(-1, 3)
    hsv_flat = rgb_to_hsv(flat)  # shape (B*H*W, 3)
    hsv = hsv_flat.reshape(shape)
    # apply per-image shifts broadcasting
    hsv[:, :, :, 0] = (hsv[:, :, :, 0] + amount_batch[:, None, None]) % 1.0
    rgb = hsv_to_rgb(hsv)
    out = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return out


# ------------------------------
# Audio / Beats extraction
# ------------------------------
def extract_audio_beat_sync(path, sr=22050):
    y, sr = librosa.load(path, sr=sr, mono=True)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    spectral = librosa.feature.spectral_centroid(y=y, sr=sr)[0]

    onset_env = librosa.util.normalize(onset_env)
    rms = librosa.util.normalize(rms)
    spectral = librosa.util.normalize(spectral)

    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    beat_features = []
    for bf in beat_frames:
        if bf >= len(onset_env):
            beat_features.append([0.0, 0.0, 0.0])
        else:
            beat_features.append([
                float(onset_env[int(bf)]),
                float(rms[min(int(bf), len(rms)-1)]),
                float(spectral[min(int(bf), len(spectral)-1)])
            ])
    beat_features = np.array(beat_features)
    return beat_times, beat_features, sr


# ------------------------------
# Main generation (batched)
# ------------------------------
def generate_video(
    network_pkl,
    audio_path,
    out="visual.mp4",
    fps=25,
    duration=60,
    seeds=[10, 123, 200, 250],
    strength=6.0,
    batch_size=8,
    workers=8,
    fp16=False,
    frames_dir="frames_fast"
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)
    torch.backends.cudnn.benchmark = True

    print("Loading StyleGAN3 model...")
    with dnnlib.util.open_url(network_pkl) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device)
    G.eval()

    print("Extracting beats & features...")
    beat_times, beat_features, sr = extract_audio_beat_sync(audio_path)
    beat_times = beat_times[beat_times <= duration]
    if len(beat_times) < 2:
        raise RuntimeError("Not enough beats detected.")

    total_frames = int(fps * duration)
    print(f"Duration -> frames: {duration}s -> {total_frames} frames. Beats: {len(beat_times)}")

    # Precompute latents (w) for all seed choices
    ws = []
    for seed in seeds:
        z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).to(device)
        with torch.no_grad():
            w = G.mapping(z, None)  # shape (1, n_latent, style_dim)
        ws.append(w)  # keep on device

    os.makedirs(frames_dir, exist_ok=True)

    # precompute for each frame: which beat interval + beat progress
    times = np.arange(total_frames) / fps  # seconds
    beat_indices = np.searchsorted(beat_times, times) - 1
    beat_indices = np.clip(beat_indices, 0, len(beat_times)-2)
    t0 = beat_times[beat_indices]
    t1 = beat_times[beat_indices + 1]
    beat_t = (times - t0) / (t1 - t0)
    # clamp 0..1
    beat_t = np.clip(beat_t, 0.0, 1.0)

    # prepare arrays for batch loop
    frames_idx = list(range(total_frames))

    # ThreadPool for saving frames
    save_executor = ThreadPoolExecutor(max_workers=workers)
    save_futures = []

    # autocast context if fp16
    amp_ctx = torch.cuda.amp.autocast if (fp16 and device.type == "cuda") else (lambda: torch.enable_grad())

    # We'll process frames batch-wise
    with torch.no_grad():
        for start in tqdm(range(0, total_frames, batch_size), desc="Batches"):
            end = min(start + batch_size, total_frames)
            batch_idxs = np.arange(start, end)
            B = len(batch_idxs)

            # For each frame in batch compute:
            # beat_index, beat_t, onset for that beat
            b_inds = beat_indices[batch_idxs]
            b_t = beat_t[batch_idxs]
            # clamp to seeds indexing scheme: choose two seeds per beat
            idx1s = (b_inds % len(ws)).astype(int)
            idx2s = ((idx1s + 1) % len(ws)).astype(int)

            # prepare batched ws: shape (B, n_styles, style_dim)
            # ws entries are (1, n_latents, style_dim) -> broadcast
            # We'll produce w_batch as (B, n_latents, style_dim)
            w_stack = []
            for k in range(B):
                w1 = ws[idx1s[k]][0]  # (n_latent, style_dim)
                w2 = ws[idx2s[k]][0]
                t = b_t[k]
                w = w1 * (1.0 - t) + w2 * t
                w_stack.append(w.unsqueeze(0))
            w_batch = torch.cat(w_stack, dim=0).to(device)  # (B, n_latent, style_dim)

            # apply beat burst noise proportional to onset
            onsets = beat_features[b_inds, 0]  # shape (B,)
            onsets = np.clip(onsets, 0.0, 1.0).astype(np.float32)
            onset_tensor = torch.from_numpy(onsets).to(device)

            # Expand onset to match w dims: (B, n_latent, style_dim)
            # Use a small scaling factor; strength controls magnitude
            burst = (strength * onset_tensor).view(B, 1, 1) * torch.randn_like(w_batch)
            w_batch = w_batch + burst

            # Synthesize batch in a single forward pass
            with amp_ctx():
                img_batch = G.synthesis(w_batch, noise_mode='const')  # (B, C, H, W)
            # convert to uint8 numpy (B,H,W,3)
            img_batch = ((img_batch.clamp(-1, 1) + 1.0) * (255.0 / 2.0)).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)

            # color shifts vectorized: prepare per-image hue shift (scale onset)
            hue_shifts = (0.2 * onsets).astype(np.float32)  # between 0..0.2
            # shift_colors vectorized
            img_batch = shift_colors_vec(img_batch, hue_shifts)

            # submit saving jobs
            for i_in_batch, frame_idx in enumerate(batch_idxs):
                arr = img_batch[i_in_batch]
                out_path = os.path.join(frames_dir, f"f_{frame_idx:06d}.png")
                # use threadpool to save (PIL save is fine)
                future = save_executor.submit(Image.fromarray(arr).save, out_path, "PNG")
                save_futures.append(future)

        # wait for saves to complete
        for f in tqdm(save_futures, desc="Saving frames", leave=False):
            try:
                _ = f.result()
            except Exception as e:
                print("Frame save error:", e)

    save_executor.shutdown(wait=True)

    # assemble with ffmpeg
    print("Running ffmpeg...")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", os.path.join(frames_dir, "f_%06d.png"),
        "-i", audio_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        out
    ]
    subprocess.run(cmd, check=True)

    print("DONE ->", out)


# ------------------------------
# CLI
# ------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--network", type=str, required=True)
    p.add_argument("--audio", type=str, required=True)
    p.add_argument("--out", type=str, default="visual.mp4")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--duration", type=float, default=60)
    p.add_argument("--strength", type=float, default=6.0)
    p.add_argument("--batch", type=int, default=8, help="GPU batch size (frames per forward pass)")
    p.add_argument("--workers", type=int, default=8, help="Parallel writers")
    p.add_argument("--fp16", action="store_true", help="Use mixed precision (fp16) on GPU")
    p.add_argument("--frames_dir", type=str, default="frames_fast", help="Temp frame folder")

    args = p.parse_args()

    generate_video(
        network_pkl=args.network,
        audio_path=args.audio,
        out=args.out,
        fps=args.fps,
        duration=args.duration,
        seeds=[10, 123, 200, 250],
        strength=args.strength,
        batch_size=args.batch,
        workers=args.workers,
        fp16=args.fp16,
        frames_dir=args.frames_dir
    )
