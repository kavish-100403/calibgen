"""Exp 15: train the class-conditional EEG diffusion model (calibgen/diffusion.py).

Training data = the GPT's training population: PhysioNet (all runs) training subjects + all OpenBMI,
each subject (OpenBMI: subject x session) Euclidean-aligned with its own trials. The 15 held-out
PhysioNet subjects are used only to report a validation loss. Dreyer2023 and IV-2a are never used.
  python scripts/train_diffusion.py --prep            # laptop: writes data/processed/diff_train.npz (float16)
  python scripts/train_diffusion.py --steps 60000     # HPC: trains, saves results/checkpoints/diffusion_v1.pt
  python scripts/train_diffusion.py --steps 200 --batch 16 --smoke   # laptop check
Exp 17: --data diff_train_plus --name diffusion_v3. Training is resumable: every 2,000 steps the full state is
saved to results/checkpoints/{name}_resume.pt and a rerun with the same arguments continues from it
(CloudBurst stops jobs after 20-60 min).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calibgen.alignment import align_per_subject  # noqa: E402
from calibgen.config import PROC_DIR, RESULTS_DIR  # noqa: E402
from calibgen.data import load  # noqa: E402
from calibgen.diffusion import Diffusion, UNet1D  # noqa: E402
from calibgen.train import DEVICE, set_seed  # noqa: E402
from scripts.pretrain_eegnet import subject_split  # noqa: E402

DATA = PROC_DIR / "diff_train.npz"


def prep():
    _, va_s = subject_split(np.unique(load("physionet")["subject"]))
    p = load("physionet_all")
    tr, va = ~np.isin(p["subject"], va_s), np.isin(p["subject"], va_s)
    lee = load("lee2019")
    grp = lee["subject"] * 10 + np.unique(lee["session"], return_inverse=True)[1]
    X = np.concatenate([align_per_subject(p["X"][tr], p["subject"][tr]), align_per_subject(lee["X"], grp)])
    y = np.concatenate([p["y"][tr], lee["y"]])
    Xv = align_per_subject(p["X"][va], p["subject"][va])
    np.savez_compressed(DATA, X=X.astype(np.float16), y=y, Xv=Xv.astype(np.float16), yv=p["y"][va])
    print(f"train {X.shape}, val {Xv.shape}, std {X.std():.2f} -> {DATA}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--name", default="diffusion_v1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-every", type=int, default=2000, help="resume-state interval (steps)")
    ap.add_argument("--data", default="diff_train", help="training file in data/processed (without .npz)")
    a = ap.parse_args()
    if a.prep:
        prep()
        sys.exit(0)
    set_seed(0)
    f = np.load(PROC_DIR / f"{a.data}.npz")
    X = torch.as_tensor(f["X"].astype(np.float32)).clamp(-10, 10)  # aligned data: unit scale; clip rare spikes
    y = torch.as_tensor(f["y"]).long()
    Xv, yv = torch.as_tensor(f["Xv"][:1000].astype(np.float32)).clamp(-10, 10), torch.as_tensor(f["yv"][:1000]).long()
    if a.smoke:
        X, y = X[:2000], y[:2000]
    X, y = X.to(DEVICE), y.to(DEVICE)
    cfg = dict(n_ch=X.shape[1], base=a.base)
    model = UNet1D(**cfg).to(DEVICE)
    ema = UNet1D(**cfg).to(DEVICE)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    D, Dema = Diffusion(model), Diffusion(ema)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 1000))
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, {len(X)} train trials", flush=True)
    t0, hist, run, start = time.time(), [], 0.0, 1
    amp = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    resume = RESULTS_DIR / "checkpoints" / f"{a.name}{'_smoke' if a.smoke else ''}_resume.pt"
    if resume.exists():
        st = torch.load(resume, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        hist, run, start = st["hist"], st["run"], st["step"] + 1
        torch.set_rng_state(st["rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(st["cuda_rng"])
        print(f"resumed from step {st['step']}", flush=True)
    for step in range(start, a.steps + 1):
        ix = torch.randint(0, len(X), (a.batch,), device=DEVICE)
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = D.loss(X[ix], y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        run = 0.98 * run + 0.02 * float(loss)
        if step % max(1, a.steps // 20) == 0 or step == a.steps:
            torch.manual_seed(0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                vl = float(np.mean([float(Dema.loss(Xv[i:i + 250].to(DEVICE), yv[i:i + 250].to(DEVICE)))
                                    for i in range(0, len(Xv), 250)]))
            hist.append(dict(step=step, train=run, val=vl))
            print(f"step {step}: train {run:.4f} val(held-out subj, EMA) {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step % a.save_every == 0 and step < a.steps:
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), hist=hist, run=run, step=step, rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None),
                       str(resume) + ".tmp")
            Path(str(resume) + ".tmp").replace(resume)  # atomic: a kill mid-save leaves the old state intact
    out = RESULTS_DIR / "checkpoints" / f"{a.name}{'_smoke' if a.smoke else ''}.pt"
    torch.save(dict(config=cfg, ema=ema.state_dict(), args=vars(a), hist=hist), out)
    (RESULTS_DIR / "gpt" / f"{a.name}{'_smoke' if a.smoke else ''}_train.json").write_text(json.dumps(hist, indent=1))
    resume.unlink(missing_ok=True)
    print("saved", out, flush=True)
