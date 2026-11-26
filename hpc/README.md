# Running CalibGen on NYU HPC (Torch)

What runs here: a larger GPT (label at every position) → the same margin fine-tune → the
downstream test (B2 vs. B2 + generated trials) on the 15 held-out PhysioNet subjects.
IV-2a never leaves the laptop.

Login host `login.torch.hpc.nyu.edu`, file transfers via `dtn.torch.hpc.nyu.edu`.
SSH shortcuts `torch` and `torch-dtn` are in `C:\Users\asus\.ssh\config` (NetID kr3565).
Every login asks for a Microsoft device-login code + Duo (SSH keys are not supported).
Off campus: connect to the NYU VPN first.

## 0. Sign-in procedure (each ssh/scp)
Run the command → it prints a PIN → open https://microsoft.com/devicelogin, enter the PIN,
sign in as kr3565@nyu.edu, approve Duo → back in the terminal press Enter.

## 1. Pack on the laptop (Git Bash, project folder)
```bash
bash hpc/pack.sh
```

## 2. Copy to Torch scratch
```bash
scp calibgen_hpc.tar.gz torch-dtn:/scratch/kr3565/
```

## 3. Log in and unpack
```bash
ssh torch
```
```bash
mkdir -p /scratch/$USER/calibgen && cd /scratch/$USER/calibgen && tar -xzf ../calibgen_hpc.tar.gz && mkdir -p logs results/gpt
```

## 4. One-time environment setup (~10 min)
```bash
bash hpc/setup_env.sh
```

## 5. Find your Slurm account and submit
```bash
my_slurm_accounts
```
```bash
sbatch --account=ACCOUNT hpc/gpt_job.sbatch
```
```bash
sbatch --account=ACCOUNT --export=ALL,SIZE=large hpc/gpt_job.sbatch
```
```bash
squeue -u $USER
```

## 6. Bring results back (from the laptop)
```bash
scp "torch-dtn:/scratch/kr3565/calibgen/results/gpt/exp6_downstream_*.json" results/gpt/
```
```bash
scp "torch-dtn:/scratch/kr3565/calibgen/logs/*every*.log" logs/
```

Notes: scratch is purged after 60 days without access (fine for this project); jobs with
<10% GPU use are auto-cancelled; `--account` is required on Torch.
