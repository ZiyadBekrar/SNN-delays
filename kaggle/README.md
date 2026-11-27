# Push-triggered Kaggle GPU run

Every push to your fork makes GitHub Actions (`.github/workflows/kaggle-gpu.yml`)
upload `kaggle/` as the Kaggle script kernel `<your-kaggle-username>/snn-delays-gpu`
and run it on a GPU. The kernel clones your fork at the pushed commit and runs
`experiments/TOY/compare_mem_delays.py --device cuda`.

## One-time setup

1. Kaggle: https://www.kaggle.com/settings -> API -> **Create New Token**. Kaggle
   now issues a single access token that looks like `KGAT_625ffa74...` (the old
   `kaggle.json` with `username` + 32-char `key` is gone). Copy the **whole
   string**, `KGAT_` prefix included.
2. GitHub repo -> **Settings -> Secrets and variables -> Actions**
   (on your fork itself, not an Environment/Dependabot secret or variable):
   - **Secrets -> New repository secret**: `KAGGLE_API_TOKEN` = the full `KGAT_...` string
   - **Variables -> New repository variable**: `KAGGLE_USERNAME` = your Kaggle account name
     (the kernel is pushed as `<KAGGLE_USERNAME>/snn-delays-gpu`)
3. Push. First run creates the kernel; later pushes add versions.

Auth failures:

- *"Authentication required to call the Kaggle API"* - `KAGGLE_API_TOKEN` is
  missing or misnamed; an unset `${{ secrets.X }}` silently expands to `""`. The
  **Configure Kaggle auth** step now fails early with an explicit message.
- *"401 - Unauthorized"* - the secret exists but the value is wrong: a **stale
  token** (clicking *Create New Token* invalidates every earlier one), or a quote
  / trailing newline pasted into the secret. The **Verify Kaggle auth** step
  isolates this; **Configure Kaggle auth** prints the token length and prefix
  (must start `KGAT_`).

Run it locally instead:

```bash
pip install --upgrade kaggle
export KAGGLE_API_TOKEN=KGAT_...          # or: mkdir -p ~/.kaggle && printf %s "$KAGGLE_API_TOKEN" > ~/.kaggle/access_token
cd kaggle
sed -i "s|__KAGGLE_USERNAME__|<your-kaggle-username>|" kernel-metadata.json
sed -i "s|__REPO_URL__|<your-fork-clone-url>|" run.py
kaggle kernels push -p .
```

(the workflow does both substitutions for you on every push; they're only needed
when pushing by hand from a clean checkout)

## Where the results are

Three places, same data:

### 1. GitHub Actions run (start here)

Repo -> **Actions** tab -> the **kaggle-gpu** run for your commit.

- **Wait for the kernel to finish** step: live `queued` / `running` / `complete`
  polling.
- **Show results** step: prints the full kernel log and the contents of
  `comparison.json` inline in the step output.
- **kaggle-output** artifact at the bottom of the run summary: a downloadable zip
  of everything the kernel wrote to `/kaggle/working`:

  ```
  kaggle-output/
    snn-delays-gpu.log                     # full stdout/stderr of the run
    delay_comparison/
      comparison.json                      # the 9-model metrics block
      delay_comparison.png / .pdf          # the 3x3 comparison figure
      ff_axonal/ ff_synaptic/ ... (9 dirs) # one per model:
        final_train.json                   #   final loss/accuracy/params
        train_res.csv                      #   per-epoch loss & accuracy
        training_summary.png / .pdf
        last.pth                           #   model + optimizer checkpoint
        config.json, dataset.pt
  ```

  The job fails (red X) if the kernel errors or times out; the log and artifact
  are still uploaded (`if: always()`).

### 2. The Kaggle kernel page

`https://www.kaggle.com/code/<your-kaggle-username>/snn-delays-gpu` -> **Output**
and **Logs** tabs. Each push is a new **Version** (top-right dropdown) with its
own output and log. This is the source of truth if the Action's download step
failed.

### 3. From your machine

```bash
kaggle kernels status <your-kaggle-username>/snn-delays-gpu            # queued | running | complete | error
kaggle kernels output <your-kaggle-username>/snn-delays-gpu -p ./out   # same files as the zip above
```

## Notes / limits

- **GPU quota** ~30 h/week per account, **one GPU session at a time**, ~9 h max
  per run. Rapid pushes queue on Kaggle; `concurrency` in the workflow only
  cancels the *waiting* Action, not a kernel already running.
- Needs a **phone-verified** Kaggle account (for `enable_internet`). Done.
- The kernel reinstalls **torch 2.5.1 / torchvision 0.20.1** (cu121). A pushed
  GPU kernel gets a **Tesla P100 (sm_60)**, and Kaggle's stock torch (2.10+cu128)
  dropped Pascal kernels, so its CUDA launches fail with *"no kernel image is
  available for execution on the device"* even though `torch.cuda.is_available()`
  is `True`. 2.5.1 is also the version `requirements.txt` pins. There is no
  kernel-metadata field to request a T4 instead of the P100.
- It then installs `DCLS`, `spikingjelly` and two small extras. The pip warning
  `torchaudio 2.10.0 requires torch==2.10.0` is harmless - nothing here imports
  torchaudio.
- `train_mem.run()` clears DCLS's `ConstructKernel` index/limit cache after
  `.to(device)`: DCLS pins those tensors to the device of the first forward and
  never follows a later move, and `compare_mem_delays.py` probes each model on
  CPU before the GPU move (would otherwise crash with a cpu/cuda device mismatch
  in `forward_vgauss`).
- These models are tiny (64 hidden units, 256 samples); the GPU is not
  necessarily faster than CPU here, but the run is short either way. To skip the
  GPU entirely, drop `enable_gpu` in `kernel-metadata.json` and the `--device
  cuda` flag / GPU check in `run.py`.
- Run by hand (see "One-time setup" for local auth): `cd kaggle && kaggle kernels push -p .`
  - with `run.py`'s `COMMIT` left as the placeholder it uses the default branch.
