# Google Colab setup for the MBRL-MC reproduction

This guide prepares a hosted Google Colab GPU runtime for this repository. It
does not use the local Docker container: a hosted Colab notebook executes on a
separate, temporary Linux virtual machine.

## Scope and limitations

- The original software stack uses Python 3.8 and PyTorch 1.8. Colab's current
  system Python is newer, so the notebook creates an isolated Python 3.8
  environment and invokes its interpreter explicitly.
- TensorBoard 2.5 requires the repository's pinned `protobuf==3.20.3`; newer
  protobuf releases fail while importing TensorBoard's generated descriptors.
- Training commands set `MPLBACKEND=Agg` because the isolated environment does
  not use Colab's interactive Matplotlib backend.
- EnergyPlus runs on the CPU. The GPU accelerates PyTorch model and policy
  training only. Benchmark before assuming that an A100 will reduce total
  runtime proportionally.
- Colab does not guarantee a particular GPU, usage limit, or VM lifetime. Save
  valuable outputs outside the temporary VM.
- The current training program does not provide complete iteration-level
  checkpoint/resume. Do not start the full 66-iteration experiment until a
  formal-sized benchmark and restart strategy have been validated.

## 1. Export the patched EnergyPlus installation once

Run these commands in a macOS terminal, not inside the container:

```bash
mkdir -p /Users/yujieming/Study/McGill/Safe_RL_Building/reproduce_MBRLMC/colab_assets

docker exec mbrlmc-dev \
  tar -czf /tmp/EnergyPlus-9-2-0-patched-linux-x86_64.tar.gz \
  -C /usr/local EnergyPlus-9-2-0

docker cp \
  mbrlmc-dev:/tmp/EnergyPlus-9-2-0-patched-linux-x86_64.tar.gz \
  /Users/yujieming/Study/McGill/Safe_RL_Building/reproduce_MBRLMC/colab_assets/

shasum -a 256 \
  /Users/yujieming/Study/McGill/Safe_RL_Building/reproduce_MBRLMC/colab_assets/EnergyPlus-9-2-0-patched-linux-x86_64.tar.gz
```

The archive must come from the current `/usr/local/EnergyPlus-9-2-0`
directory. Do not substitute `EnergyPlus-9-2-0-official.tar.gz`: that backup
predates installation of the RL-patched build.

Upload the patched archive to this Google Drive location:

```text
My Drive/MBRLMC/assets/EnergyPlus-9-2-0-patched-linux-x86_64.tar.gz
```

Record the SHA-256 value printed above. It will be used to verify that the
upload is complete and uncorrupted.

The archive exported for this reproduction on 2026-08-13 has this checksum:

```text
91e2d3d56bc6ef5851a5d7d4d757ed0fa574aab8f7d2f06a14e295aaa78b5a0f
```

## 2. Open the setup notebook

Open `colab/MBRLMC_Colab_Setup.ipynb` in VS Code and select a hosted Colab GPU
kernel, or open it directly in Google Colab. A local Conda kernel is not used:
the selected kernel controls the remote VM, while commands in the notebook
create and call the project-specific Python environment on that VM.

Run the cells in order. The notebook will:

1. inspect the assigned OS, CPU, GPU, and NVIDIA driver;
2. mount Google Drive;
3. clone the `reproduction` branch of the fork;
4. create an isolated Python 3.8 environment;
5. install the pinned dependencies and CUDA-enabled PyTorch 1.8;
6. unpack and validate patched EnergyPlus 9.2.0;
7. run import, GPU, weather-file, and RL-patch checks;
8. run a deliberately small MBRL-MC smoke test.

After the required smoke test, the notebook also contains an optional formal
two-iteration benchmark. It keeps the repository's formal training parameters
but adds `--max_iterations 2 --skip_postprocessing`. This benchmark can take
hours and is not part of the normal run-all path.

## 3. Storage policy

Train in `/content`, which is local to the Colab VM and faster than a mounted
Drive folder. Copy logs and selected results to Drive after a test completes.
Avoid running EnergyPlus directly in Drive because it creates many small files.

The optional formal benchmark creates the following persistent structure
automatically; the user only needs the existing `My Drive/MBRLMC` folder:

```text
My Drive/MBRLMC/
├── assets/
│   └── EnergyPlus-9-2-0-patched-linux-x86_64.tar.gz
└── benchmarks/
    └── mbrlmc_sf_<UTC timestamp>/
        ├── console.log
        ├── metadata.txt
        ├── status.txt
        ├── last_sync_utc.txt
        └── results/
```

The training process still writes to fast local storage. Console output is
flushed to Drive line by line, and local results are synchronized to Drive
every 60 seconds plus once on normal exit or manual interruption. If Colab
deletes the VM abruptly, the most recent synchronization interval can still be
lost, but earlier logs and completed-iteration rows remain persistent.

The repository ignores `results/`, `run_logs/`, and generated `init_mpc/` data.
These outputs must be archived separately if they need to persist.
The sampler creates `init_mpc/` automatically before writing its generated
initial-state and initial-action CSV files.

## 4. Readiness criteria

Do not proceed to the full experiment unless all of these are true:

- `torch.cuda.is_available()` is `True`;
- EnergyPlus reports version `9.2.0-921312fa1d`;
- `libenergyplusapi.so` contains both `@EXTCTRLOBS` and `@EXTCTRLACT`;
- the San Francisco weather file and IDF model exist;
- the smoke test ends with `EnergyPlus Completed Successfully`;
- there are no Severe or Fatal EnergyPlus errors;
- a formal-sized two-iteration benchmark fits the available runtime budget.

The benchmark is a timing experiment, not a final paper result: it covers the
65 initial random days plus two 10-day on-policy iterations, not two full years.

## 5. Important distinction

VS Code is only the interface when a hosted Colab kernel is selected. Code,
packages, processes, files under `/content`, and GPU computation live on the
remote Colab VM. The local Conda environments, Docker container, and Apple GPU
are not attached to that runtime.
