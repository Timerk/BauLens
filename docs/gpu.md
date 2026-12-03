# Training with the Radeon RX 6800 on Windows

Tested on Windows 11 Home build 26200, an AMD Ryzen 7 9800X3D
(8 cores, 16 threads), 32 GB installed RAM, and a Radeon RX 6800 (gfx1030, 16 GB VRAM,
driver 32.0.21045.16010).

AMD's Windows wheels for gfx1030 ran both crack backbones with ROCm 10.0.0, PyTorch
2.13.0+rocm10.0.0 (HIP runtime reported by PyTorch as 7.15.26333), and torchvision
0.28.0+rocm10.0.0. The CPU environment uses PyTorch 2.15.0+cpu and ONNX Runtime 1.32.0.
Both environments use CPython 3.12.14 and uv 0.12.19. The ROCm wheels came from
[AMD's PyTorch installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.0.0).

## Set up the environments

Run from the checkout in PowerShell. Exporting the locked requirements supplies the same
project dependencies apart from PyTorch and torchvision. Use the explicit ROCm executable
for training and evaluation. Use the locked CPU environment for export and benchmarking.

```powershell
uv python install 3.12
uv sync --locked --python 3.12
uv run --locked baulens data download all

uv venv .venv-rocm --python 3.12
$rocmPython = '.venv-rocm/Scripts/python.exe'
uv pip install --python $rocmPython --index https://stable.repo.amd.com/rocm/whl-next/ --index-strategy unsafe-best-match 'torch[device-gfx1030]==2.13.0+rocm10.0.0' 'torchvision[device-gfx1030]==0.28.0+rocm10.0.0'
uv export --locked --no-dev --no-emit-project --no-emit-package torch --no-emit-package torchvision --no-hashes --no-header --output-file data/raw/rocm-project-requirements.txt
uv pip install --python $rocmPython -r data/raw/rocm-project-requirements.txt
uv pip install --python $rocmPython --no-deps --no-sources -e .
& $rocmPython -c "import torch; print([(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())])"
$env:HIP_VISIBLE_DEVICES = '0'  # RX 6800 on this machine. Check the listing first.
```

## Verify training

Create the probe directory from the checkout.

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
```

Save the probe below to `artifacts/rocm_probe.py` and run
`& $rocmPython -u artifacts/rocm_probe.py`. The tensor multiplication returned
`[[7, 10], [15, 22]]`. The first synchronized training step took 21.16 s for
ResNet18 and 14.10 s for EfficientNet-B0. The next three steps took 34-45 ms and
70-71 ms, respectively, with a preloaded synthetic batch on the GPU. MIOpen reported
a missing optional CK grouped-convolution library for gfx1030, and the compiler warned
about XNACK capability. Both backbones completed the probe.

```python
import time

import torch

from baulens.cracks.model import build_model, configure_trainable, set_train_mode
from baulens.seed import seed_everything

device = torch.device("cuda")
assert "RX 6800" in torch.cuda.get_device_name(device)
seed_everything(42)
torch.use_deterministic_algorithms(True, warn_only=True)
a = torch.arange(1, 5, device=device, dtype=torch.float32).reshape(2, 2)
print((a @ a).cpu())

for architecture in ("resnet18", "efficientnet_b0"):
    model = build_model(architecture, pretrained=False).to(device)
    stages = configure_trainable(model, architecture, 2)
    set_train_mode(model, stages)
    opt = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    x = torch.randn(64, 3, 224, 224, device=device)
    y = torch.randint(0, 2, (64, 1), device=device).float()
    for step in range(4):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize(device)
        print(architecture, step, time.perf_counter() - start, loss.item())
```

## Run the crack experiments

Use `configs/cracks_full.yaml` for ResNet18 and `configs/cracks_efficientnet.yaml`
for EfficientNet-B0. The full configs save a checkpoint at each completed epoch.
Run the same train command after an interruption to resume. A per-run lock is held through
model publication and checkpoint cleanup. Resume checks the checkpoint format, the training
source fingerprint, the config, the data and split hashes, the ordered train and validation
path/label pairs, and the effective accelerator and software versions. The published metadata
records the accelerator for new runs. Checkpoints from the earlier unversioned format require
a fresh run. Use a separate `artifacts_dir` for a different run.

Epoch reseeding replays shuffle, augmentation and dropout random streams. Some GPU kernels
can still be nondeterministic because the GPU config uses PyTorch's warning-only mode for
deterministic algorithms.

```powershell
$config = 'configs/cracks_full.yaml'
.venv-rocm/Scripts/baulens.exe cracks train --config $config
.venv-rocm/Scripts/baulens.exe cracks evaluate --config $config
uv run --locked baulens cracks export --config $config
uv run --locked baulens cracks benchmark --config $config
```

EfficientNet-B0's first process aborted in native HIP code after completing and saving epoch 3.
Its stack trace went through `c10_hip.dll` and `torch_hip.dll` during a device-to-host scalar
read. The log gives no specific HIP error code. Rerunning the same command restored epoch 3
and completed training, evaluation and export. ResNet18 completed without a restart.

## Report comparison with Ollama

Install Ollama for Windows and run `uv sync --locked` in the checkout. Pull the
five model tags in [the GPU report config](../configs/report_gpu.yaml). On this RX 6800,
Ollama 0.40.18 discovered the discrete GPU through Vulkan. Its bundled ROCm runtime
returned `hipGetDeviceCount` error 100. Ollama documents Vulkan as a fallback for
[RX 6800-class cards on Windows](https://docs.ollama.com/windows).

Load each tag one at a time with the same context length as the comparison. For example:

```powershell
$model = 'qwen2.5:3b'
$request = @{ model = $model; options = @{ num_ctx = 4096 } } | ConvertTo-Json
Invoke-RestMethod http://localhost:11434/api/generate -Method Post -ContentType application/json -Body $request
ollama ps
ollama stop $model
```

Check the processor split and the 4,096-token context in `ollama ps`. Check
`%LOCALAPPDATA%\Ollama\server.log` for the device and the number of layers offloaded.
Record any CPU share at that context length. Unload the final probe model before timing.

```powershell
uv run --locked baulens report compare --config configs/report_gpu.yaml
```

The config writes raw results under `artifacts/report-gpu-rx6800/runs/` and
recorded replies under `data/report_replays/gpu-rx6800/`. See the
[report comparison](results/report.md#reference-run-on-the-radeon-rx-6800).
