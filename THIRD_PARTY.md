# Third-party code and data

No third-party source code is copied into this repository. The policies are the official implementations of
**LeRobot 0.7.0** (Apache-2.0), installed with `pip install "lerobot[...]==0.7.0"` and used unchanged; the scripts in
`code/` call them (training through `lerobot-train`, evaluation through `lerobot-eval`).

| Component | Source | Licence |
| --- | --- | --- |
| Policy implementations, training and evaluation scripts | huggingface/lerobot 0.7.0 | Apache-2.0 (`licenses/lerobot_LICENSE.txt`) |
| Diffusion Policy (method) | Chi et al., *Diffusion Policy*, RSS 2023; real-stanford/diffusion_policy | MIT (`licenses/diffusion_policy_LICENSE.txt`) |
| ACT (method) | Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023; tonyzhaozh/act | MIT (`licenses/act_LICENSE.txt`) |
| PushT simulator | huggingface/gym-pusht | Apache-2.0 (`licenses/gym-pusht_LICENSE.txt`) |

**Data.** `lerobot/pusht` (Hugging Face Hub, MIT) is downloaded by LeRobot at run time and not redistributed.
SoC-Reach is generated locally by `code/socreach.py`; nothing is downloaded.
**Weights.** Trained here from scratch (ACT uses the torchvision ImageNet ResNet-18 backbone that LeRobot loads by default, BSD-3-Clause).
