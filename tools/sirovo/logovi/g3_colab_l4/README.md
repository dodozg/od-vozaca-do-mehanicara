# GPU korak 3 u Colabu (NVIDIA L4): Axolotl, 5. 12. 2026.

Logovi bilježnice `prilozi/vjezbe_gpu/g3_axolotl.ipynb` (generator `tools/colab/napravi_g3.py`), onako kako ih je bilježnica spakirala (`g3_logovi.zip`). YAML je doslovno onaj iz poglavlja 16, uz `base_model: Qwen/Qwen3-8B` i `revision_of_model: b968826d9c46dd6066d109eabc6255188de91218` (`kvaka.yml`); probni YAML razlikuje se samo u `output_dir` i `max_steps: 20` (`kvaka_probni.yml`).

- Stroj: Colab, NVIDIA L4 (23034 MiB, compute capability 8.9), 12 vCPU, 54229 MB RAM, Python 3.13.16 (`00_okruzenje.txt`).
- Instalacija: `pip install "axolotl==0.21.1"` pada jer Axolotl prikvačuje `zstandard==0.22.0`, a za tu inačicu PyPI nema paket za Python 3.13 (`01_pip.txt`; u `00_nalazi.txt` su tri neuspjela pokušaja, prvi iz ranijeg pokretanja ćelije). Prošlo je kroz `uv pip install --override` sa `zstandard==0.23.0` (`01_pip_uv.txt`).
- Paketi poslije instalacije: torch 2.14.1+cu130 (Colabov), transformers 5.20.1, peft 0.21.2, trl 1.14.1, accelerate 1.15.0, bitsandbytes 0.50.2, datasets 5.0.1, xformers 0.0.36, axolotl 0.21.1 (`01_inacice.txt`, `inacice.txt`).
- Telemetrija Axolotla isključena je s `AXOLOTL_DO_NOT_TRACK=1`; Hugging Face token nije postavljen.
- Svaki korak bilježi izlazni kod, trajanje i vrh `nvidia-smi --query-gpu=memory.used --format=csv -l 5` (`00_nalazi.txt`, `*_nvidia_smi.csv`). Brojke `memory/*` u logovima su Axolotlove (PyTorch).
- `06_sazetak_treninga.json` je sažetak koji je bilježnica izvukla iz `04_probni.txt` i `05_trening.txt`.
