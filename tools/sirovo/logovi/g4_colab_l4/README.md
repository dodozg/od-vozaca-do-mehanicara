# GPU korak 4 u Colabu (NVIDIA L4): Unsloth, 5. 12. 2026.

Logovi bilježnice `prilozi/vjezbe_gpu/g4_unsloth.ipynb` (generator `tools/colab/napravi_g4.py`), onako kako ih je bilježnica spakirala (`g4_logovi.zip`). Skripta je doslovno ona iz poglavlja 16 (`kvaka_unsloth.py`); probna se razlikuje samo u `output_dir="izlaz/probni", max_steps=20` i završava nakon `trainer.train()` (`kvaka_unsloth_probni.py`). Pokrenuto u zasebnom Colab okruženju, ne u onom s Axolotlom.

- Stroj: Colab, NVIDIA L4 (23034 MiB, compute capability 8.9), 12 vCPU, 54229 MB RAM (`00_okruzenje.txt`).
- Instalacija: `pip install "unsloth==2026.11.2"`, izlazni kod 0 (`01_pip.txt`). Paketi: torch 2.14.1+cu130 i peft 0.22.0 (Colabovi), transformers 5.17.0, trl 1.15.0, bitsandbytes 0.50.2, datasets 4.8.5, xformers 0.0.36, unsloth 2026.11.2, unsloth_zoo 2026.12.2 (`01_inacice.txt`, `01_pip.txt`). Redak `unsloth_zoo GREŠKA` u `01_inacice.txt` javlja se jer provjera inačica uvozi `unsloth_zoo` prije `unsloth`; i `unsloth_zoo` i `unsloth` instalirani su (`01_pip.txt`, zadnji redak `01_inacice.txt`).
- Model: Qwen/Qwen3-8B, revizija b968826d9c46dd6066d109eabc6255188de91218, preuzet u `modeli/baza` (`02_preuzimanje.txt`, `02_model.txt`).
- `04_trening.txt` obuhvaća i trening i spajanje (`save_pretrained_merged`), jer ih skripta radi zajedno; vrh `nvidia-smi` u `00_nalazi.txt` zato vrijedi za oboje. `04_ram_prije.txt` i `04_ram_poslije.txt` su `free -m` prije i poslije skripte, ne vrh.
- `05_sazetak.json` je sažetak koji je bilježnica izvukla iz logova i izlaznih datoteka (tipovi tenzora adaptera i spojenog modela, `config.json`).
