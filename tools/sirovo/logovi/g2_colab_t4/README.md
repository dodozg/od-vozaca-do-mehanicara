# GPU korak 2 u Colabu (Tesla T4): QLoRA kroz PEFT, 5. 12. 2026.

Logovi bilježnice `prilozi/vjezbe_gpu/g2_qlora_peft.ipynb` (generator `tools/colab/napravi_g2.py`), onako kako ih je bilježnica spakirala (`g2_logovi.zip`).

- Stroj: Colab, Tesla T4 (15360 MiB, compute capability 7.5), 2 vCPU, ~13 GB RAM (`00_okruzenje.txt`). L4 nije bila slobodna.
- Paketi: torch 2.14.1+cu130 (Colabov), transformers 5.22.1, peft 0.21.2, accelerate 1.15.0 (kao na laptopu), bitsandbytes 0.50.2, huggingface_hub 1.33.0 (`01_inacice.txt`). BF16 na T4 nije izvoran, nego emuliran.
- Model: Qwen/Qwen3-8B, revizija b968826d9c46dd6066d109eabc6255188de91218; za provjeru `load_in_4bit` SmolLM2-135M-Instruct iste revizije kao u knjizi.
- Podaci: `prilozi/podaci/train.jsonl` i `val.jsonl` iz commita 44b04e1, SHA256 provjeren (`02_podaci.txt`).
- `03_load_in_4bit.txt` sadrži i mnogo upozorenja koja nisu iz alata za trening (`datetime.utcnow`, `zmq`): bilježnica je u ovom pokretanju hvatala sva upozorenja. Kasnija inačica generatora bilježi samo upozorenja iz transformersa, peft-a, bitsandbytesa, accelerate-a i huggingface_huba.
- `01_pip.txt` je prazan jer je `pip install` pokrenut s `-q` i nije javio grešku.
