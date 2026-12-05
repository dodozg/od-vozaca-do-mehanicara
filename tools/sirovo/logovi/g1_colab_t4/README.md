# GPU korak 1 u Colabu (Tesla T4), 5. 12. 2026.

Logovi bilježnice `prilozi/vjezbe_gpu/g1_llama_server_gpu.ipynb`, onako kako ih je bilježnica spakirala (`g1_logovi.zip`).

- Stroj: Colab, Tesla T4 15 GB, CUDA 13.0, 2 vCPU, ~13 GB RAM (`00_okruzenje.txt`).
- llama.cpp oznaka b12110, commit cd959ba (`01_verzija.txt`). "build 1" u ispisu verzije posljedica je plitkog klona; kod je isti.
- Model: Gemma 4 E2B Q4_K_M, ista revizija i SHA256 kao na laptopu (`02_model.txt`).
- `03_nalazi.txt` ima dva retka "NIJE USPIO" iz prvog pokušaja: tada je poslužitelj tražio port 8080, koji u Colabu drži Colabov poslužitelj. Ponovljeno na portu 8090 (`03_port.txt`); `03_*` logovi su iz tog ponovljenog pokretanja.
- Peti korak (`04_bench.txt`) pokrenut je ćelijom koja broj slojeva čita iz GGUF zaglavlja (M = 36).
- `03_C_verbose_izvadak.txt`: dodatno pokretanje poslužitelja s `-v` (iste postavke kao A), samo retci o smještaju. Prvi blok s 0.00 MiB je probni prolaz prilagodbe (`--fit`), drugi je stvarno učitavanje: 1540 + 216 MiB u RAM-u (CPU_Mapped), 1407.73 MiB težina na kartici (CUDA0), KV 24 + 30 MiB, compute 143.13 MiB.
