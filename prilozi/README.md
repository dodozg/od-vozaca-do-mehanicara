# Prilozi uz priručnik *Od vozača do mehaničara*

Ovdje su podaci i skripte s kojima su izmjerene brojke u knjizi. Sve je pokrenuto na CPU-u, osim bilježnica u `vjezbe_gpu/`, koje se pokreću na grafičkoj kartici u Google Colabu. Mjerni stroj, potpuni izlazi i ono što nije uspjelo opisani su u `mjerenja.md`.

## Sadržaj

- `podaci/train.jsonl`, `podaci/val.jsonl`: 240 i 60 **sintetičkih** zapisnika u obliku poruka (system, user, assistant).
- `podaci/zlatni.jsonl`: zlatni skup od 40 ručno pisanih zapisnika koji ne dijele predloške s treningom.
- `podaci/shema.json`, `podaci/sustav.txt`: JSON shema i sistemska poruka.
- `podaci/kvaka_prirucnik.md`: kratki priručnik za RAG. Odjeljak o jamstvu namjerno sadrži podmetnutu naredbu.
- `vjezbe_gpu/g1_llama_server_gpu.ipynb`: Colab bilježnica za poglavlje 8 (`llama-server` s `-ngl`, djelomično prebacivanje); gradi llama.cpp s CUDA-om, preuzima Gemmu bez tokena i na kraju preuzme `g1_logovi.zip`. Gradnja na dvije dretve traje oko 80 minuta.
- `vjezbe_gpu/g2_qlora_peft.ipynb`: Colab bilježnica za poglavlja 15 i 16 (QLoRA kroz PEFT na Qwen3-8B, memorija po fazama, 20 koraka treninga); preuzima model bez tokena i na kraju preuzme `g2_logovi.zip`. Na T4 preuzimanje modela traje oko 5 minuta, a 20 koraka treninga 22 minute.
- `vjezbe_gpu/g3_axolotl.ipynb`: Colab bilježnica za poglavlje 16, Axolotl. Pokreće YAML iz poglavlja doslovno, na istom Qwen3-8B kao `g2`: `preprocess`, probni trening od 20 koraka, cijeli trening i `merge-lora`. Ako `pip install` padne na Pythonu 3.13 (paket `zstandard`), sama instalira kroz `uv`. Na kraju preuzme `g3_logovi.zip`. Na L4 `preprocess`, oba treninga i spajanje zajedno traju oko 17 minuta, a spajanje zauzme 16 482 MiB na kartici.
- `vjezbe_gpu/g4_unsloth.ipynb`: Colab bilježnica za poglavlje 16, Unsloth. Pokreće skriptu iz poglavlja doslovno, na istom Qwen3-8B kao `g2`: probni trening od 20 koraka, zatim cijela skripta sa spajanjem. Pokreće se u zasebnom okruženju, ne zajedno s `g3`. Na kraju preuzme `g4_logovi.zip`. Na L4 probni trening i cijela skripta zajedno traju oko 11 minuta.
- `vjezbe_gpu/g5_cijeli_lanac.ipynb`: Colab bilježnica za poglavlja 16 i 19, cijeli lanac. Trening iz YAML-a poglavlja 16 (Axolotl, Qwen3-8B) i `merge-lora`, pretvorba u F16 GGUF i Q4_K_M llama.cppom b12110 (gradi se s CUDA-om), ista pretvorba za bazu bez treninga, zatim zlatni skup skriptom `vjezbe/l8_tocnost.py` kroz `llama-server` na kartici. Na kraju preuzme `g5_logovi.zip`. Pokrenuta 5. 12. 2026. na kartici L4, logovi su u `tools/sirovo/logovi/g5_colab_l4/`.
- `vjezbe_gpu/g6_g7_fp8_vllm.ipynb`: Colab bilježnica za poglavlje 18, koraci 6 i 7 zajedno. Recept za FP8 iz poglavlja (LLM Compressor, SmolLM3-3B), zatim naredba `vllm serve` iz poglavlja nad tim modelom, `grep` na upozorenja, provjera što štiti `--api-key` i koje metrike postoje. Test opterećenja `vjezbe/l11_opterecenje.py` i zlatni skup `vjezbe/l8_tocnost.py` kroz vLLM (FP8, izvorni BF16, FP8 uz FP8 KV cache), a ako je u istom runtimeu prošla `g5`, isto i kroz `llama-server` sa SmolLM3 Q8_0. LLM Compressor i vLLM rade u zasebnim okruženjima. Na kraju preuzme `g67_logovi.zip`. Pokrenuta na kartici L4 5. 12. 2026. (vLLM tada nije krenuo jer `ninja` nije bio na putanji, popravljeno u bilježnici) te na A100, T4 i ponovno na L4 6. 12. 2026. (na L4 u istom runtimeu nakon `g8`), logovi su u `tools/sirovo/logovi/g67_colab_l4/`, `g67_colab_a100/`, `g67_colab_t4/` i `g67_colab_l4_2/`.
- `vjezbe_gpu/g8_opterecenje_lora.ipynb`: Colab bilježnica za poglavlje 19, Kvakin cilj "p95, 4 klijenta". Ponavlja lanac iz `g5` (trening Axolotlom, `merge-lora`, F16 GGUF i Q4_K_M), ponovno mjeri zlatni skup i pokreće test opterećenja `vjezbe/l11_opterecenje.py` doslovno na LoRA Q4_K_M. Na kraju preuzme `g8_logovi.zip`. Pokrenuta na kartici L4 6. 12. 2026., logovi su u `tools/sirovo/logovi/g8_colab_l4/`. Generator je `tools/colab/napravi_g8.py`.
- `../tools/sirovo/logovi/g9_colab_l4/g9_yarn_slika.py`: ćelija (ne bilježnica) za poglavlja 17 i 9, zalijepljena u isti Colab runtime nakon `g8`. Iz baznog Qwen3-8B napravi Q4_K_M i iglom u plastu sijena usporedi llama-server s YaRN-om i bez njega, iza granice treninga; zatim naredbu iz poglavlja 9 s Gemmom E2B i `mmproj-F16.gguf` pokrene na sintetičkoj slici. Dodatak `g9_dodatak_v.py` samo bilježi retke iz pokretanja s `-v`. Pokrenuto na kartici L4 6. 12. 2026., logovi su u istoj mapi.
- `vjezbe_gpu/g10_cpu_remote_code_ollama.ipynb`: Colab bilježnica bez grafičke kartice (runtime CPU) za poglavlja 10 i 2. Prolazi korake iz knjige za `trust_remote_code=True` na modelu `LiquidAI/LFM3-1.7B` s prikvačenim commitom (preuzmi samo kod, pročitaj ga, provjeri `auto_map`, učitaj), zatim instalira Ollamu, pokreće `ollama run gemma4:e2b` i API s `"think": false` i bez njega, provjerava je li `gemma4:e2b` ista datoteka kao GGUF iz knjige i na istom stroju za usporedbu pokreće `llama-server` b12110. Otvara se izravno u Colabu: [Open in Colab](https://colab.research.google.com/github/dodozg/od-vozaca-do-mehanicara/blob/main/prilozi/vjezbe_gpu/g10_cpu_remote_code_ollama.ipynb), zatim Runtime → Run all; na kraju preuzme `g10_logovi.zip`. Generator je `tools/colab/napravi_g10.py`.
- `vjezbe_gpu/g11_nvfp4_vllm.ipynb`: Colab bilježnica za poglavlje 18 (NVFP4). Preuzima gotov NVFP4 model iz ModelOpta, `nvidia/Qwen3-8B-NVFP4` (Apache 2.0, prikvačen commit), i pokreće naredbu `vllm serve … --quantization modelopt_fp4` iz poglavlja doslovno, zatim oba `grep`a iz poglavlja na `vllm.log`, da se vidi kojom jezgrom vLLM računa. Bilježi `compute_cap` kartice: na kartici Blackwell očekuje se izvorna FP4 jezgra, a na L4 ili A100 put bez nje. Na kraju `l8_tocnost.py` i `l11_opterecenje.py` kroz vLLM, za NVFP4 i za izvorni Qwen3-8B u BF16 na istoj kartici. Otvara se izravno u Colabu: [Open in Colab](https://colab.research.google.com/github/dodozg/od-vozaca-do-mehanicara/blob/main/prilozi/vjezbe_gpu/g11_nvfp4_vllm.ipynb), zatim Runtime → Change runtime type (kartica) i Runtime → Run all; na kraju preuzme `g11_logovi.zip`. Generator je `tools/colab/napravi_g11.py`.
- `vjezbe/`: skripte, po jedna za vježbu (`l1`...`l12`), te pomoćni `mjeri.py` i `posluzitelj.py`. Uz njih `odgovori.py` i `sumnjivi.py` (provjere podataka iz poglavlja 14) te u `podaci/` `sustav2.txt` (sistemska poruka s definicijama hitnosti, poglavlje 13).

Kvaka d.o.o. je izmišljena tvrtka. Skup za trening izrađen je iz 12 predložaka i rječnika (`vjezbe/l7_generiraj.py`, sjeme 42), pa nije zamjena za stvarne zapisnike: model koji ga dobro nauči na zlatnom skupu može biti znatno slabiji.

## Najbrži put: jedna skripta

`pokreni_vjezbe.py` priprema radnu mapu, pokreće sve CPU vježbe i uspoređuje rezultate s brojkama iz knjige. Radi na Windowsu i treba Python 3.14, Git for Windows i oko 40 GB na lokalnom disku. Sve vježbe traju oko 3 sata na mjernom stroju.

```bash
python pokreni_vjezbe.py popis
python pokreni_vjezbe.py priprema C:/vjezbe
python pokreni_vjezbe.py pokreni C:/vjezbe sve
python pokreni_vjezbe.py usporedi C:/vjezbe
```

Umjesto `sve` možeš navesti pojedine vježbe, npr. `L3 L7`. Završene vježbe se preskaču, a `--ponovi` ih pokreće iznova. Naredba `usporedi` piše `izvjestaj.md`. Stroge provjere gledaju što ne bi smjelo ovisiti o stroju (veličine datoteka, perpleksnost, točnost, tokene, sažetke podataka), dok se brzina i memorija samo prikazuju. Točnost i gubitak mogu se malo razlikovati među procesorima, pa odstupanje pregledaj prije nego što zaključiš da je knjiga zastarjela.

Skripta ne pokreće `--samo-velicine` iz `l9_trening.py` ni naknadna mjerenja iz zadnjeg dijela datoteke `mjerenja.md`.

## Inačice

Točan popis je u `okruzenje/`: `verzije.json` (llama.cpp, revizije i kontrolni zbrojevi modela), `requirements.txt` i `requirements-mergekit.txt`. `preuzmi.py` preuzima točno te revizije. Podaci iz `okruzenje/referenca` služe usporedbi.

| Alat | Inačica |
|---|---|
| Windows | 11 Pro 10.0.26300 |
| Python | 3.14.5 |
| torch | 2.15.0+cpu |
| transformers | 5.22.1 |
| peft | 0.21.2 |
| safetensors | 0.8.0 |
| accelerate | 1.15.0 |
| datasets | 5.1.0 |
| huggingface_hub | 2.4.0 |
| llama.cpp | b12110 (`cd959bae9`), `llama-b12110-bin-win-cpu-x64.zip` |
| mergekit | 0.1.5 |

## Priprema

Sve naredbe pokreću se iz radne mape na lokalnom disku, nikad na disku koji se sinkronizira u oblak. Radna mapa mora imati ovakav raspored:

    llama/          raspakirani llama.cpp b12110
    llama-src/      izvorni kod iste oznake, zbog convert_hf_to_gguf.py i gguf-py
    models/         modeli i međurezultati
    podaci/         kopija mape podaci iz ovih priloga
    skripte/        kopija mape vjezbe iz ovih priloga
    okruzenje/      kopija mape okruzenje iz ovih priloga
    logovi/         prazna mapa za ispise
    grafovi/        prazna mapa za CSV datoteke
    venv/           Python okruženje

```bash
py -3.14 -m venv venv
venv/Scripts/python -m pip install -r okruzenje/requirements.txt
venv/Scripts/python -X utf8 skripte/preuzmi.py models qwen gemma smol3 smol2 bge granite
```

Na Windowsu uvijek dodaj `-X utf8`, inače se dijakritici u ispisu pokvare. Za `curl` tijelo zahtjeva šalji iz UTF-8 datoteke (`--data-binary @upit.json`), jer `-d "...č..."` vrati pogrešku 400.

Pretvorba u GGUF mora koristiti `gguf-py` iz iste oznake llama.cpp. Paket `gguf` 0.19.0 s PyPI-ja ruši `convert_hf_to_gguf.py` s `AttributeError: LazyChunkedTensor`.

## Pokretanje po vježbama

| Vježba | Naredba | Trajanje na mjernom stroju |
|---|---|---|
| L1 | `bash skripte/l1_prva_voznja.sh`, `bash skripte/l1_posluzitelj.sh`, `bash skripte/l1_curl.sh` | oko 8 min |
| L2 | `python -X utf8 skripte/l2_mapa_modela.py models/SmolLM3-3B` | sekunde |
| L3 | `python -X utf8 skripte/l3_tokeni.py models/SmolLM3-3B models/SmolLM2-135M-Instruct GEMMA.gguf QWEN.gguf` | 1 min |
| L4 | `python -X utf8 skripte/l4_predlosci.py GEMMA.gguf models/SmolLM3-3B models/SmolLM2-135M-Instruct logovi/l4_server.txt`, zatim `l4b_predlosci.py GEMMA.gguf logovi/l4b_server.txt` | oko 5 min |
| L5 | `python -X utf8 skripte/l5_memorija.py logovi/l5_raw.txt grafovi/memorija_kontekst.csv GEMMA.gguf QWEN.gguf SMOL3.gguf` | 3 min |
| L6 | `l6_tekstovi.py`, pa `convert_hf_to_gguf.py`, pa `l6_kvantizacija.py quant`, `bench`, `ppl`; redoslijed je u `glavni_lanac.sh` | 15 min kvantizacija, oko 3 min po razini za ppl |
| L7 | `python -X utf8 skripte/l7_generiraj.py podaci`, `python -X utf8 skripte/l7_provjeri.py podaci` | sekunde |
| L8 | `python -X utf8 skripte/l8_tocnost.py MODEL.gguf NAZIV podaci LOG CSV --no-rea` | oko 10 min |
| L9 | `python -X utf8 skripte/l9_trening.py models/SmolLM2-135M-Instruct podaci models/l9/glavni --epohe 5 --r 8 --lr 5e-4`, zatim `bash skripte/l9_lanac.sh` | 35 min i 5 min |
| L10 | `python -X utf8 skripte/l10_kirurgija.py models/SmolLM2-135M-Instruct models/l10`, `bash skripte/l10_mergekit.sh`, `bash skripte/l10_mergekit2.sh` | 5 min |
| L11 | `python -X utf8 skripte/l11_opterecenje.py GEMMA.gguf LOG CSV` | oko 15 min |
| L12 | `python -X utf8 skripte/l12_rag.py GEMMA.gguf BGE.gguf GRANITE.gguf podaci/kvaka_prirucnik.md LOG` | oko 10 min |

`GEMMA.gguf` je `models/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf`, `QWEN.gguf` je `models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf`, a `SMOL3.gguf` je `models/smol3/SmolLM3-Q4_K_M.gguf`. Za L9 je model `HuggingFaceTB/SmolLM2-135M-Instruct`; oznaka `-v0.2` ne postoji kao javni repozitorij. Skripta `l10_mergekit2.sh` postoji zato što se `immutables` na Pythonu 3.14 bez prevoditelja ne može instalirati: koristi se njegova čista Python inačica.

Trajanja su približna i ovise o tome što još radi na računalu. Brzine su se na istom stroju u istom danu razlikovale i do dva puta.

## Napomene o putanjama i ograničenjima skripti

- Skripte su one iz mjerenja. Naknadno su promijenjene samo `preuzmi.py` i `l10_mergekit*.sh`, da koriste točne inačice; izvornici su u `tools/sirovo/skripte` repozitorija. Putanje su relativne prema radnoj mapi opisanoj gore i tvrdo upisane (`llama/llama-server.exe`, `models/...`, `logovi/...`, `podaci`, `grafovi/...`). Bash skripte (`l1_*.sh`, `l9_lanac.sh`, `glavni_lanac.sh`, `l10_mergekit*.sh`) uz to koriste `venv/Scripts/python`, `taskkill` i `cygpath`, dakle rade samo u Git Bashu na Windowsu. `glavni_lanac.sh` je zapis redoslijeda kojim su izvedene vježbe L9 do L12 i L6 (imatrix, ppl), a ne univerzalna skripta. Neke skripte očekuju datoteke koje ovdje nisu priložene (`models/tekst/*.txt` nastaje pokretanjem `l6_tekstovi.py`; `models/l9/...` nastaje treningom).
- Izvadci s Wikipedije korišteni u mjerenju su u `podaci/tekst` (CC BY-SA, vidi `ATRIBUCIJA.md`), a u radnu mapu idu u `models/tekst`. Modeli se preuzimaju s `preuzmi.py`, a puni članci s `l6_tekstovi.py` (čeka 8 s između zahtjeva).
- `mjeri.py` mjeri memoriju samo kad je izravno pokrenuta naredba stvarni proces. Za Python pokrenut iz `venv\Scripts\python.exe` vraća brojku launchera (5 MB), pa te vrijednosti iz logova treninga ne vrijede.
- Logovi i CSV izmjerenih vrijednosti nisu u ovoj mapi: sažeti su u datoteci `mjerenja.md`, a CSV-ovi u `grafovi/`.
