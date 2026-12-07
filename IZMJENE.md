# Izmjene

Broj izdanja upisuje se samo ovdje: naslovnica i objava uzimaju najgornji zapis. Svako izdanje ima git oznaku (`v2026.11`) i Release s PDF-om na GitHubu, pa su stare inačice uvijek dostupne.

- **Novo izdanje** (`2026.11`, godina i mjesec): podignute inačice alata, nova mjerenja ili novi sadržaj. Zapis mora sadržavati redak `Stanje alata i mjerenja: D. M. GGGG.`
- **Ispravak** (`2026.11.1`, treći broj): ispravljene greške, a inačice i mjerenja ostaju isti. Datum stanja nasljeđuje se od prethodnog zapisa.
- Novo izdanje u mjesecu koji već ima izdanje dobiva treći broj (`2026.12.1`) i vlastiti redak `Stanje alata i mjerenja`.

## 2026.12.7

Novo mjerenje: NVFP4 iz poglavlja 18 pokrenut kroz vLLM na kartici A100 u Google Colabu. Stanje alata i mjerenja: 7. 12. 2026. Alati: vLLM 0.33.0 (torch 2.14.0+cu130, FlashInfer 0.7.2.post1), model `nvidia/Qwen3-8B-NVFP4` (ModelOpt 0.35.0).

- Poglavlje 18, „Zamka: model radi, a sporiji put je tih”: umjesto okvira „Nije pokrenuto” mjerenje na A100 (bez izvorne FP4 jezgre). vLLM bira `MarlinNvFp4LinearKernel` i ispisuje upozorenje `Your GPU does not have native support for FP4 computation…`; `grep` iz knjige hvata oba retka. Model sam uključuje FP8 KV cache (`kv_cache_quant_algo` u `hf_quant_config.json`). Prema BF16 na istoj kartici: 9 polja zlatnog skupa manje (120 prema 129 od 160), a po klijentu oko 160 prema 90 tokena u sekundi. Dva nova retka u „Kad zapne”.
- `mjerenja.md`: dopuna „NVFP4 kroz vLLM na A100 (poglavlje 18)” od 7. 12. 2026.; logovi u `tools/sirovo/logovi/g11_colab_a100/`.
- Nova Colab bilježnica `prilozi/vjezbe_gpu/g11_nvfp4_vllm.ipynb` (generator `tools/colab/napravi_g11.py`).
- Izvorna FP4 jezgra (kartica Blackwell) i dalje nije viđena; okvira „Nije pokrenuto” u knjizi više nema.

## 2026.12.6

Novo mjerenje: LM Studio na mjernom laptopu bez grafičke kartice te `trust_remote_code` i Ollama na procesoru u Google Colabu. Stanje alata i mjerenja: 7. 12. 2026. Alati: LM Studio 0.4.30 (motor llama.cpp `vulkan-avx2` 2.86.1), Ollama 0.40.21, transformers 5.22.1 i torch 2.14.1 (CPU), llama.cpp b12110.

- Poglavlje 2: LM Studio pokrenut i izmjeren s našom datotekom Gemma 4 E2B Q4_K_M. Po zadanom model razmišlja (oko 56 s za „Dobar dan!”); isključuje ga samo polje `"reasoning_effort": "none"` (3,8 s), a `chat_template_kwargs` i `"reasoning": "off"` ne. Integrirana grafika Intel UHD (Vulkan) sporija je od samog procesora (4,1 prema 5,5 tokena u sekundi), a `llama-server` iste večeri daje 7,1.
- Poglavlje 2, Ollama: pokrenuta u Colabu na procesoru (ne na laptopu). Oznaka `gemma4:e2b` nije naša datoteka (3,50 GB prema 3,11 GB, uz projektor za slike i pomoćni model); Ollama iznutra pokreće `llama-server` s kontekstom 4096 i spekulativnim dekodiranjem. Po zadanom razmišlja (70 do 101 s), a `"think": false` daje „Dobar dan!” za 3 do 5 s.
- Poglavlje 10, `trust_remote_code`: umjesto okvira „Nije pokrenuto” mjerenje s `LiquidAI/LFM3-1.7B` (prikvačen commit). Bez argumenta `ValueError`, s argumentom model se učitava, a kod je kopiran u `~/.cache/huggingface/modules/transformers_modules/` pod hashem commita; pretraga uzoraka u tri `.py` datoteke nije našla ništa, što ne dokazuje sigurnost.
- `mjerenja.md`: dopune „LM Studio na laptopu (poglavlje 2)” od 6. 12. i „`trust_remote_code` i Ollama na Colab CPU-u (poglavlja 10 i 2)” od 7. 12. 2026.; sirovi logovi i skripta `lms_mjeri.py` u `tools/sirovo/logovi/laptop_lmstudio/`, logovi dvaju prolaza u `tools/sirovo/logovi/g10_colab_cpu/`.
- Nova Colab bilježnica `prilozi/vjezbe_gpu/g10_cpu_remote_code_ollama.ipynb` (generator `tools/colab/napravi_g10.py`), za runtime bez kartice.
- Neprovjeren ostaje jedan okvir „Nije pokrenuto”: NVFP4 (traži karticu Blackwell).

## 2026.12.5

Novo mjerenje: završne provjere na laptopu bez grafičke kartice, test opterećenja Kvake s LoRA modelom, FP8 i vLLM iz poglavlja 18 ponovno na kartici L4 te YaRN i slika na kartici L4, sve u Google Colabu. Stanje alata i mjerenja: 6. 12. 2026. Alati: llama.cpp b12110, axolotl 0.21.1, llmcompressor 0.15.0 i vllm 0.33.0 kao dosad; na laptopu huggingface_hub 2.6.0 i 2.4.0, openai 3.65.0 i mergekit 0.1.5; ostala mjerenja nisu mijenjana.

- Zastarjeli okviri: Axolotlovi ključevi u poglavlju 14 i naredba za GPU u dodatku B sada kažu gdje su pokrenuti, a poglavlje 16 upućuje na izmjereno spajanje nakon pravog QLoRA treninga.
- Poglavlje 2: izmjereno sučelje u pregledniku i `--api-key` (bez ključa 401, s pravim 200, `/health` ostaje otvoren). U primjeru s bibliotekom `openai` promijenjen je upit jer je Gemma na „Reci dobar dan.” odgovorila indonezijski; dodan je savjet `python -X utf8` za Windows.
- Poglavlje 10: izmjereni `hf download` s provjerom SHA256, privremena varijabla okruženja i predmemorija. Upozorenje: `hf cache prune` briše preuzimanja vezana uz točnu reviziju jer nemaju referencu.
- Poglavlje 13: gramatika iz datoteke radi. Shema zadana s `-jf` u llama.cppu b12110 ruši svaki zahtjev (HTTP 400 `Unexpected empty grammar stack`); zaobilaznice su shema u zahtjevu (`response_format`) uz `--reasoning off` ili gramatika iz loga poslužitelja. Novi redak u okviru „Simptom → uzrok”.
- Poglavlje 17: spajanje passthrough izmjereno (30 slojeva, gubitak 0,4675); preklapanje slojeva daje 40 slojeva, veću datoteku, gubitak 0,6527 i krivo polje u odgovoru.
- Dodatak B: okvir uz `--api-key` sada je izmjeren.
- Poglavlja 16 i 19: treći trening istim receptom dao je 96,3 % (154/160) prema 91,9 % iz izdanja 2026.12.4, pa dva treninga istim receptom razlikuju se za 7 polja; savjet da se trenira barem dvaput. Test opterećenja na L4: p95 s četiri klijenta 4,09 s uz `-np 1` i 1,47 s uz `-np 4`, pa je cilj Kvake za brzinu na L4 dosegnut. Tablica „Gdje Kvaka stvarno stoji” i sljedeći koraci to sada kažu; trošak i dalje nije izmjeren.
- Poglavlje 18: vLLM na L4 pokrenut i izmjeren. Zlatni skup BF16 48, FP8 44 (5 polja manje u polju `uredaj`), FP8 KV cache 34; test opterećenja do 455 tokena u sekundi s osam klijenata, oko 2,1 puta više od llama-servera s Q8_0 na istoj kartici (izračun, formati se razlikuju). FP8 KV cache na L4 gotovo udvostručuje mjesto za tokene. Rečenica o točnosti na različitim karticama ublažena (mijenja se najviše za jedno polje), recept za FP8 traje 22 do 46 s.
- Poglavlje 17, YaRN: umjesto okvira „Nije pokrenuto” mjerenje na Qwen3-8B (granica treninga 40 960 tokena, `-c 81920`). Bez YaRN-a llama-server kontekst reže na granicu i zahtjev od 68 777 tokena odbija (HTTP 400); s YaRN-om log pokazuje `freq_scale = 0.5`, a igla 68 % iza granice pronađena je na sva tri mjesta, uz oko tri puta sporiji prefill. Zlatni skup isti s YaRN-om i bez njega (132/160), iako se izlaz razlikuje u 6 od 40 zapisnika. Novi redak u okviru „Simptom → uzrok”.
- Poglavlje 9, slika: naredba s `--mmproj` pokrenuta s Gemmom E2B; model je sintetičku sliku opisao točno, za 3,1 s, a bez `--mmproj` poslužitelj vraća HTTP 500 `image input is not supported`. Redak u okviru „Simptom → uzrok” sada navodi tu poruku.
- Gradnja: `tools/gradi.py` sada sam ispisuje PDF preko `tools/ispisi_pdf.py` (čeka prijelom Paged.js, PDF bez oznaka), umjesto Chromeove naredbe `--print-to-pdf` koja je davala označeni PDF i ponekad prekidala prijelom. README opisuje gradnju jednom naredbom.
- `mjerenja.md`: četiri dopune od 6. 12. 2026. (laptop, Kvaka s četiri klijenta na L4, FP8 i vLLM na L4, YaRN i slika na L4).
- Nova Colab bilježnica `prilozi/vjezbe_gpu/g8_opterecenje_lora.ipynb` (generator `tools/colab/napravi_g8.py`); sirovi logovi u `tools/sirovo/logovi/laptop_zavrsne/`, `g8_colab_l4/`, `g67_colab_l4_2/` i `g9_colab_l4/` (uz ćeliju `g9_yarn_slika.py`).
- Neprovjereno ostaju tri okvira „Nije pokrenuto”: Ollama i LM Studio, `trust_remote_code` i NVFP4 (traži karticu Blackwell).

## 2026.12.4

Novo mjerenje: cijeli lanac s pravim QLoRA treningom (Qwen3-8B, kartica L4) te FP8 i vLLM iz poglavlja 18 na karticama L4, A100 i T4, sve u Google Colabu. Stanje alata i mjerenja: 6. 12. 2026. Alati: axolotl 0.21.1 i llama.cpp b12110 kao dosad; llmcompressor 0.15.0 (uz compressed-tensors 0.20.1, transformers 5.21.0) i vllm 0.33.0 (uz compressed-tensors 0.17.0, transformers 5.20.2), svaki u svom okruženju; ostala mjerenja nisu mijenjana.

- Poglavlje 16, novi odjeljak „Cijeli lanac na kartici”: trening, spajanje, pretvorba u F16 GGUF i Q4_K_M, zlatni skup. Qwen3-8B s LoRA-om daje 91,9 % u Q4_K_M i 92,5 % u F16, baza bez treninga 83,1 %. Cilj od 90 % dosegnut je s rezervom od 3 polja, na izmišljenim podacima. Predložak je isti u sva četiri GGUF-a. Uvod poglavlja, razina 1, „Što bi Kvaki trebalo za 90 %” i sažetak to sada kažu.
- Poglavlje 19: uvod, „LoRA za zapisnike”, „Spajanje, pretvorba i kvantizacija”, „Mjerenje štete”, „Posluživanje”, „Gdje Kvaka stvarno stoji” (zasebna tablica za karticu L4), sljedeći koraci i sažetak dopunjeni rezultatima s kartice L4. Na laptopu ciljevi i dalje nisu dosegnuti.
- Poglavlje 18: umjesto četiri okvira „Nije pokrenuto” mjerenja. Naredba `vllm serve` radi doslovno na A100 i T4, a na L4 je stala jer FlashInfer traži `ninja`; log pokazuje koliko memorije ide modelu, a koliko KV cacheu. Recept za FP8 radi doslovno, za pola minute i uglavnom u RAM-u, pa oznaka vježbe sada kaže RAM 12 GB i VRAM 2 GB. Novi odjeljak „Rezultat vježbe” sa zlatnim skupom i testom opterećenja. FP8 KV cache izmjeren na A100, a na T4 ga vLLM odbija. Odjeljak „Zamka” sada ima tri kartice: na A100 nema nikakvog retka o FP8 jezgri, a na T4 FP8 model daje besmislicu i uz shemu ruši poslužitelj; `grep` je proširen riječju `selected`. Izmjereno je i što štiti `--api-key` i koje metrike postoje; dva nova retka u okviru „Simptom → uzrok”.
- `mjerenja.md`: dvije dopune, od 5. 12. (cijeli lanac) i od 5. i 6. 12. 2026. (FP8 i vLLM).
- Colab bilježnice `prilozi/vjezbe_gpu/g5_cijeli_lanac.ipynb` i `g6_g7_fp8_vllm.ipynb` (generatori `tools/colab/napravi_g5.py` i `napravi_g67.py`); sirovi logovi u `tools/sirovo/logovi/g5_colab_l4/`, `g67_colab_l4/`, `g67_colab_a100/` i `g67_colab_t4/`.

## 2026.12.3

Novo mjerenje: Axolotl i Unsloth iz poglavlja 16 pokrenuti na grafičkoj kartici (NVIDIA L4 u Google Colabu), s Qwen3-8B. Stanje alata i mjerenja: 5. 12. 2026. Alati: axolotl 0.21.1 (uz transformers 5.20.1, peft 0.21.2, trl 1.14.1) i unsloth 2026.11.2 (uz transformers 5.17.0, trl 1.15.0), oba uz bitsandbytes 0.50.2 i Colabov torch 2.14.1; ostala mjerenja nisu mijenjana.

- Poglavlje 16, Axolotl: umjesto dva okvira „Nije pokrenuto” mjerenje. YAML radi doslovno; `pip install "axolotl==0.21.1"` na Pythonu 3.13 pada na `zstandard==0.22.0`, a prolazi kroz `uv` uz `zstandard==0.23.0`. Trening 90 koraka za 589 s uz vrh 8344 MiB; `merge-lora` drži bazu na kartici, uz vrh 16 482 MiB, i daje BF16 model bez kvantizacije. Probni `max_steps: 20` uz `evals_per_epoch: 4` evaluira svaka 2 koraka.
- Poglavlje 16, Unsloth: umjesto okvira „Nije pokrenuto” mjerenje. Skripta radi doslovno: trening 420 s uz vrh 7000 MiB, uključujući spajanje; `merged_16bit` daje BF16 model iste veličine kao baza. Gubitak se računa na cijelom tekstu, a ne samo na odgovoru, pa nije usporediv s Axolotlovim.
- Poglavlje 16, „Što unajmiti”: tablica vrha VRAM-a za PEFT, Axolotl i Unsloth, vrijeme na L4, zaseban odlomak o gubitku; uvod razine 3 kaže što je pokrenuto.
- Poglavlje 15: rečenica o izmjerenom vrhu Axolotla i Unslotha (ispod 12 GB) uz neizmjerene uštede.
- `mjerenja.md`: dopuna od 5. 12. 2026. za Axolotl i Unsloth.
- Nove Colab bilježnice `prilozi/vjezbe_gpu/g3_axolotl.ipynb` i `g4_unsloth.ipynb` (generatori `tools/colab/napravi_g3.py` i `napravi_g4.py` čitaju YAML i skriptu iz poglavlja); sirovi logovi u `tools/sirovo/logovi/g3_colab_l4/` i `g4_colab_l4/`.

## 2026.12.2

Novo mjerenje: QLoRA trening kroz PEFT na grafičkoj kartici (Tesla T4 u Google Colabu), s Qwen3-8B. Stanje alata i mjerenja: 5. 12. 2026. Alati za trening su transformers 5.22.1 i peft 0.21.2 kao na laptopu, uz bitsandbytes 0.50.2 i Colabov torch 2.14.1; Axolotl i Unsloth i dalje su prema dokumentaciji od 5. 11. 2026.

- Poglavlje 15: umjesto okvira „Nije pokrenuto” uz `BitsAndBytesConfig` mjerenje (kod radi, `load_in_4bit` u `from_pretrained` javlja `TypeError`).
- Poglavlje 15, „Što staje na 8–12 GB” postaje „Koliko memorije treba”: uz račun izmjerena memorija po fazama (baza u NF4 6,1 GB jer embeddingi i izlazni sloj ostaju u BF16, nakon `prepare_model_for_kbit_training` 8,6 GB, vrh treninga 12,2 GB prema PyTorchu i 14,1 GB prema `nvidia-smi`, bez gradient checkpointinga OOM). Zaključak je ispravljen: s ovim receptom 8B ne staje na 12 GB.
- Poglavlje 16: VRAM za najam polazi od izmjerenih 13 439 MiB i kartice od 16 GB; novi odlomak o vremenu (65,7 s po koraku na T4) i gubitku; uvod razine 3 kaže što je pokrenuto.
- `mjerenja.md`: dopuna od 5. 12. 2026. sa strojem, receptom, memorijom po fazama, sastavom baze i OOM-om.
- Nova Colab bilježnica `prilozi/vjezbe_gpu/g2_qlora_peft.ipynb` (generator `tools/colab/napravi_g2.py`); sirovi logovi u `tools/sirovo/logovi/g2_colab_t4/`.

## 2026.12.1

Novo mjerenje: llama-server i djelomično prebacivanje na grafičkoj kartici (Tesla T4 u Google Colabu). Stanje alata i mjerenja: 5. 12. 2026. Alati su isti (llama.cpp b12110, ovdje izgrađen s CUDA-om), a mjerenja na laptopu su od 4. i 26. 11. 2026.

- Poglavlje 8, „NVIDIA i VRAM”: umjesto okvira „Nije pokrenuto” mjerenje naredbe `-ngl all` (84 do 92 tok/s kroz `llama-server`, 98 tok/s kroz `llama-bench`) i zadanog `-ngl auto` (svi slojevi na kartici), te izmjerena tablica djelomičnog prebacivanja uz izračunatu.
- Poglavlje 8: redak `offloaded N/M layers to GPU` llama.cpp b12110 ispisuje samo uz `-v`; ni N jednak M ne znači da je cijela datoteka na kartici (Gemmine tablice embeddinga, 1756 MiB, ostaju u RAM-u). Ograda o embeddingu i okvir „Simptom → uzrok” to sad navode; isto i tablica u poglavlju 19.
- `mjerenja.md`: dopuna od 5. 12. 2026. sa strojem, naredbama, ispisima i neuspjelim prvim pokušajima (port 8080, web-sučelje kod plitkog klona).
- Nova Colab bilježnica `prilozi/vjezbe_gpu/g1_llama_server_gpu.ipynb`; sirovi logovi u `tools/sirovo/logovi/g1_colab_t4/`.

## 2026.12

Novo mjerenje: SmolLM3-3B na zlatnom skupu. Stanje alata i mjerenja: 26. 11. 2026. Alati su isti (llama.cpp b12110), a ostala mjerenja su od 4. 11. 2026.

- Poglavlje 12, vježba, korak 4: umjesto okvira „Nije pokrenuto” izmjereni rezultat za SmolLM3 Q8_0, Q4_K_M i Q2_K (točnost po polju 31,9 %, 33,1 % i 21,2 %, trajanje 712 s, 350 s i 324 s) i usporedba s PPL-om i KLD-om istih datoteka. Petlja u koraku 4 sad prolazi Q2_K umjesto Q3_K_M, kao u mjerenju.
- Poglavlje 12: tekst o rezultatima više ne kaže da SmolLM3 na zlatnom skupu nije mjeren; okvir „Simptom → uzrok” opisuje zauzet port 8091.
- `mjerenja.md`: novi odjeljak za SmolLM3 u L8, s ponovljenim prolazom Q2_K i opisom neuspjelog prvog pokušaja.
- Sirovi logovi `l8_smol3_*` i CSV `tocnost_zlatni_smol3.csv` dodani u `tools/sirovo` i `prilozi/grafovi`.

## 2026.11.2

Ispravak bez promjene mjerenja, prema recenziji.

- Naslovnica: DOI (Zenodo), a uvod navodi adresu repozitorija s prilozima.
- Hrvatski navodnici „…” u cijeloj knjizi.
- Okvir „Pokrenuto u drugom obliku” za osam naredbi koje jesu izvedene, ali iz druge ljuske, kroz skriptu ili lanac skripti; „Nije pokrenuto” ostaje samo za neizvedeno.
- Popravljeni prikazi: `_0` u poglavlju 11, ispis iz poglavlja 17, upit s „pumpa” u poglavlju 13, eksponenti u poglavljima 7, 16 i 19.
- Decimalni zarezi u vježbi poglavlja 7, `×` u računima poglavlja 1 i 3, „macOS-u”, „izračunat”.
- Okviri „Nakon ovog poglavlja znaš” svi su liste; potpisi slika bez završne točke, potpis slike u poglavlju 11 navodi i brzinu.
- Naslov vježbe više ne ostaje sam na dnu stranice; sažetak poglavlja 13 kraći.

## 2026.11.1

Ispravak bez promjene mjerenja; repozitorij postaje javan i arhivira se na Zenodu.

- Licence: knjiga pod CC BY 4.0 (navedeno i na naslovnici), skripte pod MIT.
- Podaci za citiranje (`CITATION.cff`) i za Zenodo (`.zenodo.json`).
- Radne bilješke (planovi, upute za pisanje, stanje posla) više nisu dio repozitorija.

## 2026.11

Prvo dovršeno izdanje. Stanje alata i mjerenja: 4. 11. 2026. (llama.cpp b12110).

- Oznaka izdanja na naslovnici.
- Poglavlja 11 i 12 navode da su izvadci teksta iz mjerenja priloženi u `prilozi/podaci/tekst`.
- Poglavlje 17: izlaz modela sa šumom mijenja se od pokretanja do pokretanja, a `dare_ties` pada uz `HF_HUB_OFFLINE=1`.
- `prilozi/`: točne inačice alata i modela, `pokreni_vjezbe.py` za pokretanje i usporedbu CPU vježbi te mjesečna automatska provjera aktualnosti.
