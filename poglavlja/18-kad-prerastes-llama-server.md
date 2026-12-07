# Kad prerasteš llama-server

::: {.cilj}
**Nakon ovog poglavlja znaš:**

- izmjeriti poslužitelj pod opterećenjem i pročitati TTFT, brzinu po klijentu, ukupnu brzinu i p95
- odlučiti je li `llama-server` dovoljan ili treba prijeći na vLLM
- izabrati format kvantizacije za poslužitelj s GPU-om i prepoznati tihi pad na sporiji put
- što pratiti u pogonu i što provjeriti prije nego što poslužitelj otvoriš korisnicima
:::

Ovo je poglavlje izborno. Dosad je model služio jednom korisniku. Što se dogodi kad ih stigne četvero odjednom? Odgovor daje mjerenje, a alat biraš tek nakon njega.

## Test opterećenja

Skripta `l11_opterecenje.py` sama pokreće `llama-server`, šalje mu istodobne zahtjeve i mjeri svaki od njih. Koristi samo standardnu biblioteku Pythona.

::: {.vjezba}
**Vježba: opteretiti poslužitelj** `CPU` · RAM 8 GB · disk 3,2 GB · 15 min

Koristiš radnu mapu iz `prilozi/README.md` i Gemmu iz poglavlja 2, a putanju modela prilagodi svojoj. Skripta radi na Windowsima jer pokreće `llama/llama-server.exe` i koristi `mjeri.py`.

```bash
python -X utf8 skripte/l11_opterecenje.py \
  models/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf \
  logovi/l11_server.txt grafovi/opterecenje.csv
```

Za svaki `--parallel` skripta pokrene ovakav poslužitelj (sama koristi port 8094):

```bash
llama/llama-server.exe -m GEMMA.gguf --port 8080 --host 127.0.0.1 \
  -c 8192 -t 4 -np 4 --reasoning off
```

Svaki klijent traži popis koraka za provjeru kvara, uz `max_tokens` 48, `ignore_eos` i `stream`, pa svaki zahtjev daje točno 48 tokena. Početak poruke razlikuje se od klijenta do klijenta, da prompt cache ne bude zajednički. Ispis izgleda ovako (redak je ovdje prelomljen):

```text
### --parallel 4 []: total_slots=4, n_ctx po slotu=2048
  klijenata 4 zahtjeva 8 tokena 384: TTFT p50 4.91 s p95 5.05 s |
  latencija p50 13.17 s p95 13.36 s | po klijentu 5.7 tok/s |
  ukupno 14.61 tok/s | peak WS 2798 MB
```

Stupac peak WS zapravo je u MiB. Zadnji prolaz skripte, sa `--no-kv-unified`, zanemari: log pokazuje `kv_unified = 'false'` i u prolazima bez te zastavice, pa usporedba ništa ne mjeri. Dretve (`-t`) i slučajeve mijenjaš u popisu `SLUCAJ` na vrhu skripte.
:::

Rezultat s laptopa (i5-10210U, 16 GB, bez GPU-a), s Gemmom 4 E2B Q4_K_M. Vremena su u sekundama. Izmjeri svoje jer je ovo jedan model i jedna vrsta zahtjeva.

| `-np` / klijenata | TTFT p50 / p95 | Latencija p50 / p95 | tok/s po klijentu | tok/s ukupno |
|:---|---:|---:|---:|---:|
| 1 / 1 | 0,57 / 0,57 | 4,78 / 4,78 | 11,31 | 10,23 |
| 1 / 4 | 14,31 / 14,46 | 18,49 / 18,77 | 11,13 | 10,4 |
| 2 / 2 | 2,49 / 2,6 | 8,43 / 8,51 | 7,88 | 11,37 |
| 2 / 4 | 9,12 / 10,2 | 16,24 / 16,29 | 7,6 | 12,34 |
| 4 / 4 | 4,91 / 5,05 | 13,17 / 13,36 | 5,7 | 14,61 |
| 4 / 8 | 13,79 / 13,8 | 21,85 / 21,86 | 5,81 | 17,56 |

### Što znači koji stupac

- **TTFT** (time to first token) je vrijeme od slanja zahtjeva do prvog tokena. Uključuje čekanje u redu i prefill. To je trenutak u kojem korisnik vidi da se nešto događa.
- **Latencija** je vrijeme do zadnjeg tokena, dakle cijeli zahtjev.
- **p50 i p95**: polovica zahtjeva završi unutar p50, a 95 % unutar p95. Cilj se postavlja na p95 jer prosjek skriva one koji najdulje čekaju.
- **tok/s po klijentu** je brzina teksta nakon prvog tokena. Čekanje nije uračunato.
- **tok/s ukupno** su svi tokeni podijeljeni s ukupnim vremenom testa. To je kapacitet poslužitelja, na engleskom throughput.

Pazi na veličinu uzorka: svaki red ima 2 do 8 zahtjeva. Uz toliko malo uzoraka skripta za p95 uzima najsporiji zahtjev, a uz dva zahtjeva to je i p50, pa su u prvom redu oba broja ista. Za pravu odluku pošalji stotine zahtjeva.

### Kako čitati redove

**Jedan broj vara.** U redu 1 / 4 brzina po klijentu je odličnih 11,13 tok/s, a korisnik čeka 14,31 s na prvi token. Klijenti stoje u redu, a kad dođu na red, tekst teče punom brzinom.

**Više slotova skraćuje čekanje, a usporava tekst.** Četiri klijenta na četiri slota dočekaju prvi token za 4,91 s, ali brzina po klijentu pada na 5,7 tok/s.

**Kapacitet raste umjereno.** S ista četiri klijenta ukupna brzina ide 10,4, pa 12,34, pa 14,61 tok/s, što je 1,4 puta za četiri puta više slotova. Stroj je isti, dretve iste i memorija ista.

**Zbroj ne odgovara.** Četiri klijenta po 5,7 tok/s dala bi 22,8 tok/s, a izmjereno je 14,61. Brzina po klijentu ne računa vrijeme do prvog tokena, a ukupna ga računa.

### Kako slotovi dijele kontekst

Iz poglavlja 8 znaš da je `-c` ukupan broj koji `-np` dijeli na slotove. Log to potvrđuje za `-c 8192` (redak je prelomljen):

```text
load_model: initializing, n_slots = 4, n_ctx_slot = 2048,
  kv_unified = 'false'
```

| `-np` | Kontekst po slotu | Vršni RSS |
|---:|---:|---:|
| 1 | 8192 | 2681 do 2698 MiB |
| 2 | 4096 | 2709 do 2741 MiB |
| 4 | 2048 | 2798 do 2812 MiB |

RAM gotovo miruje jer je ukupan kontekst isti. Cijena je u tome što svaki korisnik dobiva četvrtinu konteksta, pa poruka koja je radila na jednom slotu na četiri može prijeći granicu. Broj slotova zadaj izričito: u našem pokusu `-c 4096` bez `-np` sam je dao 4 slota.

### Što to znači za Kvaku

Cilj je p95 ≤ 5 s.

| Istodobno | Najbolji p95 latencije | Cilj |
|---:|---:|:---|
| 1 | 4,78 s (`-np 1`) | ispunjen, za 0,22 s |
| 2 | 8,51 s (`-np 2`) | nije ispunjen |
| 4 | 13,36 s (`-np 4`) | nije ispunjen |

Na četiri slota već i sam prvi token stiže za 5,05 s. Račun pokazuje zašto slotovi ne mogu spasiti cilj: četiri odgovora od 48 tokena u 5 s traže 4 × 48 / 5 = 38,4 tok/s, i to prije prefilla, a laptop daje 14,61 do 17,56 tok/s. Nedostaje više nego dvostruko.

I red s jednim klijentom je povoljan slučaj: 48 tokena i dva zahtjeva. Pravi zapisnici iz poglavlja 9 imaju p95 od 6,7 s, jedan po jedan. Ovaj laptop dakle ne ispunjava Kvakin cilj ni za jednog korisnika na pravom poslu, a za više njih ni približno. To je problem kapaciteta hardvera, a vLLM ga na ovom stroju ne rješava jer traži Linux i, za svoju glavnu namjenu, GPU. Kvakin idući korak je jedna kartica prema računici iz poglavlja 8, isti test i mjerenje koliko zahtjeva stvarno stiže istodobno.

## Pravilo: kada prijeći

Prvo pokreni test na hardveru na kojem ćeš raditi, s brojem klijenata koji stvarno očekuješ. Ako je cilj ispunjen, ostani. Promjena poslužitelja donosi dodatan posao, a ovdje ništa ne bi popravila.

| Pitanje | `llama-server` | vLLM ili SGLang |
|:---|:---|:---|
| Korisnika istodobno | šačica | mnogo, s vršnim opterećenjima |
| Hardver | CPU, Apple, jedan GPU, miješano | Linux, jedan ili više GPU-a |
| Format | GGUF | safetensors s kvantizacijom za GPU |
| Prioritet | jednostavnost | tok/s po euru |

Prije prelaska isprobaj jeftinije poteze: kraći `max_tokens`, kraći prompt, manji model koji cijeli stane u VRAM i drugi `-np`. Prijeđi kad na GPU-u s optimalnim postavkama p95 i dalje ne prolazi, kad imaš više kartica ili kad na računu ima smisla izvući više tok/s iz istog najma. Usporedba je poštena samo na istoj kartici, s istim zahtjevima i na istom cilju p95: bilježiš najveću ukupnu brzinu uz koju se cilj još drži, pa je dijeliš s cijenom.

## Što vLLM dodaje

vLLM je poslužitelj građen za mnogo istodobnih zahtjeva. Službeno radi na Linuxu, a na Windowsima preko WSL-a. Govori isti OpenAI-kompatibilan API iz poglavlja 13, pa klijent ostaje gotovo isti.

**Kontinuirano spajanje u serije** (continuous batching). Klasična serija čeka da svi zahtjevi završe, pa kratak odgovor stoji uz dugi. Ovdje se sastav serije mijenja u svakom koraku: čim jedan zahtjev završi, novi uskače. `llama-server` također ima tu mogućnost (`--cont-batching`, zadano uključeno), ali unutar broja slotova zadanog pri pokretanju. vLLM ima raspoređivač koji sam odlučuje koliko zahtjeva pušta u rad prema tome koliko ima memorije.

**PagedAttention.** To je odgovor na pitanje dijeljenja `-c`. Operacijski sustav programu daje memoriju u stranicama koje mogu biti bilo gdje i dodjeljuje ih kad zatrebaju. PagedAttention isto radi s KV cacheom: dijeli ga na blokove stalne veličine, a tablica blokova povezuje redoslijed tokena s njihovim stvarnim mjestom u memoriji. Blokovi se uzimaju tek kad nastanu novi tokeni, pa kratki razgovor ne drži rezervu dugog. Zahtjevi s istim početkom mogu dijeliti iste blokove.

Posljedica za tebe: više ne dijeliš kontekst na jednake dijelove. Zadaješ koliko kartice poslužitelj smije uzeti i koliki smije biti jedan zahtjev, a ostalo je zajednički bazen.

**SGLang** je alternativa iste vrste, s OpenAI-kompatibilnim API-jem i podrškom za više GPU-a. Dokumentacija kao glavnu značajku navodi RadixAttention i prefix caching, ponovnu upotrebu već izračunatog KV cachea za zajednički početak prompta, a sam se projekt opisuje kao optimiziran za rad s agentima. Ima smisla kad mnogo zahtjeva dijeli dugačak početak, primjerice istu sistemsku poruku. Između ta dva alata ne biraj po tuđim tablicama: pusti isti test na svojem opterećenju.

### Naredba

Provjereno na docs.vllm.ai 5. 11. 2026.; zadnja inačica na PyPI-ju tada je 0.33.0. Dokumentacija se brzo mijenja, pa provjeri sa `vllm serve --help`.

```bash
vllm serve ./SmolLM3-3B-FP8-Dynamic \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size 1 \
  --api-key "$VLLM_API_KEY"
```

Naredba je pokrenuta doslovno, s vLLM-om 0.33.0, na unajmljenim karticama u Google Colabu (bilježnica `prilozi/vjezbe_gpu/g6_g7_fp8_vllm.ipynb`). Na kartici L4, 5. 12. 2026., poslužitelj se nije pokrenuo. FlashInfer, biblioteka jezgri koju vLLM koristi, pri prvom pokretanju sam prevodi jezgre i za to traži programe `ninja` i `nvcc`. `ninja` nije bio na putanji, pa je pokretanje stalo s `FileNotFoundError`. Kad je dodan, uz `CUDA_HOME=/usr/local/cuda`, poslužitelj se 6. 12. 2026. javio spremnim nakon 250 s na kartici A100 (40 GB), 241 s na kartici L4 (24 GB) i 175 s na kartici T4 (16 GB). Veći dio tog vremena odlazi na torch.compile i hvatanje CUDA grafova. Sljedeća pokretanja istog modela trajala su 78 do 95 s na A100 i 89 do 108 s na L4.

`nvidia-smi` dok poslužitelj miruje pokazuje 36 512 od 40 960 MiB na A100, 20 152 od 23 034 MiB na L4 i 13 175 od 15 360 MiB na T4, a model ima 3,4 GB. Pravi raspored piše u logu vLLM-a, ovdje s A100:

```text
Model loading took 3.16 GiB memory and 9.804884 seconds
Available KV cache memory: 31.24 GiB
GPU KV cache size: 454,960 tokens, Maximum concurrency for
  8,192 tokens per request: 55.54x
```

Model je zauzeo 3,16 GiB, a gotovo sve ostalo do 90 % kartice vLLM je unaprijed uzeo za KV cache: 31,24 GiB, dovoljno za 454 960 tokena ili 55 zahtjeva pune duljine istodobno. Na L4 to je 15,53 GiB i 226 096 tokena, a na T4 8,81 GiB i 128 272 tokena. Kod vLLM-a `nvidia-smi` dakle pokazuje koliko je dopušteno uzeti, a ne koliko modelu treba.

| Zastavica | Značenje |
|:---|:-----|
| `--max-model-len` | najveća duljina jednog zahtjeva, prompt i odgovor zajedno; bez nje uzima se iz `config.json`, što može biti mnogo |
| `--gpu-memory-utilization` | udio memorije kartice za ovu instancu, od 0 do 1; bez njega 0,92 ili 1,0, ovisno o načinu vođenja KV cachea |
| `--tensor-parallel-size` | na koliko se kartica dijeli model; zadano 1 |
| `--quantization` | metoda kvantizacije; bez nje čita se `quantization_config` iz modela, a ako je nema, model se smatra nekvantiziranim |

`--quantization` obično ne trebaš za compressed-tensors, oblik iz poglavlja 10. Dokumentacija ga izričito traži za modele iz ModelOpta: `modelopt_fp4` za NVFP4 i `modelopt_mxfp8` za MXFP8. Za starije AWQ modele navodi `auto_awq`.

## Porodice kvantizacije za poslužitelj

GGUF iz poglavlja 11 građen je za llama.cpp. Kartice imaju vlastite formate koje mogu računati izravno. Oznaka W8A8 znači 8 bitova za težine (weights) i 8 za aktivacije, međurezultate koji teku kroz slojeve. W4A16 znači 4 bita za težine i 16 za aktivacije.

| Format | Bitovi | Hardver | Alat | Kalibracija |
|:---|:---|:---|:---|:---|
| GGUF Q4_K_M | oko 5 po težini | CPU, Apple, razne kartice | `llama-quantize` | samo imatrix, izborno |
| FP8 W8A8 | 8 | NVIDIA Ada, Hopper, Blackwell | LLM Compressor | `FP8_DYNAMIC`: ne |
| AWQ (INT4 W4A16) | 4 za težine | NVIDIA, od Turinga | LLM Compressor | da |
| NVFP4 | 4, oko 4,5 sa skalama | NVIDIA Blackwell ili noviji | ModelOpt, LLM Compressor | da |
| MXFP8 | 8, grupe od 32 | novije NVIDIA, provjeri | ModelOpt | provjeri za shemu |

Stanje u studenom 2026. Podršku po karticama provjeri u tablici na docs.vllm.ai, koja za FP8 W8A8 navodi i AMD. Na starijim karticama FP8 model iz ovog poglavlja ponašao se različito: na A100 (Ampere) radi bez upozorenja, a na T4 (Turing) daje besmislicu (odjeljak „Zamka”). Na L4 (Ada) log javlja izvornu FP8 jezgru.

**Kalibracija** znači da kvantizator kroz model pusti uzorak tvojih podataka i iz njega odredi skale. `FP8_DYNAMIC` je ne treba jer se težine zaokružuju bez podataka, a aktivacije se kvantiziraju u hodu za svaki token.

**AWQ** (Activation-aware Weight Quantization) na malom uzorku gleda aktivacije, pa težine zaokružuje tako da greška manje škodi. Biblioteka AutoAWQ je napuštena i njezin je posao preuzeo LLM Compressor. vLLM i dalje učitava postojeće AWQ modele, pa stare repozitorije možeš koristiti.

**NVFP4** je 4-bitni broj s pomičnim zarezom. Svaki blok od 16 elemenata ima vlastitu skalu, otud oko 4,5 bita. **MXFP8** dolazi iz otvorene OCP MX specifikacije.

### Zašto ovdje ne koristiš GGUF

vLLM ima GGUF na popisu formata, pa pitanje ima smisla. Dokumentacija podršku opisuje kao vrlo eksperimentalnu i neoptimiziranu, moguće nespojivu s drugim značajkama, a premještena je u zaseban dodatak `vllm-gguf-plugin`. Sve što vLLM čini brzim očekuje safetensors s formatima iz gornje tablice. Zato Kvaka prema poglavlju 10 čuva izvorni safetensors: iz njega nastaje FP8, a iz GGUF-a ne može.

### Recept za FP8

::: {.vjezba}
**Vježba: FP8 model i posluživanje** `najam GPU-a` · RAM 12 GB · VRAM 2 GB · disk 15 GB · 30 min

Instalacija je `pip install llmcompressor`. Recept prati primjer iz repozitorija LLM Compressora:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
SAVE_DIR = "SmolLM3-3B-FP8-Dynamic"

model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

recipe = QuantizationModifier(
    targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]
)
oneshot(model=model, recipe=recipe)

model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
```

Zatim mapu posluži naredbom iz prethodnog odjeljka, pusti zlatni skup iz poglavlja 12 i ponovi test opterećenja na istoj kartici.
:::

Recept je pokrenut doslovno, s llmcompressorom 0.15.0, na karticama L4, A100 i T4. Trajao je 22 do 46 s, uz vrh RAM-a procesa od 9,6 do 9,7 GiB i vrh VRAM-a od 1601 do 1984 MiB. Posao je dakle u RAM-u, a ne na kartici, pa oznaka vježbe sad traži RAM 12 GB i VRAM 2 GB. Disk i ukupno trajanje vježbe nisu mjereni. LLM Compressor sam je izabrao `DataFreePipeline`, jer `FP8_DYNAMIC` ne treba kalibraciju. Mapa ima 3 357 303 697 B, a izvorni model 6 167 865 576 B (54 %, izračun), jer `lm_head` i embeddingi ostaju u BF16.

LLM Compressor i vLLM traže različite inačice istih paketa (compressed-tensors 0.20.1 prema 0.17.0, transformers 5.21.0 prema 5.20.2), pa ih instaliraj u zasebna okruženja.

### Rezultat vježbe

Zlatni skup i test opterećenja pokrenuti su skriptama `l8_tocnost.py` i `l11_opterecenje.py` bez izmjene. Zamijenjen je samo pomoćni modul `posluzitelj.py`, koji umjesto `llama-servera` pokreće `vllm serve` s istim modelom i `--max-model-len 8192`. vLLM nema slotove, pa zastavicu `-np` iz skripte zanemaruje.

Zlatni skup na A100, 6. 12. 2026., način `shema`, temperatura 0:

| Model | Točnost | `uredaj`/`kvar`/`dio`/`hitnost` | p95 |
|---|---:|---|---:|
| BF16, izvorni | 30,6 % (49/160) | 25/5/4/15 | 0,4 s |
| FP8 | 26,9 % (43/160) | 21/4/3/15 | 0,3 s |
| FP8, uz FP8 KV cache | 24,4 % (39/160) | 15/5/5/14 | 0,3 s |

Isto na kartici L4, koja ima izvorne FP8 jezgre, isti dan:

| Model | Točnost | `uredaj`/`kvar`/`dio`/`hitnost` | p95 |
|---|---:|---|---:|
| BF16, izvorni | 30,0 % (48/160) | 25/4/4/15 | 1,3 s |
| FP8 | 27,5 % (44/160) | 20/5/4/15 | 0,9 s |
| FP8, uz FP8 KV cache | 21,2 % (34/160) | 11/5/3/15 | 0,8 s |

JSON je valjan 40/40 u svakom retku, a nijedan zapisnik nije točan cijeli. Bez sheme rezultat pada na 0,6 do 2,5 % jer SmolLM3 izmišlja vlastiti oblik JSON-a. Po Kvakinu pravilu iz poglavlja 12, najviše 5 polja ukupno i 3 po polju, FP8 ne prolazi ni na jednoj kartici. Na A100 gubi 6 polja, od toga 4 u polju `uredaj`. Na L4 gubi 4 polja, ali 5 u polju `uredaj`. Gubitak je sličan s izvornom FP8 jezgrom i bez nje, pa ga ne objašnjava samo put kojim kartica računa. Model je slab za ovaj posao, pa je to pokus na malom modelu, a ne preporuka.

Na T4 izvorni BF16 model radi u FP16, jer kartica nema BF16 (vLLM to javlja upozorenjem), i daje istih 30,6 %, s istim brojem po poljima kao na A100. Isti SmolLM3 u GGUF-u Q8_0 kroz `llama-server` na kartici L4 daje 31,9 %, s brojevima po poljima 26/5/5/15, točno kao na laptopu u poglavlju 12. Na L4 isti BF16 model kroz vLLM dao je jedno polje manje nego na A100 (48 umjesto 49, u polju `kvar`). Brzina se mijenja s karticom, a točnost istog modela kroz isti poslužitelj mijenja se najviše za jedno polje.

Test opterećenja na A100, FP8, zahtjevi od 48 tokena. Svako pokretanje je novi poslužitelj s istim postavkama:

| Pokretanje | Klijenata | TTFT p50 | Latencija p95 | Po klijentu tok/s | Ukupno tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 3,03 s | 3,27 s | 202,3 | 27,3 |
| 1 | 4 | 2,62 s | 2,89 s | 192,7 | 121,9 |
| 2 | 2 | 0,09 s | 0,36 s | 188,2 | 307,0 |
| 2 | 4 | 0,05 s | 0,28 s | 204,9 | 702,1 |
| 3 | 4 | 0,09 s | 0,35 s | 197,4 | 626,9 |
| 3 | 8 | 0,05 s | 0,28 s | 199,5 | 1349,4 |

Brzina po klijentu ostaje oko 200 tok/s i s osam klijenata, pa ukupna raste s njihovim brojem, do 1349,4 tok/s. U prvom pokretanju prvi token čekao je oko 3 s. Uzrok nije izmjeren, a log tada javlja da Triton prevodi jezgre usred rada (`Triton kernel JIT compilation during inference`). Zato prvo pokretanje ne uzimaj kao mjeru i prije mjerenja pošalji nekoliko zahtjeva za zagrijavanje.

Isti test na kartici L4, FP8:

| Pokretanje | Klijenata | TTFT p50 | Latencija p95 | Po klijentu tok/s | Ukupno tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 3,50 s | 4,24 s | 62,9 | 19,1 |
| 1 | 4 | 3,03 s | 3,78 s | 62,0 | 83,6 |
| 2 | 2 | 0,11 s | 0,86 s | 62,7 | 115,8 |
| 2 | 4 | 0,05 s | 0,81 s | 61,8 | 237,6 |
| 3 | 4 | 0,12 s | 0,88 s | 62,0 | 227,9 |
| 3 | 8 | 0,06 s | 0,84 s | 60,1 | 455,2 |

Slika je ista kao na A100, s otprilike trećinom brzine po klijentu. I ovdje je prvo pokretanje čekalo oko 3 s na prvi token, uz isto upozorenje o prevođenju jezgri.

Za usporedbu, `llama-server` sa SmolLM3 Q8_0 na kartici L4, 5. 12. 2026.:

| `-np` | Klijenata | TTFT p50 | Latencija p95 | Po klijentu tok/s | Ukupno tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0,05 s | 0,74 s | 68,1 | 65,4 |
| 1 | 4 | 2,19 s | 2,88 s | 68,2 | 66,7 |
| 2 | 4 | 0,87 s | 1,62 s | 62,8 | 118,7 |
| 4 | 4 | 0,12 s | 0,96 s | 57,8 | 204,9 |
| 4 | 8 | 1,00 s | 1,81 s | 58,1 | 211,9 |

Ovdje se vidi ista slika kao na laptopu: slotovi skraćuju čekanje, a ukupnu brzinu ograničava njihov broj. Na istoj kartici L4, s istim zahtjevima, vLLM i `llama-server` uz četiri klijenta su blizu: nakon zagrijavanja p95 je 0,81 do 0,88 s prema 0,96 s uz `-np 4`. S osam klijenata razlika raste. vLLM daje 455,2 tok/s ukupno prema 211,9 (2,1 puta, izračun), uz p95 od 0,84 s prema 1,81 s. Brzina po klijentu kod obaju je oko 60 tok/s. Formati nisu isti (FP8 prema Q8_0), pa razlika nije samo zasluga poslužitelja, ali smjer odgovara pravilu iz ovog poglavlja: vLLM se isplati kad klijenata ima više.

## FP8 za KV cache

U poglavlju 8 ostalo je otvoreno: `-ctk q8_0` u llama.cpp smanjuje samo ključeve. Kod Qwena pri `-c 8192` K pada s 576 na 306 MiB, V ostaje 576 MiB, pa ukupno ide s 1152 na 882 MiB.

vLLM `--kv-cache-dtype` postavlja i ključeve i vrijednosti. Račun za Llamu 3 8B pri 32 768 tokena iz poglavlja 8 daje pad s 4,29 na 2,15 GB. Riječ je o formuli, mjerenja nema.

| Vrijednost | Značenje |
|:---|:-----|
| `auto` | tip podataka modela, zadano |
| `fp8` | isto što i `fp8_e4m3` |
| `fp8_e4m3` | 4 bita eksponenta i 3 mantise iz poglavlja 7, CUDA 11.8+ i ROCm |
| `fp8_e5m2` | veći raspon, grublji koraci, CUDA 11.8+ |

Novije inačice nude i druge vrijednosti, primjerice `nvfp4`, pa popis provjeri u `--help`.

Dvije su zamke. Bez kalibracije sve su skale 1,0, što znači da se brojevi ne prilagođavaju stvarnom rasponu, a dokumentacija preporučuje kalibraciju kroz LLM Compressor. Slojevi s kliznim prozorom, poznati iz Gemme u poglavlju 8, osjetljiviji su na ovu kvantizaciju, pa ih možeš izuzeti:

```bash
vllm serve ./model --kv-cache-dtype fp8 \
  --kv-cache-dtype-skip-layers sliding_window
```

Obje zastavice isprobane su na A100, L4 i T4, uz FP8 model i ostale zastavice iz ovog poglavlja, 6. 12. 2026. Na A100 i L4 vLLM ispisuje:

```text
Using fp8 data type to store kv cache. It reduces the GPU memory
footprint and boosts the performance. Meanwhile, it may cause
accuracy drop without a proper scaling factor
```

KV cache tada prima 899 104 tokena umjesto 454 960, gotovo dvostruko (1,98 puta, izračun). Pažnja prelazi s FlashAttentiona na FlashInfer, koji pri prvom pokretanju prevodi nove jezgre, pa je poslužitelj bio spreman nakon 146 s umjesto 81 s. Na L4 je isto: 441 952 tokena umjesto 227 088 (1,95 puta, izračun), FlashInfer i spreman nakon 157 s umjesto 89 s. Na T4 vLLM se ne pokreće i jasno kaže zašto:

```text
ValueError: FP8 KV cache is not supported by the Triton attention
backend on Tesla T4 (compute capability 7.5); native FP8 (fp8e4nv)
requires SM89+. Re-run with --kv-cache-dtype float16.
```

KV cache u FP8 mijenja brojke s kojima pažnja računa, pa i on može promijeniti odgovore. Izmjereno je to na dvije kartice. Na A100 zlatni skup pada s 43 na 39 polja, a polje `uredaj` s 21 na 15. Na L4 pada s 44 na 34 polja, a `uredaj` s 20 na 11 (rezultat vježbe gore). Model nema kalibrirane skale za KV cache (`kv_cache_scheme` u `config.json` je `null`). Nakon ove promjene ponovi zlatni skup.

## Zamka: model radi, a sporiji put je tih

Kvantizirani model ne javlja grešku kad kartica nema pravu jezgru za njega. Dokumentacija za NVFP4 kaže: na kartici bez izvorne FP4 jezgre vLLM prelazi na izvođenje W4A16 kroz Marlin i ispiše samo upozorenje. Model se učita, odgovori stižu, a propusnost može biti slabija od one zbog koje format biraš.

Zato nakon svakog pokretanja pregledaj log:

```bash
vllm serve ORG/MODEL-NVFP4 --quantization modelopt_fp4 \
  --host 127.0.0.1 --port 8000 2>&1 | tee vllm.log
grep -iE "warn|fallback|marlin|backend" vllm.log
```

::: {.drugacije}
Autor je naredbu pokrenuo 7. 12. 2026. u Google Colabu na kartici A100 80 GB (Ampere, `compute_cap` 8.0, dakle bez izvorne FP4 jezgre), s vLLM-om 0.33.0 i modelom `nvidia/Qwen3-8B-NVFP4` iz ModelOpta (commit `ccd10a8`), umjesto `ORG/MODEL-NVFP4`. Kartice Blackwell u tom pokretanju nije bilo, pa izvorna FP4 jezgra nije viđena.
:::

Model se učitao, a log je točno ono što dokumentacija opisuje. Prvo redak o jezgri, zatim upozorenje:

```text
Using MarlinNvFp4LinearKernel for NVFP4 GEMM
WARNING [marlin.py:34] Your GPU does not have native support for FP4
computation but FP4 quantization is being used. Weight-only FP4
compression will be used leveraging the Marlin kernel. This may
degrade performance for compute-heavy workloads.
```

Oba retka nalazi već prvi `grep`, preko riječi `marlin`. Redak o jezgri ovdje počinje s `Using`, ne sa `Selected` kao kod FP8, pa ga riječ `selected` iz drugog `grep`a ne bi uhvatila. Težine su zauzele 6,01 GiB, a isti model u BF16 15,27 GiB.

Usput se dogodilo nešto što naredba ne traži. Model u `hf_quant_config.json` nosi `"kv_cache_quant_algo": "FP8"`, pa je vLLM bez ikakve zastavice spremio KV cache u FP8, uz upozorenje `Using KV cache scaling factor 1.0 for fp8_e4m3`. Ista promjena u odjeljku o FP8 za KV cache sama je rušila zlatni skup. Zato provjeri i taj ključ prije nego što pripišeš rezultat samim težinama.

Na istoj kartici, s istim skriptama, NVFP4 je izgubio 9 polja zlatnog skupa prema BF16: uz shemu 120 od 160 prema 129, a cijelih zapisnika 12 prema 17. Najviše je pao `dio` (27 prema 34). Valjan JSON uz shemu bio je 40 od 40 u oba. Ovdje nisu razdvojeni udio 4-bitnih težina i udio FP8 KV cachea.

Brzina u ovom testu nije pala, nego porasla. Po klijentu NVFP4 generira 155 do 164 tokena u sekundi, a BF16 89 do 90. S osam klijenata ukupno je 1082,8 prema 655,1 tok/s, oko 1,65 puta više (izračun). Test traži kratke odgovore od 48 tokena, a tu brzinu vjerojatno najviše određuje čitanje težina iz memorije, koje su u NVFP4 manje (pretpostavka, nije mjereno). Upozorenje govori o poslovima s mnogo računanja, poput dugih promptova i velikih skupina, a oni ovdje nisu mjereni. U prva dva od četiri pokretanja NVFP4 prvi su zahtjevi na prvi token čekali 5 do 10 s, a BF16 nikad dulje od 0,11 s. Uzrok nije u logu.

FP8 model iz ovog poglavlja pokrenut je naredbom iz odjeljka „Naredba” na tri kartice, s vLLM-om 0.33.0, 5. i 6. 12. 2026. Izvorne FP8 jezgre ima samo L4:

| Kartica | Redak o jezgri u logu | Što se dogodilo |
|---|---|---|
| L4 (Ada) | `Selected CutlassFP8ScaledMMLinearKernel for CompressedTensorsW8A8Fp8` | jezgra izabrana, model radi i gubi 4 polja zlatnog skupa prema BF16 |
| A100 (Ampere) | nema | model radi, odgovori imaju smisla, upozorenja nema |
| T4 (Turing) | nema | model se učita, a odgovara besmislicom; uz JSON shemu sruši poslužitelj |

Na A100 i T4 nijedan redak u logu ne spominje `fallback` ni `marlin`, ni FP8 jezgru. `grep` iz primjera nalazi retke o pažnji (`backend`) i upozorenja o drugim stvarima, na T4 i to da kartica nema BF16, pa vLLM prelazi na FP16. Jedini trag je da redak `Selected … LinearKernel` nedostaje. Kojim putem vLLM tada računa, iz loga se ne vidi.

Na T4 je opasnost veća od sporosti. Na pitanje o dijelovima perilice FP8 model odgovara `other other other …` do granice od 60 tokena. Uz JSON shemu model izbaci token koji gramatika ne dopušta, pa vLLM javlja `grammar rejected tokens`, zahtjev vraća HTTP 500, a poslužitelj stane (`EngineDeadError`). Test opterećenja na istom poslužitelju prošao je bez greške i izmjerio ukupno do 338,5 tok/s, jer skripta traži točno 48 tokena i ne čita ih. Tek zlatni skup i jedan pročitani odgovor pokazuju da je model neupotrebljiv.

Zato `grep` proširi riječju `selected`, da vidiš i redak o jezgri:

```bash
grep -iE "warn|fallback|marlin|backend|selected" vllm.log
```

Na logovima s ove tri kartice taj redak nalazi samo na L4. Ako ga nema, ne znaš kojim putem model radi, pa ga provjeri zlatnim skupom i testom opterećenja.

Potvrdi da su učitane izvorne FP4 jezgre. Usporedi i zauzeće u `nvidia-smi` s računom iz poglavlja 8, a ukupnu brzinu s testom opterećenja. Jezgru možeš zadati izričito zastavicom `--linear-backend`.

## Što pratiti u pogonu

vLLM izlaže metrike na `/metrics`, u formatu alata Prometheus. `llama-server` ih daje uz `--metrics`, a stanje slotova na `/slots`.

| Metrika | Što pokazuje | U vLLM-u |
|:---|:-----|:-----|
| TTFT | red i prefill | `vllm:time_to_first_token_seconds` |
| razmak između tokena (ITL) | brzina generiranja | `vllm:inter_token_latency_seconds` |
| ukupna brzina | kapacitet | `vllm:generation_tokens_total` |
| memorija GPU-a | stane li sve | `nvidia-smi`, `vllm:kv_cache_usage_perc` |
| duljina reda | čekaju li zahtjevi | `vllm:num_requests_waiting` |

Cilj prati kroz `vllm:e2e_request_latency_seconds`, cijelo trajanje zahtjeva. Metrike se čitaju zajedno. Kad raste TTFT, a ITL miruje, krivi su red ili dugački promptovi. Rast ITL-a znači previše zahtjeva u seriji. Red koji raste dok ukupna brzina stoji znači da je dosegnut kapacitet. KV cache blizu 100 % uz zahtjeve koji čekaju u redu znači da je memorija postala usko grlo. Starija metrika `vllm:num_requests_swapped` u dokumentaciji je označena kao zastarjela. U vLLM-u 0.33.0 na `/metrics` je više nema, a ostalih šest metrika iz ovog odjeljka ima (izmjereno na A100, L4 i T4, 6. 12. 2026.).

## Sigurnosni popis prije otvaranja

- **Autentikacija.** Postavi ključ, ali znaj što pokriva. `--api-key` u vLLM-u štiti samo putove pod `/v1`, `/v2`, `/inference` i `/cohere`. Put `/invocations` daje iste mogućnosti bez ključa, a bez ključa rade i `/pause` i `/update_weights`. Dokumentacija zato izričito kaže da se ne oslanjaš samo na ključ. Izmjereno s vLLM-om 0.33.0 na A100, L4 i T4: `/v1/models` bez ključa vraća 401, a s ključem 200. `/invocations` bez ključa vraća 200 i odgovor modela, a bez ključa je otvoren i `/metrics`.
- **Obrnuti proxy.** Stavi nginx ili sličan poslužitelj ispred vLLM-a, propusti samo putove koje koristiš i dodaj TLS te ograničenje broja zahtjeva.
- **Nema javno otvorenog porta.** Veži se na `127.0.0.1` ili na privatnu mrežu. Vatrozid neka pušta samo API port. `torch.distributed` može i na jednom stroju slušati na svim mrežnim sučeljima, a komunikacija među čvorovima nije zaštićena.
- **Bez razvojnih načina.** `VLLM_SERVER_DEV_MODE=1` nikad u pogonu: otvara proizvoljno izvršavanje RPC metoda.
- **Logovi i privatnost.** Prompt je podatak korisnika, a Kvakini zapisnici mogu sadržavati podatke o kupcima. `--enable-log-requests` je zadano isključen, a uz razinu DEBUG upisuje i tekst prompta. Ne uključuj ga u pogonu bez dogovora o tome tko čita log i koliko se čuva.
- **`trust_remote_code` isključen.** U vLLM-u je zadano isključen. Ako ti zaista treba, slijedi postupak iz poglavlja 10 i prikvači točan commit.

::: {.kvar}
**Simptom → uzrok**

- Brzina po klijentu je dobra, a korisnici se žale → gledaš pogrešan stupac. Izmjeri TTFT, koji pokazuje red.
- Više slotova, a p95 i dalje ne prolazi → kapacitet. Izračunaj potrebne tok/s i usporedi ih s ukupnom brzinom.
- Nakon povećanja `-np` poruke prelaze kontekst → `-c` se dijeli. Povećaj `-c` razmjerno slotovima.
- Odmah nakon pokretanja vLLM drži gotovo cijelu karticu → to je zadano ponašanje, ostatak je KV cache (na A100 36 512 MiB uz model od 3,16 GiB). Smanji `--gpu-memory-utilization`.
- Prvo pokretanje vLLM-a stane s `FileNotFoundError` za `ninja` → FlashInfer prevodi jezgre. Stavi `ninja` na putanju i postavi `CUDA_HOME`.
- NVFP4 model radi, a sporiji je od očekivanog → pad na W4A16 kroz Marlin (u logu `MarlinNvFp4LinearKernel` i upozorenje `does not have native support for FP4`). Na kartici bez FP4 jezgre to je očekivano; provjeri `--linear-backend`.
- KV cache je u FP8, a to nisi tražio → model to propisuje u `hf_quant_config.json` (`kv_cache_quant_algo`). Ponovi zlatni skup.
- Kvantizirani model odgovara besmislicom ili ruši poslužitelj, a log ne javlja grešku → kartica nema podršku za format, kao FP8 na T4. Traži redak `Selected … LinearKernel` i pusti zlatni skup.
- Kvantizirani model troši memoriju kao nekvantizirani → nedostaje opis kvantizacije. Provjeri `config.json` i `--quantization`.
- Nakon `--kv-cache-dtype fp8` točnost pada → nema kalibracije ili su osjetljivi slojevi s kliznim prozorom. Kalibriraj, izuzmi ih i ponovi zlatni skup.
- `--api-key` je postavljen, a netko svejedno dobiva odgovore → koristi nezaštićeni put poput `/invocations`. Stavi proxy s popisom dopuštenih putova.
:::

## Sažetak

Test opterećenja na laptopu pokazuje da više slotova skraćuje čekanje i usporava tekst, a ukupnu brzinu diže samo 1,4 puta, pa Kvakin p95 ≤ 5 s ne prolazi čim stigne više korisnika. `llama-server` ostaje pravi izbor za šačicu korisnika, CPU ili jednu karticu, a vLLM ili SGLang imaju smisla tek kad mjerenje pokaže da cilj pada ili kad računaš tok/s po euru na više GPU-a. Njihova prednost je u kontinuiranom spajanju u serije i KV cacheu koji se dodjeljuje po blokovima, a formati su FP8, AWQ i NVFP4 iz LLM Compressora ili ModelOpta, dok GGUF ostaje za llama.cpp. Nakon pokretanja provjeri log jer pad na sporiji put ne javlja grešku, pa zatim prati TTFT, ITL, ukupnu brzinu, memoriju i red. Na unajmljenim karticama FP8 recept radi u pola minute i uglavnom u RAM-u. Na A100 FP8 radi bez ikakvog retka o jezgri i gubi 6 polja zlatnog skupa prema BF16, a na L4, s izvornom jezgrom, gubi 4 polja, od toga 5 u jednom. Na T4 daje besmislicu koju otkriva tek zlatni skup. Na istoj kartici L4 vLLM uz osam klijenata daje 2,1 puta veću ukupnu brzinu od `llama-servera`. Ključ na API-ju nije dovoljan, pa poslužitelj drži iza proxyja, bez javnog porta, s pažljivim logovima i isključenim `trust_remote_code`.
