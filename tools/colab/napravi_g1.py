# Slaže Colab bilježnicu za GPU korak 1 (pogl. 8: llama-server s GPU-om).
import json, sys

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}

celije = [
md("""
# GPU korak 1: llama-server na grafičkoj kartici

Bilježnica uz knjigu *Od vozača do mehaničara*, poglavlje 8 („NVIDIA i VRAM”). Provjerava primjer koji na laptopu nije mogao biti pokrenut:

```bash
llama-server -m model.gguf -c 8192 -ngl all --port 8080
```

Mjeri se isti model kao na laptopu (Gemma 4 E2B Q4_K_M, ista revizija i SHA256), istim llama.cppom (oznaka b12110) i istim upitom, pa su brojke usporedive.

**Pokretanje**

1. Runtime → Change runtime type → **L4 GPU** → Save. Ako L4 nije slobodna, dovoljna je i **T4**.
2. Runtime → **Run all**.
3. Na kraju preglednik preuzme `g1_logovi.zip`. Tu datoteku pošalji natrag.

Najviše vremena (10 do 25 minuta) traje gradnja llama.cppa s CUDA-om. Samo mjerenje traje nekoliko minuta.

**Što se ne koristi:** nikakav token ni ključ (Hugging Face se poziva bez tokena), nikakvi osobni podaci. Model je otvoren (Apache 2.0).
"""),
md("## 1. Stroj i okruženje"),
code(r"""
%%bash
set -euo pipefail
mkdir -p /content/g1/logovi /content/g1/models
cd /content/g1
if ! nvidia-smi > /dev/null 2>&1; then
  echo "NEMA GPU-a. Runtime → Change runtime type → L4 GPU, pa ponovno Run all."; exit 1
fi
L=logovi/00_okruzenje.txt
{
  echo "### datum (UTC)"; date -u
  echo; echo "### nvidia-smi"; nvidia-smi
  echo; echo "### kartica"; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  echo; echo "### nvcc"; nvcc --version || echo "nvcc nije nađen"
  echo; echo "### procesor"; lscpu | head -20
  echo; echo "### nproc"; nproc
  echo; echo "### RAM (MB)"; free -m
  echo; echo "### disk"; df -h /content
  echo; echo "### python"; python3 --version
  echo; echo "### cmake"; cmake --version | head -1
} > $L 2>&1
cat $L
"""),
md("## 2. Gradnja llama.cppa b12110 s CUDA-om"),
code(r"""
%%bash
set -euo pipefail
cd /content/g1
[ -d llama.cpp ] || git clone -q --depth 1 --branch b12110 https://github.com/ggml-org/llama.cpp
cd llama.cpp
echo "commit: $(git rev-parse HEAD)" | tee ../logovi/01_verzija.txt
# Plitki klon (--depth 1) daje broj gradnje 1, pa bi cmake tražio web-sučelje "b1" (ne postoji)
# i uzeo "latest", koje ne odgovara b12110. Zato se verzija sučelja zadaje izričito.
export HF_UI_VERSION=b12110
pocetak=$(date +%s)
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF > ../logovi/01_cmake.txt 2>&1 \
  || { tail -40 ../logovi/01_cmake.txt; exit 1; }
cmake --build build --config Release -j "$(nproc)" --target llama-server llama-bench > ../logovi/01_gradnja.txt 2>&1 \
  || { tail -60 ../logovi/01_gradnja.txt; exit 1; }
echo "trajanje gradnje: $(( $(date +%s) - pocetak )) s" | tee -a ../logovi/01_verzija.txt
./build/bin/llama-server --version 2>&1 | tee -a ../logovi/01_verzija.txt
"""),
md("## 3. Model: Gemma 4 E2B Q4_K_M, ista revizija kao na laptopu"),
code(r"""
import hashlib, os, time
os.environ.pop("HF_TOKEN", None)  # bez tokena, i ako je u Colabu spremljen
from huggingface_hub import hf_hub_download

REPO = "unsloth/gemma-4-E2B-it-GGUF"
DATOTEKA = "gemma-4-E2B-it-Q4_K_M.gguf"
REVIZIJA = "0314792d7f1f7e229411f620751375812bb9faf2"
SHA256 = "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"

t = time.time()
put = hf_hub_download(REPO, DATOTEKA, revision=REVIZIJA, local_dir="/content/g1/models", token=False)
trajanje = time.time() - t
h = hashlib.sha256()
with open(put, "rb") as f:
    for d in iter(lambda: f.read(2**20), b""):
        h.update(d)
ok = h.hexdigest() == SHA256
zapis = (f"repo {REPO}\ndatoteka {DATOTEKA}\nrevizija {REVIZIJA}\nput {put}\n"
         f"velicina {os.path.getsize(put)} B\nsha256 {h.hexdigest()}\nsha256 odgovara: {ok}\n"
         f"preuzimanje {trajanje:.0f} s\n")
open("/content/g1/logovi/02_model.txt", "w").write(zapis)
print(zapis)
assert ok, "SHA256 ne odgovara: model nije isti kao u knjizi"
"""),
md("""
## 4. llama-server: zadane postavke i naredba iz knjige

Dva pokretanja, svako s istim upitom kao na laptopu (`l1_curl.sh`), poslanim dvaput:

- **A, zadano:** bez `-ngl` i `--fit`, pa vrijede zadane vrijednosti koje navodi README (`-ngl auto`, `--fit on`). Ostalo kao na laptopu: `-c 4096 --reasoning off`.
- **B, knjiga:** naredba iz poglavlja 8, `-c 8192 -ngl all`.

Port 8080 iz knjige u Colabu je zauzet (na njemu radi Colabov vlastiti poslužitelj), pa se koristi prvi slobodni port od 8090 naviše. Port ne utječe na brzinu.

Za svako se bilježe log poslužitelja, redak `offloaded N/M layers to GPU`, zauzeće VRAM-a dok model radi i vremena iz odgovora.
"""),
code(r"""
%%bash
set -euo pipefail
cd /content/g1
G=models/gemma-4-E2B-it-Q4_K_M.gguf
S=llama.cpp/build/bin/llama-server
# Colab sam drži port 8080, pa se uzima prvi slobodni od 8090 naviše.
PORT=$(python3 -c "
import socket
for p in range(8090, 8100):
    s = socket.socket()
    try: s.bind(('127.0.0.1', p)); print(p); break
    except OSError: pass
    finally: s.close()
")
echo "port: $PORT" | tee logovi/03_port.txt
cat > logovi/z_upit.json <<'JSON'
{"model":"gemma","seed":1,"max_tokens":128,"messages":[{"role":"user","content":"Objasni u tri rečenice zašto perilica rublja ne izbacuje vodu i što prvo treba provjeriti."}]}
JSON

pokreni () {  # ime, pa argumenti poslužitelja
  ime=$1; shift
  echo "### naredba: $S $*" > logovi/03_${ime}_posluzitelj.txt
  $S "$@" >> logovi/03_${ime}_posluzitelj.txt 2>&1 &
  pid=$!
  for i in $(seq 1 300); do
    curl -s http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"' && break
    kill -0 $pid 2>/dev/null || { echo "poslužitelj $ime se ugasio"; tail -40 logovi/03_${ime}_posluzitelj.txt; return 1; }
    sleep 1
  done
  {
    echo "### VRAM nakon učitavanja (MiB)"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    echo "### prvi upit"
    curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" --data-binary @logovi/z_upit.json; echo
    echo "### VRAM nakon prvog upita (MiB)"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    echo "### isti upit drugi put (prompt cache)"
    curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" --data-binary @logovi/z_upit.json; echo
  } > logovi/03_${ime}_odgovori.txt 2>&1
  kill $pid; wait $pid 2>/dev/null || true
  sleep 2
  echo "== $ime"; grep -iE "offloaded|fit|CUDA0|VRAM|model buffer|KV buffer|compute buffer" logovi/03_${ime}_posluzitelj.txt | head -25 || true
  grep -A1 "VRAM nakon" logovi/03_${ime}_odgovori.txt || true
}

# Neuspjeh se bilježi kao nalaz, a bilježnica ide dalje.
pokreni A_zadano -m $G -c 4096 --port $PORT --host 127.0.0.1 --reasoning off || echo "A NIJE USPIO" | tee -a logovi/03_nalazi.txt
pokreni B_knjiga -m $G -c 8192 -ngl all --port $PORT || echo "B NIJE USPIO (naredba iz knjige)" | tee -a logovi/03_nalazi.txt
"""),
md("""
## 5. llama-bench: cijeli model na kartici i djelomično prebacivanje

Iste postavke kao na laptopu (`-p 128 -n 48 -r 2`, vidi `mjerenja.md`), uz različit broj slojeva na kartici. Udjeli slojeva u RAM-u (100 %, 50 %, 25 %, 10 %, 0 %) odgovaraju tablici iz poglavlja 8, koja je ondje samo račun. Broj slojeva M čita se iz zaglavlja GGUF datoteke (block_count + izlazni sloj).
"""),
code(r"""
%%bash
set -euo pipefail
cd /content/g1
G=models/gemma-4-E2B-it-Q4_K_M.gguf
# Broj slojeva M kao u retku "offloaded N/M layers": block_count iz GGUF zaglavlja + izlazni sloj.
# (llama.cpp b12110 taj redak ispisuje samo uz -v, pa se ne čita iz loga.)
M=$(python3 - "$G" <<'PY'
import struct, sys
VEL = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
FMT = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
def citaj(f, n): return f.read(n)
def niz(f): n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode("utf-8", "replace")
def vrijednost(f, t):
    if t == 8: return niz(f)
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et == 8:
            for _ in range(n): niz(f)
        elif et in VEL: f.seek(VEL[et] * n, 1)
        else:
            for _ in range(n): vrijednost(f, et)
        return None
    return struct.unpack(FMT[t], f.read(VEL[t]))[0]
with open(sys.argv[1], "rb") as f:
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    for _ in range(nkv):
        k = niz(f); t, = struct.unpack("<I", f.read(4)); v = vrijednost(f, t)
        if k.endswith(".block_count"):
            print(v + 1); break
PY
)
[ -n "$M" ] || { echo "Broj slojeva nije pročitan iz GGUF-a" | tee logovi/04_bench.txt; exit 1; }
NGL=$(python3 -c "M=$M; print(','.join(str(M-round(M*f)) for f in (1.0,0.5,0.25,0.10,0.0)))")
echo "slojeva M=$M, -ngl $NGL" | tee logovi/04_bench.txt
echo "### naredba: llama-bench -m $G -p 128 -n 48 -r 2 -ngl $NGL -o md" >> logovi/04_bench.txt
llama.cpp/build/bin/llama-bench -m $G -p 128 -n 48 -r 2 -ngl $NGL -o md 2>&1 | tee -a logovi/04_bench.txt
"""),
md("## 6. Sažetak i preuzimanje logova"),
code(r"""
import json, re, glob, shutil, os
os.chdir("/content/g1")
redovi = []
for ime in ("A_zadano", "B_knjiga"):
    if not os.path.exists(f"logovi/03_{ime}_odgovori.txt"):
        redovi.append({"pokretanje": ime, "nalaz": "nema odgovora, vidi log poslužitelja"}); continue
    log = open(f"logovi/03_{ime}_posluzitelj.txt", encoding="utf-8", errors="replace").read()
    odg = open(f"logovi/03_{ime}_odgovori.txt", encoding="utf-8", errors="replace").read()
    sloj = re.search(r"offloaded (\d+)/(\d+)", log)
    kartica = re.findall(r"CUDA0 model buffer size =\s*([\d.]+) MiB", log)
    ram = re.findall(r"CPU(?:_Mapped)? model buffer size =\s*([\d.]+) MiB", log)
    vram = re.findall(r"VRAM nakon prvog upita \(MiB\)\n([^\n]+)", odg)
    for i, m in enumerate(re.finditer(r'"timings":(\{[^}]*\})', odg)):
        t = json.loads(m.group(1))
        redovi.append({"pokretanje": ime, "upit": i + 1,
                       "slojeva_na_kartici": sloj.group(0) if sloj else "?",
                       "model_na_kartici_MiB": kartica[0] if kartica else "?",
                       "model_u_RAM_MiB": "+".join(ram) if ram else "?",
                       "VRAM": vram[0].strip() if vram else "?",
                       "prompt_tok": t.get("prompt_n"), "prefill_tok_s": round(t.get("prompt_per_second", 0), 2),
                       "generirano_tok": t.get("predicted_n"), "generiranje_tok_s": round(t.get("predicted_per_second", 0), 2)})
for r in redovi:
    print(r)
json.dump(redovi, open("logovi/05_sazetak.json", "w"), ensure_ascii=False, indent=1)
shutil.make_archive("/content/g1_logovi", "zip", "/content/g1/logovi")
print("\nlogovi:", sorted(os.listdir("logovi")))
from google.colab import files
files.download("/content/g1_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
