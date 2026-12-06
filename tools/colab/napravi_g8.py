# Slaže Colab bilježnicu za GPU korak 8 (pogl. 19: Kvakin cilj "p95, 4 klijenta" za Qwen3-8B s LoRA-om u Q4_K_M).
# Lanac je isti kao u g5; na kraju ide test opterećenja l11_opterecenje.py iz knjige, doslovno.
# Pokretanje: python tools/colab/napravi_g8.py prilozi/vjezbe_gpu/g8_opterecenje_lora.ipynb
import json, sys, re, pathlib

# YAML se uzima izravno iz poglavlja 16, da bude doslovno onaj iz knjige (isto kao u g3).
POGLAVLJE = pathlib.Path(__file__).resolve().parents[2] / "poglavlja" / "16-trening-u-praksi.md"
_t = POGLAVLJE.read_text(encoding="utf-8")
_t = _t[_t.index("### Axolotl"):]
KNJIGA_YAML = re.search(r"```yaml\n(.*?)```", _t, re.S).group(1)
assert "<repo_modela>" in KNJIGA_YAML and "<hash_commita>" in KNJIGA_YAML

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}

REPO_COMMIT = "f3a0f2d34840beff1986cb26e12426c50e17393c"   # main nakon izdanja 2026.12.4
MODEL = "Qwen/Qwen3-8B"
REVIZIJA = "b968826d9c46dd6066d109eabc6255188de91218"
SHA = {
    "podaci/train.jsonl": "e6f0bc7e38f959e4e2e0374e91a0e8cf3ef92ae2a8daacbfc19c4847a17d7114",
    "podaci/val.jsonl": "8a1280eb0f43d6075553acf11dcc1cc425e2c91c47cc369d2ddca67147486483",
    "podaci/zlatni.jsonl": "886ef9d73c38fc9aae742aa015d8bbd39f0e793597bd3c44be92b659b179aa2e",
    "podaci/sustav.txt": "c4309b4b9ee65ff06226b5e390e8208e605100fdbcc997e3fbddec9d26cef502",
    "podaci/shema.json": "22405a50f5b4ba561a86d595298c3c55ce35ae016cd8069b6b059837ef3d234d",
    "skripte/l8_tocnost.py": "7c7316b29bf17ae0848208577b20493e42a7f1df04a2f3e3b0cb82634af16dad",
    "skripte/posluzitelj.py": "e52aae6ebbfb684dd88b8b55aff4a7f461d78e73142cb94a11b3febaca696f35",
    "skripte/l11_opterecenje.py": "e4149ae0be7323abb633d483cdd98024eefbeae5b70df3f60dcb9068234e1c96",
}
IZVOR = {"podaci": "prilozi/podaci", "skripte": "prilozi/vjezbe"}

def zamijeni(t):
    t = t.replace("KNJIGA_YAML", KNJIGA_YAML.replace("<repo_modela>", "MODEL_REPO").replace("<hash_commita>", "MODEL_REVIZIJA"))
    return t.replace("REPO_COMMIT", REPO_COMMIT).replace("MODEL_REPO", MODEL).replace("MODEL_REVIZIJA", REVIZIJA)

PREUZMI = "\n".join(f"curl -sSfL -o {d} $URL/{IZVOR[d.split('/')[0]]}/{d.split('/')[1]}" for d in SHA)
PROVJERI = "\n".join(f'  echo "{s}  {d}"' for d, s in SHA.items())

celije = [
md("""
# GPU korak 8: Kvaka s četiri klijenta

Bilježnica uz knjigu *Od vozača do mehaničara*, poglavlje 19 („Cijeli put”). Kvaka ima tri cilja. Na kartici L4 izmjerena su dva: točnost (91,9 %) i p95 za jedan zapisnik (0,9 s). Treći, **p95 uz 4 klijenta ≤ 5 s**, nije mjeren. Ova bilježnica ga mjeri.

Model iz koraka 5 nije spremljen, pa se lanac ponavlja istim receptom:

1. trening iz YAML-a poglavlja 16 (Axolotl, Qwen3-8B) i `axolotl merge-lora`;
2. pretvorba u F16 GGUF i kvantizacija u Q4_K_M, llama.cppom b12110;
3. zlatni skup skriptom `l8_tocnost.py`, da se vidi je li ponovljeni model jednako točan kao onaj iz koraka 5;
4. **test opterećenja** skriptom `l11_opterecenje.py` iz knjige, doslovno, istim postupkom kojim je na laptopu izmjereno 13,36 s (poglavlja 18 i 19).

Gradnja llama.cppa s CUDA-om ide u pozadini dok traje trening. Skripte i podaci uzimaju se iz repozitorija knjige (commit nakon izdanja 2026.12.4), uz provjeru SHA256. Skripte iz knjige ostaju doslovne; jedino se za Linux zamjenjuje pomoćni modul `mjeri.py`, koji u knjizi mjeri memoriju samo na Windowsu.

**Pokretanje**

1. Runtime → Change runtime type → **L4 GPU** → Save. Ako L4 nije slobodna, uzmi A100; rezultat se tada upisuje kao A100, odvojeno od L4. T4 nije dovoljna: spajanje je trebalo 16 482 MiB na kartici.
2. Runtime → **Run all**.
3. Nakon spajanja preglednik preuzme `g8_logovi_prije_lanca.zip`, a na kraju `g8_logovi.zip`. Pošalji natrag `g8_logovi.zip`.

**Trajanje:** procjena iz koraka 5 na L4: gradnja 700 s i trening 764 s (usporedno), spajanje 88 s, pretvorba i kvantizacija oko 5 minuta, zlatni skup oko 1,5 minute. Test opterećenja ovdje još nije mjeren; na L4 sa SmolLM3 trajao je nekoliko minuta. Računaj ukupno oko 45 minuta. Ako neka ćelija stane s greškom, pokreni samo zadnju ćeliju: ona spakira i preuzme logove koji postoje.

**Što se ne koristi:** nikakav token ni ključ, nikakvi osobni podaci. Zapisnici su Kvakini sintetički.
"""),
md("## 1. Stroj i okruženje"),
code(r"""
%%bash
set -euo pipefail
mkdir -p /content/g8/logovi /content/g8/podaci /content/g8/skripte /content/g8/gguf
cd /content/g8
if ! nvidia-smi > /dev/null 2>&1; then
  echo "NEMA GPU-a. Runtime → Change runtime type → L4 GPU, pa ponovno Run all."; exit 1
fi
cat > okolina.sh <<'SH'
cd /content/g8
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # bez tokena, i ako je u Colabu spremljen
export AXOLOTL_DO_NOT_TRACK=1           # telemetrija isključena
export PYTHONUNBUFFERED=1
# mjeri IME naredba...: pokreće naredbu uz "nvidia-smi ... -l 5" i bilježi izlazni kod, trajanje i najveći VRAM.
# Neuspjeh je nalaz, pa ćelija ne staje.
mjeri () {
  local ime=$1; shift
  nvidia-smi --query-gpu=memory.used --format=csv -l 5 > logovi/${ime}_nvidia_smi.csv 2>&1 &
  local smi=$!
  local t0=$(date +%s)
  echo "### naredba: $*" > logovi/${ime}.txt
  set +e
  "$@" 2>&1 | tee -a logovi/${ime}.txt
  local rc=${PIPESTATUS[0]}
  set -e
  kill $smi 2>/dev/null || true
  local vrh=$(grep -oE '^[0-9]+' logovi/${ime}_nvidia_smi.csv | sort -n | tail -1)
  echo "### $ime: izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s, najveći VRAM (nvidia-smi -l 5) ${vrh:-?} MiB" | tee -a logovi/${ime}.txt logovi/00_nalazi.txt
  return 0
}
SH
L=logovi/00_okruzenje.txt
{
  echo "### datum (UTC)"; date -u
  echo; echo "### kartica"; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  echo; echo "### procesor"; lscpu | grep -E "Model name|^CPU\(s\)"
  echo; echo "### RAM (MB)"; free -m
  echo; echo "### disk"; df -h /content
  echo; echo "### python"; python3 --version
  echo; echo "### cmake, nvcc"; cmake --version | head -1 || true; nvcc --version | tail -2 || true
} > $L 2>&1
cat $L
"""),
md("""
## 2. Gradnja llama.cppa b12110 s CUDA-om, u pozadini

Ista oznaka kao u cijeloj knjizi. Gradi se `llama-server` i `llama-quantize`. Ćelija samo pokrene gradnju i odmah završi; odjeljak 7 čeka da gradnja završi.
"""),
code(r"""
%%bash
source /content/g8/okolina.sh
set -euo pipefail
[ -d llama.cpp ] || git clone -q --depth 1 --branch b12110 https://github.com/ggml-org/llama.cpp
git -C llama.cpp log -1 --format='%H %cd' | tee logovi/01_llama_commit.txt
cat > gradi.sh <<'SH'
cd /content/g8/llama.cpp
# Plitki klon daje broj gradnje 1, pa se verzija web-sučelja zadaje izričito (nalaz iz koraka 1).
export HF_UI_VERSION=b12110
t0=$(date +%s)
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF > ../logovi/01_cmake.txt 2>&1 \
  && cmake --build build --config Release -j "$(nproc)" --target llama-server llama-quantize > ../logovi/01_gradnja.txt 2>&1
rc=$?
echo "### gradnja llama.cpp: izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s" >> ../logovi/00_nalazi.txt
echo $rc > ../gradnja_gotova
SH
nohup bash gradi.sh > /dev/null 2>&1 &
echo "gradnja pokrenuta u pozadini"
"""),
md("""
## 3. Axolotl

Kao u koraku 3: najprije naredba iz knjige, a ako na Pythonu 3.13 padne na paketu `zstandard`, drugi pokušaj kroz `uv` uz `zstandard==0.23.0` (poglavlje 16).
"""),
code(r"""
%%bash
source /content/g8/okolina.sh
set -uo pipefail
t0=$(date +%s)
pip install "axolotl==0.21.1" > logovi/02_pip.txt 2>&1
rc=$?
echo "### pip izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/02_pip.txt logovi/00_nalazi.txt
if [ $rc -ne 0 ]; then
  echo "zstandard==0.23.0" > zamjena.txt
  pip install -q uv > /dev/null 2>&1
  t0=$(date +%s)
  uv pip install --system --break-system-packages "axolotl==0.21.1" --override zamjena.txt > logovi/02_pip_uv.txt 2>&1
  rc=$?
  echo "### drugi pokušaj: uv uz zstandard==0.23.0, izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/02_pip_uv.txt logovi/00_nalazi.txt
fi
# Za convert_hf_to_gguf.py (pogl. 16, razina 2): sentencepiece i protobuf iz requirements.txt knjige;
# paket gguf se ne instalira, uzima se gguf-py iz izvornog koda llama.cpp b12110.
pip install -q "sentencepiece==0.2.2" "protobuf==7.36.2" > logovi/02_pip_pretvorba.txt 2>&1 \
  || pip install -q sentencepiece protobuf >> logovi/02_pip_pretvorba.txt 2>&1
pip freeze > logovi/inacice.txt
python3 - <<'PY' 2>&1 | tee logovi/02_inacice.txt
import importlib
for m in ("torch", "transformers", "peft", "trl", "bitsandbytes", "axolotl", "numpy", "sentencepiece", "google.protobuf"):
    try:
        print(m, importlib.import_module(m).__version__)
    except Exception as e:
        print(m, "GREŠKA:", type(e).__name__, str(e)[:200])
PY
which axolotl | tee -a logovi/02_inacice.txt
"""),
md("""
## 4. Podaci, skripte i model

Podaci (trening, validacija, zlatni skup, sistemska poruka, shema) i skripte `l8_tocnost.py`, `l11_opterecenje.py` i `posluzitelj.py` iz repozitorija knjige, uz provjeru SHA256. Model se preuzima bez tokena u predmemoriju Hugging Facea, odakle ga uzima Axolotl.
"""),
code(zamijeni(r"""
%%bash
source /content/g8/okolina.sh
set -euo pipefail
URL=https://raw.githubusercontent.com/dodozg/od-vozaca-do-mehanicara/REPO_COMMIT
""" + PREUZMI + r"""
{
""" + PROVJERI + r"""
} | sha256sum -c - | tee logovi/03_podaci.txt
wc -l podaci/*.jsonl | tee -a logovi/03_podaci.txt
t0=$(date +%s)
python3 - <<'PY' > logovi/03_preuzimanje.txt 2>&1
from huggingface_hub import snapshot_download
p = snapshot_download("MODEL_REPO", revision="MODEL_REVIZIJA", token=False)
open("/content/g8/model_mapa.txt", "w").write(p)
PY
echo "preuzimanje $(( $(date +%s) - t0 )) s, mapa $(cat model_mapa.txt)" | tee logovi/03_model.txt
du -shL "$(cat model_mapa.txt)" | tee -a logovi/03_model.txt
""")),
md("""
## 5. Trening iz knjige (3 epohe) i spajanje

`kvaka.yml` je YAML iz poglavlja 16 bez promjena, osim `base_model` i `revision_of_model`. Probno pokretanje se ne ponavlja: izmjereno je u koraku 3. Trening ne daje svaki put iste brojke (poglavlje 16), zato odjeljak 9 ponovno mjeri točnost.
"""),
code(zamijeni(r"""
%%bash
source /content/g8/okolina.sh
set -euo pipefail
cat > kvaka.yml <<'YAML'
KNJIGA_YAMLYAML
cp kvaka.yml logovi/
mjeri 04_trening axolotl train kvaka.yml
ls -la izlaz/kvaka-qlora 2>&1 | tee logovi/04_izlaz.txt
free -m | tee logovi/05_ram_prije.txt
mjeri 05_spajanje axolotl merge-lora kvaka.yml --lora-model-dir="izlaz/kvaka-qlora"
ls -la izlaz/kvaka-qlora/merged 2>&1 | tee logovi/05_spojeno.txt
""")),
md("## 6. Sažetak treninga i preuzimanje logova prije lanca"),
code(r"""
import os, re, ast, json, shutil
os.chdir("/content/g8")
def dictovi(put, kljuc):
    if not os.path.exists(put): return []
    t = open(put, encoding="utf-8", errors="replace").read().replace("\r", "\n")
    van = []
    for m in re.finditer(r"\{'" + kljuc + r"'[^{}]*\}", t):
        try: van.append(ast.literal_eval(m.group(0)))
        except Exception: pass
    return van
put = "logovi/04_trening.txt"
gub = dictovi(put, "loss"); ev = dictovi(put, "eval_loss"); kraj = dictovi(put, "train_runtime")
S = {"koraka_s_gubitkom": len(gub), "gubitak_prvi_zadnji": [gub[0].get("loss"), gub[-1].get("loss")] if gub else None,
     "eval": [{k: v for k, v in e.items() if k in ("eval_loss", "epoch")} for e in ev], "kraj": kraj[-1] if kraj else None}
json.dump(gub, open("logovi/04_trening_gubitak.json", "w"))
json.dump(S, open("logovi/06_sazetak_treninga.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
print(open("logovi/00_nalazi.txt").read())
shutil.make_archive("/content/g8_logovi_prije_lanca", "zip", "/content/g8/logovi")
from google.colab import files
files.download("/content/g8_logovi_prije_lanca.zip")
"""),
md("""
## 7. Čekanje gradnje llama.cppa

Ako gradnja još traje, ćelija čeka (provjera svakih 30 s, najviše 90 minuta).
"""),
code(r"""
%%bash
source /content/g8/okolina.sh
for i in $(seq 1 180); do [ -f gradnja_gotova ] && break; sleep 30; done
if [ "$(cat gradnja_gotova 2>/dev/null)" != "0" ]; then
  echo "GRADNJA NIJE USPJELA ILI NIJE ZAVRŠILA"; tail -30 logovi/01_gradnja.txt logovi/01_cmake.txt; exit 1
fi
grep "gradnja llama.cpp" logovi/00_nalazi.txt
./llama.cpp/build/bin/llama-server --version 2>&1 | tee logovi/07_verzija.txt
ls -la llama.cpp/build/bin/ | tee -a logovi/07_verzija.txt
"""),
md("""
## 8. Pretvorba i kvantizacija (naredbe iz razine 2)

Za spojeni model: `convert_hf_to_gguf.py --outtype f16`, zatim `llama-quantize ... Q4_K_M`. Iz razine 2 poglavlja 16: u logu pretvorbe traži se redak `Setting chat_template`, a predložak u GGUF-u uspoređuje se s onim uz spojeni model.
"""),
code(r"""
%%bash
source /content/g8/okolina.sh
set -uo pipefail
export PYTHONPATH=/content/g8/llama.cpp/gguf-py
mjeri 08_pretvorba_lora python3 -X utf8 llama.cpp/convert_hf_to_gguf.py izlaz/kvaka-qlora/merged --outtype f16 --outfile gguf/kvaka-F16.gguf
mjeri 08_kvantizacija_lora ./llama.cpp/build/bin/llama-quantize gguf/kvaka-F16.gguf gguf/kvaka-Q4_K_M.gguf Q4_K_M
{
  echo "### datoteke"; ls -la gguf/
  echo "### retci o predlošku u logu pretvorbe"
  grep -h "chat_template" logovi/08_pretvorba_lora.txt | cut -c1-160
} 2>&1 | tee logovi/08_gguf.txt
python3 - <<'PY' 2>&1 | tee -a logovi/08_gguf.txt
import glob, hashlib
from gguf import GGUFReader
def predlozak(p):
    f = GGUFReader(p).fields.get("tokenizer.chat_template")
    return bytes(f.parts[f.data[0]]).decode("utf-8") if f else None
uz_model = open("izlaz/kvaka-qlora/merged/chat_template.jinja", encoding="utf-8").read() if glob.glob("izlaz/kvaka-qlora/merged/chat_template.jinja") else None
for p in sorted(glob.glob("gguf/*.gguf")):
    t = predlozak(p)
    print(p, "predložak:", "NEMA" if t is None else f"{len(t)} znakova, sha256 {hashlib.sha256(t.encode()).hexdigest()[:16]}",
          "| isti kao chat_template.jinja spojenog modela:", (t == uz_model) if (t and uz_model) else "?")
PY
"""),
md("""
## 9. Zlatni skup kroz `llama-server`

Skripta `l8_tocnost.py` iz knjige, doslovno. Ona pokreće `llama/llama-server.exe` (naziv s Windowsa), pa se tu stavlja poveznica na Linux izvršnu datoteku, a `mjeri.py` se zamjenjuje inačicom za Linux s istim sučeljem (vršni RSS iz `/proc`). Na kartici je cijeli model: `llama-server` b12110 po zadanom (`-ngl auto`) stavlja sve slojeve na GPU (korak 1).

Samo LoRA Q4_K_M, sa shemom i bez nje, kao u koraku 5 (tada 91,9 % u oba načina). Uz `--no-rea` (`--reasoning off`) i sistemsku poruku `sustav.txt`, s kojom je model i treniran.
"""),
code(r"""
%%bash
source /content/g8/okolina.sh
set -uo pipefail
mkdir -p llama
ln -sf /content/g8/llama.cpp/build/bin/llama-server llama/llama-server.exe
cat > skripte/mjeri.py <<'PY'
# Zamjena za mjeri.py iz knjige (taj radi samo na Windowsu): isto sučelje, vrijednosti iz /proc na Linuxu.
# peak = (VmHWM, najveći VmRSS) u bajtovima; slobodno_mb = MemAvailable.
import threading, time
def slobodno_mb():
    for r in open("/proc/meminfo"):
        if r.startswith("MemAvailable:"): return int(r.split()[1]) // 1024
def memorija(pid):
    try:
        d = {}
        for r in open(f"/proc/{pid}/status"):
            k, _, v = r.partition(":")
            if k in ("VmHWM", "VmRSS"): d[k] = int(v.split()[0]) * 1024
        return d.get("VmHWM", 0), d.get("VmRSS", 0)
    except OSError:
        return None
class Pracenje:
    def __init__(self, proc):
        self.proc, self.peak, self.stop = proc, (0, 0), False
        self.nit = threading.Thread(target=self._r, daemon=True); self.nit.start()
    def _r(self):
        while not self.stop and self.proc.poll() is None:
            m = memorija(self.proc.pid)
            if m: self.peak = (max(self.peak[0], m[0]), max(self.peak[1], m[1]))
            time.sleep(0.2)
PY
CSV=logovi/tocnost_zlatni.csv
mjeri 09_lora_Q4_K_M python3 -X utf8 skripte/l8_tocnost.py gguf/kvaka-Q4_K_M.gguf "Qwen3-8B-LoRA-Q4_K_M" podaci logovi/09_server_lora_Q4_K_M.txt $CSV --no-rea --port 8095 --ispis 3
echo; column -s, -t < $CSV
"""),
md("""
## 10. Test opterećenja

`l11_opterecenje.py` iz knjige, doslovno, na LoRA Q4_K_M. Skripta sama pokreće `llama-server` četiri puta (`-np` 1, 2, 4 i 4 uz `--no-kv-unified`, uvijek `-c 8192 --reasoning off`) i šalje 1, 2, 4 ili 8 istodobnih klijenata, svaki po 48 tokena. Tako je na laptopu izmjereno p95 od 13,36 s uz `-np 4` i 4 klijenta (poglavlje 18). Kvakina granica je 5 s.
"""),
code(r"""
%%bash
source /content/g8/okolina.sh
set -uo pipefail
mjeri 10_opterecenje python3 -X utf8 skripte/l11_opterecenje.py gguf/kvaka-Q4_K_M.gguf logovi/10_server_opterecenje.txt logovi/opterecenje_lora_Q4_K_M.csv
echo; (column -s, -t < logovi/opterecenje_lora_Q4_K_M.csv || cat logovi/opterecenje_lora_Q4_K_M.csv) | tee logovi/10_sazetak.txt
python3 - <<'PY' 2>&1 | tee -a logovi/10_sazetak.txt
import csv
print()
for r in csv.DictReader(open("logovi/opterecenje_lora_Q4_K_M.csv", encoding="utf-8")):
    if r["klijenti"] == "4":
        p95 = float(r["lat_p95_s"])
        print(f"-np {r['parallel']}{' --no-kv-unified' if r['kvu'] else ''}, 4 klijenta: p95 {p95:.2f} s ->", "unutar 5 s" if p95 <= 5 else "IZNAD 5 s")
PY
nvidia-smi --query-gpu=name --format=csv,noheader | tee -a logovi/10_sazetak.txt
"""),
md("## 11. Preuzimanje svih logova"),
code(r"""
import os, shutil
os.chdir("/content/g8")
shutil.make_archive("/content/g8_logovi", "zip", "/content/g8/logovi")
print("logovi:", sorted(os.listdir("logovi")))
print(open("logovi/00_nalazi.txt").read() if os.path.exists("logovi/00_nalazi.txt") else "")
from google.colab import files
files.download("/content/g8_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
