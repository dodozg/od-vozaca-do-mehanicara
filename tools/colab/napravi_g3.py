# Slaže Colab bilježnicu za GPU korak 3 (pogl. 16: Axolotl, konfiguracija iz knjige).
# Pokretanje: python tools/colab/napravi_g3.py prilozi/vjezbe_gpu/g3_axolotl.ipynb
import json, sys, re, pathlib

# YAML se uzima izravno iz poglavlja 16, da bude doslovno onaj iz knjige.
POGLAVLJE = pathlib.Path(__file__).resolve().parents[2] / "poglavlja" / "16-trening-u-praksi.md"
_t = POGLAVLJE.read_text(encoding="utf-8")
_t = _t[_t.index("### Axolotl"):]
KNJIGA_YAML = re.search(r"```yaml\n(.*?)```", _t, re.S).group(1)
assert "<repo_modela>" in KNJIGA_YAML and "<hash_commita>" in KNJIGA_YAML

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}

PODACI_COMMIT = "44b04e1abeeb78d7ce804ed85027b0680dd7b0d1"
MODEL = "Qwen/Qwen3-8B"
REVIZIJA = "b968826d9c46dd6066d109eabc6255188de91218"
SHA_TRAIN = "e6f0bc7e38f959e4e2e0374e91a0e8cf3ef92ae2a8daacbfc19c4847a17d7114"
SHA_VAL = "8a1280eb0f43d6075553acf11dcc1cc425e2c91c47cc369d2ddca67147486483"

def zamijeni(t):
    t = t.replace("KNJIGA_YAML", KNJIGA_YAML.replace("<repo_modela>", "MODEL_REPO").replace("<hash_commita>", "MODEL_REVIZIJA"))
    return (t.replace("PODACI_COMMIT", PODACI_COMMIT).replace("MODEL_REPO", MODEL)
             .replace("MODEL_REVIZIJA", REVIZIJA).replace("SHA_TRAIN", SHA_TRAIN).replace("SHA_VAL", SHA_VAL))

celije = [
md("""
# GPU korak 3: Axolotl

Bilježnica uz knjigu *Od vozača do mehaničara*, poglavlje 16 („Trening u praksi”), odjeljak „Axolotl”. Pokreće **konfiguraciju i naredbe iz knjige** onakve kakve su tiskane, uz jedine izmjene koje knjiga ostavlja tebi: `base_model` i `revision_of_model`. Sve što ne proradi zapisuje se kao nalaz, jer se tada knjiga može ispraviti.

Redom:

1. `pip install "axolotl==0.21.1"` i `pip freeze`;
2. `axolotl preprocess kvaka.yml --debug --debug-num-examples 5` (pogled na primjere prije treninga);
3. probno pokretanje od 20 koraka (kontrolni popis, točka 7): pada li gubitak, koliko traje korak, koliki je vršni VRAM;
4. cijeli trening iz YAML-a (3 epohe, 90 koraka);
5. `axolotl merge-lora` s `merge_method: legacy`.

Model je **Qwen3-8B**, ista revizija kao u koraku 2 (`g2_qlora_peft.ipynb`), da se memorija i vrijeme mogu usporediti s PEFT-om. Podaci su Kvakinih 240 + 60 **sintetičkih** zapisnika iz repozitorija knjige. Telemetrija Axolotla isključena je (`AXOLOTL_DO_NOT_TRACK=1`, prema njegovoj stranici Telemetry).

**Pokretanje**

1. Runtime → Change runtime type → **L4 GPU** (ili A100) → Save. Ako nijedna nije slobodna, uzmi **T4**. Ako je ponuđen **High-RAM**, uključi ga: spajanje drži cijelu bazu u RAM-u (za 8B oko 16 GB, poglavlje 16), a običan T4 runtime ima oko 13 GB.
2. Runtime → **Run all**.
3. Prije spajanja preglednik preuzme `g3_logovi_prije_spajanja.zip`, a na kraju `g3_logovi.zip`. Pošalji natrag `g3_logovi.zip` (ili onu prvu, ako druga ne stigne).

**Trajanje:** procjena, nije izmjereno. Na T4 je u koraku 2 jedan korak PEFT treninga trajao 66 s, pa bi probnih 20 koraka trajalo oko 25 minuta, a cijeli trening od 90 koraka s validacijom oko dva sata. L4 i A100 trebale bi biti brže. Ako neka ćelija stane s greškom, pokreni samo zadnju ćeliju: ona spakira i preuzme logove koji postoje.

**Što se ne koristi:** nikakav token ni ključ (Hugging Face se poziva bez tokena), nikakvi osobni podaci.
"""),
md("## 1. Stroj i okruženje"),
code(r"""
%%bash
set -euo pipefail
mkdir -p /content/g3/logovi /content/g3/podaci
cd /content/g3
if ! nvidia-smi > /dev/null 2>&1; then
  echo "NEMA GPU-a. Runtime → Change runtime type → L4 GPU, pa ponovno Run all."; exit 1
fi
# Zajedničke postavke i mjerenje, uključuju ih sve ćelije ispod.
cat > okolina.sh <<'SH'
cd /content/g3
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # bez tokena, i ako je u Colabu spremljen
export AXOLOTL_DO_NOT_TRACK=1           # telemetrija isključena
export PYTHONUNBUFFERED=1
# mjeri IME naredba...: pokreće naredbu, uz nju "nvidia-smi ... -l 5" iz kontrolnog popisa (pogl. 16),
# i bilježi izlazni kod, trajanje i najveći VRAM. Neuspjeh je nalaz, pa ćelija ne staje.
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
  echo; echo "### nvidia-smi"; nvidia-smi
  echo; echo "### kartica"; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  echo; echo "### procesor"; lscpu | head -20
  echo; echo "### nproc"; nproc
  echo; echo "### RAM (MB)"; free -m
  echo; echo "### disk"; df -h /content
  echo; echo "### python"; python3 --version
  echo; echo "### paketi prije instalacije"; pip list 2>/dev/null | grep -iE "^(torch|transformers|peft|trl|accelerate|bitsandbytes|datasets|xformers|triton) " || true
} > $L 2>&1
cat $L
"""),
md("""
## 2. Axolotl

Naredbe iz knjige: `pip install "axolotl==0.21.1"` i `pip freeze > logovi/inacice.txt`. Axolotl 0.21.1 sam prikvačuje svoje inačice (prema PyPI-ju npr. transformers 5.20.1 i trl 1.14.1), pa ovdje nisu iste kao na laptopu. Bilježi se i je li pip zamijenio Colabov PyTorch.
"""),
code(r"""
%%bash
source /content/g3/okolina.sh
set -uo pipefail
t0=$(date +%s)
pip install "axolotl==0.21.1" > logovi/01_pip.txt 2>&1
rc=$?
echo "### pip izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/01_pip.txt logovi/00_nalazi.txt
tail -5 logovi/01_pip.txt
if [ $rc -ne 0 ]; then
  # Nalaz 5. 12. 2026. (Colab, Python 3.13): axolotl 0.21.1 prikvačuje zstandard==0.22.0, a ta inačica
  # na PyPI-ju nema wheel za Python 3.13, pa je pip gradi iz izvora i gradnja pada. Prva inačica s
  # wheelom za 3.13 je 0.23.0. Drugi pokušaj: uv, koji smije pregaziti tu jednu prikvačenu inačicu.
  echo "zstandard==0.23.0" > zamjena.txt
  pip install -q uv > /dev/null 2>&1
  t0=$(date +%s)
  uv pip install --system --break-system-packages "axolotl==0.21.1" --override zamjena.txt > logovi/01_pip_uv.txt 2>&1
  rc=$?
  echo "### drugi pokušaj: uv uz zstandard==0.23.0 umjesto 0.22.0, izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/01_pip_uv.txt logovi/00_nalazi.txt
  tail -25 logovi/01_pip_uv.txt
fi
pip freeze > logovi/inacice.txt
python3 - <<'PY' 2>&1 | tee logovi/01_inacice.txt
import importlib
for m in ("torch", "transformers", "peft", "trl", "accelerate", "bitsandbytes", "datasets", "xformers", "triton", "axolotl"):
    try:
        print(m, importlib.import_module(m).__version__)
    except Exception as e:
        print(m, "GREŠKA:", type(e).__name__, str(e)[:200])
import torch
print("CUDA", torch.version.cuda, "dostupna:", torch.cuda.is_available())
print("kartica", torch.cuda.get_device_name(0), "compute capability", torch.cuda.get_device_capability(0))
print("bf16 izvorno:", torch.cuda.is_bf16_supported(including_emulation=False), "uz emulaciju:", torch.cuda.is_bf16_supported(including_emulation=True))
PY
which axolotl | tee -a logovi/01_inacice.txt
"""),
md("""
## 3. Podaci i model

Podaci iz repozitorija knjige, uz provjeru SHA256. Model se preuzima unaprijed, bez tokena, u uobičajenu predmemoriju Hugging Facea, odakle ga Axolotl uzima prema `revision_of_model`. Tako se vrijeme preuzimanja ne miješa s treningom.
"""),
code(zamijeni(r"""
%%bash
source /content/g3/okolina.sh
set -euo pipefail
URL=https://raw.githubusercontent.com/dodozg/od-vozaca-do-mehanicara/PODACI_COMMIT/prilozi/podaci
curl -sSfL -o podaci/train.jsonl $URL/train.jsonl
curl -sSfL -o podaci/val.jsonl $URL/val.jsonl
{
  echo "SHA_TRAIN  podaci/train.jsonl"
  echo "SHA_VAL  podaci/val.jsonl"
} | sha256sum -c - | tee logovi/02_podaci.txt
wc -l podaci/*.jsonl | tee -a logovi/02_podaci.txt
t0=$(date +%s)
python3 - <<'PY' > logovi/02_preuzimanje.txt 2>&1
from huggingface_hub import snapshot_download
p = snapshot_download("MODEL_REPO", revision="MODEL_REVIZIJA", token=False)
open("/content/g3/model_mapa.txt", "w").write(p)
PY
echo "preuzimanje $(( $(date +%s) - t0 )) s, mapa $(cat model_mapa.txt)" | tee logovi/02_model.txt
ls -laL "$(cat model_mapa.txt)" | tee -a logovi/02_model.txt
du -shL "$(cat model_mapa.txt)" | tee -a logovi/02_model.txt
df -h /content | tee -a logovi/02_model.txt
""")),
md("""
## 4. `kvaka.yml` iz knjige

YAML je prepisan iz poglavlja 16 bez promjena, osim dva retka koje knjiga ostavlja tebi (`base_model`, `revision_of_model`). Za probno pokretanje nastaje kopija `kvaka_probni.yml` s dvije razlike: `max_steps: 20` i `output_dir: izlaz/probni`.
"""),
code(zamijeni(r"""
%%bash
source /content/g3/okolina.sh
set -euo pipefail
cat > kvaka.yml <<'YAML'
KNJIGA_YAMLYAML
sed -e 's#^output_dir: .*#output_dir: izlaz/probni#' kvaka.yml > kvaka_probni.yml
echo "max_steps: 20" >> kvaka_probni.yml
cp kvaka.yml kvaka_probni.yml logovi/
diff kvaka.yml kvaka_probni.yml || true
""")),
md("""
## 5. Pogled na primjere prije treninga

Naredba iz knjige. Ispis treba pokazati primjer kao čisti tekst, s jednim početnim tokenom i s tokenom kraja (kontrolni popis, točka 5), te koji se tokeni uče (gubitak samo na odgovoru asistenta).
"""),
code(r"""
%%bash
source /content/g3/okolina.sh
mjeri 03_preprocess axolotl preprocess kvaka.yml --debug --debug-num-examples 5
"""),
md("""
## 6. Probno pokretanje: 20 koraka

Ako ovo padne, cijeli trening u sljedećoj ćeliji vjerojatno pada iz istog razloga; log to pokaže, a bilježnica ide dalje.
"""),
code(r"""
%%bash
source /content/g3/okolina.sh
mjeri 04_probni axolotl train kvaka_probni.yml
"""),
md("""
## 7. Cijeli trening iz knjige (3 epohe)

Najdulja ćelija. Gubitak se ispisuje u svakom koraku, a validacija četiri puta po epohi.
"""),
code(r"""
%%bash
source /content/g3/okolina.sh
mjeri 05_trening axolotl train kvaka.yml
ls -la izlaz/kvaka-qlora 2>&1 | tee logovi/05_izlaz.txt
"""),
md("""
## 8. Sažetak treninga i preuzimanje logova prije spajanja

Iz logova izvlači gubitke po koraku, validacijske gubitke i podatke o adapteru. Logovi se preuzimaju već sada, jer spajanje može potrošiti sav RAM.
"""),
code(r"""
import os, re, ast, json, glob, shutil
os.chdir("/content/g3")
SAZETAK = {}

def dictovi(put, kljuc):
    if not os.path.exists(put): return []
    t = open(put, encoding="utf-8", errors="replace").read().replace("\r", "\n")
    van = []
    for m in re.finditer(r"\{'" + kljuc + r"'[^{}]*\}", t):
        try: van.append(ast.literal_eval(m.group(0)))
        except Exception: pass
    return van

def redci(put, uzorak):
    if not os.path.exists(put): return []
    t = open(put, encoding="utf-8", errors="replace").read().replace("\r", "\n")
    return sorted({r.strip() for r in t.splitlines() if re.search(uzorak, r)})[:20]

for ime in ("04_probni", "05_trening"):
    put = f"logovi/{ime}.txt"
    gub = dictovi(put, "loss"); ev = dictovi(put, "eval_loss"); kraj = dictovi(put, "train_runtime")
    SAZETAK[ime] = {
        "koraka_s_gubitkom": len(gub),
        "gubitak_prvi_zadnji": [gub[0].get("loss"), gub[-1].get("loss")] if gub else None,
        "eval": [{k: v for k, v in e.items() if k in ("eval_loss", "epoch", "eval_runtime")} for e in ev],
        "kraj": kraj[-1] if kraj else None,
        "parametri": redci(put, r"(?i)trainable param"),
        "greske": redci(put, r"(Error|Traceback|error:|OutOfMemory|Killed)"),
        "nalaz": redci(put, r"^### .*izlazni kod"),
    }
    with open(f"logovi/{ime}_gubitak.json", "w") as f: json.dump(gub, f)

def safetensors_tipovi(put):
    import struct
    with open(put, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return {"tenzora": len(h), "tipovi": sorted({v["dtype"] for v in h.values()}), "bajtova": os.path.getsize(put)}

for put in glob.glob("izlaz/kvaka-qlora/adapter_model.safetensors") + glob.glob("izlaz/probni/adapter_model.safetensors"):
    SAZETAK["adapter " + put] = safetensors_tipovi(put)
SAZETAK["checkpointi"] = sorted(glob.glob("izlaz/kvaka-qlora/checkpoint-*"))
json.dump(SAZETAK, open("logovi/06_sazetak_treninga.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(SAZETAK, ensure_ascii=False, indent=1)[:6000])
shutil.make_archive("/content/g3_logovi_prije_spajanja", "zip", "/content/g3/logovi")
from google.colab import files
files.download("/content/g3_logovi_prije_spajanja.zip")
"""),
md("""
## 9. Spajanje (`merge_method: legacy`)

Naredba iz knjige. Prema knjizi spojeni model treba biti u `izlaz/kvaka-qlora/merged`, a `legacy` učitava bazu bez 4 bita. Bilježi se RAM prije spajanja, što je nastalo i u kojem je formatu.
"""),
code(r"""
%%bash
source /content/g3/okolina.sh
free -m | tee logovi/07_ram_prije.txt
mjeri 07_spajanje axolotl merge-lora kvaka.yml --lora-model-dir="izlaz/kvaka-qlora"
{
  echo "### izlaz/kvaka-qlora/merged"
  ls -la izlaz/kvaka-qlora/merged 2>&1
  du -sh izlaz/kvaka-qlora/merged 2>&1
  echo "### config.json"
  python3 -c "import json; c=json.load(open('izlaz/kvaka-qlora/merged/config.json')); print({k: c.get(k) for k in ('dtype','torch_dtype','quantization_config','architectures')})" 2>&1
  echo "### tipovi tenzora"
  python3 - <<'PY' 2>&1
import glob, json, struct, os
tip = {}
for p in sorted(glob.glob("izlaz/kvaka-qlora/merged/*.safetensors")):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    for v in h.values(): tip[v["dtype"]] = tip.get(v["dtype"], 0) + 1
print("datoteka:", len(glob.glob("izlaz/kvaka-qlora/merged/*.safetensors")), "tenzora po tipu:", tip)
PY
} | tee logovi/07_spojeno.txt
"""),
md("## 10. Preuzimanje svih logova"),
code(r"""
import os, shutil
os.chdir("/content/g3")
shutil.make_archive("/content/g3_logovi", "zip", "/content/g3/logovi")
print("logovi:", sorted(os.listdir("logovi")))
print(open("logovi/00_nalazi.txt").read() if os.path.exists("logovi/00_nalazi.txt") else "")
from google.colab import files
files.download("/content/g3_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
