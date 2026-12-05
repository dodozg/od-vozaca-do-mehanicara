# Slaže Colab bilježnicu za GPU korak 4 (pogl. 16: Unsloth, primjer iz knjige).
# Pokretanje: python tools/colab/napravi_g4.py prilozi/vjezbe_gpu/g4_unsloth.ipynb
import json, sys, re, pathlib

# Kod se uzima izravno iz poglavlja 16, da bude doslovno onaj iz knjige.
POGLAVLJE = pathlib.Path(__file__).resolve().parents[2] / "poglavlja" / "16-trening-u-praksi.md"
_t = POGLAVLJE.read_text(encoding="utf-8")
_t = _t[_t.index("### Unsloth"):]
KNJIGA_KOD = re.search(r"```python\n(.*?)```", _t, re.S).group(1)
assert "FastLanguageModel" in KNJIGA_KOD and "trainer.train()" in KNJIGA_KOD
assert 'output_dir="izlaz/kvaka",' in KNJIGA_KOD

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}

PODACI_COMMIT = "44b04e1abeeb78d7ce804ed85027b0680dd7b0d1"
MODEL = "Qwen/Qwen3-8B"
REVIZIJA = "b968826d9c46dd6066d109eabc6255188de91218"
SHA_TRAIN = "e6f0bc7e38f959e4e2e0374e91a0e8cf3ef92ae2a8daacbfc19c4847a17d7114"
SHA_VAL = "8a1280eb0f43d6075553acf11dcc1cc425e2c91c47cc369d2ddca67147486483"

def zamijeni(t):
    return (t.replace("KNJIGA_KOD", KNJIGA_KOD).replace("PODACI_COMMIT", PODACI_COMMIT).replace("MODEL_REPO", MODEL)
             .replace("MODEL_REVIZIJA", REVIZIJA).replace("SHA_TRAIN", SHA_TRAIN).replace("SHA_VAL", SHA_VAL))

celije = [
md("""
# GPU korak 4: Unsloth

Bilježnica uz knjigu *Od vozača do mehaničara*, poglavlje 16 („Trening u praksi”), odjeljak „Unsloth”. Pokreće **primjer iz knjige doslovno**, kao skriptu `kvaka_unsloth.py`, bez ijedne izmjene. Sve što ne proradi zapisuje se kao nalaz, jer se tada knjiga može ispraviti.

Redom:

1. `pip install "unsloth==2026.11.2"` i `pip freeze`;
2. baza preuzeta s `--revision` u mapu `modeli/baza` (kako kaže komentar u kodu);
3. probno pokretanje od 20 koraka (kontrolni popis, točka 7): ista skripta, samo s `max_steps=20`, drugom izlaznom mapom i bez spremanja;
4. cijeli primjer iz knjige: 3 epohe, adapter i spojeni model (`merged_16bit`).

Model je **Qwen3-8B**, ista revizija kao u koracima 2 i 3, da se memorija i vrijeme mogu usporediti s PEFT-om i Axolotlom. Podaci su Kvakinih 240 + 60 **sintetičkih** zapisnika iz repozitorija knjige.

**Pokretanje**

1. Runtime → Change runtime type → **L4 GPU** (ili A100) → Save. Ako nijedna nije slobodna, uzmi **T4**. Ako je ponuđen **High-RAM**, uključi ga: spajanje u 16 bita treba mnogo RAM-a, a običan T4 runtime ima oko 13 GB.
2. Runtime → **Run all**.
3. Nakon probnog pokretanja preglednik preuzme `g4_logovi_probni.zip`, a na kraju `g4_logovi.zip`. Pošalji natrag `g4_logovi.zip` (ili onu prvu, ako druga ne stigne).

**Trajanje:** procjena, nije izmjereno. Na T4 je u koraku 2 jedan korak PEFT treninga trajao 66 s. Unsloth tvrdi da je brži, pa probnih 20 koraka ne bi trebalo trajati dulje od oko 25 minuta, a cijeli primjer (90 koraka, validacija svakih 15) oko dva sata. Ako neka ćelija stane s greškom, pokreni samo zadnju ćeliju: ona spakira i preuzme logove koji postoje.

**Ovu bilježnicu pokreni u novom runtimeu**, ne u onom gdje je bio Axolotl: oba alata prikvačuju svoje inačice transformersa.

**Što se ne koristi:** nikakav token ni ključ (Hugging Face se poziva bez tokena), nikakvi osobni podaci.
"""),
md("## 1. Stroj i okruženje"),
code(r"""
%%bash
set -euo pipefail
mkdir -p /content/g4/logovi /content/g4/podaci /content/g4/modeli
cd /content/g4
if ! nvidia-smi > /dev/null 2>&1; then
  echo "NEMA GPU-a. Runtime → Change runtime type → L4 GPU, pa ponovno Run all."; exit 1
fi
# Zajedničke postavke i mjerenje, uključuju ih sve ćelije ispod.
cat > okolina.sh <<'SH'
cd /content/g4
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # bez tokena, i ako je u Colabu spremljen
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
  echo; echo "### paketi prije instalacije"; pip list 2>/dev/null | grep -iE "^(torch|transformers|peft|trl|accelerate|bitsandbytes|datasets|xformers|triton|unsloth) " || true
} > $L 2>&1
cat $L
"""),
md("""
## 2. Unsloth

Naredba iz knjige: `pip install "unsloth==2026.11.2"`. Unsloth sam prikvačuje svoje inačice (prema PyPI-ju transformers najviše 5.17.0 i trl najviše 1.15.0), pa ovdje nisu iste kao na laptopu. Bilježi se i je li pip zamijenio Colabov PyTorch.
"""),
code(r"""
%%bash
source /content/g4/okolina.sh
set -uo pipefail
t0=$(date +%s)
pip install "unsloth==2026.11.2" > logovi/01_pip.txt 2>&1
rc=$?
echo "### pip izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/01_pip.txt logovi/00_nalazi.txt
tail -5 logovi/01_pip.txt
pip freeze > logovi/inacice.txt
python3 - <<'PY' 2>&1 | tee logovi/01_inacice.txt
import importlib
for m in ("torch", "transformers", "peft", "trl", "accelerate", "bitsandbytes", "datasets", "xformers", "triton", "unsloth_zoo"):
    try:
        print(m, importlib.import_module(m).__version__)
    except Exception as e:
        print(m, "GREŠKA:", type(e).__name__, str(e)[:200])
import torch
print("CUDA", torch.version.cuda, "dostupna:", torch.cuda.is_available())
print("kartica", torch.cuda.get_device_name(0), "compute capability", torch.cuda.get_device_capability(0))
print("bf16 izvorno:", torch.cuda.is_bf16_supported(including_emulation=False), "uz emulaciju:", torch.cuda.is_bf16_supported(including_emulation=True))
PY
python3 -c "from importlib.metadata import version; print('unsloth', version('unsloth'))" 2>&1 | tee -a logovi/01_inacice.txt
"""),
md("""
## 3. Podaci i baza

Podaci iz repozitorija knjige, uz provjeru SHA256, u mapu `podaci/` kakvu skripta očekuje. Baza se preuzima bez tokena, s prikvačenom revizijom, u `modeli/baza`.
"""),
code(zamijeni(r"""
%%bash
source /content/g4/okolina.sh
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
snapshot_download("MODEL_REPO", revision="MODEL_REVIZIJA", token=False, local_dir="modeli/baza")
PY
echo "MODEL_REPO revizija MODEL_REVIZIJA, preuzimanje $(( $(date +%s) - t0 )) s" | tee logovi/02_model.txt
ls -la modeli/baza | tee -a logovi/02_model.txt
du -sh modeli/baza | tee -a logovi/02_model.txt
df -h /content | tee -a logovi/02_model.txt
""")),
md("""
## 4. Primjer iz knjige kao skripta

`kvaka_unsloth.py` je kod iz poglavlja 16, znak po znak. Probna kopija `kvaka_unsloth_probni.py` razlikuje se u dvije stvari: `max_steps=20` i `output_dir="izlaz/probni"`, a završava s `trainer.train()`, bez spremanja i spajanja. Razlike se ispisuju.
"""),
code(zamijeni(r'''
import os, difflib
os.chdir("/content/g4")
KOD = r"""KNJIGA_KOD"""
open("kvaka_unsloth.py", "w", encoding="utf-8").write(KOD)
staro = 'output_dir="izlaz/kvaka",'
assert KOD.count(staro) == 1 and KOD.count("trainer.train()\n") == 1
probni = KOD.replace(staro, 'output_dir="izlaz/probni", max_steps=20,')
probni = probni[:probni.index("trainer.train()\n") + len("trainer.train()\n")]
open("kvaka_unsloth_probni.py", "w", encoding="utf-8").write(probni)
for ime in ("kvaka_unsloth.py", "kvaka_unsloth_probni.py"):
    open(os.path.join("logovi", ime), "w", encoding="utf-8").write(open(ime, encoding="utf-8").read())
print("".join(difflib.unified_diff(KOD.splitlines(True), probni.splitlines(True), "kvaka_unsloth.py", "kvaka_unsloth_probni.py")))
''')),
md("""
## 5. Probno pokretanje: 20 koraka

Skripta na početku ispisuje prvi primjer kao čisti tekst (`print(ds["train"][0]["text"])`). Provjeri ga prema kontrolnom popisu (točka 5). Logovi se nakon ove ćelije preuzimaju, za slučaj da kasnije nešto pukne.
"""),
code(r"""
%%bash
source /content/g4/okolina.sh
mjeri 03_probni python3 kvaka_unsloth_probni.py
"""),
code(r"""
import shutil
shutil.make_archive("/content/g4_logovi_probni", "zip", "/content/g4/logovi")
from google.colab import files
files.download("/content/g4_logovi_probni.zip")
"""),
md("""
## 6. Cijeli primjer iz knjige

Najdulja ćelija: 3 epohe, validacija svakih 15 koraka, zatim adapter u `izlaz/adapter` i spojeni model u `izlaz/spojeno`.
"""),
code(r"""
%%bash
source /content/g4/okolina.sh
free -m | tee logovi/04_ram_prije.txt
mjeri 04_trening python3 kvaka_unsloth.py
free -m | tee logovi/04_ram_poslije.txt
"""),
md("""
## 7. Što je nastalo

Gubitci po koraku i validacija iz loga, adapter (koliko tenzora i u kojem formatu) i spojeni model (format, veličina, ima li još 4-bitnu konfiguraciju). Knjiga kaže da dokumentacija ne govori spaja li `merged_16bit` u bazu pune preciznosti; format datoteka to ne dokazuje, ali se zapisuje.
"""),
code(r"""
import os, re, ast, json, glob, struct
os.chdir("/content/g4")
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

def safetensors_tipovi(putovi):
    tip, n, bajtova = {}, 0, 0
    for p in putovi:
        with open(p, "rb") as f:
            k = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(k))
        h.pop("__metadata__", None)
        for v in h.values(): tip[v["dtype"]] = tip.get(v["dtype"], 0) + 1
        n += len(h); bajtova += os.path.getsize(p)
    return {"datoteka": len(putovi), "tenzora": n, "po_tipu": tip, "bajtova": bajtova}

for ime in ("03_probni", "04_trening"):
    put = f"logovi/{ime}.txt"
    gub = dictovi(put, "loss"); ev = dictovi(put, "eval_loss"); kraj = dictovi(put, "train_runtime")
    SAZETAK[ime] = {
        "koraka_s_gubitkom": len(gub),
        "gubitak_prvi_zadnji": [gub[0].get("loss"), gub[-1].get("loss")] if gub else None,
        "eval": [{k: v for k, v in e.items() if k in ("eval_loss", "epoch", "eval_runtime")} for e in ev],
        "kraj": kraj[-1] if kraj else None,
        "parametri": redci(put, r"(?i)trainable param"),
        "unsloth": redci(put, r"(?i)unsloth.*(version|patch|fast|gradient|offload)"),
        "greske": redci(put, r"(Error|Traceback|error:|OutOfMemory|Killed)"),
        "nalaz": redci(put, r"^### .*izlazni kod"),
    }
    with open(f"logovi/{ime}_gubitak.json", "w") as f: json.dump(gub, f)

ad = glob.glob("izlaz/adapter/*.safetensors")
if ad: SAZETAK["adapter"] = safetensors_tipovi(ad)
sp = sorted(glob.glob("izlaz/spojeno/*.safetensors"))
if sp: SAZETAK["spojeno"] = safetensors_tipovi(sp)
if os.path.exists("izlaz/spojeno/config.json"):
    c = json.load(open("izlaz/spojeno/config.json"))
    SAZETAK["spojeno_config"] = {k: c.get(k) for k in ("dtype", "torch_dtype", "quantization_config", "architectures")}
SAZETAK["izlaz"] = {d: sorted(os.listdir(d)) for d in glob.glob("izlaz/*") if os.path.isdir(d)}
json.dump(SAZETAK, open("logovi/05_sazetak.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(SAZETAK, ensure_ascii=False, indent=1)[:6000])
"""),
md("## 8. Preuzimanje svih logova"),
code(r"""
import os, shutil
os.chdir("/content/g4")
shutil.make_archive("/content/g4_logovi", "zip", "/content/g4/logovi")
print("logovi:", sorted(os.listdir("logovi")))
print(open("logovi/00_nalazi.txt").read() if os.path.exists("logovi/00_nalazi.txt") else "")
from google.colab import files
files.download("/content/g4_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
