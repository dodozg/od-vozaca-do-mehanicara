# Slaže Colab bilježnicu g11 (pogl. 18, okvir „Nije pokrenuto” uz NVFP4): gotov NVFP4 model iz ModelOpta kroz vLLM,
# naredba i grep iz poglavlja doslovno, zatim zlatni skup i test opterećenja (NVFP4 i izvorni BF16 na istoj kartici).
# Pokretanje: python tools/colab/napravi_g11.py prilozi/vjezbe_gpu/g11_nvfp4_vllm.ipynb
import json, sys, re, pathlib

KORIJEN = pathlib.Path(__file__).resolve().parents[2]

# Pomoćni moduli (mjeri.py za Linux, posluzitelj.py koji pokreće vLLM), popis skripti i podataka sa SHA256 te
# inačica vLLM-a preuzimaju se iz generatora g67, da obje bilježnice mjere istim kodom.
_g67 = (KORIJEN / "tools" / "colab" / "napravi_g67.py").read_text(encoding="utf-8")
_ns = {"__file__": str(KORIJEN / "tools" / "colab" / "napravi_g67.py")}
exec(_g67.split("\ncelije = [", 1)[0], _ns)
MJERI, SHA, IZVOR, REPO_COMMIT, VLLM = _ns["MJERI"], _ns["SHA"], _ns["IZVOR"], _ns["REPO_COMMIT"], _ns["VLLM"]
POSLUZITELJ_VLLM = _ns["POSLUZITELJ_VLLM"].replace("/content/g67/", "/content/g11/")
assert "/content/g67" not in POSLUZITELJ_VLLM and VLLM == "vllm==0.33.0"

# Naredba i oba grepa iz poglavlja 18, odjeljak „Zamka: model radi, a sporiji put je tih”.
_t = (KORIJEN / "poglavlja" / "18-kad-prerastes-llama-server.md").read_text(encoding="utf-8")
_z = _t[_t.index("## Zamka"):]
_b = re.findall(r"```bash\n(.*?)```", _z, re.S)
KNJIGA_SERVE = _b[0].split("\ngrep ")[0].strip()          # vllm serve ORG/MODEL-NVFP4 --quantization modelopt_fp4 ... | tee vllm.log
KNJIGA_GREP = [r for r in _b[0].splitlines() if r.startswith("grep ")][0]
KNJIGA_GREP2 = [r for r in _b[1].splitlines() if r.startswith("grep ")][0]
assert KNJIGA_SERVE.startswith("vllm serve ORG/MODEL-NVFP4 --quantization modelopt_fp4") and KNJIGA_SERVE.endswith("tee vllm.log")
assert KNJIGA_GREP.endswith(" vllm.log") and "selected" in KNJIGA_GREP2 and KNJIGA_GREP2.endswith(" vllm.log")

MODEL = "nvidia/Qwen3-8B-NVFP4"
REVIZIJA = "ccd10a893cbca613259517c3efe08e151ddf2b8e"     # main na Hugging Faceu 7. 12. 2026. (ModelOpt 0.35.0, Apache 2.0)
BAZA = "Qwen/Qwen3-8B"
BAZA_REVIZIJA = "b968826d9c46dd6066d109eabc6255188de91218"  # ista kao u g2 do g5, g8 i g9
RAW = "https://" + "raw.githubusercontent" + ".com/dodozg/od-vozaca-do-mehanicara/"
PREUZMI = "\n".join(f"curl -sSfL -o {d} $URL/{IZVOR[d.split('/')[0]]}/{d.split('/')[1]}" for d in SHA)
PROVJERI = "\n".join(f'  echo "{s}  {d}"' for d, s in SHA.items())

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}
def z(t):
    for k, v in (("KNJIGA_SERVE", KNJIGA_SERVE), ("KNJIGA_GREP2", KNJIGA_GREP2), ("KNJIGA_GREP", KNJIGA_GREP),
                 ("REPO_COMMIT", REPO_COMMIT), ("BAZA_REVIZIJA", BAZA_REVIZIJA), ("BAZA_REPO", BAZA),
                 ("MODEL_REVIZIJA", REVIZIJA), ("MODEL_REPO", MODEL), ("PIN_VLLM", VLLM), ("RAW_URL", RAW)):
        t = t.replace(k, v)
    return t

celije = [
md(z("""
# GPU korak 11: NVFP4 kroz vLLM (poglavlje 18)

Bilježnica uz knjigu *Od vozača do mehaničara*, poglavlje 18, odjeljak „Zamka: model radi, a sporiji put je tih”. Okvir uz njega kaže da primjer s NVFP4 nije pokrenut. Dokumentacija vLLM-a navodi: na kartici bez izvorne FP4 jezgre vLLM prelazi na W4A16 kroz Marlin i ispiše samo upozorenje. Ova bilježnica to provjerava na kartici koju dobiješ:

1. **Stroj:** koja je kartica i koja je njezina `compute_cap` (Blackwell ima 10.0 ili više).
2. **Model:** gotov NVFP4 model iz ModelOpta, `MODEL_REPO`, prikvačen na commit `ccd10a8`, bez tokena. Za usporedbu i izvorni `BAZA_REPO` u BF16 (ista revizija kao u ranijim bilježnicama).
3. **Naredba iz poglavlja 18 doslovno** (`ORG/MODEL-NVFP4` zamijenjen preuzetom mapom), zatim oba `grep`a iz poglavlja na `vllm.log` i popis redaka o FP4 jezgrama. Uz to `vllm serve --help` za `--linear-backend`.
4. **Zlatni skup i test opterećenja** skriptama `l8_tocnost.py` i `l11_opterecenje.py`, doslovno, kroz vLLM: NVFP4 pa BF16 na istoj kartici.

**Pokretanje**

1. Runtime → Change runtime type → izaberi karticu. Ako Colab nudi karticu Blackwell, uzmi nju: tada se vidi izvorna FP4 jezgra. Na **L4** ili A100 vidi se upravo ono što okvir opisuje: put bez izvorne jezgre i (ili ne) upozorenje o njemu. Obje su vožnje korisne; T4 nije provjeren.
2. Runtime → **Run all**.
3. Na kraju preglednik preuzme `g11_logovi.zip`. Pošalji ga natrag.

**Trajanje:** procjena, nije mjereno: oko sat vremena (instalacija vLLM-a, oko 23 GB preuzimanja, šest pokretanja vLLM-a). Ako neka ćelija stane s greškom, pokreni samo zadnju ćeliju: ona spakira i preuzme logove koji postoje.

**Što se ne koristi:** nikakav token ni ključ s tvojih računa, nikakvi osobni podaci. Zapisnici u zlatnom skupu su Kvakini sintetički. Ćelija s modelima staje ako SHA256 podataka ne odgovara.
""")),
md("## 1. Stroj"),
code(r"""
%%bash
set -euo pipefail
mkdir -p /content/g11/logovi /content/g11/podaci /content/g11/skripte /content/g11/skripte_vllm /content/g11/bin
cd /content/g11
if ! nvidia-smi > /dev/null 2>&1; then
  echo "NEMA GPU-a. Runtime → Change runtime type → izaberi karticu, pa ponovno Run all."; exit 1
fi
cat > okolina.sh <<'SH'
cd /content/g11
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # bez tokena, i ako je u Colabu spremljen
export PYTHONUNBUFFERED=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1   # vLLM bez slanja statistike korištenja
export PATH=/content/g11/bin:$PATH            # u bin/ su samo poveznice na vllm i ninja iz njegovog okruženja
export CUDA_HOME=/usr/local/cuda              # FlashInfer pri prvom pokretanju prevodi jezgre: treba nvcc i ninja
# mjeri IME naredba...: pokreće naredbu uz "nvidia-smi ... -l 5" i bilježi izlazni kod, trajanje i najveći VRAM.
# Neuspjeh je nalaz, pa ćelija ne staje.
mjeri () {
  local ime=$1; shift
  nvidia-smi --query-gpu=memory.used --format=csv -l 5 > logovi/${ime}_nvidia_smi.csv 2>&1 &
  local smi=$!
  local t0=$(date +%s)
  echo "### naredba: $*" > logovi/${ime}.txt
  local rc=0
  { "$@" 2>&1 | tee -a logovi/${ime}.txt; rc=${PIPESTATUS[0]}; } || true
  kill $smi 2>/dev/null || true
  local vrh=$(grep -oE '^[0-9]+' logovi/${ime}_nvidia_smi.csv | sort -n | tail -1)
  echo "### $ime: izlazni kod $rc, trajanje $(( $(date +%s) - t0 )) s, najveći VRAM (nvidia-smi -l 5) ${vrh:-?} MiB" | tee -a logovi/${ime}.txt logovi/00_nalazi.txt
  return 0
}
SH
L=logovi/00_okruzenje.txt
{
  echo "### datum (UTC)"; date -u
  echo; echo "### kartica"; nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,compute_cap --format=csv
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
  if [ "${CC%%.*}" -ge 10 ]; then echo "compute_cap $CC: Blackwell ili noviji (izvorna FP4 jezgra očekivana)";
  else echo "compute_cap $CC: nije Blackwell (izvorne FP4 jezgre nema; okvir u poglavlju 18 očekuje pad na W4A16 kroz Marlin)"; fi
  echo; echo "### procesor"; lscpu | grep -E "Model name|^CPU\(s\)"
  echo; echo "### RAM (MB)"; free -m
  echo; echo "### disk"; df -h /content
  echo; echo "### python"; python3 --version
} > $L 2>&1
cat $L
"""),
md("""
## 2. vLLM u zasebnom okruženju

Ista inačica i isti način kao u bilježnici g67 (`vllm==0.33.0`, poglavlje 18). Ako se CUDA ne vidi, drugi pokušaj ide uz `--torch-backend=auto`.
"""),
code(z(r"""
%%bash
source /content/g11/okolina.sh
set -uo pipefail
pip install -q uv > /dev/null 2>&1
PY=$(command -v python3)
t0=$(date +%s)
uv venv -q --python "$PY" v_vllm && uv pip install --python v_vllm/bin/python "PIN_VLLM" > logovi/02_pip_vllm.txt 2>&1
echo "### okruženje vllm: izlazni kod $?, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/00_nalazi.txt
if ! v_vllm/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" > /dev/null 2>&1; then
  t0=$(date +%s)
  uv pip install --python v_vllm/bin/python "PIN_VLLM" --torch-backend=auto --reinstall-package torch > logovi/02_pip_vllm_auto.txt 2>&1
  echo "### vllm: CUDA se nije vidjela, drugi pokušaj uz --torch-backend=auto: izlazni kod $?, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/00_nalazi.txt
fi
ln -sf /content/g11/v_vllm/bin/vllm bin/vllm
ln -sf /content/g11/v_vllm/bin/ninja bin/ninja
v_vllm/bin/python - <<'PY' 2>&1 | tee logovi/02_inacice.txt
import importlib
for m in ("torch", "transformers", "vllm", "flashinfer", "huggingface_hub"):
    try:
        v = importlib.import_module(m).__version__
        if m == "torch":
            import torch; v += f" | CUDA vidljiv: {torch.cuda.is_available()} | torch.version.cuda {torch.version.cuda}"
        print(" ", m, v)
    except ModuleNotFoundError:
        print(" ", m, "nije instaliran")
    except Exception as e:
        print(" ", m, "GREŠKA:", type(e).__name__, str(e)[:200])
PY
uv pip freeze --python v_vllm/bin/python > logovi/inacice_v_vllm.txt 2>&1
vllm --version 2>&1 | tail -1 | tee -a logovi/02_inacice.txt
{
  echo "### vllm serve --help: --quantization i --linear-backend"
  vllm serve --help=all 2>/dev/null > logovi/02_vllm_help.txt || vllm serve --help > logovi/02_vllm_help.txt 2>&1
  grep -n -A12 -E "^\s*--quantization|^\s*--linear-backend" logovi/02_vllm_help.txt | cut -c1-250 | head -60
  echo; echo "modelopt_fp4 u pomoći: $(grep -c modelopt_fp4 logovi/02_vllm_help.txt) redaka; --linear-backend: $(grep -c -- '--linear-backend' logovi/02_vllm_help.txt) redaka"
} 2>&1 | tee logovi/02_pomoc.txt
""")),
md("""
## 3. Podaci, skripte i oba modela

Zlatni skup, sistemska poruka i shema te skripte `l8_tocnost.py`, `l11_opterecenje.py` i `posluzitelj.py` iz repozitorija knjige, uz provjeru SHA256 (ako ne odgovara, ćelija staje). Zatim NVFP4 model i izvorni Qwen3-8B, bez tokena, na prikvačene revizije.
"""),
code(z(r"""
%%bash
source /content/g11/okolina.sh
set -euo pipefail
URL=RAW_URLREPO_COMMIT
""" + PREUZMI + r"""
{
""" + PROVJERI + r"""
} | sha256sum -c - | tee logovi/03_podaci.txt
for par in "MODEL_REPO MODEL_REVIZIJA nvfp4" "BAZA_REPO BAZA_REVIZIJA bf16"; do
  set -- $par
  t0=$(date +%s)
  v_vllm/bin/python - "$1" "$2" "$3" <<'PY' >> logovi/03_preuzimanje.txt 2>&1
import sys
from huggingface_hub import snapshot_download
repo, rev, ime = sys.argv[1:]
p = snapshot_download(repo, revision=rev, token=False)
open(f"/content/g11/mapa_{ime}.txt", "w").write(p)
PY
  M=$(cat mapa_$3.txt)
  echo "### $1 @ $2: preuzimanje $(( $(date +%s) - t0 )) s, $(du -shL "$M" | cut -f1), mapa $M" | tee -a logovi/03_modeli.txt
done
M=$(cat mapa_nvfp4.txt)
{
  echo; echo "### hf_quant_config.json (NVFP4)"; cat "$M/hf_quant_config.json"
  echo; echo "### quantization_config iz config.json (NVFP4)"
  v_vllm/bin/python -c "import json,sys; c=json.load(open(sys.argv[1]+'/config.json')); print(json.dumps(c.get('quantization_config'), indent=1)[:2000])" "$M"
  echo; echo "### datoteke težina"; ls -laL "$M"/*.safetensors "$(cat mapa_bf16.txt)"/*.safetensors
} 2>&1 | tee -a logovi/03_modeli.txt
""")),
md(z("""
## 4. Naredba iz poglavlja 18, doslovno

```bash
KNJIGA_SERVE
```

`ORG/MODEL-NVFP4` je zamijenjen mapom preuzetog modela, i to je jedina izmjena. Dok poslužitelj radi, idu dva zahtjeva (hrvatsko pitanje i pitanje o perilici iz poglavlja 18) i snimka `nvidia-smi`. Nakon gašenja:

- `KNJIGA_GREP`
- `KNJIGA_GREP2`
- retci koji spominju FP4, NVFP4, ModelOpt, Marlin, CUTLASS, FlashInfer, W4A16 ili jezgru (`kernel`).
""")),
code(z(r"""
%%bash
source /content/g11/okolina.sh
set -uo pipefail
M=$(cat mapa_nvfp4.txt)
cat > vllm_knjiga.sh <<'SH'
KNJIGA_SERVE
SH
sed -i "s#ORG/MODEL-NVFP4#$M#" vllm_knjiga.sh
cp vllm_knjiga.sh logovi/04_naredba.sh
nvidia-smi --query-gpu=memory.used --format=csv -l 5 > logovi/04_nvidia_smi.csv 2>&1 &
SMI=$!
t0=$(date +%s)
setsid bash vllm_knjiga.sh > /dev/null 2>&1 &
PID=$!
spreman=0
for i in $(seq 1 360); do
  if curl -sf http://127.0.0.1:8000/health > /dev/null; then spreman=1; break; fi
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
echo "### vllm serve iz knjige (NVFP4): spreman=$spreman nakon $(( $(date +%s) - t0 )) s" | tee -a logovi/00_nalazi.txt
if [ $spreman = 1 ]; then
  {
    echo "### nvidia-smi dok poslužitelj miruje"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv
    for pitanje in "Pozdravi me jednom rečenicom na hrvatskom." "Name three parts of a washing machine."; do
      echo; echo "### pitanje: $pitanje"
      v_vllm/bin/python - "$M" "$pitanje" <<'PY'
import json, sys, time, urllib.request
model, pitanje = sys.argv[1:]
tijelo = {"model": model, "messages": [{"role": "user", "content": pitanje}], "max_tokens": 60, "temperature": 0,
          "chat_template_kwargs": {"enable_thinking": False}}
t = time.time()
z = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(tijelo).encode(), {"Content-Type": "application/json"})
o = json.load(urllib.request.urlopen(z, timeout=300))
print(f"{time.time()-t:.2f} s | usage {o.get('usage')}")
print("odgovor:", o["choices"][0]["message"]["content"])
PY
    done
  } 2>&1 | tee logovi/04_zahtjevi.txt
fi
kill -TERM -- -$PID 2>/dev/null; sleep 20; kill -KILL -- -$PID 2>/dev/null || true
kill $SMI 2>/dev/null || true
cp vllm.log logovi/04_vllm.log 2>/dev/null || echo "vllm.log ne postoji" | tee -a logovi/00_nalazi.txt
echo "### najveći VRAM (nvidia-smi -l 5) $(grep -oE '^[0-9]+' logovi/04_nvidia_smi.csv | sort -n | tail -1) MiB" | tee -a logovi/00_nalazi.txt
{
  echo '### KNJIGA_GREP'
  KNJIGA_GREP | cut -c1-300
  echo; echo '### KNJIGA_GREP2'
  KNJIGA_GREP2 | cut -c1-300
  echo; echo "### retci o FP4 jezgrama"
  grep -iE "fp4|nvfp4|modelopt|marlin|cutlass|flashinfer|w4a16|kernel" vllm.log | cut -c1-300 | head -80
  echo; echo "### KV cache"
  grep -iE "kv cache|kv_cache|fp8" vllm.log | cut -c1-300 | head -30
} 2>&1 | tee logovi/04_grep.txt
""")),
md("""
## 5. Zlatni skup i test opterećenja: NVFP4 pa BF16 na istoj kartici

`l8_tocnost.py` i `l11_opterecenje.py` doslovno, iz mape `skripte_vllm`, uz isti zamjenski `posluzitelj.py` kao u g67 (pokreće `vllm serve`; što radi drukčije od llama-servera, piše u njegovom zaglavlju). Za NVFP4 dodaje se `--quantization modelopt_fp4`, kao u naredbi iz knjige. Usporedba je poštena jer su kartica, zahtjevi i vLLM isti, a razlikuje se samo model.
"""),
code(r"""
%%bash
source /content/g11/okolina.sh
set -uo pipefail
cat > skripte/mjeri.py <<'PY'
""" + MJERI.strip("\n") + r"""
PY
cp skripte/mjeri.py skripte/l8_tocnost.py skripte/l11_opterecenje.py skripte_vllm/
cat > skripte_vllm/posluzitelj.py <<'PY'
""" + POSLUZITELJ_VLLM.strip("\n") + r"""
PY
cp skripte/mjeri.py skripte_vllm/posluzitelj.py logovi/
NV=$(cat mapa_nvfp4.txt)
BF=$(cat mapa_bf16.txt)
CSV=logovi/tocnost_zlatni.csv
export VLLM_DODATNO="--quantization modelopt_fp4"
mjeri 05_zlatni_NVFP4 python3 -X utf8 skripte_vllm/l8_tocnost.py "$NV" "Qwen3-8B-NVFP4-vLLM" podaci logovi/05_server_zlatni_NVFP4.txt $CSV --no-rea --port 8095 --ispis 3
mjeri 05_opterecenje_NVFP4 python3 -X utf8 skripte_vllm/l11_opterecenje.py "$NV" logovi/05_server_opterecenje_NVFP4.txt logovi/opterecenje_NVFP4.csv
unset VLLM_DODATNO
mjeri 05_zlatni_BF16 python3 -X utf8 skripte_vllm/l8_tocnost.py "$BF" "Qwen3-8B-BF16-vLLM" podaci logovi/05_server_zlatni_BF16.txt $CSV --no-rea --port 8095 --ispis 3
mjeri 05_opterecenje_BF16 python3 -X utf8 skripte_vllm/l11_opterecenje.py "$BF" logovi/05_server_opterecenje_BF16.txt logovi/opterecenje_BF16.csv
{
  echo "### zlatni skup"; (column -s, -t < $CSV || cat $CSV)
  for k in NVFP4 BF16; do echo; echo "### opterećenje, vLLM, $k"; (column -s, -t < logovi/opterecenje_$k.csv || cat logovi/opterecenje_$k.csv); done
  echo; echo "### jezgre, KV cache i memorija iz logova poslužitelja"
  for f in logovi/05_server_*.txt; do
    echo "== $f"
    grep -iE "#CMD|#MJERI|selected|marlin|fp4|fallback|KV cache|Model loading took|model weights" $f | sort | uniq -c | sort -rn | cut -c1-250 | head -25
  done
} 2>&1 | tee logovi/05_sazetak.txt
"""),
md("## 6. Preuzimanje svih logova"),
code(r"""
import os, shutil
os.chdir("/content/g11")
shutil.make_archive("/content/g11_logovi", "zip", "/content/g11/logovi")
print("logovi:", sorted(os.listdir("logovi")))
print(open("logovi/00_nalazi.txt").read() if os.path.exists("logovi/00_nalazi.txt") else "")
from google.colab import files
files.download("/content/g11_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
