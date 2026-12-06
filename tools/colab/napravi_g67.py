# Slaže Colab bilježnicu za GPU korake 6 i 7 (pogl. 18: FP8 kroz LLM Compressor, posluživanje kroz vLLM).
# Pokretanje: python tools/colab/napravi_g67.py prilozi/vjezbe_gpu/g6_g7_fp8_vllm.ipynb
import json, sys, re, pathlib

# Recept, naredba vllm serve, grep i zastavice za FP8 KV cache uzimaju se izravno iz poglavlja 18.
POGLAVLJE = pathlib.Path(__file__).resolve().parents[2] / "poglavlja" / "18-kad-prerastes-llama-server.md"
_t = POGLAVLJE.read_text(encoding="utf-8")
def blok(naslov, jezik):
    d = _t[_t.index(naslov):]
    return re.search(r"```" + jezik + r"\n(.*?)```", d, re.S).group(1)
KNJIGA_RECEPT = blok("### Recept za FP8", "python")
KNJIGA_SERVE = blok("### Naredba", "bash")
KNJIGA_GREP = [r for r in blok("## Zamka", "bash").splitlines() if r.startswith("grep ")][0]
assert KNJIGA_GREP.endswith(" vllm.log")
KNJIGA_GREP = KNJIGA_GREP[:-len(" vllm.log")]   # datoteka se zadaje posebno
_kv = blok("## FP8 za KV cache", "bash")
KNJIGA_KV = " ".join(_kv.replace("\\\n", " ").split()).split("./model ", 1)[1]
assert 'MODEL_ID = "HuggingFaceTB/SmolLM3-3B"' in KNJIGA_RECEPT and 'SAVE_DIR = "SmolLM3-3B-FP8-Dynamic"' in KNJIGA_RECEPT
assert KNJIGA_SERVE.startswith("vllm serve ./SmolLM3-3B-FP8-Dynamic") and "$VLLM_API_KEY" in KNJIGA_SERVE
assert KNJIGA_GREP.startswith("grep -iE") and KNJIGA_KV.startswith("--kv-cache-dtype fp8")

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}

REPO_COMMIT = "40a10fd07c5404d7e84d3e6bd61387b45140bc85"   # main nakon izdanja 2026.12.3
MODEL = "HuggingFaceTB/SmolLM3-3B"
REVIZIJA = "a07cc9a04f16550a088caea529712d1d335b0ac1"     # main na Hugging Faceu 5. 12. 2026.
LLMC = "llmcompressor==0.15.0"   # inačica koju navodi poglavlje 18
VLLM = "vllm==0.33.0"            # inačica uz koju je provjerena naredba u poglavlju 18 (5. 11. 2026.)
SHA = {
    "podaci/zlatni.jsonl": "886ef9d73c38fc9aae742aa015d8bbd39f0e793597bd3c44be92b659b179aa2e",
    "podaci/sustav.txt": "c4309b4b9ee65ff06226b5e390e8208e605100fdbcc997e3fbddec9d26cef502",
    "podaci/shema.json": "22405a50f5b4ba561a86d595298c3c55ce35ae016cd8069b6b059837ef3d234d",
    "skripte/l8_tocnost.py": "7c7316b29bf17ae0848208577b20493e42a7f1df04a2f3e3b0cb82634af16dad",
    "skripte/l11_opterecenje.py": "e4149ae0be7323abb633d483cdd98024eefbeae5b70df3f60dcb9068234e1c96",
    "skripte/posluzitelj.py": "e52aae6ebbfb684dd88b8b55aff4a7f461d78e73142cb94a11b3febaca696f35",
}
IZVOR = {"podaci": "prilozi/podaci", "skripte": "prilozi/vjezbe"}
PREUZMI = "\n".join(f"curl -sSfL -o {d} $URL/{IZVOR[d.split('/')[0]]}/{d.split('/')[1]}" for d in SHA)
PROVJERI = "\n".join(f'  echo "{s}  {d}"' for d, s in SHA.items())

def zamijeni(t):
    t = t.replace("KNJIGA_RECEPT", KNJIGA_RECEPT).replace("KNJIGA_SERVE", KNJIGA_SERVE).replace("KNJIGA_GREP", KNJIGA_GREP).replace("KNJIGA_KV", KNJIGA_KV)
    return (t.replace("REPO_COMMIT", REPO_COMMIT).replace("MODEL_REPO", MODEL).replace("MODEL_REVIZIJA", REVIZIJA)
             .replace("PIN_LLMC", LLMC).replace("PIN_VLLM", VLLM))

# Zamjena za mjeri.py iz knjige (taj radi samo na Windowsu). Isto sučelje; peak = (najveći zbroj VmRSS cijelog
# stabla procesa, najveći VmRSS glavnog procesa) u bajtovima. vLLM model drži u zasebnom procesu, pa se broji stablo.
MJERI = r'''
# Zamjena za mjeri.py iz knjige (taj radi samo na Windowsu): isto sučelje, vrijednosti iz /proc na Linuxu.
# peak = (najveći zbroj VmRSS cijelog stabla procesa, najveći VmRSS glavnog procesa) u bajtovima.
# Stablo se broji jer vLLM model drži u zasebnom procesu; llama-server nema podprocesa, pa su mu oba broja ista.
import os, threading, time
def slobodno_mb():
    for r in open("/proc/meminfo"):
        if r.startswith("MemAvailable:"): return int(r.split()[1]) // 1024
def rss(pid):
    try:
        for r in open(f"/proc/{pid}/status"):
            if r.startswith("VmRSS:"): return int(r.split()[1]) * 1024
    except OSError:
        pass
    return 0
def stablo(pid):
    djeca = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
                djeca.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    van, red = [], [pid]
    while red:
        p = red.pop(); van.append(p); red += djeca.get(p, [])
    return van
class Pracenje:
    def __init__(self, proc):
        self.proc, self.peak, self.stop = proc, (0, 0), False
        self.nit = threading.Thread(target=self._r, daemon=True); self.nit.start()
    def _r(self):
        while not self.stop and self.proc.poll() is None:
            uk = sum(rss(p) for p in stablo(self.proc.pid))
            self.peak = (max(self.peak[0], uk), max(self.peak[1], rss(self.proc.pid)))
            time.sleep(1)
'''

# Posluzitelj s istim sučeljem kao posluzitelj.py iz knjige, ali pokreće vLLM. Skripte l8 i l11 ostaju doslovne.
POSLUZITELJ_VLLM = r'''
# Zamjena za posluzitelj.py iz knjige: isto sučelje, ali pokreće "vllm serve" umjesto llama-servera,
# da skripte l8_tocnost.py i l11_opterecenje.py ostanu doslovne.
# - Zastavice llama-servera iz skripti (-c, -t, -np, --reasoning, --no-kv-unified) vLLM nema. Od njih se
#   koristi samo -c, kao --max-model-len; ostale se upisuju u log i ne prosljeđuju. Broj istodobnih
#   zahtjeva vLLM određuje sam.
# - Ostale zastavice su iz naredbe u poglavlju 18 (--gpu-memory-utilization 0.90, --tensor-parallel-size 1),
#   bez --api-key, jer skripte ključ ne šalju. Poslužitelj sluša samo na 127.0.0.1.
# - Dodatne zastavice vLLM-a zadaju se varijablom VLLM_DODATNO (npr. za FP8 KV cache).
# - "--reasoning off" iz skripte postaje chat_template_kwargs {"enable_thinking": false} u zahtjevima
#   kroz post(), jer vLLM nema tu zastavicu. Klijent iz l11 šalje zahtjeve sam, pa mu se to ne dodaje.
# - /props i /slots postoje samo u llama-serveru: get() za njih vraća prazne vrijednosti (ispis "None").
# - vLLM ne vraća "timings", pa post() upisuje NaN: brzina generiranja u ispisu l8 tada je "nan".
import json, os, shlex, signal, subprocess, time, urllib.request, urllib.error
import mjeri
VLLM = "/content/g67/bin/vllm"
class Posluzitelj:
    def __init__(self, model, log, port=8080, args=()):
        self.url = f"http://127.0.0.1:{port}"
        a = list(map(str, args)); self.bez_razmisljanja = False; dulj = "8192"; preskoceno = []
        i = 0
        while i < len(a):
            if a[i] == "-c": dulj = a[i+1]; i += 2
            elif a[i] in ("-t", "-np"): preskoceno += a[i:i+2]; i += 2
            elif a[i] == "--reasoning": self.bez_razmisljanja = a[i+1] == "off"; preskoceno += a[i:i+2]; i += 2
            else: preskoceno.append(a[i]); i += 1
        self.preskoceno = preskoceno
        self.naredba = [VLLM, "serve", model, "--host", "127.0.0.1", "--port", str(port), "--max-model-len", dulj,
                        "--gpu-memory-utilization", "0.90", "--tensor-parallel-size", "1", *shlex.split(os.environ.get("VLLM_DODATNO", ""))]
        self.log = log
    def __enter__(self):
        self.f = open(self.log, "ab")
        self.f.write(("\n#CMD " + shlex.join(self.naredba) + f"\n#PRESKOCENO_IZ_SKRIPTE {self.preskoceno}\n#SLOBODNO_MB_PRIJE {mjeri.slobodno_mb()}\n").encode()); self.f.flush()
        self.t0 = time.time()
        self.p = subprocess.Popen(self.naredba, stdout=self.f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        self.pr = mjeri.Pracenje(self.p)
        while True:
            if self.p.poll() is not None: raise RuntimeError(f"posluzitelj je stao, exit={self.p.returncode}")
            if time.time() - self.t0 > 1800: self._ugasi(); raise RuntimeError("vLLM se nije podigao za 30 min")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200: break
            except (urllib.error.URLError, ConnectionError, TimeoutError): pass
            time.sleep(1)
        self.ucitavanje_s = time.time() - self.t0
        return self
    def post(self, put, tijelo, vrijeme=900):
        if self.bez_razmisljanja: tijelo = {**tijelo, "chat_template_kwargs": {"enable_thinking": False}}
        z = urllib.request.Request(self.url + put, json.dumps(tijelo, ensure_ascii=False).encode("utf-8"), {"Content-Type": "application/json"})
        with urllib.request.urlopen(z, timeout=vrijeme) as r: o = json.loads(r.read().decode("utf-8"))
        o.setdefault("timings", {"predicted_per_second": float("nan"), "prompt_per_second": float("nan")})
        return o
    def get(self, put):
        if put == "/props": return {}
        if put == "/slots": return [{}]
        with urllib.request.urlopen(self.url + put, timeout=60) as r: return json.loads(r.read().decode("utf-8"))
    def memorija_mb(self): return self.pr.peak[0]/2**20, self.pr.peak[1]/2**20
    def _ugasi(self):
        try: os.killpg(self.p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: self.p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(self.p.pid, signal.SIGKILL); self.p.wait()
        # pričekaj da kartica bude slobodna prije idućeg pokretanja
        for _ in range(60):
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
            if o and int(o[0]) < 1000: break
            time.sleep(1)
    def __exit__(self, *a):
        self.pr.stop = True
        self.f.write(f"\n#MJERI ucitavanje_s={self.ucitavanje_s:.1f} peakRSS_stablo_MB={self.pr.peak[0]/2**20:.0f} peakRSS_glavni_MB={self.pr.peak[1]/2**20:.0f}\n".encode()); self.f.flush()
        self._ugasi(); self.f.close()
'''

celije = [
md("""
# GPU koraci 6 i 7: FP8 model kroz LLM Compressor i posluživanje kroz vLLM

Bilježnica uz knjigu *Od vozača do mehaničara*, poglavlje 18 („Kad prerasteš llama-server”). Koraci su ulančani jer je izlaz šestog ulaz sedmog:

1. **Korak 6:** recept za FP8 iz poglavlja 18, doslovno: SmolLM3-3B u `SmolLM3-3B-FP8-Dynamic` (`FP8_DYNAMIC`, bez kalibracije). Bilježi se trajanje, RAM, VRAM i disk.
2. **Korak 7:** naredba `vllm serve` iz poglavlja 18, doslovno, nad tom mapom. Zatim `grep` iz poglavlja na upozorenja, provjera što `--api-key` štiti (`/v1/models` i `/invocations` bez ključa) i koje metrike iz tablice poglavlja postoje na `/metrics`.
3. **Test opterećenja** skriptom `l11_opterecenje.py` i **zlatni skup** skriptom `l8_tocnost.py`, obje doslovne, kroz vLLM: FP8 model, izvorni BF16 model i FP8 model uz FP8 KV cache (zastavice iz poglavlja 18).
4. **Usporedba na istoj kartici:** ako je u istom runtimeu prije prošla bilježnica `g5_cijeli_lanac.ipynb`, ista dva testa idu i kroz `llama-server` (CUDA, b12110) sa SmolLM3 u Q8_0. Bez g5 ovaj se dio preskače.

LLM Compressor i vLLM traže različite inačice paketa (vLLM 0.33.0 traži torch 2.14.0, Colab ima 2.14.1), pa svaki dobiva zasebno virtualno okruženje i Colabov Python ostaje netaknut. Skripte i podaci uzimaju se iz repozitorija knjige (commit nakon izdanja 2026.12.3), uz provjeru SHA256. Skripte `l8` i `l11` ostaju doslovne; zamjenjuju se samo pomoćni moduli `mjeri.py` (Linux) i, za vLLM, `posluzitelj.py` (pokreće `vllm serve`; što radi drukčije, piše u njegovom zaglavlju).

**Pokretanje**

1. Runtime → Change runtime type → **L4 GPU** → Save. FP8 W8A8 u tablici poglavlja 18 traži NVIDIA Ada ili noviju; L4 je Ada, T4 nije.
2. Runtime → **Run all**. Ako se pokreće u runtimeu u kojem je upravo prošao g5, pričekaj da g5 završi.
3. Na kraju preglednik preuzme `g67_logovi.zip`. Pošalji ga natrag.

**Trajanje:** procjena, nije mjereno: oko sat vremena. vLLM se pokreće desetak puta, a svako pokretanje traje nekoliko minuta. Ako neka ćelija stane s greškom, pokreni samo zadnju ćeliju: ona spakira i preuzme logove koji postoje.

**Što se ne koristi:** nikakav token ni ključ s tvojih računa (ključ za vLLM je slučajan, nastaje i nestaje u runtimeu), nikakvi osobni podaci. Zapisnici u zlatnom skupu su Kvakini sintetički.
"""),
md("## 1. Stroj i okruženje"),
code(r"""
%%bash
set -euo pipefail
mkdir -p /content/g67/logovi /content/g67/podaci /content/g67/skripte /content/g67/skripte_vllm /content/g67/bin /content/g67/gguf
cd /content/g67
if ! nvidia-smi > /dev/null 2>&1; then
  echo "NEMA GPU-a. Runtime → Change runtime type → L4 GPU, pa ponovno Run all."; exit 1
fi
cat > okolina.sh <<'SH'
cd /content/g67
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # bez tokena, i ako je u Colabu spremljen
export PYTHONUNBUFFERED=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1   # vLLM bez slanja statistike korištenja
export PATH=/content/g67/bin:$PATH            # u bin/ su samo poveznice na vllm i ninja iz njegovog okruženja
export CUDA_HOME=/usr/local/cuda              # FlashInfer (uzorkovanje u vLLM-u) pri prvom pokretanju prevodi jezgre: treba nvcc i ninja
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
  echo; echo "### procesi na kartici (prije početka)"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  echo; echo "### procesor"; lscpu | grep -E "Model name|^CPU\(s\)"
  echo; echo "### RAM (MB)"; free -m
  echo; echo "### disk"; df -h /content
  echo; echo "### python"; python3 --version
  echo; echo "### je li u ovom runtimeu prošao g5 (llama-server s CUDA-om)"; ls -la /content/g5/llama.cpp/build/bin/llama-server 2>&1 || true
} > $L 2>&1
cat $L
"""),
md("""
## 2. Dva odvojena okruženja: LLM Compressor i vLLM

`uv` stvara svako okruženje i instalira inačicu iz poglavlja 18: llmcompressor 0.15.0 i vllm 0.33.0. Za vLLM poglavlje ne daje naredbu za instalaciju; ako se nakon obične instalacije CUDA ne vidi, drugi pokušaj ide uz `--torch-backend=auto`, koji bira torch prema upravljačkom programu kartice.
"""),
code(zamijeni(r"""
%%bash
source /content/g67/okolina.sh
set -uo pipefail
pip install -q uv > /dev/null 2>&1
command -v /usr/bin/time > /dev/null || apt-get -qq install -y time > /dev/null 2>&1
PY=$(command -v python3)
t0=$(date +%s)
uv venv -q --python "$PY" v_llmc && uv pip install --python v_llmc/bin/python "PIN_LLMC" > logovi/02_pip_llmc.txt 2>&1
echo "### okruženje llmcompressor: izlazni kod $?, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/00_nalazi.txt
t0=$(date +%s)
uv venv -q --python "$PY" v_vllm && uv pip install --python v_vllm/bin/python "PIN_VLLM" > logovi/02_pip_vllm.txt 2>&1
echo "### okruženje vllm: izlazni kod $?, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/00_nalazi.txt
if ! v_vllm/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" > /dev/null 2>&1; then
  t0=$(date +%s)
  uv pip install --python v_vllm/bin/python "PIN_VLLM" --torch-backend=auto --reinstall-package torch > logovi/02_pip_vllm_auto.txt 2>&1
  echo "### vllm: CUDA se nije vidjela, drugi pokušaj uz --torch-backend=auto: izlazni kod $?, trajanje $(( $(date +%s) - t0 )) s" | tee -a logovi/00_nalazi.txt
fi
ln -sf /content/g67/v_vllm/bin/vllm bin/vllm
# Prvo pokretanje 5. 12. 2026. palo je jer ninja iz okruženja nije bio na PATH-u: FlashInfer ga traži za JIT prevođenje.
ln -sf /content/g67/v_vllm/bin/ninja bin/ninja
for o in v_llmc v_vllm; do
  echo "### $o"
  $o/bin/python - <<'PY' 2>&1
import importlib
for m in ("torch", "transformers", "compressed_tensors", "llmcompressor", "vllm", "huggingface_hub"):
    try:
        v = importlib.import_module(m).__version__
        if m == "torch":
            import torch; v += f" | CUDA vidljiv: {torch.cuda.is_available()} | torch.version.cuda {torch.version.cuda}"
        print(" ", m, v)
    except ModuleNotFoundError:
        pass
    except Exception as e:
        print(" ", m, "GREŠKA:", type(e).__name__, str(e)[:200])
PY
  uv pip freeze --python $o/bin/python > logovi/inacice_$o.txt 2>&1
done 2>&1 | tee logovi/02_inacice.txt
vllm --version 2>&1 | tail -1 | tee -a logovi/02_inacice.txt
""")),
md("""
## 3. Podaci, skripte i model

Zlatni skup, sistemska poruka i shema te skripte `l8_tocnost.py`, `l11_opterecenje.py` i `posluzitelj.py` iz repozitorija knjige, uz provjeru SHA256. SmolLM3-3B se preuzima bez tokena, na prikvačenu reviziju; recept iz knjige poslije ga uzima iz predmemorije.
"""),
code(zamijeni(r"""
%%bash
source /content/g67/okolina.sh
set -euo pipefail
URL=https://raw.githubusercontent.com/dodozg/od-vozaca-do-mehanicara/REPO_COMMIT
""" + PREUZMI + r"""
{
""" + PROVJERI + r"""
} | sha256sum -c - | tee logovi/03_podaci.txt
t0=$(date +%s)
v_llmc/bin/python - <<'PY' > logovi/03_preuzimanje.txt 2>&1
from huggingface_hub import snapshot_download
p = snapshot_download("MODEL_REPO", revision="MODEL_REVIZIJA", token=False)
open("/content/g67/model_mapa.txt", "w").write(p)
PY
echo "preuzimanje $(( $(date +%s) - t0 )) s, mapa $(cat model_mapa.txt)" | tee logovi/03_model.txt
du -shL "$(cat model_mapa.txt)" | tee -a logovi/03_model.txt
grep -E '"(architectures|torch_dtype|dtype|max_position_embeddings)"' -A1 "$(cat model_mapa.txt)/config.json" | tee -a logovi/03_model.txt
""")),
md("""
## 4. Korak 6: recept za FP8 iz poglavlja 18

`fp8.py` je kod iz poglavlja doslovno. `/usr/bin/time -v` daje najveći RAM procesa.
"""),
code(zamijeni(r"""
%%bash
source /content/g67/okolina.sh
set -uo pipefail
cat > fp8.py <<'PY'
KNJIGA_RECEPTPY
cp fp8.py logovi/
free -m > logovi/04_ram_prije.txt
mjeri 04_fp8 /usr/bin/time -v v_llmc/bin/python fp8.py
{
  echo "### najveći RAM procesa (time -v)"; grep -E "Maximum resident set size|Elapsed \(wall" logovi/04_fp8.txt
  echo; echo "### mapa"; ls -la SmolLM3-3B-FP8-Dynamic
  echo; echo "### veličina: FP8 pa izvorni model"; du -sb SmolLM3-3B-FP8-Dynamic; du -sbL "$(cat model_mapa.txt)"
  echo; echo "### quantization_config iz config.json"
  v_llmc/bin/python -c "import json; c=json.load(open('SmolLM3-3B-FP8-Dynamic/config.json')); print(json.dumps(c.get('quantization_config'), indent=1)[:3000])"
} 2>&1 | tee logovi/04_fp8_rezultat.txt
""")),
md("""
## 5. Korak 7: naredba `vllm serve` iz poglavlja 18

Naredba se pokreće doslovno, uz slučajan ključ u `VLLM_API_KEY` (u logove se ne upisuje). Dok poslužitelj radi:

- jedan zahtjev s ključem, da se vidi da model odgovara;
- `/v1/models` bez ključa i s njim te `/invocations` bez ključa: poglavlje tvrdi da ključ štiti samo putove pod `/v1` i još neke, a `/invocations` ne;
- `/metrics`: koje od metrika iz tablice poglavlja postoje.

Nakon gašenja ide `grep` iz poglavlja na log, te retci o FP8 jezgri i KV cacheu.
"""),
code(zamijeni(r"""
%%bash
source /content/g67/okolina.sh
set -uo pipefail
cat > vllm_knjiga.sh <<'SH'
KNJIGA_SERVESH
cp vllm_knjiga.sh logovi/
export VLLM_API_KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))")
L=logovi/05_vllm_knjiga.txt
nvidia-smi --query-gpu=memory.used --format=csv -l 5 > logovi/05_vllm_knjiga_nvidia_smi.csv 2>&1 &
SMI=$!
t0=$(date +%s)
setsid bash vllm_knjiga.sh > $L 2>&1 &
PID=$!
spreman=0
for i in $(seq 1 360); do
  if curl -sf http://127.0.0.1:8000/health > /dev/null; then spreman=1; break; fi
  kill -0 $PID 2>/dev/null || break
  sleep 5
done
echo "### vllm serve iz knjige: spreman=$spreman nakon $(( $(date +%s) - t0 )) s" | tee -a logovi/00_nalazi.txt
O=logovi/05_provjere.txt
if [ $spreman = 1 ]; then
  {
    echo "### nvidia-smi dok poslužitelj miruje"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv
    echo; echo "### zahtjev s ključem"
    curl -s http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $VLLM_API_KEY" -H "Content-Type: application/json" \
      -d '{"model":"./SmolLM3-3B-FP8-Dynamic","messages":[{"role":"user","content":"Name three parts of a washing machine."}],"max_tokens":60,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | head -c 1500
    echo; echo; echo "### što ključ štiti (HTTP kod)"
    echo "/v1/models bez ključa: $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/v1/models)"
    echo "/v1/models s ključem: $(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models)"
    echo "/invocations bez ključa: $(curl -s -o logovi/05_invocations_odgovor.txt -w '%{http_code}' http://127.0.0.1:8000/invocations -H 'Content-Type: application/json' \
      -d '{"model":"./SmolLM3-3B-FP8-Dynamic","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"temperature":0}')"
    echo "    odgovor: $(head -c 400 logovi/05_invocations_odgovor.txt)"
    echo "/metrics bez ključa: $(curl -s -o logovi/05_metrics.txt -w '%{http_code}' http://127.0.0.1:8000/metrics)"
    echo; echo "### metrike iz tablice poglavlja 18 (broj redaka na /metrics)"
    for m in vllm:time_to_first_token_seconds vllm:inter_token_latency_seconds vllm:generation_tokens_total vllm:kv_cache_usage_perc vllm:num_requests_waiting vllm:e2e_request_latency_seconds vllm:num_requests_swapped; do
      echo "  $m: $(grep -c "^$m" logovi/05_metrics.txt)"
    done
  } 2>&1 | tee $O
fi
kill -TERM -- -$PID 2>/dev/null; sleep 20; kill -KILL -- -$PID 2>/dev/null || true
kill $SMI 2>/dev/null || true
echo "### vllm serve iz knjige: najveći VRAM (nvidia-smi -l 5) $(grep -oE '^[0-9]+' logovi/05_vllm_knjiga_nvidia_smi.csv | sort -n | tail -1) MiB" | tee -a logovi/00_nalazi.txt
{
  echo '### grep iz poglavlja 18: KNJIGA_GREP'
  KNJIGA_GREP $L | cut -c1-300
  echo; echo "### retci o kvantizaciji, jezgrama i KV cacheu"
  grep -iE "fp8|quantiz|cutlass|kernel|KV cache|memory|cuda graph|compil" $L | grep -viE "^\s*$" | cut -c1-300 | head -60
} 2>&1 | tee logovi/05_grep.txt
""")),
md(zamijeni("""
## 6. Test opterećenja i zlatni skup kroz vLLM

`l11_opterecenje.py` i `l8_tocnost.py` doslovno, iz mape `skripte_vllm`, uz zamjenski `posluzitelj.py` koji pokreće `vllm serve` (zaglavlje modula kaže što radi drukčije od llama-servera). Redom:

1. test opterećenja na FP8 modelu (isti klijenti kao u knjizi: 1, 2, 4 i 8 istodobnih; prolaz sa `--no-kv-unified` ovdje je samo ponovljeni prolaz jer vLLM tu zastavicu nema);
2. zlatni skup, sa shemom i bez nje: FP8, izvorni BF16 i FP8 uz FP8 KV cache (`KNJIGA_KV`).
""")),
code(zamijeni(r"""
%%bash
source /content/g67/okolina.sh
set -uo pipefail
cat > skripte/mjeri.py <<'PY'
""" + MJERI.strip("\n") + r"""
PY
cp skripte/mjeri.py skripte/l8_tocnost.py skripte/l11_opterecenje.py skripte_vllm/
cat > skripte_vllm/posluzitelj.py <<'PY'
""" + POSLUZITELJ_VLLM.strip("\n") + r"""
PY
cp skripte/mjeri.py skripte_vllm/posluzitelj.py logovi/
FP8=SmolLM3-3B-FP8-Dynamic
BF16="$(cat model_mapa.txt)"
mjeri 06_opterecenje_vllm_FP8 python3 -X utf8 skripte_vllm/l11_opterecenje.py $FP8 logovi/06_server_opterecenje_vllm.txt logovi/opterecenje_vllm_FP8.csv
CSV=logovi/tocnost_zlatni.csv
mjeri 06_zlatni_vllm_FP8 python3 -X utf8 skripte_vllm/l8_tocnost.py $FP8 "SmolLM3-3B-FP8-vLLM" podaci logovi/06_server_zlatni_FP8.txt $CSV --no-rea --port 8095 --ispis 3
mjeri 06_zlatni_vllm_BF16 python3 -X utf8 skripte_vllm/l8_tocnost.py "$BF16" "SmolLM3-3B-BF16-vLLM" podaci logovi/06_server_zlatni_BF16.txt $CSV --no-rea --port 8095 --ispis 3
export VLLM_DODATNO="KNJIGA_KV"
mjeri 06_zlatni_vllm_FP8_kvfp8 python3 -X utf8 skripte_vllm/l8_tocnost.py $FP8 "SmolLM3-3B-FP8-kvFP8-vLLM" podaci logovi/06_server_zlatni_FP8_kvfp8.txt $CSV --no-rea --port 8095 --ispis 3
unset VLLM_DODATNO
{
  echo "### opterećenje, vLLM, FP8"; (column -s, -t < logovi/opterecenje_vllm_FP8.csv || cat logovi/opterecenje_vllm_FP8.csv)
  echo; echo "### zlatni skup"; (column -s, -t < $CSV || cat $CSV)
  echo; echo "### KV cache iz logova poslužitelja"
  for f in logovi/06_server_*.txt; do echo "== $f"; grep -iE "KV cache|kv_cache|#CMD|#MJERI" $f | cut -c1-250 | head -30; done
  echo; echo "### grep iz poglavlja 18 na logove poslužitelja"
  for f in logovi/06_server_*.txt; do echo "== $f"; KNJIGA_GREP $f | sort | uniq -c | sort -rn | cut -c1-250 | head -25; done
} 2>&1 | tee logovi/06_sazetak.txt
""")),
md("""
## 7. Ista dva testa kroz `llama-server` na istoj kartici (samo ako je prošao g5)

Poglavlje 18 kaže da je usporedba poštena samo na istoj kartici i s istim zahtjevima. Ako u ovom runtimeu postoji `llama-server` s CUDA-om iz bilježnice g5, SmolLM3 se pretvara u GGUF Q8_0 (8 bitova, najbliže FP8-u) skriptom `convert_hf_to_gguf.py` iz llama.cppa b12110, pa `l11` i `l8` idu doslovno, s izvornim `posluzitelj.py` iz knjige. Inače se ovaj odjeljak preskače.
"""),
code(r"""
%%bash
source /content/g67/okolina.sh
set -uo pipefail
LS=/content/g5/llama.cpp/build/bin/llama-server
if [ ! -x $LS ]; then echo "Nema llama-servera iz g5 u ovom runtimeu: odjeljak 7 preskočen." | tee -a logovi/00_nalazi.txt; exit 0; fi
mkdir -p llama; ln -sf $LS llama/llama-server.exe
$LS --version 2>&1 | tee logovi/07_verzija.txt
BF16="$(cat model_mapa.txt)"
export PYTHONPATH=/content/g5/llama.cpp/gguf-py
mjeri 07_pretvorba_Q8_0 python3 -X utf8 /content/g5/llama.cpp/convert_hf_to_gguf.py "$BF16" --outtype q8_0 --outfile gguf/SmolLM3-3B-Q8_0.gguf
ls -la gguf/ | tee -a logovi/07_verzija.txt
if [ -f gguf/SmolLM3-3B-Q8_0.gguf ]; then
  mjeri 07_opterecenje_llama_Q8_0 python3 -X utf8 skripte/l11_opterecenje.py gguf/SmolLM3-3B-Q8_0.gguf logovi/07_server_opterecenje_llama.txt logovi/opterecenje_llama_Q8_0.csv
  mjeri 07_zlatni_llama_Q8_0 python3 -X utf8 skripte/l8_tocnost.py gguf/SmolLM3-3B-Q8_0.gguf "SmolLM3-3B-Q8_0-llama-server" podaci logovi/07_server_zlatni_Q8_0.txt logovi/tocnost_zlatni.csv --no-rea --port 8095 --ispis 3
  { echo "### opterećenje, llama-server, Q8_0"; (column -s, -t < logovi/opterecenje_llama_Q8_0.csv || cat logovi/opterecenje_llama_Q8_0.csv)
    echo; echo "### zlatni skup (svi)"; (column -s, -t < logovi/tocnost_zlatni.csv || cat logovi/tocnost_zlatni.csv); } 2>&1 | tee logovi/07_sazetak.txt
fi
"""),
md("## 8. Preuzimanje svih logova"),
code(r"""
import os, shutil
os.chdir("/content/g67")
shutil.make_archive("/content/g67_logovi", "zip", "/content/g67/logovi")
print("logovi:", sorted(os.listdir("logovi")))
print(open("logovi/00_nalazi.txt").read() if os.path.exists("logovi/00_nalazi.txt") else "")
from google.colab import files
files.download("/content/g67_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
