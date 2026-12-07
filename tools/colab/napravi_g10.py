# Slaže Colab bilježnicu g10 za CPU (bez grafičke kartice): trust_remote_code (pogl. 10) i Ollama (pogl. 2),
# uz llama-server b12110 na istom stroju za usporedbu.
# Pokretanje: python tools/colab/napravi_g10.py prilozi/vjezbe_gpu/g10_cpu_remote_code_ollama.ipynb
import json, sys

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}

RC_REPO = "LiquidAI/LFM3-1.7B"
RC_REV = "f382538cba9c99c6706a608e91c567c7b530b751"          # kod pročitan 6. 12. 2026.
GEMMA_REPO = "unsloth/gemma-4-E2B-it-GGUF"
GEMMA_REV = "0314792d7f1f7e229411f620751375812bb9faf2"         # isti kao u g9
GEMMA_SHA = "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"
LLAMA_TAR = "llama-b12110-bin-ubuntu-x64.tar.gz"
LLAMA_SHA = "368227edcc229be5f9bed16a2223d79b5e41d0ac2e19bcf5825e82291c060e55"
GH = "https://" + "github" + ".com"

def z(t):
    for k, v in {"RC_REPO": RC_REPO, "RC_REV": RC_REV, "GEMMA_REPO": GEMMA_REPO, "GEMMA_REV": GEMMA_REV,
                 "GEMMA_SHA": GEMMA_SHA, "LLAMA_TAR": LLAMA_TAR, "LLAMA_SHA": LLAMA_SHA, "GH_URL": GH}.items():
        t = t.replace(k, v)
    return t

celije = [
md("""
# Korak 10 (CPU): trust_remote_code i Ollama

Bilježnica uz knjigu *Od vozača do mehaničara*. Ne treba grafičku karticu: **Runtime → Change runtime type → CPU**, zatim **Runtime → Run all**. Traje dvadesetak minuta; na kraju se preuzme `g10_logovi.zip`.

1. **Poglavlje 10, `trust_remote_code=True`.** Model `LiquidAI/LFM3-1.7B` (3,46 GB, licenca LFM Open License v1.0) nosi vlastiti Python (`modeling_lfm3.py`), a Transformers 5.22.1 njegovu arhitekturu ne poznaje. Prolaze se koraci iz knjige: preuzmi samo kod, pročitaj ga, provjeri `auto_map`, prikvači commit, pa tek onda učitaj. Bilježi se i kakvu grešku Transformers javlja bez tog argumenta.
2. **Poglavlje 2, Ollama.** Instalacija službenom skriptom, naredba `ollama run gemma4:e2b` iz knjige, API na portu 11434 s `"think": false` i bez njega, te je li `gemma4:e2b` ista datoteka kao GGUF iz knjige.
3. **Usporedba na istom stroju:** `llama-server` b12110 (službeni paket za Linux) s GGUF-om iz knjige, isto pitanje.

Colab je ovdje i izolacija: tuđi kod iz koraka 1 izvršava se na Googleovu stroju, a ne na tvom računalu. **Ne koristi se nikakav token ni ključ.** LM Studio je program s grafičkim sučeljem i ovdje se ne pokreće.
"""),
md("## 0. Stroj"),
code(r"""
%%bash
mkdir -p /content/g10/logovi
cd /content/g10
{
  echo "### datum (UTC)"; date -u
  echo; echo "### procesor"; lscpu | grep -E "Model name|^CPU\(s\)|Thread"
  echo; echo "### RAM (MB)"; free -m
  echo; echo "### disk"; df -h /content
  echo; echo "### python"; python3 --version
  echo; echo "### kartica"; nvidia-smi -L 2>&1 || echo "nema (očekivano: CPU runtime)"
} 2>&1 | tee logovi/00_stroj.txt
"""),
md("""
## 1. trust_remote_code (poglavlje 10)

### 1a. Transformers iz knjige

Ista inačica kao u `prilozi/okruzenje`: transformers 5.22.1. PyTorch ostaje Colabov.
"""),
code(r"""
%%bash
cd /content/g10
pip install -q "transformers==5.22.1" 2>&1 | tail -3 | tee logovi/01_pip.txt
python3 -c "import transformers, torch, huggingface_hub; print('transformers', transformers.__version__, '| torch', torch.__version__, '| huggingface_hub', huggingface_hub.__version__)" | tee -a logovi/01_pip.txt
"""),
md("""
### 1b. Korak 1 i 2 iz knjige: preuzmi samo kod i pročitaj ga

Preuzimaju se samo `.py`, `.json` i licenca, bez težina. Traže se obrasci iz knjige: mrežni pozivi, `subprocess`, `eval`, `exec`, kodirani nizovi, pisanje datoteka. Zatim `auto_map`: upućuje li na drugi repozitorij (zapis `repo--modul.Klasa`).
"""),
code(z(r"""
import os, re, json, glob, time
os.environ.pop("HF_TOKEN", None); os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
os.chdir("/content/g10")
from huggingface_hub import snapshot_download, HfApi
R, H = "RC_REPO", "RC_REV"
L = open("logovi/02_citanje_koda.txt", "w", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.write(s + "\n")
t = time.time()
kod = snapshot_download(R, revision=H, allow_patterns=["*.py", "*.json", "LICENSE"], token=False, local_dir="lfm3_samo_kod")
p(f"preuzeto bez težina za {time.time()-t:.1f} s:", sorted(os.listdir(kod)))
p("commit na kojem je 'main' danas:", HfApi().model_info(R, token=False).sha, "| prikvačeni:", H)
OBRASCI = {
    "mreža": r"\b(requests|urllib|http\.client|socket|aiohttp|httpx)\b",
    "procesi": r"\b(subprocess|os\.system|os\.popen|Popen|pty)\b",
    "eval/exec": r"\b(eval|exec|compile|__import__)\s*\(",
    "kodirani nizovi": r"\b(base64|b64decode|marshal|pickle\.loads|codecs\.decode)\b|[0-9a-fA-F]{120,}",
    "pisanje datoteka": r"open\([^)]*['\"][wa]b?['\"]|\.write_text\(|\.write_bytes\(|shutil\.(rmtree|move|copy)",
}
for f in sorted(glob.glob(kod + "/*.py")):
    redci = open(f, encoding="utf-8").read().splitlines()
    uvozi = sorted({re.sub(r"\s+", " ", r.strip()) for r in redci if re.match(r"\s*(import|from)\s", r)})
    p(f"\n## {os.path.basename(f)}: {len(redci)} redaka; uvozi: {uvozi}")
    for ime, ob in OBRASCI.items():
        nadeno = [(i + 1, r.strip()[:120]) for i, r in enumerate(redci) if re.search(ob, r)]
        p(f"  {ime}: {len(nadeno)}", nadeno[:5])
cfg = json.load(open(kod + "/config.json"))
p("\nauto_map:", cfg.get("auto_map"))
p("drugi repozitorij u auto_map:", [v for v in (cfg.get("auto_map") or {}).values() if "--" in str(v)] or "nema")
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
p(f"model_type '{cfg.get('model_type')}' poznat ugrađenom Transformersu:", cfg.get("model_type") in CONFIG_MAPPING_NAMES)
L.close()
""")),
md("""
### 1c. Učitavanje: bez argumenta, pa s `trust_remote_code=True` i prikvačenim commitom

Prvo bez argumenta (očekuje se greška), zatim primjer iz knjige s `revision` na pročitani commit. Na kraju kratak odgovor na hrvatskom, samo da se vidi da model radi.
"""),
code(z(r"""
import os, time, gc, resource, json, glob, torch
os.chdir("/content/g10")
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers
R, H = "RC_REPO", "RC_REV"
L = open("logovi/03_ucitavanje.txt", "w", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.write(s + "\n"); L.flush()
p("transformers", transformers.__version__, "| torch", torch.__version__, "| dretvi", torch.get_num_threads())
# Bez argumenta, u zasebnom procesu bez ulaza s tipkovnice (inače Transformers u bilježnici može pitati y/N).
import subprocess, sys
r = subprocess.run([sys.executable, "-c", "from transformers import AutoModelForCausalLM as A; A.from_pretrained('" + R + "', revision='" + H + "')"],
                   stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
p("BEZ trust_remote_code: izlazni kod", r.returncode, "| zadnji retci:", " / ".join((r.stderr or r.stdout).strip().splitlines()[-3:])[:700])
t = time.time()
model = AutoModelForCausalLM.from_pretrained(R, trust_remote_code=True, revision=H)
p(f"S trust_remote_code: učitano za {time.time()-t:.1f} s (uključuje preuzimanje težina)")
p("klasa:", type(model).__module__, type(model).__name__, "| dtype:", model.dtype,
  "| parametara:", sum(x.numel() for x in model.parameters()))
p("vrh RSS (MB):", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
try:
    from transformers.utils import HF_MODULES_CACHE
except ImportError:
    from transformers.dynamic_module_utils import HF_MODULES_CACHE
p("kamo je kod kopiran (HF_MODULES_CACHE):", HF_MODULES_CACHE)
for f in sorted(glob.glob(HF_MODULES_CACHE + "/transformers_modules/**/*.py", recursive=True))[:10]:
    p("  ", f.replace(HF_MODULES_CACHE, "…"))
tok = AutoTokenizer.from_pretrained(R, revision=H, trust_remote_code=True)
ulaz = tok.apply_chat_template([{"role": "user", "content": "Pozdravi me jednom rečenicom na hrvatskom."}],
                               add_generation_prompt=True, return_tensors="pt", return_dict=True)
t = time.time()
with torch.no_grad():
    izlaz = model.generate(**ulaz, max_new_tokens=40, do_sample=False)
novi = izlaz[0][ulaz["input_ids"].shape[1]:]
p(f"odgovor ({len(novi)} tokena, {time.time()-t:.1f} s, {len(novi)/(time.time()-t):.2f} tok/s):",
  repr(tok.decode(novi, skip_special_tokens=True)))
p("vrh RSS (MB):", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
L.close()
del model; gc.collect()
""")),
md("""
## 2. Ollama (poglavlje 2)

### 2a. Instalacija i pokretanje

Službena skripta s `ollama.com`; spremi se i zabilježi njezin SHA256. Colab nema systemd, pa se `ollama serve` pokreće ručno u pozadini.
"""),
code(r"""
%%bash
cd /content/g10
apt-get -qq install -y zstd pciutils lshw > /dev/null 2>&1 || true
curl -fsSL https://ollama.com/install.sh -o install_ollama.sh
sha256sum install_ollama.sh | tee logovi/04_instalacija.txt
sh install_ollama.sh >> logovi/04_instalacija.txt 2>&1; echo "izlazni kod instalacije: $?" | tee -a logovi/04_instalacija.txt
tail -5 logovi/04_instalacija.txt
ollama --version 2>&1 | tee -a logovi/04_instalacija.txt
nohup ollama serve > logovi/05_ollama_serve.txt 2>&1 &
for i in $(seq 1 60); do curl -s http://127.0.0.1:11434/api/version && break; sleep 1; done | tee -a logovi/04_instalacija.txt
"""),
md("""
### 2b. Model `gemma4:e2b`: preuzimanje i što je unutra
"""),
code(r"""
%%bash
cd /content/g10
{ echo "### ollama pull gemma4:e2b"; time ollama pull gemma4:e2b 2>&1 | grep -vE "pulling [0-9a-f]+: +[0-9]+%" | tail -25
  echo; echo "### ollama list"; ollama list
  echo; echo "### ollama show gemma4:e2b"; ollama show gemma4:e2b
  echo; echo "### ollama show --modelfile (prvih 15 redaka)"; ollama show --modelfile gemma4:e2b | head -15
  echo; echo "### manifest"; find /root /usr/share/ollama -path "*manifests/registry.ollama.ai/library/gemma4/e2b" 2>/dev/null | head -1 | xargs cat
  echo; echo "### blobovi"; ls -la $(find /root /usr/share/ollama -type d -name blobs -path "*ollama*" 2>/dev/null | head -1)
} 2>&1 | tee logovi/06_model.txt
"""),
md("""
### 2c. Naredba iz knjige i API

`ollama run gemma4:e2b` iz knjige je razgovor u terminalu; ovdje se pitanje daje kao argument, uz `--verbose` za brzinu. Zatim Ollamin API (`/api/chat`) s `"think": false` i bez tog polja, po tri puta, te OpenAI-kompatibilni API na `/v1`.
"""),
code(r"""
%%bash
cd /content/g10
{ echo '### ollama run gemma4:e2b "Pozdravi me jednom rečenicom na hrvatskom." --verbose'
  ollama run gemma4:e2b "Pozdravi me jednom rečenicom na hrvatskom." --verbose; echo "izlazni kod: $?"
} 2>&1 | tee logovi/07_ollama_run.txt
"""),
code(r"""
import json, time, urllib.request, os
os.chdir("/content/g10")
L = open("logovi/08_ollama_api.txt", "w", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.write(s + "\n"); L.flush()
def post(put, tijelo):
    r = urllib.request.Request("http://127.0.0.1:11434" + put, json.dumps(tijelo).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as o: return o.status, json.loads(o.read()), time.time() - t
    except urllib.error.HTTPError as e: return e.code, e.read().decode()[:400], time.time() - t
PIT = [{"role": "user", "content": "Pozdravi me jednom rečenicom na hrvatskom."}]
rez = []
for nacin in ("think false", "bez polja think"):
    for i in range(3):
        tijelo = {"model": "gemma4:e2b", "messages": PIT, "stream": False, "options": {"temperature": 0, "seed": 1, "num_predict": 256}}
        if nacin == "think false": tijelo["think"] = False
        k, o, s = post("/api/chat", tijelo)
        if k != 200: p(nacin, i, "HTTP", k, o); continue
        m = o["message"]; ev = o.get("eval_count", 0) / max(o.get("eval_duration", 1), 1) * 1e9
        pe = o.get("prompt_eval_count", 0) / max(o.get("prompt_eval_duration", 1), 1) * 1e9
        r_ = {"nacin": nacin, "i": i, "s": round(s, 1), "tokena": o.get("eval_count"), "gen_tok_s": round(ev, 2),
              "prompt_tok_s": round(pe, 1), "load_s": round(o.get("load_duration", 0) / 1e9, 2),
              "razmisljanje_znakova": len(m.get("thinking") or ""), "odgovor": (m.get("content") or "")[:150]}
        rez.append(r_); p(json.dumps(r_, ensure_ascii=False))
k, o, s = post("/v1/chat/completions", {"model": "gemma4:e2b", "messages": PIT, "temperature": 0, "seed": 1, "max_tokens": 256})
p("\n/v1/chat/completions: HTTP", k, f"{s:.1f} s |", json.dumps(o, ensure_ascii=False)[:700] if k == 200 else o)
json.dump(rez, open("logovi/08_ollama_api.json", "w"), ensure_ascii=False, indent=1)
L.close()
"""),
md(z("""
## 3. llama-server b12110 na istom stroju

Službeni paket za Linux (`LLAMA_TAR`, SHA256 se provjerava; ako ne odgovara, ćelija staje) i GGUF iz knjige s prikvačenog commita. Ollama se prije toga gasi da ne dijele procesor. Isto pitanje tri puta, uz `--reasoning off`.
""")),
code(z(r"""
%%bash
cd /content/g10
pkill -f "[o]llama" ; sleep 3
curl -fsSL -o LLAMA_TAR GH_URL/ggml-org/llama.cpp/releases/download/b12110/LLAMA_TAR
set -o pipefail   # bez ovoga tee sakrije grešku iz sha256sum
echo "LLAMA_SHA  LLAMA_TAR" | sha256sum -c - | tee logovi/09_llama.txt || { echo "SHA256 paketa ne odgovara, prekidam" | tee -a logovi/09_llama.txt; exit 1; }
mkdir -p llama && tar -xzf LLAMA_TAR -C llama
SERVER=$(find llama -name llama-server -type f | head -1); echo "$SERVER" > server_put.txt
"$SERVER" --version 2>&1 | tee -a logovi/09_llama.txt
python3 - <<'PY' 2>&1 | tee -a logovi/09_llama.txt
import time
from huggingface_hub import hf_hub_download
t = time.time()
put = hf_hub_download("GEMMA_REPO", "gemma-4-E2B-it-Q4_K_M.gguf", revision="GEMMA_REV", token=False, local_dir="gemma")
print(f"GGUF preuzet za {time.time()-t:.0f} s:", put)
PY
echo "GEMMA_SHA  gemma/gemma-4-E2B-it-Q4_K_M.gguf" | sha256sum -c - | tee -a logovi/09_llama.txt || { echo "SHA256 GGUF-a ne odgovara, prekidam" | tee -a logovi/09_llama.txt; exit 1; }
echo "### je li Ollamin blob ista datoteka kao GGUF iz knjige (isti SHA256 = isto ime bloba)?" | tee -a logovi/09_llama.txt
B=$(find /root /usr/share/ollama -type d -name blobs -path "*ollama*" 2>/dev/null | head -1)
ls -la "$B" | tee -a logovi/09_llama.txt
if [ -e "$B/sha256-GEMMA_SHA" ]; then echo "DA: blob sha256-GEMMA_SHA postoji" ; else echo "NE: u Ollami nema bloba sha256-GEMMA_SHA"; fi | tee -a logovi/09_llama.txt
"""))
,
code(r"""
import json, time, subprocess, urllib.request, os
os.chdir("/content/g10")
SERVER = open("server_put.txt").read().strip()
L = open("logovi/10_llama_server.txt", "w", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.write(s + "\n"); L.flush()
arg = [SERVER, "-m", "gemma/gemma-4-E2B-it-Q4_K_M.gguf", "--port", "8090", "--reasoning", "off"]
p("naredba:", " ".join(arg))
f = open("logovi/10_llama_server_log.txt", "w")
pr = subprocess.Popen(arg, stdout=f, stderr=subprocess.STDOUT)
t = time.time()
while time.time() - t < 300:
    try:
        urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=2); break
    except Exception: time.sleep(1)
p(f"spreman za {time.time()-t:.1f} s")
PIT = [{"role": "user", "content": "Pozdravi me jednom rečenicom na hrvatskom."}]
rez = []
for i in range(3):
    r = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",
        json.dumps({"messages": PIT, "temperature": 0, "seed": 1, "max_tokens": 256}).encode(), {"Content-Type": "application/json"})
    t = time.time(); o = json.loads(urllib.request.urlopen(r, timeout=900).read()); s = time.time() - t
    tm = o.get("timings", {})
    r_ = {"i": i, "s": round(s, 1), "tokena": tm.get("predicted_n"), "gen_tok_s": round(tm.get("predicted_per_second", 0), 2),
          "prompt_tok_s": round(tm.get("prompt_per_second", 0), 1), "odgovor": o["choices"][0]["message"].get("content", "")[:150]}
    rez.append(r_); p(json.dumps(r_, ensure_ascii=False))
pr.terminate(); pr.wait(timeout=30); f.close()
json.dump(rez, open("logovi/10_llama_server.json", "w"), ensure_ascii=False, indent=1)
L.close()
"""),
md("## 4. Sažetak i preuzimanje logova"),
code(r"""
import json, os, shutil
os.chdir("/content/g10")
for ime in ("03_ucitavanje.txt", "09_llama.txt"):
    if os.path.exists("logovi/" + ime): print(f"===== {ime}\n" + open("logovi/" + ime, encoding="utf-8").read())
for ime, kljuc in (("08_ollama_api.json", "nacin"), ("10_llama_server.json", None)):
    if os.path.exists("logovi/" + ime):
        r = json.load(open("logovi/" + ime))
        print(f"===== {ime}")
        for x in r: print(" ", x.get(kljuc, "llama-server"), "|", x["gen_tok_s"], "tok/s |", x["tokena"], "tokena |", x.get("razmisljanje_znakova", "-"), "| ", x["odgovor"][:70])
shutil.make_archive("/content/g10_logovi", "zip", "/content/g10/logovi")
from google.colab import files
files.download("/content/g10_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
