# Slaže Colab bilježnicu za GPU korak 2 (pogl. 15 i 16: QLoRA kroz PEFT).
# Pokretanje: python tools/colab/napravi_g2.py prilozi/vjezbe_gpu/g2_qlora_peft.ipynb
import json, sys

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}

PODACI_COMMIT = "44b04e1abeeb78d7ce804ed85027b0680dd7b0d1"

celije = [
md("""
# GPU korak 2: QLoRA kroz PEFT

Bilježnica uz knjigu *Od vozača do mehaničara*, poglavlja 15 („LoRA i QLoRA”) i 16 („Trening u praksi”). Provjerava tri stvari koje na laptopu nisu mogle biti pokrenute:

1. kod `BitsAndBytesConfig` iz poglavlja 15 i tvrdnju da je argument `load_in_4bit` uklonjen iz `from_pretrained`;
2. koliko memorije kartice stvarno zauzima baza od 8 milijardi parametara u NF4 (tablica „Što staje na 8–12 GB”: baza oko 4 GB, ukupno bez aktivacija oko 4,5 GB);
3. probno pokretanje od 20 koraka iz poglavlja 16: pada li gubitak, koliko traje korak i koliki je vršni VRAM, s gradient checkpointingom i bez njega.

Model je **Qwen3-8B** (Apache 2.0, 8,2 milijarde parametara, istih sedam projekcija kao Llama). Podaci su Kvakinih 240 **sintetičkih** zapisnika iz repozitorija knjige. Postavke su polazište iz poglavlja 15: `r=16`, `α=32`, dropout 0,05, svih sedam projekcija, batch 2 uz akumulaciju 4, stopa učenja `2e-4`, AdamW.

**Pokretanje**

1. Runtime → Change runtime type → **L4 GPU** → Save. L4 izvorno podržava BF16, koji koristi kod iz knjige. Ako L4 nije slobodna, uzmi **T4**: memorija je dovoljna, a bilježnica zabilježi kako se T4 ponaša s BF16.
2. Runtime → **Run all**.
3. Na kraju preglednik preuzme `g2_logovi.zip`. Tu datoteku pošalji natrag.

Ovdje nema gradnje llama.cppa. Najdulje traje preuzimanje modela (16 GB) i trening; ukupno otprilike 20 do 40 minuta. Ako neka ćelija stane s greškom, pokreni samo zadnju ćeliju: ona spakira i preuzme logove koji postoje.

**Što se ne koristi:** nikakav token ni ključ (Hugging Face se poziva bez tokena), nikakvi osobni podaci.
"""),
md("## 1. Stroj i okruženje"),
code(r"""
%%bash
set -euo pipefail
mkdir -p /content/g2/logovi /content/g2/models /content/g2/podaci
cd /content/g2
if ! nvidia-smi > /dev/null 2>&1; then
  echo "NEMA GPU-a. Runtime → Change runtime type → L4 GPU, pa ponovno Run all."; exit 1
fi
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
  echo; echo "### paketi prije instalacije"; pip list 2>/dev/null | grep -iE "^(torch|transformers|peft|accelerate|bitsandbytes|huggingface.hub|safetensors) " || true
} > $L 2>&1
cat $L
"""),
md("""
## 2. Paketi

`transformers`, `peft` i `accelerate` iste su inačice kao na laptopu (`prilozi/okruzenje/verzije.json`). `bitsandbytes` na laptopu nije korišten, pa se uzima trenutačna inačica i zapisuje. PyTorch ostaje onaj koji Colab već ima, jer je izgrađen za CUDA ovog stroja.
"""),
code(r"""
%%bash
set -euo pipefail
cd /content/g2
pip install -q "transformers==5.22.1" "peft==0.21.2" "accelerate==1.15.0" bitsandbytes > logovi/01_pip.txt 2>&1 \
  || { tail -30 logovi/01_pip.txt; exit 1; }
python3 - <<'PY' | tee logovi/01_inacice.txt
import torch, transformers, peft, accelerate, bitsandbytes, huggingface_hub, safetensors
print("torch", torch.__version__, "CUDA", torch.version.cuda)
for m in (transformers, peft, accelerate, bitsandbytes, huggingface_hub, safetensors):
    print(m.__name__, m.__version__)
print("kartica", torch.cuda.get_device_name(0), "compute capability", torch.cuda.get_device_capability(0))
print("bf16 izvorno (bez emulacije):", torch.cuda.is_bf16_supported(including_emulation=False))
print("bf16 uz emulaciju:", torch.cuda.is_bf16_supported(including_emulation=True))
PY
"""),
md("## 3. Pomoćne funkcije i podaci"),
code(r"""
import os, json, time, hashlib, threading, subprocess, urllib.request, logging, warnings, gc
os.environ.pop("HF_TOKEN", None)  # bez tokena, i ako je u Colabu spremljen
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
import torch
os.chdir("/content/g2")
LOG = "logovi"
SAZETAK = {}

def zapisi(ime, tekst):
    print(tekst)
    with open(os.path.join(LOG, ime), "a", encoding="utf-8") as f:
        f.write(tekst + "\n")

def smi_mib():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip()
    return int(o.splitlines()[0])

def vram(oznaka):
    torch.cuda.synchronize()
    d = {"oznaka": oznaka,
         "allocated_MiB": round(torch.cuda.memory_allocated() / 2**20, 1),
         "max_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
         "reserved_MiB": round(torch.cuda.memory_reserved() / 2**20, 1),
         "max_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
         "nvidia_smi_MiB": smi_mib()}
    return d

class Uzorkovac:
    # Svakih pola sekunde čita nvidia-smi i pamti najveću vrijednost (uključuje i CUDA kontekst).
    def __init__(self):
        self.najvise = 0; self.radi = True
        self.t = threading.Thread(target=self.petlja, daemon=True); self.t.start()
    def petlja(self):
        while self.radi:
            try: self.najvise = max(self.najvise, smi_mib())
            except Exception: pass
            time.sleep(0.5)
    def stani(self):
        self.radi = False; self.t.join(); return self.najvise

class Hvataj(logging.Handler):
    # Skuplja upozorenja iz loggera transformersa, da se vidi i ono što nije iznimka.
    def __init__(self): super().__init__(logging.WARNING); self.poruke = []
    def emit(self, z): self.poruke.append(f"{z.levelname} {z.name}: {z.getMessage()}")

URL = "https://raw.githubusercontent.com/dodozg/od-vozaca-do-mehanicara/PODACI_COMMIT/prilozi/podaci/"
SHA = {"train.jsonl": "e6f0bc7e38f959e4e2e0374e91a0e8cf3ef92ae2a8daacbfc19c4847a17d7114",
       "val.jsonl": "8a1280eb0f43d6075553acf11dcc1cc425e2c91c47cc369d2ddca67147486483"}
for ime, ocek in SHA.items():
    put = os.path.join("podaci", ime)
    urllib.request.urlretrieve(URL + ime, put)
    h = hashlib.sha256(open(put, "rb").read()).hexdigest()
    zapisi("02_podaci.txt", f"{ime} sha256 {h} odgovara: {h == ocek}")
    assert h == ocek, "podaci nisu isti kao u knjizi"
""".replace("PODACI_COMMIT", PODACI_COMMIT)),
md("""
## 4. `load_in_4bit` i kod iz knjige, na malom modelu

Poglavlje 15 kaže da se u Transformersu v5 postavke predaju kroz `quantization_config`, jer je argument `load_in_4bit` uklonjen iz `from_pretrained`. Ovdje se oboje proba na SmolLM2-135M (ista revizija kao u knjizi), da provjera traje sekunde, a ne minute.
"""),
code(r"""
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
SMOL, SMOL_REV = "HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"

def broj_4bit(m):
    return sum(1 for x in m.modules() if type(x).__name__ == "Linear4bit")

# a) stari način: load_in_4bit izravno u from_pretrained
h = Hvataj(); logging.getLogger("transformers").addHandler(h)
with warnings.catch_warnings(record=True) as upoz:
    warnings.simplefilter("always")
    try:
        m = AutoModelForCausalLM.from_pretrained(SMOL, revision=SMOL_REV, load_in_4bit=True, device_map={"": 0}, token=False)
        zapisi("03_load_in_4bit.txt", f"a) load_in_4bit=True u from_pretrained: UČITANO, Linear4bit modula: {broj_4bit(m)}")
        del m
    except Exception as e:
        zapisi("03_load_in_4bit.txt", f"a) load_in_4bit=True u from_pretrained: {type(e).__name__}: {e}")
logging.getLogger("transformers").removeHandler(h)
# Samo upozorenja iz alata za trening; ostala (npr. Colabova vlastita) nisu dio provjere.
NASA = ("transformers", "bitsandbytes", "peft", "accelerate", "huggingface_hub")
for p in h.poruke + [f"{w.category.__name__}: {w.message}" for w in upoz if any(n in (w.filename or "") for n in NASA)]:
    zapisi("03_load_in_4bit.txt", "   upozorenje: " + str(p)[:400])

# b) kod iz knjige, doslovno (poglavlje 15)
kv4 = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype="bfloat16",
)
try:
    m = AutoModelForCausalLM.from_pretrained(SMOL, revision=SMOL_REV, quantization_config=kv4, device_map={"": 0}, token=False)
    zapisi("03_load_in_4bit.txt", f"b) quantization_config=kv4 (kod iz knjige): UČITANO, Linear4bit modula: {broj_4bit(m)}")
    del m
except Exception as e:
    zapisi("03_load_in_4bit.txt", f"b) quantization_config=kv4 (kod iz knjige): {type(e).__name__}: {e}")
gc.collect(); torch.cuda.empty_cache()
"""),
md("## 5. Preuzimanje Qwen3-8B (prikvačena revizija, bez tokena)"),
code(r"""
from huggingface_hub import snapshot_download
REPO, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
t = time.time()
MAPA = snapshot_download(REPO, revision=REV, local_dir="/content/g2/models/Qwen3-8B", token=False,
                         allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
vel = sum(os.path.getsize(os.path.join(MAPA, f)) for f in os.listdir(MAPA) if f.endswith(".safetensors"))
zapisi("04_model.txt", f"repo {REPO}\nrevizija {REV}\nsafetensors ukupno {vel} B\npreuzimanje {time.time() - t:.0f} s")
cfg = json.load(open(os.path.join(MAPA, "config.json")))
zapisi("04_model.txt", "config: " + json.dumps({k: cfg.get(k) for k in ("architectures", "num_hidden_layers", "hidden_size",
       "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings")}))
"""),
md("""
## 6. Učitavanje u NF4 kodom iz knjige

Isti `kv4` kao u ćeliji 4. Bilježi se memorija kartice i od čega se sastoji: koliko je težina u 4 bita (`Linear4bit`), a koliko ih ostaje u većoj preciznosti (embedding, izlazni sloj, normalizacije).
"""),
code(r"""
gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
SAZETAK["prazno"] = vram("prije ucitavanja")
t = time.time()
model = AutoModelForCausalLM.from_pretrained(MAPA, quantization_config=kv4, device_map={"": 0})
SAZETAK["ucitavanje_s"] = round(time.time() - t)
SAZETAK["nakon_ucitavanja"] = vram("nakon ucitavanja u NF4")
SAZETAK["get_memory_footprint_MiB"] = round(model.get_memory_footprint() / 2**20, 1)

# Sastav: izvorni broj težina u 4-bitnim slojevima i sve ostalo po tipu podataka.
param_4bit = 0; bajtova_4bit = 0; ostalo = {}; najveci = []
for ime, mod in model.named_modules():
    if type(mod).__name__ == "Linear4bit":
        param_4bit += mod.in_features * mod.out_features
for ime, p in model.named_parameters():
    b = p.numel() * p.element_size()
    if type(p).__name__ == "Params4bit":
        bajtova_4bit += b
    else:
        k = str(p.dtype); ostalo.setdefault(k, [0, 0]); ostalo[k][0] += p.numel(); ostalo[k][1] += b
        najveci.append((b, ime, str(p.dtype), tuple(p.shape)))
najveci.sort(reverse=True)
SAZETAK["sastav"] = {"tezina_u_Linear4bit": param_4bit, "Params4bit_spremljeno_MiB": round(bajtova_4bit / 2**20, 1),
                     "ostalo_po_tipu": {k: {"parametara": v[0], "MiB": round(v[1] / 2**20, 1)} for k, v in ostalo.items()},
                     "najveci_ne_4bit": [f"{i} {d} {s} {round(b / 2**20, 1)} MiB" for b, i, d, s in najveci[:6]]}
zapisi("05_ucitavanje.txt", json.dumps({k: SAZETAK[k] for k in ("prazno", "ucitavanje_s", "nakon_ucitavanja",
       "get_memory_footprint_MiB", "sastav")}, ensure_ascii=False, indent=1))
"""),
md("""
## 7. Adapter: `prepare_model_for_kbit_training` i LoRA

`prepare_model_for_kbit_training` je uobičajeni korak u PEFT-u prije QLoRA treninga: uključuje gradient checkpointing i pripremi model za trening. Memorija se bilježi prije i poslije njega, jer on mijenja i tip podataka slojeva koji nisu u 4 bita. Broj parametara adaptera uspoređuje se s formulom iz poglavlja 15, r × (d + k), po svakoj matrici.
"""),
code(r"""
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
CILJEVI = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
R = 16
formula = sum(R * (m.in_features + m.out_features) for i, m in model.named_modules()
              if type(m).__name__ == "Linear4bit" and i.split(".")[-1] in CILJEVI)
# use_reentrant=True je ono što PyTorch ionako bira kad se ništa ne kaže; ovdje se kaže
# izričito samo da ne bi ispisivao isto upozorenje desetke puta po koraku.
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": True})
SAZETAK["nakon_prepare"] = vram("nakon prepare_model_for_kbit_training")
tipovi = {}
for i, p in model.named_parameters():
    if type(p).__name__ != "Params4bit":
        tipovi[str(p.dtype)] = tipovi.get(str(p.dtype), 0) + p.numel() * p.element_size()
SAZETAK["ne_4bit_nakon_prepare_MiB"] = {k: round(v / 2**20, 1) for k, v in tipovi.items()}
model = get_peft_model(model, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.05, target_modules=CILJEVI,
                                         bias="none", task_type="CAUSAL_LM"))
tren = sum(p.numel() for p in model.parameters() if p.requires_grad)
tip_lora = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
SAZETAK["adapter"] = {"r": R, "alpha": 2 * R, "parametara_trenira_se": tren, "formula_r_puta_d_plus_k": formula,
                      "tip_tezina_adaptera": tip_lora}
SAZETAK["nakon_lora"] = vram("nakon get_peft_model")
zapisi("06_lora.txt", json.dumps({k: SAZETAK[k] for k in ("nakon_prepare", "ne_4bit_nakon_prepare_MiB", "adapter",
       "nakon_lora")}, ensure_ascii=False, indent=1))
"""),
md("""
## 8. Podaci u chat predlošku

Gubitak se računa samo na odgovoru, kao u vježbi L9. Razmišljanje Qwena isključeno je (`enable_thinking=False`), pa predložak umeće prazan blok `<think>` prije odgovora. Prvi primjer zapisuje se kao čisti tekst, kako preporučuje poglavlje 15.
"""),
code(r"""
tok = AutoTokenizer.from_pretrained(MAPA)
KRAJ = "<|im_end|>\n"
def kodiraj(poruke):
    prompt = tok.apply_chat_template(poruke[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt, add_special_tokens=False).input_ids
    o = tok(poruke[2]["content"] + KRAJ, add_special_tokens=False).input_ids
    return p + o, [-100] * len(p) + o
ucitaj = lambda ime: [json.loads(l)["messages"] for l in open(os.path.join("podaci", ime), encoding="utf-8")]
TRENING = [kodiraj(m) for m in ucitaj("train.jsonl")]
VAL = [kodiraj(m) for m in ucitaj("val.jsonl")][:20]
duljine = [len(x[0]) for x in TRENING]
SAZETAK["podaci"] = {"primjera": len(TRENING), "val_za_gubitak": len(VAL), "tokena_prosjek": round(sum(duljine) / len(duljine), 1),
                     "tokena_najvise": max(duljine), "tokena_najmanje": min(duljine)}
zapisi("07_podaci.txt", json.dumps(SAZETAK["podaci"], ensure_ascii=False))
zapisi("07_podaci.txt", "prvi primjer kao tekst:\n" + tok.decode(TRENING[0][0]))

def serija(prim):
    d = max(len(x[0]) for x in prim)
    ids = torch.full((len(prim), d), tok.pad_token_id); lab = torch.full((len(prim), d), -100)
    mas = torch.zeros((len(prim), d), dtype=torch.long)
    for i, (x, y) in enumerate(prim):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); mas[i, :len(x)] = 1
    return ids.cuda(), mas.cuda(), lab.cuda()
"""),
md("""
## 9. Probno pokretanje: 20 koraka s gradient checkpointingom

Batch 2, akumulacija 4 (8 primjera po koraku, 160 ukupno), stopa učenja `2e-4` sa zagrijavanjem kroz prva 2 koraka (10 %), AdamW iz PyTorcha (stanje u FP32, kao u tablici iz poglavlja 15), računanje u BF16 kao u `kv4`. Validacijski gubitak na 20 primjera mjeri se prije i poslije.
"""),
code(r"""
import random, csv
random.seed(42); torch.manual_seed(42)
DT = torch.bfloat16

@torch.no_grad()
def val_gubitak():
    model.eval(); u = 0.0; n = 0
    for i in range(0, len(VAL), 2):
        ids, mas, lab = serija(VAL[i:i + 2])
        with torch.autocast("cuda", dtype=DT):
            u += model(input_ids=ids, attention_mask=mas, labels=lab).loss.item(); n += 1
    return u / n

def treniraj(koraka, oznaka, batch=2, akum=4, lr=2e-4, zagrij=2):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / zagrij) * max(0.0, 1 - k / koraka))
    red = list(range(len(TRENING))); random.shuffle(red); poz = 0
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    uz = Uzorkovac(); redci = []; t0 = time.time()
    for k in range(1, koraka + 1):
        model.train(); tk = time.time(); zbroj = 0.0
        for _ in range(akum):
            if poz + batch > len(red): random.shuffle(red); poz = 0
            ids, mas, lab = serija([TRENING[j] for j in red[poz:poz + batch]]); poz += batch
            with torch.autocast("cuda", dtype=DT):
                l = model(input_ids=ids, attention_mask=mas, labels=lab).loss / akum
            l.backward(); zbroj += l.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        r = {"korak": k, "gubitak": round(zbroj, 4), "sekunde": round(time.time() - tk, 2),
             "max_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
        redci.append(r); zapisi(f"08_{oznaka}.txt", json.dumps(r))
    vrsno = vram(f"vrsno, {oznaka}"); vrsno["nvidia_smi_vrsno_uzorkovano_MiB"] = uz.stani()
    vrsno["trajanje_s"] = round(time.time() - t0, 1); vrsno["s_po_koraku_prosjek"] = round(vrsno["trajanje_s"] / koraka, 2)
    with open(f"logovi/08_{oznaka}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(redci[0])); w.writeheader(); w.writerows(redci)
    del opt; gc.collect(); torch.cuda.empty_cache()
    return vrsno, redci

SAZETAK["val_prije"] = round(val_gubitak(), 4)
zapisi("08_s_gc.txt", f"val gubitak prije: {SAZETAK['val_prije']}")
SAZETAK["trening_s_gc"], redci = treniraj(20, "s_gc")
SAZETAK["val_poslije"] = round(val_gubitak(), 4)
SAZETAK["gubitak_prvi_zadnji"] = [redci[0]["gubitak"], redci[-1]["gubitak"]]
zapisi("08_s_gc.txt", f"val gubitak poslije: {SAZETAK['val_poslije']}\nvršno: {json.dumps(SAZETAK['trening_s_gc'])}")
"""),
md("""
## 10. Isto bez gradient checkpointinga (3 koraka)

Samo za memoriju: koliko aktivacije zauzimaju kad se ne računaju ponovno. Ako kartici ponestane memorije, to se zapisuje kao nalaz.
"""),
code(r"""
try:
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    SAZETAK["trening_bez_gc"], _ = treniraj(3, "bez_gc")
except torch.OutOfMemoryError as e:
    SAZETAK["trening_bez_gc"] = {"OOM": str(e)[:300]}
    gc.collect(); torch.cuda.empty_cache()
zapisi("09_bez_gc.txt", json.dumps(SAZETAK["trening_bez_gc"], ensure_ascii=False))
"""),
md("## 11. Adapter na disku"),
code(r"""
from safetensors import safe_open
model.save_pretrained("adapter")
datoteka = "adapter/adapter_model.safetensors"
with safe_open(datoteka, "pt") as f:
    kljucevi = list(f.keys()); tipovi = sorted({str(f.get_slice(k).get_dtype()) for k in kljucevi})
    elemenata = sum(f.get_tensor(k).numel() for k in kljucevi)
SAZETAK["adapter_datoteka"] = {"bajtova": os.path.getsize(datoteka), "tenzora": len(kljucevi), "elemenata": elemenata, "tipovi": tipovi}
zapisi("10_adapter.txt", json.dumps(SAZETAK["adapter_datoteka"]))
zapisi("10_adapter.txt", open("adapter/adapter_config.json").read())
"""),
md("## 12. Sažetak i preuzimanje logova"),
code(r"""
import json, os, shutil
os.chdir("/content/g2")
try:
    json.dump(SAZETAK, open("logovi/11_sazetak.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(SAZETAK, ensure_ascii=False, indent=1)[:4000])
except NameError:
    print("Sažetak nije nastao (ćelija 3 nije pokrenuta); pakiraju se postojeći logovi.")
shutil.make_archive("/content/g2_logovi", "zip", "/content/g2/logovi")
print("\nlogovi:", sorted(os.listdir("logovi")))
from google.colab import files
files.download("/content/g2_logovi.zip")
"""),
]

nb = {"cells": celije, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
print("zapisano", sys.argv[1], len(celije), "ćelija")
