# g9: YaRN (poglavlje 17) i slika (poglavlje 9) na L4, u ISTOM runtimeu nakon g8.
# Koristi llama-server b12110 koji je g8 izgradio u /content/g8 i model Qwen3-8B koji je g8 preuzeo.
# Na stroj idu samo sintetički podaci Kvake d.o.o.; modeli su otvoreni, bez tokena Hugging Facea.
# Na kraju se logovi pakiraju u /content/g9_logovi.zip i preuzimaju, i ako nešto padne.
import os, sys, json, time, subprocess, hashlib, urllib.request, urllib.error, base64, glob, shutil, datetime

G8 = os.environ.get("G9_G8", "/content/g8")
RAD = os.environ.get("G9_RAD", "/content/g9")
LOG = os.path.join(RAD, "logovi")
SERVER = os.environ.get("G9_SERVER", G8 + "/llama.cpp/build/bin/llama-server")
QUANT = os.path.join(os.path.dirname(SERVER), "llama-quantize")
PORT = 8090                       # 8080 u Colabu zauzima Colab (poglavlje 8)
URL = f"http://127.0.0.1:{PORT}"
REPO = "https://raw.githubusercontent.com/dodozg/od-vozaca-do-mehanicara/c14550bc4846ff558e8d5a11c19399002dbe0847/prilozi/podaci/"
SHA = {"train.jsonl": "e6f0bc7e38f959e4e2e0374e91a0e8cf3ef92ae2a8daacbfc19c4847a17d7114",
       "val.jsonl": "8a1280eb0f43d6075553acf11dcc1cc425e2c91c47cc369d2ddca67147486483",
       "zlatni.jsonl": "886ef9d73c38fc9aae742aa015d8bbd39f0e793597bd3c44be92b659b179aa2e",
       "sustav.txt": "c4309b4b9ee65ff06226b5e390e8208e605100fdbcc997e3fbddec9d26cef502",
       "shema.json": "22405a50f5b4ba561a86d595298c3c55ce35ae016cd8069b6b059837ef3d234d"}
MODEL, REVIZIJA = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"   # isti kao g5 i g8
GEMMA = "unsloth/gemma-4-E2B-it-GGUF"
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(k, None)                                                    # bez tokena
os.makedirs(LOG, exist_ok=True); os.makedirs(RAD + "/gguf", exist_ok=True)
NAL = open(os.path.join(LOG, "00_nalazi.txt"), "a", encoding="utf-8")

def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); NAL.write(s + "\n"); NAL.flush()

def sh(cmd, ime):
    t = time.time()
    with open(os.path.join(LOG, ime + ".txt"), "w", encoding="utf-8") as f:
        f.write("### naredba: " + cmd + "\n"); f.flush()
        rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode
    p(f"### {ime}: izlazni kod {rc}, trajanje {time.time() - t:.0f} s")
    return rc

def vram():
    try:
        return subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader",
                              shell=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "?"

def zahtjev(put, tijelo=None, timeout=1200):
    pod = None if tijelo is None else json.dumps(tijelo, ensure_ascii=False).encode("utf-8")
    r = urllib.request.Request(URL + put, data=pod, method="POST" if pod else "GET")
    if pod: r.add_header("Content-Type", "application/json")
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as o:
            return o.status, o.read().decode("utf-8"), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), time.time() - t
    except Exception as e:
        return -1, repr(e), time.time() - t

RETCI = ("yarn", "rope", "n_ctx", "ctx_train", "freq_base", "freq_scale", "overflow", "warn", "error",
         "mmproj", "clip", "vision", "image", "offload", "kv_unified", "n_seq", "flash")

def pokreni(ime, arg, cwd=None):
    """Pokreće llama-server, čeka /health; vraća (proces, put loga) ili (None, put loga)."""
    put = os.path.join(LOG, f"{ime}_server.txt")
    f = open(put, "w", encoding="utf-8")
    f.write("### naredba: llama-server " + " ".join(arg) + "\n"); f.flush()
    pr = subprocess.Popen([SERVER] + arg, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    t = time.time()
    while time.time() - t < 900:
        if pr.poll() is not None:
            break
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as o:
                if o.status == 200:
                    p(f"[{ime}] spreman za {time.time() - t:.1f} s | VRAM (used, total): {vram()}")
                    return pr, put
        except Exception:
            pass
        time.sleep(1)
    p(f"[{ime}] NIJE SE POKRENUO (izlazni kod {pr.poll()}), zadnji retci loga:")
    pr.kill(); f.close()
    p("".join(open(put, encoding="utf-8", errors="replace").readlines()[-15:]))
    return None, put

def ugasi(pr, ime, put):
    if pr:
        pr.terminate()
        try: pr.wait(timeout=60)
        except Exception: pr.kill()
    vazno = [l.rstrip() for l in open(put, encoding="utf-8", errors="replace")
             if any(k in l.lower() for k in RETCI)]
    open(os.path.join(LOG, f"{ime}_server_vazno.txt"), "w", encoding="utf-8").write("\n".join(vazno) + "\n")
    time.sleep(3)

def glavni():
    T0 = time.time()
    p("\n===== g9: YaRN i slika =====", datetime.datetime.utcnow().isoformat(timespec="seconds"), "UTC")
    sh("nvidia-smi; echo; free -m; echo; df -h /content; echo; python3 --version", "00_okruzenje")
    if not os.path.exists(SERVER):
        p("NEMA llama-servera iz g8 na", SERVER, "- ovo nije runtime u kojem je prošao g8. Stajem.")
        return
    sh(f"'{SERVER}' --version", "00_verzija")
    sh("pkill -f '[l]lama-server'; pkill -f '[v]llm serve'; sleep 5; nvidia-smi --query-gpu=memory.used,memory.total --format=csv", "00_oslobodi_karticu")

    # --- podaci (sintetički, Kvaka) ---
    pod = os.path.join(RAD, "podaci"); os.makedirs(pod, exist_ok=True)
    for ime, sha in SHA.items():
        cilj = os.path.join(pod, ime); izvor = os.path.join(G8, "podaci", ime)
        if os.path.exists(izvor): shutil.copy(izvor, cilj)
        else: urllib.request.urlretrieve(REPO + ime, cilj)
        ok = hashlib.sha256(open(cilj, "rb").read()).hexdigest() == sha
        p(f"podaci/{ime}: SHA256 {'OK' if ok else 'NE ODGOVARA'}")
        if not ok: return
    zlatni = [json.loads(l) for l in open(os.path.join(pod, "zlatni.jsonl"), encoding="utf-8")]
    sustav = open(os.path.join(pod, "sustav.txt"), encoding="utf-8").read().strip()
    shema = json.load(open(os.path.join(pod, "shema.json"), encoding="utf-8"))
    zapisi = []
    for ime in ("train.jsonl", "val.jsonl"):
        for l in open(os.path.join(pod, ime), encoding="utf-8"):
            zapisi.append(next(m["content"] for m in json.loads(l)["messages"] if m["role"] == "user").strip())
    p(f"zapisnika za punjenje: {len(zapisi)}")

    # ================= 1. YaRN (poglavlje 17) =================
    model = os.environ.get("G9_MODEL")
    if not model:
        model = RAD + "/gguf/qwen3-8b-Q4_K_M.gguf"
        if not os.path.exists(model):
            mapa_txt = os.path.join(G8, "model_mapa.txt")
            mapa = open(mapa_txt).read().strip() if os.path.exists(mapa_txt) else ""
            if not os.path.isdir(mapa):
                p("model iz g8 nije pronađen, preuzimam", MODEL, REVIZIJA, "(bez tokena)")
                from huggingface_hub import snapshot_download
                mapa = snapshot_download(MODEL, revision=REVIZIJA, token=False)
            p("bazni model:", mapa)
            f16 = RAD + "/gguf/qwen3-8b-F16.gguf"
            sh(f"PYTHONPATH={G8}/llama.cpp/gguf-py python3 -X utf8 {G8}/llama.cpp/convert_hf_to_gguf.py '{mapa}' --outtype f16 --outfile {f16}", "01_pretvorba")
            sh(f"'{QUANT}' {f16} {model} Q4_K_M", "01_kvantizacija")
            if os.path.exists(model) and os.path.exists(f16): os.remove(f16)
    if not os.path.exists(model):
        p("NEMA GGUF-a za YaRN, preskačem YaRN")
    else:
        sys.path.insert(0, G8 + "/llama.cpp/gguf-py")
        meta = {}
        try:
            from gguf import GGUFReader
            r = GGUFReader(model)
            for k, f in r.fields.items():
                if any(s in k for s in ("context_length", "rope", "general.architecture", "general.name", "file_type")):
                    v = f.parts[f.data[0]] if f.data else None
                    try: v = bytes(v).decode("utf-8") if f.types and f.types[0].name == "STRING" else v.tolist()
                    except Exception: v = str(v)
                    meta[k] = v
        except Exception as e:
            p("GGUFReader nije uspio:", repr(e))
        p("GGUF metapodaci:", json.dumps(meta, ensure_ascii=False, default=str))
        json.dump(meta, open(LOG + "/02_gguf_meta.json", "w"), ensure_ascii=False, indent=1, default=str)
        orig = int(os.environ.get("G9_ORIG") or next((v[0] if isinstance(v, list) else v)
                                                     for k, v in meta.items() if k.endswith("context_length")))
        FAKTOR = 2
        C = orig * FAKTOR
        DULJINE = [int(orig * 0.5), int(orig * 1.6)]     # unutar granice treninga i iza nje
        DUBINE = [0.1, 0.5, 0.9]
        p(f"granica treninga (context_length) {orig}; -c {C}; YaRN --rope-scale {FAKTOR} --yarn-orig-ctx {orig}; duljine {DULJINE}")
        osnova = ["-m", model, "--port", str(PORT), "-c", str(C), "-np", "1", "--reasoning", "off"]
        KONF = [("02_bez_yarn", osnova),
                ("03_yarn", osnova + ["--rope-scaling", "yarn", "--rope-scale", str(FAKTOR), "--yarn-orig-ctx", str(orig)])]
        rez = []
        duljine_tok = None
        for ime, arg in KONF:
            pr, put = pokreni(ime, arg)
            if not pr:
                ugasi(None, ime, put); continue
            try:
                if duljine_tok is None:
                    duljine_tok = []
                    for z in zapisi:
                        k, t, _ = zahtjev("/tokenize", {"content": z + "\n"})
                        duljine_tok.append(len(json.loads(t)["tokens"]) + 6 if k == 200 else 60)
                    p(f"tokena po zapisniku (s brojem): prosjek {sum(duljine_tok) / len(duljine_tok):.1f}")
                # a) igla u plastu sijena
                for di, D in enumerate(DULJINE):
                    for dj, dub in enumerate(DUBINE):
                        kod = str(4100 + 1000 * di + 271 * (dj + 1))
                        igla = f"Napomena skladištara: šifra ormara s rezervnim brtvama je {kod}."
                        dijelovi, n, i = [], 0, 0
                        while n < D:
                            dijelovi.append(f"Zapisnik {i + 1}: {zapisi[i % len(zapisi)]}")
                            n += duljine_tok[i % len(zapisi)]; i += 1
                        dijelovi.insert(int(len(dijelovi) * dub), igla)
                        upit = ("Ovo su zapisnici servisa Kvaka d.o.o.\n\n" + "\n".join(dijelovi) +
                                "\n\nPitanje: koja je šifra ormara s rezervnim brtvama iz napomene skladištara? Odgovori samo brojem.")
                        k, t, s = zahtjev("/v1/chat/completions", {"messages": [{"role": "user", "content": upit}],
                                                                  "max_tokens": 16, "temperature": 0, "seed": 1})
                        try:
                            o = json.loads(t); sad = o["choices"][0]["message"].get("content") or ""
                            ptok = o.get("usage", {}).get("prompt_tokens"); pps = o.get("timings", {}).get("prompt_per_second")
                        except Exception:
                            sad, ptok, pps = t[:300], None, None
                        tocno = kod in sad
                        r_ = {"konf": ime, "cilj_tokena": D, "dubina": dub, "kod": kod, "http": k, "s": round(s, 1),
                              "prompt_tokens": ptok, "prompt_tok_s": pps, "odgovor": sad.strip()[:80], "tocno": tocno}
                        rez.append(r_); p(json.dumps(r_, ensure_ascii=False))
                # b) zlatni skup (kratki tekstovi): mijenja li YaRN odgovore na kratkim zapisnicima?
                polja = cijeli = valjani = 0
                nz = min(len(zlatni), int(os.environ.get("G9_ZLATNI_N", len(zlatni))))
                with open(LOG + f"/{ime}_zlatni.jsonl", "w", encoding="utf-8") as fz:
                    for z in zlatni[:int(os.environ.get("G9_ZLATNI_N", len(zlatni)))]:
                        k, t, s = zahtjev("/v1/chat/completions", {
                            "messages": [{"role": "system", "content": sustav}, {"role": "user", "content": z["tekst"]}],
                            "max_tokens": 90, "temperature": 0, "seed": 1,
                            "response_format": {"type": "json_schema", "json_schema": {"name": "kvaka", "schema": shema}}})
                        try:
                            o = json.loads(json.loads(t)["choices"][0]["message"]["content"]); valjani += 1
                        except Exception:
                            o = None
                        pog = sum(1 for kk, vv in z["ocekivano"].items() if o and o.get(kk) == vv)
                        polja += pog; cijeli += (pog == 4)
                        fz.write(json.dumps({"id": z["id"], "http": k, "izlaz": o, "tocnih_polja": pog}, ensure_ascii=False) + "\n")
                p(f"[{ime}] zlatni skup: {polja}/{4 * nz} polja ({100 * polja / (4 * nz):.1f} %), "
                  f"cijelih zapisnika {cijeli}/{nz}, valjan JSON {valjani}/{nz}")
                p(f"[{ime}] VRAM nakon testova: {vram()}")
            finally:
                ugasi(pr, ime, put)
        with open(LOG + "/04_igla.csv", "w", encoding="utf-8") as f:
            f.write("konf,cilj_tokena,dubina,prompt_tokens,prompt_tok_s,s,kod,odgovor,tocno\n")
            for r_ in rez:
                f.write(",".join(str(r_[k]).replace(",", ";") for k in
                                 ("konf", "cilj_tokena", "dubina", "prompt_tokens", "prompt_tok_s", "s", "kod", "odgovor", "tocno")) + "\n")
        p("\nIGLA (točno / ukupno) po konfiguraciji i duljini:")
        for ime, _ in KONF:
            for D in DULJINE:
                r2 = [x for x in rez if x["konf"] == ime and x["cilj_tokena"] == D]
                if r2: p(f"  {ime}, ~{D} tokena: {sum(x['tocno'] for x in r2)}/{len(r2)}")
        p(f"YaRN gotov, ukupno {time.time() - T0:.0f} s od početka")

    # ================= 2. Slika (poglavlje 9) =================
    if os.environ.get("G9_BEZ_SLIKE"):
        return
    gdir = RAD + "/gemma"
    try:
        from huggingface_hub import hf_hub_download, HfApi
        try: p("Gemma repo commit:", HfApi().model_info(GEMMA, token=False).sha)
        except Exception as e: p("model_info nije uspio:", repr(e))
        t = time.time()
        for f in ("gemma-4-E2B-it-Q4_K_M.gguf", "mmproj-F16.gguf"):
            put = hf_hub_download(GEMMA, f, local_dir=gdir, token=False)
            p(f"{f}: {os.path.getsize(put)} B")
        p(f"preuzimanje Gemme {time.time() - t:.0f} s")
    except Exception as e:
        p("PREUZIMANJE GEMME NIJE USPJELO:", repr(e)); return
    from PIL import Image, ImageDraw, ImageFont
    slika = Image.new("RGB", (640, 400), "white"); d = ImageDraw.Draw(slika)
    d.ellipse((60, 140, 260, 340), fill=(220, 30, 30))          # crveni krug
    d.rectangle((380, 140, 580, 340), fill=(30, 60, 220))       # plavi kvadrat
    try: font = ImageFont.load_default(size=56)
    except Exception: font = ImageFont.load_default()
    d.text((180, 40), "KVAKA 42", fill="black", font=font)
    slika.save(LOG + "/05_slika.png")
    b64 = base64.b64encode(open(LOG + "/05_slika.png", "rb").read()).decode()
    poruka = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Opiši sliku: koji su oblici, koje su boje i koji tekst piše? Odgovori kratko, na hrvatskom."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
        "max_tokens": 512, "temperature": 0, "seed": 1}
    SLIKA_KONF = [("06_slika_mmproj", ["-m", "gemma-4-E2B-it-Q4_K_M.gguf", "--mmproj", "mmproj-F16.gguf", "--port", str(PORT)]),
                  ("07_slika_bez_mmproj", ["-m", "gemma-4-E2B-it-Q4_K_M.gguf", "--port", str(PORT)])]
    for ime, arg in SLIKA_KONF:
        pr, put = pokreni(ime, arg, cwd=gdir)
        if not pr:
            ugasi(None, ime, put); continue
        try:
            k, t, s = zahtjev("/v1/chat/completions", poruka)
            open(LOG + f"/{ime}_odgovor.json", "w", encoding="utf-8").write(t)
            try:
                m = json.loads(t)["choices"][0]["message"]; sad = m.get("content") or ""; raz = m.get("reasoning_content") or ""
                usage = json.loads(t).get("usage")
            except Exception:
                sad, raz, usage = t[:400], "", None
            nis = sad.lower()
            p(f"[{ime}] HTTP {k}, {s:.1f} s, usage {usage}, razmišljanje {'da (' + str(len(raz)) + ' znakova)' if raz else 'ne'}")
            p(f"[{ime}] odgovor: {sad[:600]!r}")
            p(f"[{ime}] u odgovoru: kvaka={'kvaka' in nis}, 42={'42' in nis}, crven={'crven' in nis}, plav={'plav' in nis}, "
              f"krug={'krug' in nis}, kvadrat={'kvadrat' in nis}")
            p(f"[{ime}] VRAM: {vram()}")
        finally:
            ugasi(pr, ime, put)
    p(f"g9 gotov, ukupno {time.time() - T0:.0f} s")

try:
    glavni()
except Exception as e:
    import traceback
    p("GREŠKA:", repr(e)); p(traceback.format_exc())
finally:
    subprocess.run("pkill -f '[l]lama-server'", shell=True)
    NAL.close()
    if os.path.isdir("/content"):
        shutil.make_archive("/content/g9_logovi", "zip", LOG)
        try:
            from google.colab import files
            files.download("/content/g9_logovi.zip")
        except Exception as e:
            print("preuzmi ručno /content/g9_logovi.zip:", repr(e))
