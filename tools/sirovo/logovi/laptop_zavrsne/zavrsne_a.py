# Provjere s laptopa: --api-key (pogl. 2, dodatak B), --grammar-file i -jf (pogl. 13).
# Pokretanje: py -I zavrsne_a.py  (radna mapa D:/llm-vjezbe, logovi u logovi/zavrsne)
import json, os, subprocess, sys, time, urllib.request, urllib.error, platform, datetime

RAD = "D:/llm-vjezbe"
LOG = os.path.join(RAD, "logovi", "zavrsne")
os.makedirs(LOG, exist_ok=True)
SERVER = os.path.join(RAD, "llama", "llama-server.exe")
MODEL = "models/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf"
ZLATNI = "G:/My Drive/Code/llm-prirucnik/prilozi/podaci/zlatni.jsonl"
SUSTAV = open(os.path.join(RAD, "podaci", "sustav.txt"), encoding="utf-8").read().strip()
SHEMA = json.load(open(os.path.join(RAD, "podaci", "shema.json"), encoding="utf-8"))
URL = "http://127.0.0.1:8080"

out = open(os.path.join(LOG, "a_rezultati.txt"), "w", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.write(s + "\n"); out.flush()

def zahtjev(put, tijelo=None, kljuc=None, metoda=None):
    pod = None if tijelo is None else json.dumps(tijelo, ensure_ascii=False).encode("utf-8")
    r = urllib.request.Request(URL + put, data=pod, method=metoda or ("POST" if pod else "GET"))
    if pod: r.add_header("Content-Type", "application/json")
    if kljuc: r.add_header("Authorization", "Bearer " + kljuc)
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=600) as o:
            return o.status, o.read().decode("utf-8"), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), time.time() - t

def pokreni(ime, argumenti):
    p("\n=====", ime, "=====")
    p("naredba: ./llama/llama-server " + " ".join(argumenti))
    f = open(os.path.join(LOG, f"a_{ime}_server.txt"), "w", encoding="utf-8")
    pr = subprocess.Popen([SERVER] + argumenti, cwd=RAD, stdout=f, stderr=subprocess.STDOUT)
    t = time.time()
    while time.time() - t < 180:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as o:
                if o.status == 200: break
        except urllib.error.HTTPError as e:
            if e.code == 401: break
        except Exception:
            pass
        time.sleep(0.5)
    p(f"spreman za {time.time()-t:.1f} s")
    return pr, f

def ugasi(pr, f):
    pr.terminate(); pr.wait(timeout=30); f.close()

p("datum:", datetime.datetime.now().isoformat(timespec="seconds"), "|", platform.platform(), "|", platform.processor())
zlatni = [json.loads(l) for l in open(ZLATNI, encoding="utf-8")]

# --- A1: --api-key ---
KLJUC = "proba-kljuc-123"
pr, f = pokreni("apikey", ["-m", MODEL, "-c", "4096", "-t", "4", "--port", "8080",
                           "--host", "127.0.0.1", "--reasoning", "off", "--api-key", KLJUC])
poruka = {"model": "gemma", "seed": 1, "max_tokens": 16,
          "messages": [{"role": "user", "content": "Reci dobar dan."}]}
for opis, put, tijelo, kljuc in [
    ("GET /health bez ključa", "/health", None, None),
    ("GET /v1/models bez ključa", "/v1/models", None, None),
    ("POST /v1/chat/completions bez ključa", "/v1/chat/completions", poruka, None),
    ("POST /v1/chat/completions s krivim ključem", "/v1/chat/completions", poruka, "krivi"),
    ("POST /v1/chat/completions s pravim ključem", "/v1/chat/completions", poruka, KLJUC),
    ("GET / (sučelje) bez ključa", "/", None, None),
]:
    k, tekst, _ = zahtjev(put, tijelo, kljuc)
    p(f"{opis}: HTTP {k} | {tekst[:160]!r}")
ugasi(pr, f)

# --- A2: --grammar-file ---
open(os.path.join(RAD, "hitnost.gbnf"), "w", encoding="utf-8").write(
    'root ::= "hitnost: " ("niska" | "srednja" | "visoka")\n')
pr, f = pokreni("gramatika", ["-m", MODEL, "--port", "8080", "--grammar-file", "hitnost.gbnf"])
for z in zlatni[:5]:
    tijelo = {"messages": [{"role": "user", "content": "Kolika je hitnost ovog zapisnika?\n" + z["tekst"]}],
              "max_tokens": 30, "temperature": 0, "seed": 1}
    k, tekst, t = zahtjev("/v1/chat/completions", tijelo)
    try:
        m = json.loads(tekst)["choices"][0]["message"]
        sad = m.get("content"); raz = m.get("reasoning_content")
    except Exception:
        sad, raz = tekst[:200], None
    p(f"id {z['id']}: HTTP {k}, {t:.1f} s, content={sad!r}, reasoning={'da' if raz else 'ne'}, očekivano={z['ocekivano']['hitnost']}")
ugasi(pr, f)

# --- A3: -jf podaci/shema.json ---
pr, f = pokreni("shema", ["-m", MODEL, "--port", "8080", "-jf", "podaci/shema.json"])
valjani = 0; tocni = 0; N = 10
for z in zlatni[:N]:
    tijelo = {"messages": [{"role": "system", "content": SUSTAV}, {"role": "user", "content": z["tekst"]}],
              "max_tokens": 90, "temperature": 0, "seed": 1}
    k, tekst, t = zahtjev("/v1/chat/completions", tijelo)
    sad = None
    try:
        sad = json.loads(tekst)["choices"][0]["message"].get("content")
        o = json.loads(sad)
        ok = (set(o) == set(SHEMA["required"]) and
              all(o[pk] in SHEMA["properties"][pk]["enum"] for pk in o))
    except Exception as e:
        o, ok = None, False
    valjani += ok
    tocni += (o == z["ocekivano"])
    p(f"id {z['id']}: HTTP {k}, {t:.1f} s, prema shemi={'da' if ok else 'NE'}, izlaz={sad!r}")
p(f"prema shemi {valjani}/{N}, cijeli zapisnik točan {tocni}/{N}")
ugasi(pr, f)
out.close()
