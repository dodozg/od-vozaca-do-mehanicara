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

out = open(os.path.join(LOG, "b_rezultati.txt"), "w", encoding="utf-8")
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
    f = open(os.path.join(LOG, f"b_{ime}_server.txt"), "w", encoding="utf-8")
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

p("datum:", datetime.datetime.now().isoformat(timespec="seconds"))
zlatni = [json.loads(l) for l in open(ZLATNI, encoding="utf-8")]
def shema_test(ime, arg, N=5, rf=False):
    pr, f = pokreni(ime, arg)
    valjani = 0
    for z in zlatni[:N]:
        tijelo = {"messages": [{"role": "system", "content": SUSTAV}, {"role": "user", "content": z["tekst"]}],
                  "max_tokens": 90, "temperature": 0, "seed": 1}
        if rf:
            tijelo["response_format"] = {"type": "json_schema", "json_schema": {"name": "zapisnik", "strict": True, "schema": SHEMA}}
        k, tekst, t = zahtjev("/v1/chat/completions", tijelo)
        sad = None
        try:
            sad = json.loads(tekst)["choices"][0]["message"].get("content")
            o = json.loads(sad)
            ok = set(o) == set(SHEMA["required"]) and all(o[pk] in SHEMA["properties"][pk]["enum"] for pk in o)
        except Exception:
            ok = False
        valjani += ok
        p(f"id {z['id']}: HTTP {k}, {t:.1f} s, prema shemi={'da' if ok else 'NE'}, izlaz={(sad if sad is not None else tekst[:150])!r}")
    p(f"{ime}: prema shemi {valjani}/{N}")
    ugasi(pr, f)
G = "models/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf"
Q = "models/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf"
shema_test("gemma_jf_reasoning_off", ["-m", G, "--port", "8080", "-jf", "podaci/shema.json", "--reasoning", "off"])
shema_test("gemma_grammar_file_iz_sheme", ["-m", G, "--port", "8080", "--grammar-file", "shema_iz_loga.gbnf"])
shema_test("gemma_response_format", ["-m", G, "--port", "8080"], rf=True)
shema_test("qwen_jf", ["-m", Q, "--port", "8080", "-jf", "podaci/shema.json", "--reasoning", "off"])
out.close()
