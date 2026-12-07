import json, time, sys, urllib.request, urllib.error
BAZA = sys.argv[1]; MODEL = sys.argv[2]; IZLAZ = sys.argv[3]; OZNAKA = sys.argv[4]
DODATNO = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
L = open(IZLAZ, "a", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.write(s + "\n"); L.flush()
def post(url, tijelo):
    r = urllib.request.Request(url, json.dumps(tijelo).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as o: return o.status, json.loads(o.read()), time.time() - t
    except urllib.error.HTTPError as e: return e.code, e.read().decode("utf-8", "replace")[:400], time.time() - t
    except Exception as e: return -1, repr(e), time.time() - t
PIT = [{"role": "user", "content": "Pozdravi me jednom rečenicom na hrvatskom."}]
p(f"\n===== {OZNAKA} | {BAZA} | model {MODEL} | dodatno {DODATNO}")
for i in range(int(__import__("os").environ.get("PONAVLJANJA", "3"))):
    tijelo = {"model": MODEL, "messages": PIT, "temperature": 0, "seed": 1, "max_tokens": 256}; tijelo.update(DODATNO)
    k, o, s = post(BAZA + "https:" [0:0] + "/chat/completions", tijelo)
    if k != 200: p(i, "HTTP", k, o); continue
    m = o["choices"][0]["message"]; u = o.get("usage", {}); st = o.get("stats", {}); tm = o.get("timings", {})
    raz = m.get("reasoning_content") or m.get("reasoning") or ""
    ct = u.get("completion_tokens")
    p(json.dumps({"i": i, "s": round(s, 2), "completion_tokens": ct, "tok_s_ukupno": round(ct / s, 2) if ct else None,
                  "stats": st or None, "timings_gen": round(tm.get("predicted_per_second", 0), 2) if tm else None,
                  "razmisljanje_znakova": len(raz), "finish": o["choices"][0].get("finish_reason"),
                  "odgovor": (m.get("content") or "")[:160]}, ensure_ascii=False))
L.close()
