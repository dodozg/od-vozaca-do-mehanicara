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
VLLM = "/content/g11/bin/vllm"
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
