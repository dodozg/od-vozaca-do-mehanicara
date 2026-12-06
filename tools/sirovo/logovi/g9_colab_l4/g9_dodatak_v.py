# g9 dodatak: samo retci iz llama-servera s -v (freq_scale, n_ctx_train, YaRN), bez ijednog zahtjeva.
# Pokreni NAKON što prva g9 ćelija završi, u istom runtimeu. Traje oko minutu.
import os, json, time, subprocess, urllib.request, shutil
SERVER = "/content/g8/llama.cpp/build/bin/llama-server"
MODEL = "/content/g9/gguf/qwen3-8b-Q4_K_M.gguf"
LOG = "/content/g9/logovi"
meta = json.load(open(LOG + "/02_gguf_meta.json"))
orig = next((v[0] if isinstance(v, list) else v) for k, v in meta.items() if k.endswith("context_length"))
osnova = ["-m", MODEL, "--port", "8090", "-c", str(2 * orig), "-np", "1", "--reasoning", "off", "-v"]
KONF = [("08_bez_yarn_v", osnova),
        ("09_yarn_v", osnova + ["--rope-scaling", "yarn", "--rope-scale", "2", "--yarn-orig-ctx", str(orig)])]
subprocess.run("pkill -f '[l]lama-server'; sleep 3", shell=True)
out = open(LOG + "/08_09_retci_v.txt", "w", encoding="utf-8")
for ime, arg in KONF:
    put = f"{LOG}/{ime}_server.txt"
    f = open(put, "w", encoding="utf-8")
    pr = subprocess.Popen([SERVER] + arg, stdout=f, stderr=subprocess.STDOUT)
    t = time.time()
    while time.time() - t < 300 and pr.poll() is None:
        try:
            urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=2); break
        except Exception:
            time.sleep(1)
    pr.terminate(); pr.wait(timeout=60); f.close(); time.sleep(3)
    retci = [l.rstrip() for l in open(put, encoding="utf-8", errors="replace")
             if any(k in l.lower() for k in ("freq_scale", "freq_base", "n_ctx_train", "n_ctx_orig", "rope_scaling", "yarn", "n_ctx_seq"))]
    s = f"### {ime}: llama-server " + " ".join(arg) + "\n" + "\n".join(retci) + "\n"
    print(s); out.write(s + "\n")
    os.remove(put)          # puni -v log je velik; zadržani su samo bitni retci
out.close()
shutil.make_archive("/content/g9_logovi", "zip", LOG)
from google.colab import files
files.download("/content/g9_logovi.zip")
