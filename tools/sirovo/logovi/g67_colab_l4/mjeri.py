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
