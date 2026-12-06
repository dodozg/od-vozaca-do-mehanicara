#!/bin/bash
# Mergekit passthrough iz poglavlja 17, doslovno (YAML), plus preklopljeni rasponi.
cd /d/llm-vjezbe
# (ranije: LAB = stara privremena mapa; više se ne koristi)
L=logovi/zavrsne/f_mergekit.txt; : > $L
V=models/venv_mk2/Scripts
SP="$(cygpath -w "$PWD/venv/Lib/site-packages")"; IM="$(cygpath -w "$PWD/models/mk_dep/immutables-0.21")"
export PYTHONPATH="$IM;$SP" PYTHONUTF8=1
unset HF_HUB_OFFLINE
mkdir -p models/l10/mk
awk '/^slices:/{p=1} p{print} p&&/^dtype: float16/{exit}' "G:/My Drive/Code/llm-prirucnik/poglavlja/17-kirurgija-i-spajanje.md" > models/l10/mk/passthrough.yml
cat > models/l10/mk/passthrough_preklop.yml <<'YML'
slices:
  - sources:
      - model: models/l9/spojeno
        layer_range: [0, 20]
  - sources:
      - model: models/l9/spojeno_prenaucen
        layer_range: [10, 30]
merge_method: passthrough
dtype: float16
YML
echo "datum: $(date -Iseconds)" | tee -a $L
for c in passthrough passthrough_preklop; do
  echo "=== $c.yml ===" | tee -a $L; cat models/l10/mk/$c.yml | tee -a $L
  rm -rf models/l10/mk/izlaz_$c
  s=$(date +%s)
  $V/mergekit-yaml models/l10/mk/$c.yml models/l10/mk/izlaz_$c --lazy-unpickle > logovi/zavrsne/f_mk_$c.txt 2>&1
  echo "[mergekit-yaml izlaz $?, $(( $(date +%s)-s )) s]" | tee -a $L
  ls -la models/l10/mk/izlaz_$c | tee -a $L
  grep -E '"num_hidden_layers"|"torch_dtype"|"dtype"' models/l10/mk/izlaz_$c/config.json | tee -a $L
  $V/python.exe -c "
import sys
from safetensors import safe_open
import glob
n=0; sl=set()
for f in glob.glob(sys.argv[1]+'/*.safetensors'):
    with safe_open(f,'pt') as h:
        for k in h.keys():
            n+=1
            if k.startswith('model.layers.'): sl.add(int(k.split('.')[2]))
print('tenzora', n, '| slojeva u tenzorima', len(sl), '| najveći indeks', max(sl))
" models/l10/mk/izlaz_$c 2>&1 | tee -a $L
  s=$(date +%s)
  $V/python.exe skripte/l10_provjera_spoja.py models/l10/mk/izlaz_$c "G:/My Drive/Code/llm-prirucnik/prilozi/podaci" 2>&1 | grep -v -i warn | tail -3 | tee -a $L
  echo "[provjera $(( $(date +%s)-s )) s]" | tee -a $L
done
