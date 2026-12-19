# Cache rename + gate — 2026-12-14 11:18:39

## 1. spaCy re-tokenisation (restoring the COLIEE token cache)
```
  [tokenizer] CACHE REJECTED: COLIEE_864600d84ce1.pkl was built with re.Pattern, this run uses spacy.lang.en.English. Re-tokenising.
  sidecar COLIEE_81c4616edcbf.engine.json {"engine": "unknown"}
  sidecar COLIEE_864600d84ce1.engine.json {"engine": "spacy.lang.en.English"}
sidecars now:
  cache/COLIEE_81c4616edcbf.engine.json {"engine": "unknown"}
  cache/COLIEE_864600d84ce1.engine.json {"engine": "spacy.lang.en.English"}
```

## 2. cache names before
```
cache/COLIEE_81c4616edcbf.pkl
cache/COLIEE_864600d84ce1.pkl
cache/LeCaRD_db6bcec441d4.pkl
cache/LeCaRD_eeb387696c5d.pkl
cache/LeCaRDv2_59e479eded65.pkl
cache/LeCaRDv2_684a6c5036fb.pkl
cache/LeCaRDv2_6a749df895ab.pkl
cache/LeCaRDv2_c6c3e2beacd9.pkl
cache/LeCaRDv2_dee2254e4f13.pkl
cache/LeCaRDv2_f3a3eda581e4.pkl
cache/LEGAR_stricter_55b0159f6a0a.pkl
cache/LEGAR_stricter_7992cb5bc80f.pkl
```

## 3. rename pass (four datasets in parallel)
```
[tokenizer] English: spaCy 로드 성공
  [tokenizer] cache renamed: COLIEE_864600d84ce1.pkl -> COLIEE__5452docs_130Mchars__864600d84ce1.pkl
COLIEE: ok
[tokenizer] Korean: python-mecab-ko 로드 성공
  [tokenizer] cache renamed: LEGAR_stricter_7992cb5bc80f.pkl -> LEGAR_stricter__14525docs_24Mchars__7992cb5bc80f.pkl
LEGAR_stricter: ok
  [tokenizer] cache renamed: LeCaRD_eeb387696c5d.pkl -> LeCaRD__9088docs_59Mchars__eeb387696c5d.pkl
LeCaRD: ok
  [tokenizer] cache renamed: LeCaRDv2_c6c3e2beacd9.pkl -> LeCaRDv2__55192docs_88Mchars__c6c3e2beacd9.pkl
LeCaRDv2: ok
```

## 4. cache names after
```
cache/COLIEE__5452docs_130Mchars__864600d84ce1.pkl
cache/COLIEE_81c4616edcbf.pkl
cache/LeCaRD__9088docs_59Mchars__eeb387696c5d.pkl
cache/LeCaRD_db6bcec441d4.pkl
cache/LeCaRDv2__55192docs_88Mchars__c6c3e2beacd9.pkl
cache/LeCaRDv2_59e479eded65.pkl
cache/LeCaRDv2_684a6c5036fb.pkl
cache/LeCaRDv2_6a749df895ab.pkl
cache/LeCaRDv2_dee2254e4f13.pkl
cache/LeCaRDv2_f3a3eda581e4.pkl
cache/LEGAR_stricter__14525docs_24Mchars__7992cb5bc80f.pkl
cache/LEGAR_stricter_55b0159f6a0a.pkl
```

## 5. gate (29 cells, parallel)
```
cells OK: 29
  게이트 판정 -> measurements/gate_runs.json (29/29 OK)
```

_finished 2026-12-14 11:20:49_
