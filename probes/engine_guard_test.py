"""Does the token-cache guard now fire, and does it adopt the old sidecars?"""
import sys, os, json, importlib.abc, glob
sys.path.insert(0, "/home/yoosun/legal/evolve_legal")
sys.path.insert(0, "/home/yoosun/legal/SimpleMem/EvolveMem")
os.chdir("/home/yoosun/legal/evolve_legal")
MODE = sys.argv[1]
if MODE == "regex":
    class _B(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "spacy" or name.startswith("spacy."):
                raise ImportError("blocked on purpose")
            return None
    sys.meta_path.insert(0, _B())
import evaluate as E, legal_retriever as L
if MODE == "regex":
    L.ALLOW_TOKENIZER_FALLBACK = True
cases = json.load(open("corpus/COLIEE_cases.json", encoding="utf-8"))
qs = json.load(open("corpus/COLIEE_queries.json", encoding="utf-8"))
L.build_index("COLIEE", cases, qs, semantic=False)
for f in sorted(glob.glob("cache/COLIEE_*.engine.json")):
    print("  sidecar", os.path.basename(f), open(f).read().strip(), flush=True)
