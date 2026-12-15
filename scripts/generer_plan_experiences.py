"""Génère le plan d'expériences de référence (hypercube latin) livré avec l'appli.

Usage : python scripts/generer_plan_experiences.py [n]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skilab.database import Database  # noqa: E402
from skilab.design import Design  # noqa: E402
from skilab.doe import Space, lhs, run_doe  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
db = Database.load()
sp = Space.from_db(db)
t = time.time()
df = run_doe(sp, lhs(sp, n, seed=42), Design(), db)
out = Path(__file__).resolve().parent.parent / "data" / "plan_experiences.csv"
df.to_csv(out, index=False)
print(f"{n} points en {time.time()-t:.0f} s -> {out}")
