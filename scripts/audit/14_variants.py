"""Step 14: verify suspected romanization variants actually coexist in the data."""
import sys

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
CHECKS = {
    "StateName": [("TAMILNADU", "TAMIL NADU"), ("JHARKAND", "JHARKHAND"),
                  ("ODISHA", "ORISSA"), ("UTTARAKHAND", "UTTARANCHAL")],
    "DistrictName": [("HISSAR", "HISAR"), ("NASIK", "NASHIK"), ("BULDANA", "BULDHANA"),
                     ("YEVATMAL", "YAVATMAL"), ("VILLUPPURAM", "VILUPPURAM"),
                     ("GANGANAGAR", "SRIGANGANAGAR"), ("AHMADNAGAR", "AHMEDNAGAR"),
                     ("BALRAMPUR", "Balrampur"), ("HISAR-I", "HISAR")],
    "Crop": [("Chillies", "Chilly"), ("Paddy (Dhan)", "Paddy"), ("Others", "Other"),
             ("Soybean (bhat)", "Soyabean"), ("Green Gram (Moong Bean/ Moong)", "Moong")],
    "Season": [("JAYAD", "ZAID")],
    "QueryType": [("Seeds", "Seeds and Planting Material"),
                  ("Plant Protection", "\tPlant Protection\t")],
}

for col, pairs in CHECKS.items():
    s = tr[col].astype(str)
    print(col)
    for a, b in pairs:
        na, nb = int((s == a).sum()), int((s == b).sum())
        flag = "  <-- BOTH PRESENT" if na and nb else ("  (only first)" if na else "  (absent)")
        print(f"   {a!r:42s}={na:6d}   {b!r:30s}={nb:6d}{flag}")
    print()
