from pathlib import Path
import random
import pandas as pd

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

random.seed(42)

# 10 unikaliai skirtingų reporterių (kad nesikartotų tame pačiame periode)
reporters = [
    ("FM001", "AB Baltic Bank"),
    ("FM002", "UAB Finansai LT"),
    ("FM003", "UAB Investicijos"),
    ("FM004", "UAB Capital Group"),
    ("FM005", "UAB North Finance"),
    ("FM006", "AB Vilniaus Kreditas"),
    ("FM007", "UAB Klaipėdos Invest"),
    ("FM008", "AB Riga Funds"),
    ("FM009", "UAB Tallinn Capital"),
    ("FM010", "AB Baltic Trading"),
]

countries = ["LT", "LV", "EE"]
asset_classes = ["Loans", "Deposits", "Securities"]
segments = ["SME", "HSH", "RSD", "GRM", "CNS", "CRP", "EQY"]
activities = ["B", "T"]
sectors = ["HH", "NFC", "GG", "FI"]
instruments = ["RES_MORTG", "CONS_LOAN", "CORP_LOAN", "BOND", "EQUITY", "TERM_DEP", "ON_DEP"]

report_files = [f"report_{c}.csv" for c in list("ABCDEFGHIJ")]

# Vienas periodas per reportą (dauguma 2025-12, keli senesni)
period_by_report = {
    "report_A.csv": "2025-12",
    "report_B.csv": "2025-12",
    "report_C.csv": "2025-12",
    "report_D.csv": "2025-12",
    "report_E.csv": "2025-12",
    "report_F.csv": "2025-12",
    "report_G.csv": "2025-11",  # senesnis
    "report_H.csv": "2025-12",
    "report_I.csv": "2025-10",  # dar senesnis
    "report_J.csv": "2025-12",
}

# Po vieną ne-VALID statusą (failas yra, išskyrus MISSING)
STATUS_BY_REPORT = {
    "report_H.csv": "INVALID",
    "report_I.csv": "PENDING",
    "report_G.csv": "WITHDRAWN",
    "report_J.csv": "MISSING",  # failo NEGAMINAM
}

# Priskiriam unikalų reporterį kiekvienam reportui
reporter_by_report = {fname: reporters[i] for i, fname in enumerate(report_files)}

def make_rows(report_id, reporter_id, reporter_name, period, status, n=220):
    rows = []
    for _ in range(n):
        ac = random.choice(asset_classes)
        seg = random.choice(segments)
        act = random.choice(activities)

        base = random.uniform(50_000, 2_000_000)
        if ac == "Loans":
            base *= 1.2
        elif ac == "Deposits":
            base *= 0.9
        else:
            base *= 1.1

        # invalid: įmetam anomalijų (pvz. neigiamų)
        if status == "INVALID" and random.random() < 0.06:
            base *= -1

        rows.append({
            "report_name": report_id,
            "report_period": period,
            "report_status": status,
            "reporter_id": reporter_id,
            "reporter_name": reporter_name,
            "country": random.choice(countries),
            "asset_class": ac,
            "segment": seg,
            "activity": act,
            "sector": random.choice(sectors),
            "instrument": random.choice(instruments),
            "amount_eur": round(base, 2),
        })
    return rows

# 1) Sukuriam expected registry (kas turėjo pateikti)
expected_rows = []
for fname in report_files:
    reporter_id, reporter_name = reporter_by_report[fname]
    expected_rows.append({
        "report_file": fname,
        "reporter_id": reporter_id,
        "reporter_name": reporter_name,
        "expected_period": period_by_report.get(fname, "2025-12"),
    })

expected_df = pd.DataFrame(expected_rows)
expected_df.to_csv(DATA_DIR / "expected_registry.csv", index=False)

# 2) Paruošiam specialius atvejus: ištrinam MISSING failą, jei buvo likęs
for fname, stt in STATUS_BY_REPORT.items():
    if stt == "MISSING":
        p = DATA_DIR / fname
        if p.exists():
            p.unlink()

# 3) Sugeneruojam CSV failus (išskyrus MISSING)
for fname in report_files:
    status = STATUS_BY_REPORT.get(fname, "VALID")
    if status == "MISSING":
        continue  # negeneruojam failo

    reporter_id, reporter_name = reporter_by_report[fname]
    period = period_by_report.get(fname, "2025-12")
    n_rows = random.randint(180, 280)

    rows = make_rows(fname, reporter_id, reporter_name, period, status=status, n=n_rows)
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / fname, index=False)

print("Done.")
print(f"- Generated {len(report_files) - 1} report CSV files into ./data (1 is MISSING).")
print("- Wrote expected registry: ./data/expected_registry.csv")
print("Statuses:")
for fname in report_files:
    print(f"  {fname}: {STATUS_BY_REPORT.get(fname, 'VALID')} | period={period_by_report[fname]} | reporter={reporter_by_report[fname][0]} {reporter_by_report[fname][1]}")
