from pathlib import Path
import random
import pandas as pd

# -----------------------------
# Setup
# -----------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

random.seed(42)

# -----------------------------
# Reporteriai (10 įmonių)
# -----------------------------
reporters = [
    ("PI001", "UAB Baltic Payments"),
    ("PI002", "UAB FinPay LT"),
    ("PI003", "UAB Digital Transfers"),
    ("PI004", "UAB Capital Payments"),
    ("PI005", "UAB NorthPay"),
    ("PI006", "UAB PayUnion"),
    ("PI007", "UAB Klaipėda Payments"),
    ("PI008", "UAB RigaPay"),
    ("PI009", "UAB TallinnPay"),
    ("PI010", "UAB Baltic E-Money"),
]

# -----------------------------
# Atributų pasirinkimai
# -----------------------------
countries = ["LT", "LV", "EE"]
payment_types = [
    "CARD_PAYMENT",
    "CREDIT_TRANSFER",
    "DIRECT_DEBIT",
    "CASH_WITHDRAWAL",
    "E_MONEY_PAYMENT",
]
channels = ["ONLINE", "POS", "ATM", "MOBILE"]
currencies = ["EUR", "USD", "GBP", "PLN"]

# -----------------------------
# Periodai
# -----------------------------
PERIOD_CURRENT = "2025-12"
PERIOD_PREVIOUS = "2025-11"

# -----------------------------
# Statusai dabartiniam periodui
# -----------------------------
STATUS_CURRENT = {
    "PI001": "VALID",
    "PI002": "VALID",
    "PI003": "VALID",
    "PI004": "VALID",
    "PI005": "VALID",
    "PI006": "INVALID",     # bus klaidų
    "PI007": "PENDING",
    "PI008": "WITHDRAWN",
    "PI009": "VALID",
    "PI010": "MISSING",     # failo negeneruosime
}

# Ankstesnis periodas – visos VALID
STATUS_PREVIOUS = {code: "VALID" for code, _ in reporters}

# -----------------------------
# Helperis įrašams generuoti
# -----------------------------
def make_rows(reporter_id, reporter_name, period, status, n=50):
    rows = []
    for _ in range(n):
        pt = random.choice(payment_types)
        ch = random.choice(channels)
        cur = random.choice(currencies)

        num_tx = random.randint(1, 5000)
        amount = round(random.uniform(10, 500_000), 2)
        client_funds = round(random.uniform(1000, 5_000_000), 2)
        e_money = round(random.uniform(100, 1_000_000), 2)

        # INVALID failams įterpiame klaidų
        if status == "INVALID":
            if random.random() < 0.15:
                amount = -abs(amount)  # neigiama suma
            if random.random() < 0.10:
                cur = "XXX"  # neteisinga valiuta
            if random.random() < 0.05:
                pt = ""  # tuščias payment_type

        rows.append({
            "report_period": period,
            "report_status": status,
            "reporter_id": reporter_id,
            "reporter_name": reporter_name,
            "country": random.choice(countries),
            "payment_type": pt,
            "channel": ch,
            "currency": cur,
            "number_of_transactions": num_tx,
            "total_amount": amount,
            "client_funds_held": client_funds,
            "e_money_issued": e_money,
        })
    return rows

# -----------------------------
# Expected registry
# -----------------------------
expected_rows = []

def add_expected(reporter_id, reporter_name, period):
    fname = f"PAY_{reporter_id}_{period.replace('-', '')}.csv"
    expected_rows.append({
        "report_file": fname,
        "reporter_id": reporter_id,
        "reporter_name": reporter_name,
        "expected_period": period,
    })
    return fname

# -----------------------------
# Generavimas
# -----------------------------
print("Generating sample payment institution reports...")

# 1) Ankstesnis periodas (visos VALID)
for reporter_id, reporter_name in reporters:
    fname = add_expected(reporter_id, reporter_name, PERIOD_PREVIOUS)
    rows = make_rows(reporter_id, reporter_name, PERIOD_PREVIOUS, "VALID", n=random.randint(40, 60))
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / fname, index=False)

# 2) Dabartinis periodas (mišrus statusas)
for reporter_id, reporter_name in reporters:
    status = STATUS_CURRENT[reporter_id]
    fname = add_expected(reporter_id, reporter_name, PERIOD_CURRENT)

    if status == "MISSING":
        # failo negeneruojame
        continue

    rows = make_rows(reporter_id, reporter_name, PERIOD_CURRENT, status, n=random.randint(40, 60))
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / fname, index=False)

# 3) expected_registry.csv
expected_df = pd.DataFrame(expected_rows)
expected_df.to_csv(DATA_DIR / "expected_registry.csv", index=False)

print("Done.")
print(f"- Generated reports for periods {PERIOD_PREVIOUS} and {PERIOD_CURRENT}.")
print("- expected_registry.csv created.")
