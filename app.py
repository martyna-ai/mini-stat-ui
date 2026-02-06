from pathlib import Path
from datetime import datetime
import streamlit as st
import polars as pl
import html
import os


# -----------------------------
# App config
# -----------------------------
st.set_page_config(page_title="Mini Stat UI", layout="wide")

DATA_DIR = Path("data")
UPLOADED_DIR = Path("data_uploaded")
OUTPUT_DIR = Path("outputs")
SDMX_DIR = OUTPUT_DIR / "sdmx"

UPLOADED_DIR.mkdir(exist_ok=True)
SDMX_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Helpers
# -----------------------------
def list_report_files():
    sample = sorted(DATA_DIR.glob("report_*.csv"))
    uploaded = sorted(UPLOADED_DIR.glob("*.csv"))
    return sample, uploaded


def load_selected_reports(selected_names: list[str]) -> pl.DataFrame:
    dfs = []
    for name in selected_names:
        fpath_data = DATA_DIR / name
        fpath_uploaded = UPLOADED_DIR / name

        if fpath_data.exists():
            fpath = fpath_data
        elif fpath_uploaded.exists():
            fpath = fpath_uploaded
        else:
            continue

        df = pl.read_csv(fpath).with_columns(pl.lit(name).alias("source_file"))
        dfs.append(df)

    if not dfs:
        return None
    return pl.concat(dfs)


def format_eur(n: float) -> str:
    try:
        return f"{n:,.2f}".replace(",", " ")
    except Exception:
        return str(n)


def basic_validations(df: pl.DataFrame) -> pl.DataFrame:
    """
    Returns a table with validation issues:
    columns: rule, severity, row_count, details
    Plus we also return a row-level issues table separately in session_state.
    """
    required_cols = [
        "report_id", "reporter_id", "reporter_name", "period",
        "asset_class", "instrument", "currency", "amount_eur",
        "country", "sector", "book", "trade_date"
    ]

    issues = []
    row_issues = []

    # Rule 1: required columns exist
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        issues.append({
            "rule": "Required columns present",
            "severity": "ERROR",
            "row_count": None,
            "details": f"Missing columns: {', '.join(missing_cols)}"
        })
        # If required columns missing, many other checks may fail
        return pl.DataFrame(issues), pl.DataFrame(row_issues)

    # Rule 2: amount_eur should be numeric and >= 0
    # Polars reads CSV types automatically; we try to cast.
    df2 = df.with_columns(
        pl.col("amount_eur").cast(pl.Float64, strict=False).alias("amount_eur_num")
    )

    bad_amount_null = df2.filter(pl.col("amount_eur_num").is_null())
    if bad_amount_null.height > 0:
        issues.append({
            "rule": "amount_eur is numeric",
            "severity": "ERROR",
            "row_count": bad_amount_null.height,
            "details": "Non-numeric amount_eur values found"
        })
        for r in bad_amount_null.select(["source_file", "report_id", "reporter_id", "amount_eur"]).head(50).to_dicts():
            row_issues.append({
                "rule": "amount_eur is numeric",
                "severity": "ERROR",
                **r
            })

    negative_amount = df2.filter(pl.col("amount_eur_num") < 0)
    if negative_amount.height > 0:
        issues.append({
            "rule": "amount_eur non-negative",
            "severity": "ERROR",
            "row_count": negative_amount.height,
            "details": "Negative amount_eur values found"
        })
        for r in negative_amount.select(["source_file", "report_id", "reporter_id", "amount_eur"]).head(50).to_dicts():
            row_issues.append({
                "rule": "amount_eur non-negative",
                "severity": "ERROR",
                **r
            })

    # Rule 3: currency should be EUR (for our demo)
    non_eur = df.filter(pl.col("currency") != "EUR")
    if non_eur.height > 0:
        issues.append({
            "rule": "currency == EUR",
            "severity": "WARN",
            "row_count": non_eur.height,
            "details": "Currency differs from EUR"
        })
        for r in non_eur.select(["source_file", "report_id", "reporter_id", "currency"]).head(50).to_dicts():
            row_issues.append({
                "rule": "currency == EUR",
                "severity": "WARN",
                **r
            })

    # Rule 4: period format YYYY-MM (basic check)
    # We'll just check length and presence of '-'
    bad_period = df.filter((pl.col("period").str.len_chars() != 7) | (~pl.col("period").str.contains("-")))
    if bad_period.height > 0:
        issues.append({
            "rule": "period format YYYY-MM",
            "severity": "WARN",
            "row_count": bad_period.height,
            "details": "Period should look like YYYY-MM"
        })
        for r in bad_period.select(["source_file", "report_id", "reporter_id", "period"]).head(50).to_dicts():
            row_issues.append({
                "rule": "period format YYYY-MM",
                "severity": "WARN",
                **r
            })

    # Rule 5: duplicates (same report_id + instrument + amount + trade_date)
    dup = (
        df.group_by(["report_id", "instrument", "amount_eur", "trade_date"])
        .agg(pl.len().alias("cnt"))
        .filter(pl.col("cnt") > 1)
    )
    if dup.height > 0:
        issues.append({
            "rule": "No duplicates (report_id+instrument+amount+trade_date)",
            "severity": "WARN",
            "row_count": dup.select(pl.col("cnt").sum()).item(),
            "details": "Potential duplicates found"
        })

    if not issues:
        issues.append({
            "rule": "All basic validations",
            "severity": "OK",
            "row_count": 0,
            "details": "No issues found"
        })

    return pl.DataFrame(issues), pl.DataFrame(row_issues)


def compute_statistics(df: pl.DataFrame) -> dict:
    # Ensure numeric amount
    df2 = df.with_columns(
        pl.col("amount_eur").cast(pl.Float64, strict=False).alias("amount_eur_num")
    )

    by_asset_class = (
        df2.group_by("asset_class")
        .agg(pl.col("amount_eur_num").sum().alias("total_amount_eur"))
        .sort("total_amount_eur", descending=True)
    )

    by_country = (
        df2.group_by("country")
        .agg(pl.col("amount_eur_num").sum().alias("total_amount_eur"))
        .sort("total_amount_eur", descending=True)
    )

    by_sector = (
        df2.group_by("sector")
        .agg(pl.col("amount_eur_num").sum().alias("total_amount_eur"))
        .sort("total_amount_eur", descending=True)
    )

    by_reporter = (
        df2.group_by("reporter_name")
        .agg(pl.col("amount_eur_num").sum().alias("total_amount_eur"))
        .sort("total_amount_eur", descending=True)
    )

    by_asset_country = (
        df2.group_by(["asset_class", "country"])
        .agg(pl.col("amount_eur_num").sum().alias("total_amount_eur"))
        .sort("total_amount_eur", descending=True)
    )

    total = df2.select(pl.col("amount_eur_num").sum().alias("total_amount_eur")).item()

    return {
        "total": total,
        "by_asset_class": by_asset_class,
        "by_country": by_country,
        "by_sector": by_sector,
        "by_reporter": by_reporter,
        "by_asset_country": by_asset_country,
    }


def generate_sdmx_like_xml(stats: dict, dataset_id: str, period: str) -> str:
    """
    Demo SDMX-like XML (not a full SDMX-ML spec).
    Good for MVP preview + download.
    """
    now = datetime.now().isoformat(timespec="seconds")

    def table_to_xml(table: pl.DataFrame, dim_name: str) -> str:
        parts = []
        for row in table.to_dicts():
            dim_val = html.escape(str(row.get(dim_name)))
            obs = html.escape(str(row.get("total_amount_eur")))
            parts.append(f'    <Obs><Dim name="{dim_name}" value="{dim_val}"/><ObsValue value="{obs}"/></Obs>')
        return "\n".join(parts)

    xml = []
    xml.append('<?xml version="1.0" encoding="UTF-8"?>')
    xml.append("<SDMXData>")
    xml.append(f"  <Header>")
    xml.append(f"    <Prepared>{html.escape(now)}</Prepared>")
    xml.append(f"    <DataSetID>{html.escape(dataset_id)}</DataSetID>")
    xml.append(f"    <Period>{html.escape(period)}</Period>")
    xml.append(f"  </Header>")
    xml.append("  <DataSets>")

    xml.append('  <DataSet name="BY_ASSET_CLASS">')
    xml.append(table_to_xml(stats["by_asset_class"], "asset_class"))
    xml.append("  </DataSet>")

    xml.append('  <DataSet name="BY_COUNTRY">')
    xml.append(table_to_xml(stats["by_country"], "country"))
    xml.append("  </DataSet>")

    xml.append('  <DataSet name="BY_SECTOR">')
    xml.append(table_to_xml(stats["by_sector"], "sector"))
    xml.append("  </DataSet>")

    xml.append("  </DataSets>")
    xml.append("</SDMXData>")
    return "\n".join(xml)


# -----------------------------
# Session state
# -----------------------------
if "combined_df" not in st.session_state:
    st.session_state["combined_df"] = None
if "loaded_files" not in st.session_state:
    st.session_state["loaded_files"] = []
if "stats" not in st.session_state:
    st.session_state["stats"] = None
if "validation_summary" not in st.session_state:
    st.session_state["validation_summary"] = None
if "validation_rows" not in st.session_state:
    st.session_state["validation_rows"] = None
if "sdmx_xml" not in st.session_state:
    st.session_state["sdmx_xml"] = None
if "last_period" not in st.session_state:
    st.session_state["last_period"] = "2025-12"


# -----------------------------
# Sidebar navigation (atnaujintas)
# -----------------------------
st.sidebar.markdown("### 📊 Mini Stat UI")

page = st.sidebar.radio(
    label="",
    options=[
        "Ataskaitos",
        "Subjektų statistika",
        "Sektorių statistika",
        "Validavimas",
        "SDMX"
    ],
    horizontal=False
)

st.sidebar.divider()
st.sidebar.caption("Mini Stat UI • MVP")


# -----------------------------
# Page: Ataskaitos
# -----------------------------
if page == "Ataskaitos":
    import pandas as pd
    import polars as pl
    from pathlib import Path
    from datetime import datetime

    st.title("Ataskaitos")

    DATA_DIR = Path("data")
    UPLOADED_DIR = Path("data_uploaded")

    # -----------------------------
    # CSS: neleisti laužyti teksto
    # -----------------------------
    st.markdown("""
    <style>
    div.stButton > button {
        white-space: nowrap;
    }
    div.stAlert {
        white-space: nowrap;
    }
    </style>
    """, unsafe_allow_html=True)

    # -----------------------------
    # Helperiai
    # -----------------------------
    def find_report_path(name: str):
        p = DATA_DIR / name
        if p.exists():
            return p
        p2 = UPLOADED_DIR / name
        if p2.exists():
            return p2
        return None

    def received_at_from_file(path: Path) -> str:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

    def read_meta(path: Path):
        df = pl.read_csv(path)
        period = df.select(pl.first("report_period")).item() if "report_period" in df.columns else ""
        status = df.select(pl.first("report_status")).item() if "report_status" in df.columns else ""
        reporter = df.select(pl.first("reporter_name")).item() if "reporter_name" in df.columns else ""
        return period, (status or "UNKNOWN").upper(), (reporter or "")

    def status_badge(status: str) -> str:
        s = (status or "").upper()
        return {
            "VALID": "🟩 VALID",
            "INVALID": "🟥 INVALID",
            "PENDING": "🟨 PENDING",
            "WITHDRAWN": "⬛ WITHDRAWN",
            "MISSING": "⬜ MISSING",
        }.get(s, f"⬜ {s or 'UNKNOWN'}")

    def collect_periods_from_existing_files():
        periods = set()
        for f in DATA_DIR.glob("PAY_*.csv"):
            try:
                df = pl.read_csv(f)
                if "report_period" in df.columns:
                    periods.add(df.select(pl.first("report_period")).item())
            except:
                pass
        return sorted(periods)

    # -----------------------------
    # Registry builder
    # -----------------------------
    def build_registry_pd():
        expected_path = DATA_DIR / "expected_registry.csv"

        if not expected_path.exists():
            st.error("Nerastas expected_registry.csv. Paleisk duomenų generatorių.")
            st.stop()

        registry = pd.read_csv(expected_path)

        # Surenkame visus failus
        all_files = list(DATA_DIR.glob("PAY_*.csv")) + list(UPLOADED_DIR.glob("PAY_*.csv"))

        rows = []

        # Ištraukiame periodus ir reporter_id iš failų
        file_info = []
        for f in all_files:
            df = pl.read_csv(f)
            period = df.select(pl.first("report_period")).item()
            reporter_id = df.select(pl.first("reporter_id")).item()
            reporter_name = df.select(pl.first("reporter_name")).item()
            status = df.select(pl.first("report_status")).item()
            file_info.append((f.name, reporter_id, reporter_name, period, status, f))

        file_df = pd.DataFrame(file_info, columns=[
            "report_file", "reporter_id", "reporter_name", "period", "report_status", "path"
        ])

        # Kiekvienam periodui tikriname, kas pateikė, kas ne
        periods = sorted(file_df["period"].unique())

        for period in periods:
            for _, reg in registry.iterrows():
                rid = reg["reporter_id"]
                rname = reg["reporter_name"]

                match = file_df[(file_df["reporter_id"] == rid) & (file_df["period"] == period)]

                if match.empty:
                    rows.append({
                        "report_file": "",
                        "reporter_id": rid,
                        "reporter_name": rname,
                        "received": False,
                        "received_at": "",
                        "report_period": period,
                        "report_status": "MISSING",
                        "status": status_badge("MISSING"),
                        "include_in_stats": False,
                    })
                else:
                    m = match.iloc[0]
                    received_at = datetime.fromtimestamp(m["path"].stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")

                    rows.append({
                        "report_file": m["report_file"],
                        "reporter_id": rid,
                        "reporter_name": m["reporter_name"],
                        "received": True,
                        "received_at": received_at,
                        "report_period": period,
                        "report_status": m["report_status"],
                        "status": status_badge(m["report_status"]),
                        "include_in_stats": False,
                    })

        df = pd.DataFrame(rows)
        df = df.sort_values(by=["report_period", "reporter_id"]).reset_index(drop=True)
        return df

    # -----------------------------
    # Session state
    # -----------------------------
    if "report_registry_pd" not in st.session_state or st.session_state["report_registry_pd"] is None:
        st.session_state["report_registry_pd"] = build_registry_pd()

    if "default_selection_applied" not in st.session_state:
        st.session_state["default_selection_applied"] = False

    # -----------------------------
    # Refresh button
    # -----------------------------
    col_refresh, col_spacer = st.columns([1, 6])
    with col_refresh:
        if st.button("Atnaujinti ataskaitas", key="refresh_status_btn"):
            st.session_state["report_registry_pd"] = build_registry_pd()
            st.session_state["default_selection_applied"] = False
            st.success("Ataskaitos atnaujintos.")

    df_all = st.session_state["report_registry_pd"]

    # -----------------------------
    # Periodai
    # -----------------------------
    periods = collect_periods_from_existing_files()
    newest_period = periods[-1] if periods else ""

    # -----------------------------
    # Default selection: VALID + newest period
    # -----------------------------
    if (not st.session_state["default_selection_applied"]) and newest_period:
        df_all["include_in_stats"] = (
            df_all["report_status"].astype(str).str.upper().eq("VALID")
            & df_all["report_period"].astype(str).eq(newest_period)
        )
        st.session_state["default_selection_applied"] = True
        st.session_state["report_registry_pd"] = df_all

    # -----------------------------
    # KPI (tik naujausiam periodui)
    # -----------------------------
    df_kpi = df_all[df_all["report_period"] == newest_period]

    total_expected = len(df_kpi)
    received_cnt = int(df_kpi["received"].astype(bool).sum())
    valid_cnt = int((df_kpi["report_status"] == "VALID").sum())
    invalid_cnt = int((df_kpi["report_status"] == "INVALID").sum())
    pending_cnt = int((df_kpi["report_status"] == "PENDING").sum())
    withdrawn_cnt = int((df_kpi["report_status"] == "WITHDRAWN").sum())
    missing_cnt = int((df_kpi["report_status"] == "MISSING").sum())

    # KPI HTML
    st.markdown("""
    <style>
    .kpi-row { display:flex; gap:12px; flex-wrap:wrap; margin-top: 4px; }
    .kpi-card { border: 1px solid rgba(120,120,120,0.25); border-radius: 14px; padding: 10px 12px; min-width: 170px; }
    .kpi-title { font-size: 12px; opacity: 0.85; margin-bottom: 2px; }
    .kpi-value { font-size: 20px; font-weight: 700; line-height: 1.1; }
    .kpi-sub { font-size: 12px; opacity: 0.75; margin-top: 2px; }
    </style>
    """, unsafe_allow_html=True)

    def kpi_card(title, value, sub="", bg="#ffffff08"):
        return f"""
        <div class="kpi-card" style="background:{bg};">
          <div class="kpi-title">{title}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """

    st.markdown(
        f"""
        <div class="kpi-row">
          {kpi_card("Gauta ataskaitų", f"{received_cnt}/{total_expected}", f"Periodas: {newest_period}", bg="#ffffff08")}
          {kpi_card("VALID", f"{valid_cnt}/{total_expected}", "Patvirtintos", bg="#EAF7EA")}
          {kpi_card("INVALID", f"{invalid_cnt}/{total_expected}", "Su klaidomis", bg="#FBEAEA")}
          {kpi_card("PENDING", f"{pending_cnt}/{total_expected}", "Tikrinamos", bg="#FFF6E0")}
          {kpi_card("WITHDRAWN", f"{withdrawn_cnt}/{total_expected}", "Atšauktos", bg="#EFEFEF")}
          {kpi_card("MISSING", f"{missing_cnt}/{total_expected}", "Nepateiktos", bg="#F5F5F5")}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()
    st.subheader("Ataskaitų sąrašas")

    # -----------------------------
    # Filtrai
    # -----------------------------
    f1, f2 = st.columns([3, 2])
    with f1:
        status_filter = st.multiselect(
            "Statusas:",
            options=["VALID", "INVALID", "PENDING", "WITHDRAWN", "MISSING"],
            default=["VALID", "INVALID", "PENDING", "WITHDRAWN", "MISSING"],
        )
    with f2:
        period_filter = st.multiselect(
            "Periodas:",
            options=periods if periods else ["(no periods)"],
            default=periods if periods else ["(no periods)"],
        )

    df_view = df_all.copy()

    if status_filter:
        df_view = df_view[df_view["report_status"].isin(status_filter)]

    if period_filter and "(no periods)" not in period_filter:
        df_view = df_view[
            (df_view["report_status"] == "MISSING")
            | (df_view["report_period"].isin(period_filter))
        ]

    # -----------------------------
    # Rūšiavimas: period DESC + VALID viršuje
    # -----------------------------
    df_view["status_order"] = df_view["report_status"].map({
        "VALID": 0,
        "PENDING": 1,
        "INVALID": 2,
        "WITHDRAWN": 3,
        "MISSING": 4,
    }).fillna(99)

    df_view = df_view.sort_values(
        by=["report_period", "status_order", "report_file"],
        ascending=[False, True, True]
    ).drop(columns=["status_order"])

    df_view = df_view.reset_index(drop=True)
    df_view.index = df_view.index + 1

    # -----------------------------
    # Lentelė
    # -----------------------------
    edited_view = st.data_editor(
        df_view,
        use_container_width=True,
        hide_index=False,
        disabled=["report_file", "reporter_name", "received", "received_at", "report_period", "report_status", "status"],
        column_order=["report_file", "reporter_name", "status", "report_period", "received_at", "include_in_stats"],
        column_config={
            "report_file": st.column_config.TextColumn("Failo pavadinimas"),
            "reporter_name": st.column_config.TextColumn("Įmonė"),
            "status": st.column_config.TextColumn("Statusas"),
            "report_period": st.column_config.TextColumn("Periodas"),
            "received_at": st.column_config.TextColumn("Gauta ataskaita"),

            "payment_type": st.column_config.TextColumn(
                "Mokėjimo tipas",
                help=(
                    "CARD_PAYMENT – kortelių mokėjimai\n"
                    "CREDIT_TRANSFER – banko pavedimai\n"
                    "DIRECT_DEBIT – tiesioginio debeto operacijos\n"
                    "CASH_WITHDRAWAL – grynųjų pinigų išėmimai\n"
                    "E_MONEY_PAYMENT – e‑pinigų mokėjimai"
                )
            ),

            "channel": st.column_config.TextColumn(
                "Kanalas",
                help=(
                    "ONLINE – interneto bankas\n"
                    "POS – kortelių terminalai\n"
                    "ATM – bankomatai\n"
                    "MOBILE – mobiliosios programėlės"
                )
            ),

            "currency": st.column_config.TextColumn(
                "Valiuta",
                help=(
                    "EUR – euras\n"
                    "USD – JAV doleris\n"
                    "GBP – Didžiosios Britanijos svaras\n"
                    "PLN – Lenkijos zlotas"
                )
            ),

            "number_of_transactions": st.column_config.NumberColumn(
                "Operacijų skaičius",
                help="Bendras atliktų mokėjimų skaičius"
            ),

            "total_amount": st.column_config.NumberColumn(
                "Suma",
                help="Bendra mokėjimų suma per ataskaitinį laikotarpį"
            ),

            "client_funds_held": st.column_config.NumberColumn(
                "Klientų lėšos",
                help="Įmonės laikomos klientų lėšos (ne mokėjimų suma)"
            ),

            "e_money_issued": st.column_config.NumberColumn(
                "Išduoti e‑pinigai",
                help="Per ataskaitinį laikotarpį išleisti e‑pinigai"
            ),

            "include_in_stats": st.column_config.CheckboxColumn("Įtraukti į statistiką"),
        },
        key="registry_editor",
    )

    edited_map = {row["report_file"]: bool(row["include_in_stats"]) for row in edited_view.to_dict(orient="records")}
    df_all.loc[df_all["report_file"].isin(edited_map.keys()), "include_in_stats"] = (
        df_all.loc[df_all["report_file"].isin(edited_map.keys()), "report_file"].map(edited_map).astype(bool).values
    )
    st.session_state["report_registry_pd"] = df_all

    st.caption("Paaiškinimas: 🟩 - VALID (Patvirtintos), 🟥 - INVALID (Su klaidomis), 🟨 - PENDING (Tikrinamos), ⬛ - WITHDRAWN (Atšauktos), ⬜ - MISSING (Nepateiktos)")

    st.divider()

    # -----------------------------
    # Combined dataset
    # -----------------------------
    selected_files = df_all[df_all["include_in_stats"]]["report_file"].tolist()

    if not selected_files:
        st.info("Pažymėk ataskaitas (Įtraukti į statistiką), kurias nori įtraukti.")
        st.session_state["combined_df"] = None
        st.session_state["loaded_files"] = []
        st.session_state["stats"] = None
        st.session_state["validation_summary"] = None
        st.session_state["validation_rows"] = None
        st.session_state["sdmx_xml"] = None
    else:
        combined = load_selected_reports(selected_files)
        if combined is None:
            st.warning("Nepavyko užkrauti pasirinktų ataskaitų.")
            st.session_state["combined_df"] = None
            st.session_state["loaded_files"] = []
        else:
            st.session_state["combined_df"] = combined
            st.session_state["loaded_files"] = selected_files
            st.session_state["stats"] = None
            st.session_state["validation_summary"] = None
            st.session_state["validation_rows"] = None
            st.session_state["sdmx_xml"] = None

    # -----------------------------
    # Preview
    # -----------------------------
    st.subheader("Ataskaitų duomenų peržiūra")

    if st.session_state["combined_df"] is None:
        st.info("Nėra suformuoto duomenų rinkinio.")
    else:
        st.caption(
            f"Pasirinkta ataskaitų: **{len(selected_files)}** | "
            f"Sugeneruota įrašų: **{st.session_state['combined_df'].height}**"
        )

    # -----------------------------
    # Bendra visų ataskaitų peržiūra (su tooltip'ais, read-only)
    # -----------------------------
    st.write("**Bendra visų ataskaitų peržiūra**")

    df_preview = (
        st.session_state["combined_df"]
        .head(200)
        .to_pandas()
        .drop(columns=["source_file"], errors="ignore")
        .reset_index(drop=True)
    )

    df_preview = df_preview.rename(columns={
        "report_period": "Periodas",
        "report_status": "Statusas",
        "reporter_id": "Įmonės kodas",
        "reporter_name": "Įmonė",
        "country": "Šalis",
        "payment_type": "Mokėjimo tipas",
        "channel": "Kanalas",
        "currency": "Valiuta",
        "number_of_transactions": "Operacijų skaičius",
        "total_amount": "Suma",
        "client_funds_held": "Klientų lėšos",
        "e_money_issued": "Išduoti e‑pinigai",
    })

    df_preview.index = df_preview.index + 1

    st.data_editor(
        df_preview,
        use_container_width=True,
        hide_index=False,
        disabled=df_preview.columns.tolist(),   # ★ VISI stulpeliai read-only
        column_config={
            "Periodas": st.column_config.TextColumn("Periodas"),
            "Statusas": st.column_config.TextColumn("Statusas"),
            "Įstaigos kodas": st.column_config.TextColumn("Įstaigos kodas"),
            "Įstaiga": st.column_config.TextColumn("Įstaiga"),
            "Šalis": st.column_config.TextColumn("Šalis"),

            "Mokėjimo tipas": st.column_config.TextColumn(
                "Mokėjimo tipas",
                help=(
                    "\u2022 CARD_PAYMENT – kortelių mokėjimai\u000A"
                    "\u2022 CREDIT_TRANSFER – banko pavedimai\u000A"
                    "\u2022 DIRECT_DEBIT – tiesioginio debeto operacijos\u000A"
                    "\u2022 CASH_WITHDRAWAL – grynųjų pinigų išėmimai\u000A"
                    "\u2022 E_MONEY_PAYMENT – e‑pinigų mokėjimai"
                )
            ),

            "Kanalas": st.column_config.TextColumn(
                "Kanalas",
                help=(
                    "\u2022 ONLINE – interneto bankas\u000A"
                    "\u2022 POS – kortelių terminalai\u000A"
                    "\u2022 ATM – bankomatai\u000A"
                    "\u2022 MOBILE – mobiliosios programėlės"
                )
            ),

            "Valiuta": st.column_config.TextColumn(
                "Valiuta",
                help=(
                    "\u2022 EUR – euras\u000A"
                    "\u2022 USD – JAV doleris\u000A"
                    "\u2022 GBP – Didžiosios Britanijos svaras\u000A"
                    "\u2022 PLN – Lenkijos zlotas"
                )
            ),

            "Operacijų skaičius": st.column_config.NumberColumn(
                "Operacijų skaičius",
                help="Bendras atliktų mokėjimų skaičius"
            ),

            "Suma": st.column_config.NumberColumn(
                "Suma",
                help="Bendra mokėjimų suma per ataskaitinį laikotarpį"
            ),

            "Klientų lėšos": st.column_config.NumberColumn(
                "Klientų lėšos",
                help="Įmonės laikomos klientų lėšos (ne mokėjimų suma)"
            ),

            "Išduoti e‑pinigai": st.column_config.NumberColumn(
                "Išduoti e‑pinigai",
                help="Per ataskaitinį laikotarpį išleisti e‑pinigai"
            ),
        }
    )

    # -----------------------------
    # Ataskaitų duomenys (su tooltip'ais, read-only)
    # -----------------------------
    with st.expander("Ataskaitų duomenys"):
        for fname in selected_files:
            p = find_report_path(fname)
            if p is None:
                continue

            df_one = pl.read_csv(p)
            rep = df_one.select(pl.first("reporter_name")).item() if "reporter_name" in df_one.columns else ""
            st.write(f"**{fname}** — {rep} — eil.: {df_one.height}")

            df_one_preview = (
                df_one
                .head(50)
                .to_pandas()
                .drop(columns=["source_file"], errors="ignore")
                .reset_index(drop=True)
            )

            df_one_preview = df_one_preview.rename(columns={
                "report_period": "Periodas",
                "report_status": "Statusas",
                "reporter_id": "Įmonės kodas",
                "reporter_name": "Įmonė",
                "country": "Šalis",
                "payment_type": "Mokėjimo tipas",
                "channel": "Kanalas",
                "currency": "Valiuta",
                "number_of_transactions": "Operacijų skaičius",
                "total_amount": "Suma",
                "client_funds_held": "Klientų lėšos",
                "e_money_issued": "Išduoti e‑pinigai",
            })

            df_one_preview.index = df_one_preview.index + 1

            st.data_editor(
                df_one_preview,
                use_container_width=True,
                hide_index=False,
                disabled=df_one_preview.columns.tolist(),   # ★ VISI stulpeliai read-only
                column_config={
                    "Periodas": st.column_config.TextColumn("Periodas"),
                    "Statusas": st.column_config.TextColumn("Statusas"),
                    "Įstaigos kodas": st.column_config.TextColumn("Įstaigos kodas"),
                    "Įstaiga": st.column_config.TextColumn("Įstaiga"),
                    "Šalis": st.column_config.TextColumn("Šalis"),

                    "Mokėjimo tipas": st.column_config.TextColumn(
                        "Mokėjimo tipas",
                        help=(
                            "CARD_PAYMENT – kortelių mokėjimai\n"
                            "CREDIT_TRANSFER – banko pavedimai\n"
                            "DIRECT_DEBIT – tiesioginio debeto operacijos\n"
                            "CASH_WITHDRAWAL – grynųjų pinigų išėmimai\n"
                            "E_MONEY_PAYMENT – e‑pinigų mokėjimai"
                        )
                    ),

                    "Kanalas": st.column_config.TextColumn(
                        "Kanalas",
                        help=(
                            "ONLINE – interneto bankas\n"
                            "POS – kortelių terminalai\n"
                            "ATM – bankomatai\n"
                            "MOBILE – mobiliosios programėlės"
                        )
                    ),

                    "Valiuta": st.column_config.TextColumn(
                        "Valiuta",
                        help="Operacijos valiuta (EUR, USD, GBP, PLN)"
                    ),

                    "Operacijų skaičius": st.column_config.NumberColumn(
                        "Operacijų skaičius",
                        help="Bendras atliktų mokėjimų skaičius"
                    ),

                    "Suma": st.column_config.NumberColumn(
                        "Suma",
                        help="Bendra mokėjimų suma per ataskaitinį laikotarpį"
                    ),

                    "Klientų lėšos": st.column_config.NumberColumn(
                        "Klientų lėšos",
                        help="Įmonės laikomos klientų lėšos (ne mokėjimų suma)"
                    ),

                    "Išduoti e‑pinigai": st.column_config.NumberColumn(
                        "Išduoti e‑pinigai",
                        help="Per ataskaitinį laikotarpį išleisti e‑pinigai"
                    ),
                }
            )


# -----------------------------
# Page: Subjektų statistika
# -----------------------------
if page == "Subjektų statistika":
    import pandas as pd
    import hashlib

    st.title("AST Statistika – subjektų lygis")

    combined = st.session_state.get("combined_df", None)
    registry_pd = st.session_state.get("report_registry_pd", None)

    # -----------------------------
    # 1) Pasirinktos ataskaitos
    # -----------------------------
    st.subheader("Pasirinktos ataskaitos")

    if registry_pd is None or "include_in_stats" not in registry_pd.columns:
        st.error("Nėra ataskaitų registro. Grįžk į Ataskaitų skiltį.")
        st.stop()

    selected = registry_pd[registry_pd["include_in_stats"] == True].copy()

    if selected.empty:
        st.info("Nėra pažymėtų ataskaitų. Grįžk į Ataskaitų skiltį ir pažymėk 'Įtraukti į statistiką'.")
        st.stop()

    # Lietuviški pavadinimai
    column_translations = {
        "report_file": "Ataskaitos failas",
        "reporter_name": "Pranešėjas",
        "report_status": "Statusas",
        "report_period": "Periodas",
        "received_at": "Gauta",
    }

    cols = ["report_file", "reporter_name", "report_status", "report_period", "received_at"]
    selected = selected[cols].rename(columns=column_translations).reset_index(drop=True)
    selected.index = selected.index + 1

    st.dataframe(
        selected,
        use_container_width=True,
        height=min(400, 40 + 35 * len(selected))
    )

    st.divider()

    # -----------------------------
    # 2) Periodų pasirinkimas
    # -----------------------------
    if combined is None or combined.height == 0:
        st.warning("Nėra duomenų. Grįžk į Ataskaitų skiltį ir pažymėk ataskaitas.")
        st.stop()

    periods_all = (
        combined.select(pl.col("report_period"))
        .unique()
        .sort("report_period")
        .to_series()
        .to_list()
    )

    default_periods = periods_all[-1:] if periods_all else []

    periods_selected = st.multiselect(
        "Skaičiuoti statistiką (subjektų lygyje) už periodą(-us)",
        options=periods_all,
        default=default_periods
    )

    gen = st.button("Generuoti statistiką (subjektų lygyje)", type="primary")

    if not periods_selected:
        st.info("Pasirinkite bent vieną periodą.")
        st.stop()

    # -----------------------------
    # 3) Valiutų kursai (CSV)
    # -----------------------------
    fx_df = pd.read_csv("data/fx_rates.csv")
    fx_map = dict(zip(fx_df["currency"], fx_df["rate_to_eur"]))

    # -----------------------------
    # 4) Mapping funkcijos
    # -----------------------------
    payment_type_map = {
        "CARD_PAYMENT": "CP",
        "CREDIT_TRANSFER": "CT",
        "CASH_WITHDRAWAL": "CW",
        "DIRECT_DEBIT": "DD",
        "E_MONEY_PAYMENT": "EM",
    }

    def map_payment_type(x: str) -> str:
        return payment_type_map.get((x or "").upper(), "UN")

    channel_map = {
        "ONLINE": "ONL",
        "MOBILE": "MOB",
        "ATM": "ATM",
        "POS": "POS",
    }

    def map_channel(x: str) -> str:
        return channel_map.get((x or "").upper(), "UNK")

    def clean_code(x: str, max_len: int = 12) -> str:
        x = "" if x is None else str(x)
        x = x.strip().replace(" ", "_").replace(".", "_")
        return x[:max_len] if x else "UNK"

    def pick_obs_status(code: str) -> str:
        h = int(hashlib.md5(code.encode("utf-8")).hexdigest(), 16)
        return ["A", "B", "L", "K"][h % 4]

    def pick_conf_status(code: str) -> str:
        h = int(hashlib.sha1(code.encode("utf-8")).hexdigest(), 16)
        return ["C", "E", "T"][h % 3]

    # -----------------------------
    # 5) Statistinių eilučių generavimas
    # -----------------------------
    if gen:
        df = combined.filter(pl.col("report_period").is_in(periods_selected))

        # --- Prijungiame įmonių klasifikatorių (expected_registry.csv) ---
        reg = pd.read_csv("data/expected_registry.csv") 
        reg_pl = pl.from_pandas(reg)
        
        df = df.join( 
            pl.from_pandas(reg), 
            on="reporter_id", 
            how="left" 
        )

        # --- Paruošiame laukus TIME_SERIES_CODE generavimui ---
        df = df.with_columns([
            (
                pl.col("total_amount").cast(pl.Float64) *
                pl.col("currency").map_elements(lambda c: fx_map.get(c, 1.0))
            ).alias("value_eur"),

            pl.col("reporter_id").alias("_reporter"), 
            pl.col("country").alias("_country"), # iš registry 
            pl.col("sector").alias("_sector"), # iš registry 
            pl.col("payment_type").alias("_ptype"), 
            pl.col("channel").alias("_channel"), 
            pl.col("report_period").alias("_period"),
        ])

        grouped = (
            df.group_by(["_period", "_reporter", "_country", "_ptype", "_channel"])
              .agg(pl.col("value_eur").sum())
              .sort(["_period", "_reporter"])
        )

        g = grouped.to_pandas()

        STAT, FREQ, UNIT = "AST", "M", "EUR"
        codes, obs, conf = [], [], []

        for _, r in g.iterrows():
            rep = clean_code(r["_reporter"], 12)
            ctry = clean_code(r["_country"], 3)
            ptype = map_payment_type(r["_ptype"])
            channel = map_channel(r["_channel"])

            code = f"{STAT}.{FREQ}.{rep}.{ctry}.{ptype}.{channel}.{UNIT}"
            codes.append(code)
            obs.append("A") # A = Normalus / patvirtintas 
            conf.append("C") # C = Confidential (subjektų lygio duomenys)

        out = pd.DataFrame({
            "TIME_SERIES_CODE": codes,
            "VALUE": g["value_eur"].round(2),
            "OBS_STATUS": obs,
            "CONF_STATUS": conf,
            "PERIOD": g["_period"],
        })

        out.index = out.index + 1
        st.session_state["stats_df_pd"] = out

    # -----------------------------
    # 6) Rezultato rodymas
    # -----------------------------
    out = st.session_state.get("stats_df_pd", None)

    if out is None:
        st.info("Paspauskite 'Generuoti statistiką'.")
        st.stop()

    st.subheader("Sugeneruota statistika (subjektų lygis)")

    # --- STATISTIKOS LENTELĖ ---
    st.dataframe(
        out,
        use_container_width=True,
        height=min(700, 40 + 35 * len(out))
    )

    # --- ATSISIŲSTI MYGTUKAS (IŠKART PO LENTELĖS) ---
    st.download_button(
        "Atsisiųsti statistiką - subjektų lygis (CSV)",
        data=out.reset_index(drop=True).to_csv(index=False).encode("utf-8"),
        file_name=f"statistics_{'-'.join(periods_selected)}.csv",
        mime="text/csv"
    )

    # --- KODŲ PAAIŠKINIMAI (ŽEMIAU, SUBTILIAI) ---
    with st.expander("Kodų paaiškinimai (Payment Type / Channel)"):
        st.markdown(
            """
            <div style='font-size: 13px; line-height: 1.4;'>

            **Payment Type (Mokėjimo tipas)**  
            • **CP** – Card payment *(Mokėjimas kortele)*  
            • **CT** – Credit transfer *(Pavedimas)*  
            • **CW** – Cash withdrawal *(Grynųjų išėmimas)*  
            • **DD** – Direct debit *(Tiesioginis nurašymas)*  
            • **EM** – E-money payment *(E-pinigų mokėjimas)*  
            <br>
            **Channel (Kanalas)**  
            • **ONL** – Online *(Internetu)*  
            • **MOB** – Mobile *(Mobilioji programėlė)*  
            • **ATM** – ATM *(Bankomatas)*  
            • **POS** – Point of sale *(Atsiskaitymo terminalas)*  

            </div>
            """,
            unsafe_allow_html=True
        )


# -----------------------------
# Page: Sektorių statistika
# -----------------------------
if page == "Sektorių statistika":
    import pandas as pd
    import hashlib

    st.title("AST Statistika – sektorių lygis")

    combined = st.session_state.get("combined_df", None)
    registry_pd = st.session_state.get("report_registry_pd", None)

    if combined is None or combined.height == 0:
        st.warning("Nėra duomenų. Grįžk į Ataskaitų skiltį ir pažymėk ataskaitas.")
        st.stop()

    # -----------------------------
    # 1) Pasirinktos ataskaitos
    # -----------------------------
    st.subheader("Pasirinktos ataskaitos")

    if registry_pd is None or "include_in_stats" not in registry_pd.columns:
        st.error("Nėra ataskaitų registro. Grįžk į Ataskaitų skiltį.")
        st.stop()

    selected = registry_pd[registry_pd["include_in_stats"] == True].copy()

    if selected.empty:
        st.info("Nėra pažymėtų ataskaitų. Grįžk į Ataskaitų skiltį ir pažymėk 'Įtraukti į statistiką'.")
        st.stop()

    column_translations = {
        "report_file": "Ataskaitos failas",
        "reporter_name": "Pranešėjas",
        "report_status": "Statusas",
        "report_period": "Periodas",
        "received_at": "Gauta",
    }

    cols = ["report_file", "reporter_name", "report_status", "report_period", "received_at"]
    selected = selected[cols].rename(columns=column_translations).reset_index(drop=True)
    selected.index = selected.index + 1

    st.dataframe(
        selected,
        use_container_width=True,
        height=min(400, 40 + 35 * len(selected))
    )

    st.divider()

    # -----------------------------
    # 2) Periodų pasirinkimas
    # -----------------------------
    periods_all = (
        combined.select(pl.col("report_period"))
        .unique()
        .sort("report_period")
        .to_series()
        .to_list()
    )

    default_periods = periods_all[-1:] if periods_all else []

    periods_selected = st.multiselect(
        "Skaičiuoti statistiką (sektorių lygyje) už periodą(-us)",
        options=periods_all,
        default=default_periods
    )

    gen = st.button("Generuoti statistiką (sektorių lygyje)", type="primary")

    if not periods_selected:
        st.info("Pasirinkite bent vieną periodą.")
        st.stop()

    # -----------------------------
    # 3) Valiutų kursai
    # -----------------------------
    fx_df = pd.read_csv("data/fx_rates.csv")
    fx_map = dict(zip(fx_df["currency"], fx_df["rate_to_eur"]))

    # -----------------------------
    # 4) Mapping funkcijos
    # -----------------------------
    payment_type_map = {
        "CARD_PAYMENT": "CP",
        "CREDIT_TRANSFER": "CT",
        "CASH_WITHDRAWAL": "CW",
        "DIRECT_DEBIT": "DD",
        "E_MONEY_PAYMENT": "EM",
    }

    channel_map = {
        "ONLINE": "ONL",
        "MOBILE": "MOB",
        "ATM": "ATM",
        "POS": "POS",
    }

    def map_payment_type(x): return payment_type_map.get((x or "").upper(), "UN")
    def map_channel(x): return channel_map.get((x or "").upper(), "UNK")

    # -----------------------------
    # 5) Statistinių eilučių generavimas
    # -----------------------------
    if gen:
        df = combined.filter(pl.col("report_period").is_in(periods_selected))

        # Prijungiame įmonių klasifikatorių
        reg = pd.read_csv("data/expected_registry.csv")
        reg_pl = pl.from_pandas(reg)

        df = df.join(reg_pl, on="reporter_id", how="left")

        df = df.with_columns([
            (
                pl.col("total_amount").cast(pl.Float64) *
                pl.col("currency").map_elements(lambda c: fx_map.get(c, 1.0))
            ).alias("value_eur"),

            pl.col("sector").alias("_sector"),
            pl.col("country").alias("_country"),
            pl.col("payment_type").alias("_ptype"),
            pl.col("channel").alias("_channel"),
            pl.col("report_period").alias("_period"),
        ])

        grouped = (
            df.group_by(["_period", "_sector", "_country", "_ptype", "_channel"])
              .agg([
                  pl.col("value_eur").sum().alias("value_eur"),
                  pl.col("reporter_id").n_unique().alias("n_subj")
              ])
              .sort(["_period", "_sector"])
        )

        g = grouped.to_pandas()

        STAT, FREQ, UNIT = "AST", "M", "EUR"
        codes, obs, conf = [], [], []

        for _, r in g.iterrows():
            sector = r["_sector"]
            ctry = r["_country"]
            ptype = map_payment_type(r["_ptype"])
            channel = map_channel(r["_channel"])

            code = f"{STAT}.{FREQ}.{sector}.{ctry}.{ptype}.{channel}.{UNIT}"
            codes.append(code)

            obs.append("A")

            n = r["n_subj"]
            if n >= 3:
                conf.append("F")
            elif n == 2:
                conf.append("E")
            else:
                conf.append("C")

        out = pd.DataFrame({
            "TIME_SERIES_CODE": codes,
            "VALUE": g["value_eur"].round(2),
            "OBS_STATUS": obs,
            "CONF_STATUS": conf,
            "PERIOD": g["_period"],
            "SUBJECTS_IN_SECTOR": g["n_subj"]
        })

        out.index = out.index + 1
        st.session_state["sector_stats_df"] = out

    # -----------------------------
    # 6) Rezultato rodymas
    # -----------------------------
    out = st.session_state.get("sector_stats_df", None)

    if out is None:
        st.info("Paspauskite 'Generuoti statistiką'.")
        st.stop()

    st.subheader("Sugeneruota statistika (sektorių lygis)")

    st.dataframe(
        out,
        use_container_width=True,
        height=min(700, 40 + 35 * len(out))
    )

    st.download_button(
        "Atsisiųsti statistiką - sektorių lygis (CSV)",
        data=out.reset_index(drop=True).to_csv(index=False).encode("utf-8"),
        file_name=f"sector_statistics_{'-'.join(periods_selected)}.csv",
        mime="text/csv"
    )

    with st.expander("Kodų paaiškinimai (Payment Type / Channel / Sector / Confidentiality)"):
        st.markdown(
            """
            <div style='font-size: 13px; line-height: 1.4;'>

            ### **Sector (Sektorius)**
            • **PAY** – Payment institutions *(Mokėjimų įstaigos)*  
            • **EMI** – Electronic money institutions *(Elektroninių pinigų įstaigos)*  
            • **FIN** – Fintech service providers *(Finansinių technologijų paslaugų teikėjai)*  
            • **XBD** – Cross‑Baltic operators *(Kryžminiai Baltijos operatoriai)*  
            <br>
            ### **CONF_STATUS (Konfidencialumo statusas)**  
            • **C** – Confidential *(Konfidencialu; 1 subjektas sektoriuje)*  
            • **E** – Exclusive *(Išskirtinai konfidencialu; 2 subjektai sektoriuje)*  
            • **F** – Free *(Viešinama; ≥3 subjektai sektoriuje)*  

            </div>
            """,
            unsafe_allow_html=True
        )


# -----------------------------
# Page: Validavimas (SEKTORIŲ)
# -----------------------------
if page == "Validavimas":
    import pandas as pd
    import numpy as np

    st.title("🔍 Sektorių statistikos validavimas")

    sect_df = st.session_state.get("sector_stats_df", None)
    registry = pd.read_csv("data/expected_registry.csv")

    if sect_df is None or len(sect_df) == 0:
        st.warning("Nėra sugeneruotos sektorių statistikos. Eik į 'Sektorių statistika' ir sugeneruok duomenis.")
        st.stop()

    run = st.button("Paleisti validavimą", type="primary")

    if not run:
        st.info("Paspausk **Paleisti validavimą**.")
        st.stop()

    # Helperis
    def add_issue(issues, severity, rule_id, message, code=None, period=None, value=None, explanation=None):
        issues.append({
            "SEVERITY": severity,
            "RULE": rule_id,
            "MESSAGE": message,
            "TIME_SERIES_CODE": "" if code is None else str(code),
            "PERIOD": "" if period is None else str(period),
            "VALUE": "" if value is None else value,
            "EXPLANATION": explanation or ""
        })

    issues = []
    df = sect_df.reset_index(drop=True).copy()

    # -----------------------------------------
    # R1 – Privalomi stulpeliai
    # -----------------------------------------
    required_cols = ["TIME_SERIES_CODE", "VALUE", "PERIOD", "CONF_STATUS", "OBS_STATUS", "SUBJECTS_IN_SECTOR"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        add_issue(
            issues, "ERROR", "R1",
            f"Trūksta privalomų stulpelių: {', '.join(missing)}",
            explanation="Šie stulpeliai būtini SDMX ir viešinimui."
        )

    # -----------------------------------------
    # R2 – TIME_SERIES_CODE struktūra
    # -----------------------------------------
    parts = df["TIME_SERIES_CODE"].astype(str).str.split(".")
    wrong = parts.apply(lambda x: len(x) != 7)
    for _, r in df[wrong].iterrows():
        add_issue(
            issues, "ERROR", "R2",
            "TIME_SERIES_CODE turi turėti 7 dalis",
            r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
            explanation="Kodas turi būti formatu AST.M.<sector>.<country>.<ptype>.<channel>.EUR"
        )

    # -----------------------------------------
    # R3 – Allowed values
    # -----------------------------------------
    allowed_stat = {"AST"}
    allowed_freq = {"M"}
    allowed_unit = {"EUR"}
    allowed_country = {"LT", "LV", "EE"}
    allowed_ptype = {"CP", "CT", "CW", "DD", "EM"}
    allowed_channel = {"ONL", "MOB", "ATM", "POS"}
    allowed_sectors = set(registry["sector"])

    for _, r in df.iterrows():
        p = r["TIME_SERIES_CODE"].split(".")
        if len(p) != 7:
            continue

        stat, freq, sector, ctry, ptype, channel, unit = p

        if stat not in allowed_stat:
            add_issue(issues, "ERROR", "R3", f"Neleistinas STAT: {stat}", r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                      explanation="STAT turi būti AST.")
        if freq not in allowed_freq:
            add_issue(issues, "ERROR", "R3", f"Neleistinas FREQ: {freq}", r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                      explanation="FREQ turi būti M (monthly).")
        if sector not in allowed_sectors:
            add_issue(issues, "ERROR", "R3", f"Neleistinas sektorius: {sector}", r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                      explanation="Sektorius turi būti vienas iš registry.")
        if ctry not in allowed_country:
            add_issue(issues, "ERROR", "R3", f"Neleistinas COUNTRY: {ctry}", r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                      explanation="Šalis turi būti LT, LV arba EE.")
        if ptype not in allowed_ptype:
            add_issue(issues, "ERROR", "R3", f"Neleistinas PAYMENT TYPE: {ptype}", r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                      explanation="Leistini CP, CT, CW, DD, EM.")
        if channel not in allowed_channel:
            add_issue(issues, "ERROR", "R3", f"Neleistinas CHANNEL: {channel}", r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                      explanation="Leistini ONL, MOB, ATM, POS.")
        if unit not in allowed_unit:
            add_issue(issues, "ERROR", "R3", f"Neleistinas UNIT: {unit}", r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                      explanation="UNIT turi būti EUR.")

    # -----------------------------------------
    # R4 – VALUE kokybė
    # -----------------------------------------
    val_num = pd.to_numeric(df["VALUE"], errors="coerce")

    non_numeric = val_num.isna()
    for _, r in df[non_numeric].iterrows():
        add_issue(
            issues, "ERROR", "R4", "VALUE nėra skaičius",
            r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
            explanation="VALUE turi būti skaitinė reikšmė."
        )

    neg = val_num < 0
    for _, r in df[neg].iterrows():
        add_issue(
            issues, "ERROR", "R4", "VALUE neigiamas",
            r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
            explanation="Neigiamos reikšmės negalimos viešinimui."
        )

    # -----------------------------------------
    # R5 – Dublikatai
    # -----------------------------------------
    dup = df.duplicated(subset=["TIME_SERIES_CODE", "PERIOD"], keep=False)
    for _, r in df[dup].iterrows():
        add_issue(
            issues, "ERROR", "R5", "Dublikuojasi TIME_SERIES_CODE + PERIOD",
            r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
            explanation="Kiekviena serija turi būti unikali."
        )

    # -----------------------------------------
    # R6 – PERIOD formatas YYYY-MM
    # -----------------------------------------
    for _, r in df.iterrows():
        period = str(r["PERIOD"])
        if not (len(period) == 7 and period[4] == "-" and period[:4].isdigit() and period[5:].isdigit()):
            add_issue(
                issues, "ERROR", "R6", f"Neteisingas PERIOD formatas: {period}",
                r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                explanation="Periodas turi būti YYYY-MM formatu."
            )

    # -----------------------------------------
    # R7 – OBS_STATUS = A
    # -----------------------------------------
    wrong_obs = df["OBS_STATUS"] != "A"
    for _, r in df[wrong_obs].iterrows():
        add_issue(
            issues, "ERROR", "R7", "OBS_STATUS turi būti A",
            r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
            explanation="OBS_STATUS šiuo metu visada turi būti A."
        )

    # -----------------------------------------
    # R8 – CONF_STATUS logika
    # -----------------------------------------
    for _, r in df.iterrows():
        n = r["SUBJECTS_IN_SECTOR"]
        expected = "F" if n >= 3 else ("E" if n == 2 else "C")
        if r["CONF_STATUS"] != expected:
            add_issue(
                issues, "ERROR", "R8",
                f"Neteisingas CONF_STATUS: {r['CONF_STATUS']} (turi būti {expected})",
                r["TIME_SERIES_CODE"], r["PERIOD"], r["VALUE"],
                explanation="CONF_STATUS turi atitikti subjektų skaičių sektoriuje."
            )

    # -----------------------------------------
    # Rezultatai
    # -----------------------------------------
    results = pd.DataFrame(issues)

    # 🔥 ČIA SVARBIAUSIA EILUTĖ
    st.session_state["validation_results"] = results

    if len(results) == 0:
        st.success("🎉 Klaidų nerasta!")
        st.stop()

    st.subheader("Validavimo rezultatai")

    err_cnt = (results["SEVERITY"] == "ERROR").sum()
    warn_cnt = (results["SEVERITY"] == "WARNING").sum()

    c1, c2 = st.columns(2)
    c1.metric("❌ Errors", err_cnt)
    c2.metric("⚠️ Warnings", warn_cnt)

    results_display = results.copy()
    results_display["MESSAGE"] = results_display.apply(
        lambda row: f"{row['MESSAGE']}  \n💡 *{row['EXPLANATION']}*", axis=1
    )

    st.dataframe(results_display[["SEVERITY", "RULE", "MESSAGE", "TIME_SERIES_CODE", "PERIOD", "VALUE"]],
                 use_container_width=True)


# -----------------------------
# Page: SDMX eksportas
# -----------------------------
if page == "SDMX":
    import pandas as pd
    from xml.dom import minidom
    from datetime import datetime
    import html

    st.title("📦 SDMX formavimas")

    # -----------------------------
    # 1. Patikrinam ar yra sektorių statistika
    # -----------------------------
    df = st.session_state.get("sector_stats_df", None)
    if df is None or len(df) == 0:
        st.warning("Nesugeneruota statistika sektorių lygyje. Pirmiausia sugeneruok statistiką.")
        st.stop()

    # -----------------------------
    # 2. Patikrinam validavimo rezultatus
    # -----------------------------
    validation_results = st.session_state.get("validation_results", None)

    if validation_results is None:
        st.info("Neatliktas validavimas.")
        force = st.checkbox("Generuoti SDMX be validavimo")
        if not force:
            st.stop()

    elif validation_results.empty:
        st.success("Validavimas įvykdytas. Klaidų nerasta. Galima saugiai generuoti SDMX.")

    else:
        if "SEVERITY" not in validation_results.columns:
            st.success("Validavimas įvykdytas. Klaidų nerasta. Galima saugiai generuoti SDMX.")
        else:
            errors_count = (validation_results["SEVERITY"] == "ERROR").sum()
            if errors_count > 0:
                st.error(f"Rasta validavimo klaidų. Prieš generuojant SDMX, rekomenduojama ištaisyti klaidas.")
                force = st.checkbox("Generuoti SDMX nepaisant klaidų")
                if not force:
                    st.stop()
            else:
                st.success("Validavimas įvykdytas. Klaidų nerasta. Galima saugiai generuoti SDMX.")

    # -----------------------------
    # 3. SDMX HEADER parametrai
    # -----------------------------
    dataset_id = "AST_M_PAYMENTS"
    agency_id = "LB"
    version = "1.0"
    prepared = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    structure_ref = "LB:PAYMENTS_DSD(1.0)"
    dataset_name = "Aggregated Payment Statistics"

    st.subheader("SDMX header santrauka")
    header_preview = pd.DataFrame([
        {"Laukas": "Dataset ID", "Reikšmė": dataset_id},
        {"Laukas": "Agency ID", "Reikšmė": agency_id},
        {"Laukas": "Version", "Reikšmė": version},
        {"Laukas": "Prepared", "Reikšmė": prepared},
        {"Laukas": "Structure", "Reikšmė": structure_ref},
        {"Laukas": "Name", "Reikšmė": dataset_name},
    ])
    st.table(header_preview)

    # -----------------------------
    # 4. SDMX XML generavimo funkcija
    # -----------------------------
    def build_sdmx_xml(df: pd.DataFrame) -> str:
        lines = []
        lines.append('<?xml version="1.0" encoding="UTF-8"?>')
        lines.append('<mes:StructureSpecificData '
                     'xmlns:mes="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message" '
                     'xmlns:gen="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/data/generic" '
                     'xmlns:com="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common">')

        # HEADER
        lines.append("  <mes:Header>")
        lines.append(f"    <mes:ID>{dataset_id}</mes:ID>")
        lines.append("    <mes:Test>false</mes:Test>")
        lines.append(f"    <mes:Prepared>{prepared}</mes:Prepared>")
        lines.append(f"    <mes:Sender id=\"{agency_id}\"><com:Name xml:lang=\"en\">{agency_id}</com:Name></mes:Sender>")
        lines.append("    <mes:Receiver id=\"ALL\"/>")
        lines.append("    <mes:Structure>")
        lines.append(f"      <com:StructureRef>{structure_ref}</com:StructureRef>")
        lines.append("    </mes:Structure>")
        lines.append(f"    <mes:Name xml:lang=\"en\">{dataset_name}</mes:Name>")
        lines.append("  </mes:Header>")

        # DATASET
        lines.append("  <mes:DataSet>")

        for code, g in df.groupby("TIME_SERIES_CODE"):
            parts = str(code).split(".")
            if len(parts) != 7:
                continue

            stat, freq, sector, country, ptype, channel, unit = parts

            lines.append(
                f'    <gen:Series FREQ="{freq}" SECTOR="{sector}" REF_AREA="{country}" '
                f'PTYPE="{ptype}" CHANNEL="{channel}" UNIT="{unit}">'
            )

            for _, r in g.iterrows():
                period = str(r["PERIOD"])
                value = r["VALUE"]
                conf = r.get("CONF_STATUS", "")
                obs_status = r.get("OBS_STATUS", "")

                lines.append(
                    f'      <gen:Obs TIME_PERIOD="{period}" OBS_VALUE="{value}" '
                    f'CONF_STATUS="{conf}" OBS_STATUS="{obs_status}"/>'
                )

            lines.append("    </gen:Series>")

        lines.append("  </mes:DataSet>")
        lines.append("</mes:StructureSpecificData>")

        raw_xml = "\n".join(lines)

        # Pretty formatting
        parsed = minidom.parseString(raw_xml)

        def remove_whitespace_nodes(node):
            for child in list(node.childNodes):
                if child.nodeType == child.TEXT_NODE and child.data.strip() == "":
                    node.removeChild(child)
                elif child.hasChildNodes():
                    remove_whitespace_nodes(child)

        remove_whitespace_nodes(parsed)

        pretty_xml = parsed.toprettyxml(indent="  ")
        pretty_xml = "\n".join([line for line in pretty_xml.split("\n") if line.strip() != ""])

        return pretty_xml

    # -----------------------------
    # 5. SDMX XML peržiūra ir atsisiuntimas
    # -----------------------------
    st.subheader("SDMX failo peržiūra")

    if st.button("Generuoti SDMX"):
        xml_text = build_sdmx_xml(df)
        st.session_state["sdmx_xml"] = xml_text

    xml_text = st.session_state.get("sdmx_xml", None)

    if xml_text:

        import html
        escaped_xml = html.escape(xml_text)

        # GitHub-style scrollable XML viewer
        st.markdown(
            f"""
            <div style="
                max-height: 480px;
                overflow-y: auto;
                overflow-x: auto;
                background: #f6f8fa;
                border: 1px solid #d0d7de;
                border-radius: 6px;
                padding: 16px;
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
                font-size: 13px;
                line-height: 1.45;
                white-space: pre;
                color: #24292f;
                box-shadow: inset 0 1px 2px rgba(0,0,0,0.05);
            ">
            {escaped_xml}
            </div>
            """,
            unsafe_allow_html=True
        )

        # Tarpelis prieš mygtuką
        st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

        st.download_button(
            "📥 Atsisiųsti SDMX failą",
            data=xml_text.encode("utf-8"),
            file_name="payments_sdmx.xml",
            mime="application/xml"
        )

    # -----------------------------
    # 6. DSD paaiškinimas
    # -----------------------------
    with st.expander("📘 PAYMENTS_DSD(1.0) dimensijos ir kodai"):
        st.markdown("""
### **Pagrindinės dimensijos**

**FREQ** – dažnis  
- `M` – mėnesiniai duomenys  

**SECTOR** – sektorius  
- `PAY` – mokėjimo įstaigos  
- `EMI` – elektroninių pinigų įstaigos  
- `FIN` – kitos finansų įstaigos  
- `XBD` – kiti subjektai  

**REF_AREA** – šalis  
- `LT`, `LV`, `EE`  

**PTYPE** – mokėjimo tipas  
- `CP`, `CT`, `CW`, `DD`, `EM`  

**CHANNEL** – kanalas  
- `ONL`, `MOB`, `ATM`, `POS`  

**UNIT** – mato vienetas  
- `EUR`  

### **Stebėjimo atributai**

**CONF_STATUS** – konfidencialumo statusas  
**OBS_STATUS** – stebėjimo statusas  
""")
