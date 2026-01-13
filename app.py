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
# Sidebar navigation
# -----------------------------
st.sidebar.title("Navigacija")
page = st.sidebar.radio(
    "Pasirink skyrių",
    ["Ataskaitos", "Statistika", "Validavimas", "SDMX"],
)

st.sidebar.divider()
st.sidebar.caption("Mini Stat UI • MVP")


# -----------------------------
# Page: Ataskaitos
# -----------------------------
if page == "Ataskaitos":
    import pandas as pd

    st.title("Ataskaitos")

    expected_reports = [
        "report_A.csv", "report_B.csv", "report_C.csv", "report_D.csv", "report_E.csv",
        "report_F.csv", "report_G.csv", "report_H.csv", "report_I.csv", "report_J.csv",
    ]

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
        if s == "VALID":
            return "🟩 VALID"
        if s == "INVALID":
            return "🟥 INVALID"
        if s == "PENDING":
            return "🟨 PENDING"
        if s == "WITHDRAWN":
            return "⬛ WITHDRAWN"
        if s == "MISSING":
            return "⬜ MISSING"
        return f"⬜ {s or 'UNKNOWN'}"

    def collect_periods_from_existing_files():
        periods = set()
        for name in expected_reports:
            p = find_report_path(name)
            if p is not None:
                rp, _rs, _rep = read_meta(p)
                if rp:
                    periods.add(rp)
        return sorted(periods) if periods else []

    def build_registry_pd():
        import pandas as pd

        expected_path = DATA_DIR / "expected_registry.csv"

        # 1) Užkraunam "expected registry" (kas turėjo pateikti)
        if expected_path.exists():
            exp = pd.read_csv(expected_path)

            # Normalizuojam stulpelius
            if "expected_period" not in exp.columns:
                exp["expected_period"] = ""
            if "reporter_id" not in exp.columns:
                exp["reporter_id"] = ""
            if "reporter_name" not in exp.columns:
                exp["reporter_name"] = ""
            if "report_file" not in exp.columns:
                if "file" in exp.columns:
                    exp["report_file"] = exp["file"]
                else:
                    raise ValueError("expected_registry.csv turi turėti stulpelį report_file")

            expected_reports_local = exp["report_file"].astype(str).tolist()
        else:
            # fallback: jei nėra expected_registry.csv, naudokim seną expected_reports
            exp = pd.DataFrame({
                "report_file": expected_reports,
                "reporter_id": [""] * len(expected_reports),
                "reporter_name": [""] * len(expected_reports),
                "expected_period": [""] * len(expected_reports),
            })
            expected_reports_local = expected_reports

        # 2) Surenkam faktinę būseną iš failų (jei failas egzistuoja)
        rows = []
        for name in expected_reports_local:
            # expected info
            exp_row = exp[exp["report_file"].astype(str) == str(name)]
            exp_reporter_id = exp_row["reporter_id"].iloc[0] if len(exp_row) else ""
            exp_reporter_name = exp_row["reporter_name"].iloc[0] if len(exp_row) else ""
            exp_period = exp_row["expected_period"].iloc[0] if len(exp_row) else ""

            p = find_report_path(name)

            if p is None:
                # MISSING, bet žinom kas/už ką turėjo pateikti
                rows.append({
                    "report_file": name,
                    "reporter_id": exp_reporter_id,
                    "reporter_name": exp_reporter_name,
                    "received": False,
                    "received_at": "",
                    "report_period": exp_period,
                    "report_status": "MISSING",
                    "status": status_badge("MISSING"),
                    "include_in_stats": False,
                })
                continue

            # Failas yra: skaitom metą iš failo
            rp, rs, reporter_from_file = read_meta(p)
            received_at = received_at_from_file(p)

            reporter_name_final = reporter_from_file if reporter_from_file else exp_reporter_name
            rp_final = rp if rp else exp_period
            rs_final = (rs or "VALID").upper()

            rows.append({
                "report_file": name,
                "reporter_id": exp_reporter_id,
                "reporter_name": reporter_name_final,
                "received": True,
                "received_at": received_at,
                "report_period": rp_final,
                "report_status": rs_final,
                "status": status_badge(rs_final),
                "include_in_stats": False,
            })

        df = pd.DataFrame(rows)

        # 3) Tvarka (gautos pirmiau)
        if "received" in df.columns:
            df = df.sort_values(by=["received", "report_file"], ascending=[False, True]).reset_index(drop=True)

        return df


    # --- Stable editor source ---
    if "report_registry_pd" not in st.session_state or st.session_state["report_registry_pd"] is None:
        st.session_state["report_registry_pd"] = build_registry_pd()

    if "default_selection_applied" not in st.session_state:
        st.session_state["default_selection_applied"] = False

    # ---- Refresh status
    col_refresh, col_spacer = st.columns([1, 6])
    with col_refresh:
        if st.button("Atnaujinti ataskaitas", key="refresh_status_btn"):
            st.session_state["report_registry_pd"] = build_registry_pd()
            st.session_state["default_selection_applied"] = False
            st.success("Ataskaitos atnaujintos.")

    df_all = st.session_state["report_registry_pd"]

    # ---- Newest period
    periods = collect_periods_from_existing_files()
    newest_period = periods[-1] if periods else ""

    # ---- Default selection: VALID + newest period (once)
    if (not st.session_state["default_selection_applied"]) and newest_period:
        df_all["include_in_stats"] = (
            df_all["report_status"].astype(str).str.upper().eq("VALID")
            & df_all["report_period"].astype(str).eq(newest_period)
        )
        st.session_state["default_selection_applied"] = True
        st.session_state["report_registry_pd"] = df_all

    # ---- KPI cards (spalvoti be kvadratėlių)
    total_expected = len(df_all)
    received_cnt = int(df_all["received"].astype(bool).sum())
    valid_cnt = int((df_all["report_status"].astype(str).str.upper() == "VALID").sum())
    invalid_cnt = int((df_all["report_status"].astype(str).str.upper() == "INVALID").sum())
    pending_cnt = int((df_all["report_status"].astype(str).str.upper() == "PENDING").sum())
    withdrawn_cnt = int((df_all["report_status"].astype(str).str.upper() == "WITHDRAWN").sum())
    missing_cnt = int((df_all["report_status"].astype(str).str.upper() == "MISSING").sum())

    st.markdown(
        """
<style>
.kpi-row { display:flex; gap:12px; flex-wrap:wrap; margin-top: 4px; }
.kpi-card { border: 1px solid rgba(120,120,120,0.25); border-radius: 14px; padding: 10px 12px; min-width: 170px; }
.kpi-title { font-size: 12px; opacity: 0.85; margin-bottom: 2px; }
.kpi-value { font-size: 20px; font-weight: 700; line-height: 1.1; }
.kpi-sub { font-size: 12px; opacity: 0.75; margin-top: 2px; }
</style>
""",
        unsafe_allow_html=True
    )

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
  {kpi_card("Gauta ataskaitų", f"{received_cnt}/{total_expected}", f"Naujausias periodas: {newest_period or '-'}", bg="#ffffff08")}
  {kpi_card("VALID", f"{valid_cnt}/{total_expected}", "Patvirtintos", bg="#EAF7EA")}
  {kpi_card("INVALID", f"{invalid_cnt}/{total_expected}", "Gautos su klaidomis", bg="#FBEAEA")}
  {kpi_card("PENDING", f"{pending_cnt}/{total_expected}", "Vis dar tikrinamos", bg="#FFF6E0")}
  {kpi_card("WITHDRAWN", f"{withdrawn_cnt}/{total_expected}", "Atšauktos/Netinkamos", bg="#EFEFEF")}
  {kpi_card("MISSING", f"{missing_cnt}/{total_expected}", "Nepateiktos", bg="#F5F5F5")}
</div>
""",
        unsafe_allow_html=True
    )

    st.divider()
    st.subheader("Ataskaitų sąrašas")

    # ---- Filters (status wider, periods smaller)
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
        df_view = df_view[df_view["report_status"].astype(str).str.upper().isin(status_filter)]

    if period_filter and "(no periods)" not in period_filter:
        df_view = df_view[
            (df_view["report_status"].astype(str).str.upper() == "MISSING")
            | (df_view["report_period"].astype(str).isin(period_filter))
        ]

    # ---- Numeracija nuo 1 registry lentelei
    df_view = df_view.reset_index(drop=True)
    df_view.index = df_view.index + 1

    edited_view = st.data_editor(
        df_view,
        use_container_width=True,
        hide_index=False,  # <- rodom numeraciją
        disabled=["report_file", "reporter_name", "received", "received_at", "report_period", "report_status", "status"],
        column_order=["report_file", "reporter_name", "status", "report_period", "received_at", "include_in_stats"],
        column_config={
            "status": st.column_config.TextColumn("Status"),
            "include_in_stats": st.column_config.CheckboxColumn("Include in stats"),
        },
        key="registry_editor",
    )

    # ---- Save checkbox changes back to df_all by report_file (stable)
    edited_map = {row["report_file"]: bool(row["include_in_stats"]) for row in edited_view.to_dict(orient="records")}
    df_all.loc[df_all["report_file"].isin(edited_map.keys()), "include_in_stats"] = (
        df_all.loc[df_all["report_file"].isin(edited_map.keys()), "report_file"].map(edited_map).astype(bool).values
    )
    st.session_state["report_registry_pd"] = df_all

    st.caption("Paaiškinimas: 🟩 - VALID (Patvirtintos); 🟥 - INVALID (Su klaidomis); 🟨 - PENDING (Vis dar tikrinamos); ⬛ - WITHDRAWN (Atšauktos/Netinkamos); ⬜ - MISSING (Nepateiktos)")

    st.divider()

    # ---- Build combined from selection
    selected_files = df_all[df_all["include_in_stats"].astype(bool)]["report_file"].tolist()

    if not selected_files:
        st.info("Pažymėk ataskaitas (Include in stats), kurias nori įtraukti į statistiką.")
        st.session_state["combined_df"] = None
        st.session_state["loaded_files"] = []
        st.session_state["stats"] = None
        st.session_state["validation_summary"] = None
        st.session_state["validation_rows"] = None
        st.session_state["sdmx_xml"] = None
    else:
        combined = load_selected_reports(selected_files)
        if combined is None:
            st.warning("Nepavyko užkrauti pasirinktų ataskaitų į atmintį.")
            st.session_state["combined_df"] = None
            st.session_state["loaded_files"] = []
        else:
            st.session_state["combined_df"] = combined
            st.session_state["loaded_files"] = selected_files
            st.session_state["stats"] = None
            st.session_state["validation_summary"] = None
            st.session_state["validation_rows"] = None
            st.session_state["sdmx_xml"] = None

    # ---- Preview tables (numeracija nuo 1)
    st.subheader("Ataskaitų duomenų peržiūra")

    if st.session_state["combined_df"] is None:
        st.info("Nėra suformuoto duomenų rinkinio (pasirink ataskaitas viršuje).")
    else:
        st.caption(
            f"Pasirinkta ataskaitų: **{len(selected_files)}** | "
            f"Sugeneruota įrašų: **{st.session_state['combined_df'].height}**"
        )

        st.write("**Bendra visų ataskaitų peržiūra**")
        df_preview = st.session_state["combined_df"].head(200).to_pandas().reset_index(drop=True)
        df_preview.index = df_preview.index + 1
        st.dataframe(df_preview, use_container_width=True)

        with st.expander("Ataskaitų duomenys"):
            for fname in selected_files:
                p = find_report_path(fname)
                if p is None:
                    continue
                df_one = pl.read_csv(p)
                rep = df_one.select(pl.first("reporter_name")).item() if "reporter_name" in df_one.columns else ""
                st.write(f"**{fname}** — {rep} — eil.: {df_one.height}")

                df_one_preview = df_one.head(50).to_pandas().reset_index(drop=True)
                df_one_preview.index = df_one_preview.index + 1
                st.dataframe(df_one_preview, use_container_width=True)

# -----------------------------
# Page: Statistika
# -----------------------------
if page == "Statistika":
    import pandas as pd
    import hashlib

    st.title("AST Statistika")

    combined = st.session_state.get("combined_df", None)
    registry_pd = st.session_state.get("report_registry_pd", None)

    if combined is None or combined.height == 0:
        st.warning("Nėra duomenų statistikoms. Pirmiausia Ataskaitų skiltyje pažymėk ataskaitas (Include in stats).")
        st.stop()

    # --- Pasirinktos ataskaitos (faktas) ---
    st.subheader("Pasirinktos ataskaitos")

    if registry_pd is not None and "include_in_stats" in registry_pd.columns:
        sel = registry_pd[registry_pd["include_in_stats"].astype(bool)].copy()
        if len(sel) == 0:
            st.info("Pasirinktų ataskaitų nėra. Grįžk į Ataskaitų skiltį ir pasirink ataskaitas.")
            st.stop()

        cols = [c for c in ["report_file", "reporter_name", "report_status", "report_period", "received_at"] if c in sel.columns]
        sel = sel[cols].reset_index(drop=True)
        sel.index = sel.index + 1

        # Tikslus aukštis be "tuščių eilučių"
        ROW_H, HEADER_H, PAD = 35, 35, 5
        h_sel = HEADER_H + ROW_H * len(sel) + PAD
        h_sel = min(h_sel, 420)

        st.dataframe(sel, use_container_width=True, height=h_sel)
    else:
        st.caption("Pasirinktų ataskaitų registry nerasta (session).")

    st.divider()

    # --- Periodai: leidžiam rinktis kelis ---
    st.subheader("Parametrai")

    if "report_period" not in combined.columns:
        st.error("combined_df neturi report_period stulpelio. Patikrink sample CSV struktūrą.")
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
        "Skaičiuoti statistiką už periodą(-us)",
        options=periods_all,
        default=default_periods
    )

    gen = st.button("Generuoti statistiką", type="primary")

    if not periods_selected:
        st.info("Pasirink bent vieną periodą.")
        st.stop()

    # Skaičiuojam tik paspaudus (arba jei jau yra sugeneruota ir periodai tie patys)
    if "stats_df_pd" not in st.session_state:
        st.session_state["stats_df_pd"] = None
    if "stats_periods_selected" not in st.session_state:
        st.session_state["stats_periods_selected"] = None

    if not gen and st.session_state["stats_df_pd"] is None:
        st.caption("Pasirink periodą(-us) ir spausk **Generuoti statistiką**.")
        st.stop()

    # --- Mapping funkcijos (kaip sutarėm) ---
    def clean_code(x: str, max_len: int = 12) -> str:
        x = "" if x is None else str(x)
        x = x.strip().replace(" ", "_").replace(".", "_")
        return x[:max_len] if x else "UNK"

    def map_lds(asset_class: str) -> str:
        ac = (asset_class or "").lower()
        if "loan" in ac:
            return "L"
        if "depos" in ac:
            return "D"
        if "secur" in ac or "bond" in ac:
            return "S"
        return "O"

    def map_segment(segment: str) -> str:
        s = (segment or "").upper()
        known = {"SME","HSH","RSD","GRM","CNS","CRP","EQY"}
        return s if s in known else "UNK"

    def map_activity(activity: str) -> str:
        a = (activity or "").upper()
        return a if a in {"B","T"} else "B"

    def pick_obs_status(code: str) -> str:
        h = int(hashlib.md5(code.encode("utf-8")).hexdigest(), 16)
        return ["A", "B", "L", "K"][h % 4]

    def pick_conf_status(code: str) -> str:
        h = int(hashlib.sha1(code.encode("utf-8")).hexdigest(), 16)
        return ["C", "E", "T"][h % 3]

    # --- Generavimas ---
    if gen or (st.session_state["stats_df_pd"] is not None and st.session_state["stats_periods_selected"] != periods_selected):
        df = combined.filter(pl.col("report_period").is_in(periods_selected))

        needed = ["amount_eur", "asset_class", "country", "report_period"]
        for c in needed:
            if c not in df.columns:
                st.error(f"Nerandu stulpelio `{c}` duomenyse. Patikrink sample CSV struktūrą.")
                st.stop()

        reporter_col = (
            pl.col("reporter_id").cast(pl.Utf8).fill_null("RUNK")
            if "reporter_id" in df.columns else
            pl.col("reporter_name").cast(pl.Utf8).fill_null("RUNK")
            if "reporter_name" in df.columns else
            pl.lit("RUNK")
        )

        activity_col = pl.col("activity").cast(pl.Utf8).fill_null("B") if "activity" in df.columns else pl.lit("B")
        segment_col = pl.col("segment").cast(pl.Utf8).fill_null("UNK") if "segment" in df.columns else pl.lit("UNK")

        enriched = df.with_columns([
            reporter_col.alias("_reporter"),
            pl.col("country").cast(pl.Utf8).fill_null("XX").alias("_country"),
            pl.col("asset_class").cast(pl.Utf8).fill_null("OTH").alias("_asset_class"),
            activity_col.alias("_activity"),
            segment_col.alias("_segment"),
            pl.col("report_period").cast(pl.Utf8).alias("_period"),
        ])

        # Įtraukiam periodą į group_by, kad gautume atskiras sumas kiekvienam periodui
        grouped = (
            enriched
            .group_by(["_period", "_reporter", "_country", "_asset_class", "_segment", "_activity"])
            .agg(pl.col("amount_eur").sum().alias("value"))
            .sort(["_period", "_reporter", "_country"])
        )

        g = grouped.to_pandas()

        STAT, FREQ, UNIT = "AST", "M", "EUR"
        codes, obs, conf = [], [], []

        for _, r in g.iterrows():
            rep = clean_code(r["_reporter"], 12)
            ctry = clean_code(r["_country"], 3)
            lds = map_lds(r["_asset_class"])
            seg = map_segment(r["_segment"])
            act = map_activity(r["_activity"])

            code = f"{STAT}.{FREQ}.{rep}.{ctry}.{lds}.{seg}.{act}.{UNIT}"
            codes.append(code)
            obs.append(pick_obs_status(code))
            conf.append(pick_conf_status(code))

        out = pd.DataFrame({
            "TIME_SERIES_CODE": codes,
            "VALUE": g["value"].round(2),
            "OBS_STATUS": obs,
            "CONF_STATUS": conf,
            "PERIOD": g["_period"],
        })

        out = out.reset_index(drop=True)
        out.index = out.index + 1

        st.session_state["stats_df_pd"] = out
        st.session_state["stats_periods_selected"] = list(periods_selected)

    out = st.session_state["stats_df_pd"]
    if out is None or len(out) == 0:
        st.warning("Statistikos dar nėra. Paspausk **Generuoti statistiką**.")
        st.stop()

    st.subheader("Sugeneruota statistika")

    # Tikslus aukštis (be tuščių eilučių)
    ROW_H, HEADER_H, PAD = 35, 35, 5
    h_out = HEADER_H + ROW_H * len(out) + PAD
    h_out = min(h_out, 700)

    st.dataframe(out, use_container_width=True, height=h_out)

    st.download_button(
        "Atsisiųsti statistiką kaip CSV",
        data=out.reset_index(drop=True).to_csv(index=False).encode("utf-8"),
        file_name=f"statistics_{'-'.join(periods_selected)}.csv",
        mime="text/csv"
    )

# -----------------------------
# Page: Validavimas
# -----------------------------
if page == "Validavimas":
    import pandas as pd
    import numpy as np

    st.title("Validavimo taisyklės")

    stats_df = st.session_state.get("stats_df_pd", None)

    if stats_df is None or len(stats_df) == 0:
        st.warning("Nėra sugeneruotos statistikos. Eik į 'Statistika' ir paspausk 'Generuoti statistiką'.")
        st.stop()

    # stats_df pas mus yra pandas DataFrame su index nuo 1 (display), bet validacijoms geriau turėti 0..n
    df = stats_df.reset_index(drop=True).copy()

    st.caption(f"Statistikos eilučių: {len(df)}")

    run = st.button("Paleisti validavimą", type="primary")

    if not run and st.session_state.get("validation_results_pd", None) is None:
        st.caption("Paspausk **Paleisti validavimą**.")
        st.stop()

    def add_issue(issues, severity, rule_id, message, code=None, period=None, value=None):
        issues.append({
            "SEVERITY": severity,   # ERROR / WARNING
            "RULE": rule_id,
            "MESSAGE": message,
            "TIME_SERIES_CODE": "" if code is None else str(code),
            "PERIOD": "" if period is None else str(period),
            "VALUE": "" if value is None else value,
        })

    # --- Validacijos taisyklės ---
    if run:
        issues = []

        # 1) Required columns
        required_cols = ["TIME_SERIES_CODE", "VALUE", "PERIOD"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            add_issue(
                issues,
                "ERROR",
                "REQ_COLS",
                f"Trūksta privalomų stulpelių: {', '.join(missing_cols)}"
            )
            # jei trūksta bazinių stulpelių, kitos taisyklės nebeturi prasmės
            results = pd.DataFrame(issues)
            st.session_state["validation_results_pd"] = results
        else:
            # 2) Null/empty checks
            null_code = df["TIME_SERIES_CODE"].isna() | (df["TIME_SERIES_CODE"].astype(str).str.strip() == "")
            if null_code.any():
                bad_rows = df[null_code].head(20)
                for _, r in bad_rows.iterrows():
                    add_issue(issues, "ERROR", "EMPTY_CODE", "TIME_SERIES_CODE yra tuščias", code=r.get("TIME_SERIES_CODE"), period=r.get("PERIOD"), value=r.get("VALUE"))
                add_issue(issues, "ERROR", "EMPTY_CODE_SUM", f"Rasta tuščių TIME_SERIES_CODE: {int(null_code.sum())}")

            null_period = df["PERIOD"].isna() | (df["PERIOD"].astype(str).str.strip() == "")
            if null_period.any():
                bad_rows = df[null_period].head(20)
                for _, r in bad_rows.iterrows():
                    add_issue(issues, "ERROR", "EMPTY_PERIOD", "PERIOD yra tuščias", code=r.get("TIME_SERIES_CODE"), period=r.get("PERIOD"), value=r.get("VALUE"))
                add_issue(issues, "ERROR", "EMPTY_PERIOD_SUM", f"Rasta tuščių PERIOD: {int(null_period.sum())}")

            # VALUE numeric
            # (paverčiam į numeric, invalid -> NaN)
            val_num = pd.to_numeric(df["VALUE"], errors="coerce")
            non_numeric = val_num.isna()
            if non_numeric.any():
                bad_rows = df[non_numeric].head(20)
                for _, r in bad_rows.iterrows():
                    add_issue(issues, "ERROR", "VALUE_NAN", "VALUE nėra skaičius (NaN/invalid)", code=r.get("TIME_SERIES_CODE"), period=r.get("PERIOD"), value=r.get("VALUE"))
                add_issue(issues, "ERROR", "VALUE_NAN_SUM", f"Rasta ne skaitinių VALUE: {int(non_numeric.sum())}")

            # 3) TIME_SERIES_CODE format: 8 parts
            # AST.M.REP.CTRY.LDS.SEG.ACT.EUR
            code_series = df["TIME_SERIES_CODE"].astype(str)
            parts = code_series.str.split(".", expand=False)

            wrong_parts = parts.apply(lambda x: len(x) != 8)
            if wrong_parts.any():
                bad = df[wrong_parts].head(30)
                for _, r in bad.iterrows():
                    add_issue(issues, "ERROR", "CODE_PARTS", "TIME_SERIES_CODE turi turėti 8 dalis (AST.M.REP.CTRY.LDS.SEG.ACT.EUR)", code=r.get("TIME_SERIES_CODE"), period=r.get("PERIOD"), value=r.get("VALUE"))
                add_issue(issues, "ERROR", "CODE_PARTS_SUM", f"Netinkamo formato kodų: {int(wrong_parts.sum())}")

            # 4) Allowed values (tik tom eilutėm, kur 8 dalys)
            allowed_stat = {"AST"}
            allowed_freq = {"M"}
            allowed_country = {"LT", "LV", "EE", "XX"}
            allowed_lds = {"L", "D", "S", "O"}
            allowed_seg = {"SME", "HSH", "RSD", "GRM", "CNS", "CRP", "EQY", "UNK"}
            allowed_act = {"B", "T"}
            allowed_unit = {"EUR"}

            def safe_get_part(p, idx):
                try:
                    return p[idx]
                except Exception:
                    return None

            for i, code in enumerate(code_series.tolist()):
                p = code.split(".")
                if len(p) != 8:
                    continue
                stat, freq, rep, ctry, lds, seg, act, unit = p

                if stat not in allowed_stat:
                    add_issue(issues, "ERROR", "CODE_STAT", f"Neleistinas STAT: {stat}", code=code, period=df.loc[i, "PERIOD"], value=df.loc[i, "VALUE"])
                if freq not in allowed_freq:
                    add_issue(issues, "ERROR", "CODE_FREQ", f"Neleistinas FREQ: {freq}", code=code, period=df.loc[i, "PERIOD"], value=df.loc[i, "VALUE"])
                if ctry not in allowed_country:
                    add_issue(issues, "ERROR", "CODE_CTRY", f"Neleistinas COUNTRY: {ctry}", code=code, period=df.loc[i, "PERIOD"], value=df.loc[i, "VALUE"])
                if lds not in allowed_lds:
                    add_issue(issues, "ERROR", "CODE_LDS", f"Neleistinas LDS: {lds}", code=code, period=df.loc[i, "PERIOD"], value=df.loc[i, "VALUE"])
                if seg not in allowed_seg:
                    add_issue(issues, "ERROR", "CODE_SEG", f"Neleistinas SEGMENT: {seg}", code=code, period=df.loc[i, "PERIOD"], value=df.loc[i, "VALUE"])
                if act not in allowed_act:
                    add_issue(issues, "ERROR", "CODE_ACT", f"Neleistinas ACTIVITY: {act}", code=code, period=df.loc[i, "PERIOD"], value=df.loc[i, "VALUE"])
                if unit not in allowed_unit:
                    add_issue(issues, "ERROR", "CODE_UNIT", f"Neleistinas UNIT: {unit}", code=code, period=df.loc[i, "PERIOD"], value=df.loc[i, "VALUE"])

            # 5) Duplicates for (TIME_SERIES_CODE, PERIOD)
            dup_mask = df.duplicated(subset=["TIME_SERIES_CODE", "PERIOD"], keep=False)
            if dup_mask.any():
                dups = df[dup_mask].sort_values(["TIME_SERIES_CODE", "PERIOD"]).head(50)
                for _, r in dups.iterrows():
                    add_issue(issues, "ERROR", "DUP_SERIES", "Dublikuojasi TIME_SERIES_CODE + PERIOD (turi būti unikalus)", code=r.get("TIME_SERIES_CODE"), period=r.get("PERIOD"), value=r.get("VALUE"))
                add_issue(issues, "ERROR", "DUP_SERIES_SUM", f"Dublikatų (TIME_SERIES_CODE, PERIOD): {int(dup_mask.sum())}")

            # 6) Negative values (ERROR)
            if "VALUE" in df.columns:
                val_num = pd.to_numeric(df["VALUE"], errors="coerce")
                neg_mask = val_num < 0
                if neg_mask.any():
                    negs = df[neg_mask].head(30)
                    for _, r in negs.iterrows():
                        add_issue(issues, "ERROR", "NEG_VALUE", "VALUE yra neigiama (šiame MVP laikom kaip klaidą)", code=r.get("TIME_SERIES_CODE"), period=r.get("PERIOD"), value=r.get("VALUE"))
                    add_issue(issues, "ERROR", "NEG_VALUE_SUM", f"Neigiamų VALUE: {int(neg_mask.sum())}")

            # 7) Outliers (WARNING) – paprastas robust check
            val_num = pd.to_numeric(df["VALUE"], errors="coerce").dropna()
            if len(val_num) >= 10:
                med = float(val_num.median())
                if med > 0:
                    out_mask = pd.to_numeric(df["VALUE"], errors="coerce") > (20 * med)
                    if out_mask.any():
                        outs = df[out_mask].head(20)
                        for _, r in outs.iterrows():
                            add_issue(issues, "WARNING", "OUTLIER", "VALUE labai didelė (outlier, >20x median)", code=r.get("TIME_SERIES_CODE"), period=r.get("PERIOD"), value=r.get("VALUE"))
                        add_issue(issues, "WARNING", "OUTLIER_SUM", f"Outlier eilučių: {int(out_mask.sum())}")

            # 8) Too few series (WARNING)
            if len(df) < 10:
                add_issue(issues, "WARNING", "TOO_FEW", f"Labai mažai time series eilučių: {len(df)} (gal per griežti filtrai?)")

            results = pd.DataFrame(issues)
            st.session_state["validation_results_pd"] = results

    results = st.session_state.get("validation_results_pd", pd.DataFrame())

    # --- KPI ---
    err_cnt = 0
    warn_cnt = 0
    if len(results) > 0 and "SEVERITY" in results.columns:
        err_cnt = int((results["SEVERITY"] == "ERROR").sum())
        warn_cnt = int((results["SEVERITY"] == "WARNING").sum())

    uniq_series = 0
    if "TIME_SERIES_CODE" in df.columns and "PERIOD" in df.columns:
        uniq_series = int(df[["TIME_SERIES_CODE", "PERIOD"]].drop_duplicates().shape[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Errors", err_cnt)
    c2.metric("Warnings", warn_cnt)
    c3.metric("Rows checked", len(df))
    c4.metric("Unique series", uniq_series)

    st.divider()

    # --- Results table ---
    st.subheader("Validavimo rezultatai")

    if results is None or len(results) == 0:
        st.success("✅ Klaidos nerastos (pagal esamas taisykles).")
        st.stop()

    severity_filter = st.multiselect(
        "Rodyti",
        options=["ERROR", "WARNING"],
        default=["ERROR", "WARNING"]
    )

    view = results.copy()
    if severity_filter:
        view = view[view["SEVERITY"].isin(severity_filter)]

    view = view.reset_index(drop=True)
    view.index = view.index + 1

    # aukštis, kad nebūtų "tuščių eilučių"
    ROW_H, HEADER_H, PAD = 35, 35, 5
    h = HEADER_H + ROW_H * len(view) + PAD
    h = min(h, 650)

    st.dataframe(view, use_container_width=True, height=h)

    st.download_button(
        "Atsisiųsti validavimo rezultatus (CSV)",
        data=view.reset_index(drop=True).to_csv(index=False).encode("utf-8"),
        file_name="validation_results.csv",
        mime="text/csv"
    )



# -----------------------------
# Page: SDMX
# -----------------------------
if page == "SDMX":
    import pandas as pd
    import os
    from datetime import datetime
    import xml.etree.ElementTree as ET
    from xml.dom import minidom

    st.title("SDMX")

    # ----------------------------
    # Header metaduomenys (UI)
    # ----------------------------
    st.subheader("SDMX metaduomenys (Header)")

    colA, colB, colC, colD = st.columns([1, 1, 1, 1])
    with colA:
        agency_id = st.text_input("Agency ID", value="LT_CB")
    with colB:
        agency_name = st.text_input("Agency name", value="Bank of Lithuania (demo)")
    with colC:
        flow_id = st.text_input("Flow (Dataflow) ID", value="AST_FLOW")
    with colD:
        flow_version = st.text_input("Flow version", value="1.0")

    colE, colF = st.columns([1, 1])
    with colE:
        dsd_id = st.text_input("DSD (DataStructure) ID", value="AST_DSD")
    with colF:
        dsd_version = st.text_input("DSD version", value="1.0")

    st.divider()

    # ----------------------------
    # Source data
    # ----------------------------
    stats_df = st.session_state.get("stats_df_pd", None)
    if stats_df is None or len(stats_df) == 0:
        st.warning("Nėra sugeneruotos statistikos. Eik į 'Statistika' ir paspausk 'Generuoti statistiką'.")
        st.stop()

    # Validavimo rezultatai (jei turi)
    val_res = st.session_state.get("validation_results_pd", None)
    error_cnt = 0
    if isinstance(val_res, pd.DataFrame) and len(val_res) > 0 and "SEVERITY" in val_res.columns:
        error_cnt = int((val_res["SEVERITY"] == "ERROR").sum())

    if error_cnt > 0:
        st.error(f"Yra validavimo ERROR: {error_cnt}. SDMX generavimas paprastai turėtų būti blokuojamas.")
        override = st.checkbox("Vis tiek generuoti (override)")
    else:
        override = True

    df = stats_df.reset_index(drop=True).copy()

    # ----------------------------
    # Period filter (multi)
    # ----------------------------
    if "PERIOD" not in df.columns:
        st.error("Statistika neturi stulpelio PERIOD.")
        st.stop()

    periods_all = sorted(df["PERIOD"].astype(str).unique().tolist())
    default_periods = periods_all[-1:] if periods_all else []
    periods_selected = st.multiselect(
        "Periodai SDMX faile",
        options=periods_all,
        default=default_periods
    )

    if not periods_selected:
        st.info("Pasirink bent vieną periodą.")
        st.stop()

    df = df[df["PERIOD"].astype(str).isin([str(p) for p in periods_selected])].copy()

    # ----------------------------
    # Helpers
    # ----------------------------
    def parse_time_series_code(code: str):
        # AST.M.REP.CTRY.LDS.SEG.ACT.EUR
        if code is None:
            return None
        parts = str(code).split(".")
        if len(parts) != 8:
            return None
        return {
            "STAT": parts[0],
            "FREQ": parts[1],
            "REPORTER": parts[2],
            "COUNTRY": parts[3],
            "LDS": parts[4],
            "SEGMENT": parts[5],
            "ACTIVITY": parts[6],
            "UNIT": parts[7],
        }

    def pretty_xml(elem: ET.Element) -> str:
        rough = ET.tostring(elem, encoding="utf-8")
        reparsed = minidom.parseString(rough)
        return reparsed.toprettyxml(indent="  ")

    # ----------------------------
    # SDMX 2.1 GenericData builder
    # ----------------------------
    def build_sdmx_generic(
        data: pd.DataFrame,
        agency_id: str,
        agency_name: str,
        flow_id: str,
        flow_version: str,
        dsd_id: str,
        dsd_version: str
    ) -> str:
        """
        DataFrame columns expected:
        TIME_SERIES_CODE, VALUE, PERIOD, optional OBS_STATUS, CONF_STATUS
        Produces SDMX 2.1 GenericData XML with Header Structure refs:
        - Dataflow (StructureUsage/Ref)
        - DataStructure (Structure/Ref)
        """

        # Namespaces
        NS_MESSAGE = "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"
        NS_GENERIC = "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/data/generic"
        NS_COMMON = "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common"

        ET.register_namespace("mes", NS_MESSAGE)
        ET.register_namespace("gen", NS_GENERIC)
        ET.register_namespace("com", NS_COMMON)

        # Root
        root = ET.Element(f"{{{NS_MESSAGE}}}GenericData")

        # Header
        header = ET.SubElement(root, f"{{{NS_MESSAGE}}}Header")

        ET.SubElement(header, f"{{{NS_COMMON}}}ID").text = f"MINI_STAT_UI_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
        ET.SubElement(header, f"{{{NS_COMMON}}}Test").text = "true"
        ET.SubElement(header, f"{{{NS_COMMON}}}Prepared").text = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

        # Sender (Agency)
        sender = ET.SubElement(header, f"{{{NS_COMMON}}}Sender", attrib={"id": str(agency_id).strip() or "UNKNOWN"})
        ET.SubElement(sender, f"{{{NS_COMMON}}}Name").text = str(agency_name).strip() or "Unknown agency"

        # Structure refs (Flow + DSD)
        structure = ET.SubElement(header, f"{{{NS_MESSAGE}}}Structure")

        # Flow (Dataflow) reference
        usage = ET.SubElement(structure, f"{{{NS_COMMON}}}StructureUsage")
        ET.SubElement(
            usage,
            f"{{{NS_COMMON}}}Ref",
            attrib={
                "id": str(flow_id).strip() or "FLOW",
                "agencyID": str(agency_id).strip() or "UNKNOWN",
                "version": str(flow_version).strip() or "1.0",
                "package": "datastructure",
                "class": "Dataflow",
            },
        )

        # DSD (DataStructure) reference
        struct_ref = ET.SubElement(structure, f"{{{NS_COMMON}}}Structure")
        ET.SubElement(
            struct_ref,
            f"{{{NS_COMMON}}}Ref",
            attrib={
                "id": str(dsd_id).strip() or "DSD",
                "agencyID": str(agency_id).strip() or "UNKNOWN",
                "version": str(dsd_version).strip() or "1.0",
                "package": "datastructure",
                "class": "DataStructure",
            },
        )

        # How to interpret ObsDimension
        ET.SubElement(structure, f"{{{NS_COMMON}}}DimensionAtObservation").text = "TIME_PERIOD"

        # DataSet
        dataset = ET.SubElement(root, f"{{{NS_MESSAGE}}}DataSet")

        # Group into Series by dimensions (without PERIOD)
        series_map = {}

        for _, r in data.iterrows():
            code = r.get("TIME_SERIES_CODE", "")
            dims = parse_time_series_code(code)
            if dims is None:
                # Blogas kodas -> skip (arba galima kelti error)
                continue

            period = str(r.get("PERIOD", ""))
            value = r.get("VALUE", "")

            obs_status = r.get("OBS_STATUS", "")
            conf_status = r.get("CONF_STATUS", "")

            skey = (
                dims["STAT"], dims["FREQ"], dims["REPORTER"], dims["COUNTRY"],
                dims["LDS"], dims["SEGMENT"], dims["ACTIVITY"], dims["UNIT"]
            )

            if skey not in series_map:
                s_el = ET.SubElement(dataset, f"{{{NS_GENERIC}}}Series")

                sk_el = ET.SubElement(s_el, f"{{{NS_GENERIC}}}SeriesKey")
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "STAT", "value": dims["STAT"]})
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "FREQ", "value": dims["FREQ"]})
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "REPORTER", "value": dims["REPORTER"]})
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "COUNTRY", "value": dims["COUNTRY"]})
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "LDS", "value": dims["LDS"]})
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "SEGMENT", "value": dims["SEGMENT"]})
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "ACTIVITY", "value": dims["ACTIVITY"]})
                ET.SubElement(sk_el, f"{{{NS_GENERIC}}}Value", attrib={"id": "UNIT", "value": dims["UNIT"]})

                series_map[skey] = s_el

            s_el = series_map[skey]

            obs = ET.SubElement(s_el, f"{{{NS_GENERIC}}}Obs")
            ET.SubElement(obs, f"{{{NS_GENERIC}}}ObsDimension", attrib={"value": period})
            ET.SubElement(obs, f"{{{NS_GENERIC}}}ObsValue", attrib={"value": str(value)})

            if obs_status or conf_status:
                attrs = ET.SubElement(obs, f"{{{NS_GENERIC}}}Attributes")
                if obs_status:
                    ET.SubElement(attrs, f"{{{NS_GENERIC}}}Value", attrib={"id": "OBS_STATUS", "value": str(obs_status)})
                if conf_status:
                    ET.SubElement(attrs, f"{{{NS_GENERIC}}}Value", attrib={"id": "CONF_STATUS", "value": str(conf_status)})

        return pretty_xml(root)

    # ----------------------------
    # UI actions
    # ----------------------------
    st.subheader("Generavimas")
    col1, col2 = st.columns([1, 2])
    with col1:
        generate = st.button("Generuoti SDMX", type="primary", disabled=(not override))
    with col2:
        st.caption("SDMX formatuojamas iš sugeneruotos statistikos: TIME_SERIES_CODE + PERIOD + VALUE.")

    if not generate and st.session_state.get("sdmx_xml", None) is None:
        st.stop()

    if generate:
        xml_text = build_sdmx_generic(
            df,
            agency_id=agency_id,
            agency_name=agency_name,
            flow_id=flow_id,
            flow_version=flow_version,
            dsd_id=dsd_id,
            dsd_version=dsd_version
        )
        st.session_state["sdmx_xml"] = xml_text

        # Save to folder
        out_dir = os.path.join("output", "sdmx")
        os.makedirs(out_dir, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        periods_tag = "-".join([str(p) for p in periods_selected])
        filename = f"sdmx_{periods_tag}_{ts}.xml"
        filepath = os.path.join(out_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(xml_text)

        st.success(f"SDMX sugeneruotas ir išsaugotas: {filepath}")

    xml_text = st.session_state.get("sdmx_xml", "")
    if not xml_text:
        st.stop()

    st.subheader("SDMX peržiūra (preview)")
    st.code(xml_text[:20000], language="xml")
    if len(xml_text) > 20000:
        st.caption("Rodoma tik pirmos ~20 000 simbolių. Atsisiųsk pilną failą.")

    st.download_button(
        "Atsisiųsti SDMX XML",
        data=xml_text.encode("utf-8"),
        file_name=f"sdmx_{'-'.join([str(p) for p in periods_selected])}.xml",
        mime="application/xml"
    )
