import streamlit as st
import polars as pl

st.set_page_config(page_title="Mini Stat UI", layout="wide")

if "combined_df" not in st.session_state:
    st.session_state["combined_df"] = None

st.title("Mini Stat UI (MVP)")
st.write("Jei matai šį tekstą – Streamlit veikia ✅")


st.divider()
st.subheader("Įkelk CSV failą")

uploaded_file = st.file_uploader(
    "Pasirink CSV failą",
    type=["csv"]
)

if uploaded_file is not None:
    df_uploaded = pl.read_csv(uploaded_file)
    st.write("Įkeltas failas:")
    st.dataframe(df_uploaded.to_pandas(), use_container_width=True)



from pathlib import Path

st.divider()
st.subheader("Sample duomenys (rinkos dalyvių ataskaitos)")

if st.button("Load sample data from /data"):
    data_path = Path("data")

    files = list(data_path.glob("report_*.csv"))

    if not files:
        st.error("Nerasta jokių report_*.csv failų /data aplanke")
    else:
        dfs = []
        for file in files:
            df = pl.read_csv(file)
            df = df.with_columns(pl.lit(file.name).alias("source_file"))
            dfs.append(df)

        combined_df = pl.concat(dfs)
        st.session_state["combined_df"] = combined_df
        
        st.success(f"Įkelta ataskaitų: {len(files)}")
        st.dataframe(combined_df.to_pandas(), use_container_width=True)



st.divider()
st.subheader("1-a statistika: suvestinės sumos")

if st.session_state["combined_df"] is None:
    st.info("Pirma paspausk „Load sample data from /data“.")
else:
    if st.button("Run statistics"):
        df = st.session_state["combined_df"]

        # 1) Suma pagal asset_class
        by_asset_class = (
            df.group_by("asset_class")
            .agg(pl.col("amount_eur").sum().alias("total_amount_eur"))
            .sort("total_amount_eur", descending=True)
        )

        # 2) Suma pagal country
        by_country = (
            df.group_by("country")
            .agg(pl.col("amount_eur").sum().alias("total_amount_eur"))
            .sort("total_amount_eur", descending=True)
        )

        # 3) Suma pagal sector
        by_sector = (
            df.group_by("sector")
            .agg(pl.col("amount_eur").sum().alias("total_amount_eur"))
            .sort("total_amount_eur", descending=True)
        )

        st.write("### Suma pagal sector")
        st.dataframe(by_sector.to_pandas(), use_container_width=True)

        # 4) Suma pagal reporter_name
        by_reporter = (
            df.group_by("reporter_name")
            .agg(pl.col("amount_eur").sum().alias("total_amount_eur"))
            .sort("total_amount_eur", descending=True)
        )

        st.write("### Suma pagal rinkos dalyvį (reporter)")
        st.dataframe(by_reporter.to_pandas(), use_container_width=True)

        # 5) Asset class x country (pivot tipo)
        by_asset_country = (
            df.group_by(["asset_class", "country"])
            .agg(pl.col("amount_eur").sum().alias("total_amount_eur"))
            .sort("total_amount_eur", descending=True)
        )

        st.write("### Asset class × Country")
        st.dataframe(by_asset_country.to_pandas(), use_container_width=True)


        st.write("### Suma pagal asset_class")
        st.dataframe(by_asset_class.to_pandas(), use_container_width=True)

        st.write("### Suma pagal country")
        st.dataframe(by_country.to_pandas(), use_container_width=True)
        st.success("Statistika apskaičiuota!")

        