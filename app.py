import itertools

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox


# =========================================================
# KONFIGURASI DAN TAMPILAN
# =========================================================
st.set_page_config(
    page_title="SARIMAX | Wisatawan Bali",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        max-width: 1450px;
    }
    [data-testid="stMetric"] {
        background: #f3f6f8;
        border: 1px solid #dce5e9;
        padding: 16px;
        border-radius: 10px;
    }
    h1, h2, h3 {
        color: #17344d;
    }
    [data-testid="stSidebar"] {
        background: #f2f5f7;
    }
</style>
""", unsafe_allow_html=True)

S = 12
EXOG = ["libur"]

EXPECTED = pd.date_range(
    "2020-01-01",
    "2025-12-01",
    freq="MS"
)

st.title("Peramalan Wisatawan Domestik Bali")
st.caption("SARIMAX · Data bulanan 2020–2025 · Proyeksi 2026")


# =========================================================
# PEMBACAAN DAN VALIDASI CSV
# =========================================================
def read_csv(upload):
    raw = pd.read_csv(upload, sep=None, engine="python")
    raw.columns = raw.columns.str.strip().str.lower()

    required = {"tanggal", "jumlah", "libur"}

    if not required.issubset(raw.columns):
        raise ValueError(
            "CSV wajib memiliki kolom tanggal, jumlah, libur."
        )

    raw = raw[["tanggal", "jumlah", "libur"]].copy()
    dates = raw["tanggal"].astype(str).str.strip()

    # Mendukung DD/MM/YYYY dan YYYY-MM-DD.
    parsed = pd.to_datetime(
        dates, format="%d/%m/%Y", errors="coerce"
    )

    iso = pd.to_datetime(
        dates, format="%Y-%m-%d", errors="coerce"
    )

    raw["tanggal"] = parsed.fillna(iso)

    if raw["tanggal"].isna().any():
        raise ValueError(
            "Ada tanggal tidak valid. Gunakan DD/MM/YYYY "
            "atau YYYY-MM-DD."
        )

    # Samakan tanggal menjadi awal bulan.
    raw["tanggal"] = (
        raw["tanggal"].dt.to_period("M").dt.to_timestamp()
    )

    raw = raw.set_index("tanggal").sort_index()

    if raw.index.has_duplicates:
        duplicates = raw.index[
            raw.index.duplicated(keep=False)
        ].unique()
        months = ", ".join(duplicates.strftime("%Y-%m"))
        raise ValueError(f"Ada bulan duplikat: {months}")

    missing = EXPECTED.difference(raw.index)
    extra = raw.index.difference(EXPECTED)

    if len(missing) or len(extra) or len(raw) != 72:
        detail = [
            f"Jumlah baris: {len(raw)}; seharusnya 72."
        ]
        if len(missing):
            detail.append(
                "Bulan hilang: " + ", ".join(missing.strftime("%Y-%m"))
            )
        if len(extra):
            detail.append(
                "Bulan di luar periode: "
                + ", ".join(extra.strftime("%Y-%m"))
            )
        raise ValueError(" ".join(detail))

    raw = raw[["jumlah", "libur"]].apply(
        pd.to_numeric, errors="raise"
    )

    if not np.isfinite(raw.to_numpy(dtype=float)).all():
        raise ValueError("Jumlah dan libur harus terisi angka valid.")

    if (raw["jumlah"] <= 0).any():
        raise ValueError("Jumlah harus lebih dari nol untuk transformasi ln.")

    if (raw["libur"] < 0).any() or (raw["libur"] % 1 != 0).any():
        raise ValueError("Libur harus bilangan bulat nonnegatif.")

    return raw.asfreq("MS")


# =========================================================
# INPUT DASHBOARD
# =========================================================
with st.sidebar:
    st.header("Sumber data")

    upload = st.file_uploader(
        "Unggah CSV historis",
        type=["csv"]
    )

    st.caption(
        "Kolom: tanggal, jumlah, libur. "
        "Periode Januari 2020–Desember 2025."
    )

    st.header("Hari libur 2026")
    st.caption(
        "Nilai awal di bawah hanya contoh. "
        "Sesuaikan dengan data libur yang digunakan di Colab."
    )

    future_input = st.data_editor(
        pd.DataFrame({
            "Bulan": list(range(1, 13)),
            "libur": [2, 2, 7, 2, 6, 2, 0, 2, 0, 0, 0, 1]
        }),
        hide_index=True,
        disabled=["Bulan"],
        key="future_input"
    )

    st.header("Konfigurasi")
    st.write("Transformasi: ln · Uji: 2025")
    st.write("Musiman: 12 bulan · d = 1, D = 0")
    st.write("p, q = 0–2; P, Q = 0–1")

if upload is None:
    st.info("Unggah CSV melalui panel kiri untuk memulai analisis.")
    st.stop()

try:
    df = read_csv(upload)

    vals = pd.to_numeric(future_input["libur"], errors="raise")
    if (
        len(vals) != 12
        or not np.isfinite(vals.to_numpy(dtype=float)).all()
        or (vals < 0).any()
        or (vals % 1 != 0).any()
    ):
        raise ValueError(
            "Hari libur 2026 harus berisi 12 bilangan bulat nonnegatif."
        )

    libur_2026 = vals.astype(int).tolist()

except (ValueError, TypeError, KeyError) as e:
    st.error(f"Data tidak valid: {e}")
    st.stop()

st.success("Data valid: 72 bulan lengkap.")

train = df.loc[df.index < "2025-01-01"]
test = df.loc[df.index >= "2025-01-01"]


# =========================================================
# PEMODELAN SARIMAX
# =========================================================
def fit(y, x, order, seasonal):
    return SARIMAX(
        y,
        exog=x,
        order=order,
        seasonal_order=seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False, maxiter=500)


@st.cache_data(show_spinner=False)
def search(train):
    rows = []

    for p, q, P, Q in itertools.product(
        range(3), range(3), range(2), range(2)
    ):
        order = (p, 1, q)
        seasonal = (P, 0, Q, S)

        try:
            result = fit(
                np.log(train["jumlah"]),
                train[EXOG],
                order,
                seasonal
            )

            if not np.isfinite(result.aic):
                continue

            lb = acorr_ljungbox(
                result.resid.iloc[1:],
                lags=[12],
                model_df=p + q + P + Q,
                return_df=True
            )

            rows.append({
                "order": order,
                "seasonal": seasonal,
                "AIC": result.aic,
                "LB_p": float(lb["lb_pvalue"].iloc[0])
            })

        except (ValueError, np.linalg.LinAlgError):
            continue

    if not rows:
        return pd.DataFrame(
            columns=["order", "seasonal", "AIC", "LB_p"]
        )

    return (
        pd.DataFrame(rows)
        .sort_values("AIC")
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def calculate(df, train, test, order, seasonal, libur_2026):
    # Evaluasi: model dilatih dengan data 2020–2024.
    result = fit(
        np.log(train["jumlah"]),
        train[EXOG],
        order,
        seasonal
    )

    fc = result.get_forecast(
        steps=len(test),
        exog=test[EXOG]
    )

    pred = np.exp(fc.predicted_mean)
    ci = np.exp(fc.conf_int())

    actual = test["jumlah"]

    metrics = {
        "MAPE": float(
            np.mean(np.abs((actual - pred) / actual)) * 100
        ),
        "MAPE_ln": float(
            np.mean(
                np.abs(
                    (np.log(actual) - np.log(pred))
                    / np.log(actual)
                )
            ) * 100
        ),
        "RMSE": float(np.sqrt(np.mean((actual - pred) ** 2)))
    }

    # Latih ulang model dengan seluruh data 2020–2025.
    full = fit(
        np.log(df["jumlah"]),
        df[EXOG],
        order,
        seasonal
    )

    idx = pd.date_range(
        "2026-01-01", periods=12, freq="MS"
    )

    xf = pd.DataFrame(
        {"libur": libur_2026},
        index=idx
    )

    f = full.get_forecast(steps=12, exog=xf[EXOG])
    ci2 = np.exp(f.conf_int())

    future = pd.DataFrame({
        "Libur": xf["libur"],
        "Prediksi": np.exp(f.predicted_mean).round(0),
        "Batas bawah 95%": ci2.iloc[:, 0].round(0),
        "Batas atas 95%": ci2.iloc[:, 1].round(0)
    })

    params = pd.DataFrame({
        "Estimasi": full.params,
        "P-value": full.pvalues
    })

    comparison = pd.DataFrame({
        "Aktual": actual,
        "Prediksi": pred
    })

    return (
        metrics, pred, ci, future, params,
        full.summary().as_text(), comparison
    )


# =========================================================
# GRAFIK
# =========================================================
def chart(title, series, band=None):
    fig = go.Figure()

    if band is not None:
        x, lo, hi = band

        fig.add_trace(go.Scatter(
            x=x, y=lo, mode="lines",
            line=dict(width=0), showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=x, y=hi, mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(20,140,135,0.13)",
            name="Interval 95%"
        ))

    for name, x, y, color, dash in series:
        fig.add_trace(go.Scatter(
            x=x,
            y=y,
            name=name,
            mode="lines+markers",
            line=dict(color=color, dash=dash, width=2),
            marker=dict(size=4)
        ))

    fig.update_layout(
        title=title,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=15, r=15, t=55, b=20),
        height=420,
        legend=dict(orientation="h", y=-0.2),
        yaxis_title="Jumlah wisatawan"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# PENCARIAN DAN PEMILIHAN MODEL
# =========================================================
st.info(
    "Grid search dapat memerlukan waktu cukup lama "
    "pada perhitungan pertama."
)

with st.spinner("Mencari model SARIMAX..."):
    table = search(train)

if table.empty:
    st.error("Tidak ada model yang berhasil diestimasi.")
    st.stop()

eligible = table[table["LB_p"] > 0.05]
best = (eligible if not eligible.empty else table).iloc[0]

order = best["order"]
seasonal = best["seasonal"]

if eligible.empty:
    st.warning(
        "Tidak ada model dengan p-value Ljung–Box > 0,05. "
        "Model dengan AIC terkecil digunakan sebagai alternatif."
    )

with st.spinner("Menghitung evaluasi dan prediksi..."):
    (
        metrics, pred, ci, future, params, summary, comparison
    ) = calculate(
        df, train, test, order, seasonal, libur_2026
    )


# =========================================================
# RINGKASAN
# =========================================================
tabs = st.tabs([
    "Ringkasan",
    "Evaluasi 2025",
    "Prediksi 2026",
    "Diagnostik"
])

with tabs[0]:
    a, b, c = st.columns(3)
    a.metric("Data latih", f"{len(train)} bulan")
    b.metric("Data uji", f"{len(test)} bulan")
    c.metric("AIC terpilih", f"{best['AIC']:.2f}")

    st.subheader("Model terpilih")
    st.write(f"SARIMAX {order} × {seasonal}")
    st.write(f"Ljung–Box p-value: {best['LB_p']:.4f}")

    chart("Riwayat kunjungan", [
        ("Aktual", df.index, df["jumlah"], "#17344d", "solid")
    ])

    with st.expander("Data historis"):
        st.dataframe(df, use_container_width=True)


# =========================================================
# EVALUASI 2025
# =========================================================
with tabs[1]:
    a, b, c = st.columns(3)
    a.metric("MAPE skala asli", f"{metrics['MAPE']:.2f}%")
    b.metric("RMSE", f"{metrics['RMSE']:,.0f}")
    c.metric("MAPE skala ln", f"{metrics['MAPE_ln']:.2f}%")

    chart(
        "Aktual dan prediksi data uji",
        [
            ("Aktual", df.index, df["jumlah"], "#17344d", "solid"),
            ("Prediksi", pred.index, pred, "#148c87", "dash")
        ],
        (ci.index, ci.iloc[:, 0], ci.iloc[:, 1])
    )

    st.dataframe(comparison.round(0), use_container_width=True)

    st.caption(
        "MAPE skala ln hanya sebagai pembanding. "
        "MAPE skala asli digunakan untuk menilai kesalahan "
        "prediksi dalam satuan jumlah wisatawan."
    )


# =========================================================
# PREDIKSI 2026
# =========================================================
with tabs[2]:
    st.metric(
        "Total prediksi 2026",
        f"{future['Prediksi'].sum():,.0f}"
    )

    chart(
        "Prediksi 2026",
        [
            ("Aktual", df.index, df["jumlah"], "#17344d", "solid"),
            (
                "Prediksi", future.index, future["Prediksi"],
                "#148c87", "dash"
            )
        ],
        (
            future.index,
            future["Batas bawah 95%"],
            future["Batas atas 95%"]
        )
    )

    st.dataframe(future, use_container_width=True)

    st.download_button(
        "Unduh CSV prediksi",
        future.to_csv().encode("utf-8"),
        "prediksi_2026.csv",
        "text/csv"
    )

    with st.expander("Parameter model akhir"):
        st.dataframe(params.round(4), use_container_width=True)
        st.text(summary)


# =========================================================
# DIAGNOSTIK
# =========================================================
with tabs[3]:
    st.subheader("Uji stasioneritas ADF")

    y = np.log(df["jumlah"])

    for name, series in [
        ("Level", y),
        ("Diff 1", y.diff()),
        ("Diff musiman", y.diff(S)),
        ("Diff musiman + 1", y.diff(S).diff())
    ]:
        stat, p = adfuller(
            series.dropna(), autolag="AIC"
        )[:2]

        st.write(f"{name}: statistik {stat:.4f}, p = {p:.4f}")

    st.subheader("10 model AIC terkecil")
    st.dataframe(table.head(10), use_container_width=True)

    st.subheader("Deteksi outlier IQR")

    for name, series in [
        ("Asli", df["jumlah"]),
        ("ln", y)
    ]:
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1

        count = (
            (series < q1 - 1.5 * iqr)
            | (series > q3 + 1.5 * iqr)
        ).sum()

        st.write(f"{name}: {count} outlier")