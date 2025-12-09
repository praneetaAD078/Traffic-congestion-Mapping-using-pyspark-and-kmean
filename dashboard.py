import streamlit as st
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, hour
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans

import pandas as pd
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(page_title="Smart Traffic Dashboard", layout="wide")

# ---------------------------------------------------------
# CSS (Clean UI + Glow effect)
# ---------------------------------------------------------
st.markdown("""
<style>
body {
    background: #eef2f3;
    font-family: 'Segoe UI', sans-serif;
}
h1, h2, h3 { 
    color: #004e92; 
    font-weight: 700; 
}
[data-testid="stMetric"] {
    background: #ffffff; 
    padding: 18px; 
    border-radius: 12px;
    border: 2px solid #e6e6e6; 
    text-align:center; 
    color: #004e92;
}
.bar-glow {
    box-shadow: 0px 0px 12px 3px #007bff;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SPARK SESSION
# ---------------------------------------------------------
spark = SparkSession.builder \
    .appName("Smart Traffic System") \
    .config("spark.ui.port", "4040") \
    .getOrCreate()

# ---------------------------------------------------------
# LOAD DATA FIRST (so dropdown works)
# ---------------------------------------------------------
df = spark.read.csv("karur_traffic_dataset.csv", header=True, inferSchema=True)
df = df.withColumn("hour", hour(col("timestamp")))

agg = df.groupBy("area_name").agg(
    avg("speed_kmph").alias("speed"),
    avg("traffic_volume").alias("volume"),
    avg("latitude").alias("lat"),
    avg("longitude").alias("lon")
)

# ML MODEL
assembler = VectorAssembler(inputCols=["speed", "volume"], outputCol="features")
df_features = assembler.transform(agg)

kmeans = KMeans(k=3, seed=42)
model = kmeans.fit(df_features)
pred = model.transform(df_features)

pdf = pred.toPandas()

def map_cluster(x):
    if x == 0: return "High"
    elif x == 1: return "Medium"
    return "Low"

pdf["congestion"] = pdf["prediction"].apply(map_cluster)

# PEAK LOW HOURS
hourly = df.groupBy("area_name", "hour").agg(
    avg("traffic_volume").alias("volume")
).toPandas()

def peak_low(area):
    d = hourly[hourly["area_name"] == area]
    if d.empty: return "-", "-"
    pk = d.loc[d["volume"].idxmax(), "hour"]
    lw = d.loc[d["volume"].idxmin(), "hour"]
    return f"{pk}:00 - {pk+1}:00", f"{lw}:00 - {lw+1}:00"

pdf["peak_hour"] = pdf["area_name"].apply(lambda x: peak_low(x)[0])
pdf["low_hour"]  = pdf["area_name"].apply(lambda x: peak_low(x)[1])

# ---------------------------------------------------------
# SIDEBAR (Dropdown NOW works because pdf is ready)
# ---------------------------------------------------------
st.sidebar.title("🚦 Smart Traffic Navigation")
page = st.sidebar.radio("Pages", ["Dashboard", "Live Map", "Heatmap", "System"])

selected_area = st.sidebar.selectbox("Highlight Area", ["All Areas"] + list(pdf["area_name"]))

st.sidebar.info("Spark UI → http://localhost:4040")

# =========================================================
# ======================= DASHBOARD =======================
# =========================================================
if page == "Dashboard":

    st.title("🌆 Smart City Traffic Dashboard")

    st.markdown("### 🚗 Traffic Volume Comparison Across Areas")

    sorted_pdf = pdf.sort_values("volume", ascending=False)

    # Colors
    colors = []
    for _, row in sorted_pdf.iterrows():
        if selected_area != "All Areas" and row["area_name"] == selected_area:
            colors.append("#0066ff")   # Highlight blue
        else:
            if row["congestion"] == "High": colors.append("red")
            elif row["congestion"] == "Medium": colors.append("orange")
            else: colors.append("green")

    fig = px.bar(sorted_pdf, x="area_name", y="volume")
    fig.update_traces(marker_color=colors, marker_line_width=2)

    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 High", len(pdf[pdf["congestion"] == "High"]))
    c2.metric("🟠 Medium", len(pdf[pdf["congestion"] == "Medium"]))
    c3.metric("🟢 Low", len(pdf[pdf["congestion"] == "Low"]))

    if selected_area != "All Areas":
        x = pdf[pdf["area_name"] == selected_area].iloc[0]
        st.success(f"""
        **Area:** {x['area_name']}  
        **Speed:** {round(x['speed'],1)} km/h  
        **Volume:** {round(x['volume'],1)}  
        **Peak Hour:** {x['peak_hour']}  
        **Low Hour:** {x['low_hour']}  
        """)

# =========================================================
# ======================== LIVE MAP ========================
# =========================================================
if page == "Live Map":

    st.title("🗺 Live Traffic Map")

    base_loc = [pdf["lat"].mean(), pdf["lon"].mean()]
    m = folium.Map(location=base_loc, zoom_start=12)

    for _, row in pdf.iterrows():

        color = "darkred" if row["congestion"] == "High" else \
                "orange" if row["congestion"] == "Medium" else "green"

        popup_data = f"""
        <b>Area:</b> {row['area_name']}<br>
        <b>Speed:</b> {round(row['speed'],1)} km/h<br>
        <b>Volume:</b> {round(row['volume'],1)}<br>
        <b>Peak Hour:</b> {row['peak_hour']}<br>
        <b>Low Hour:</b> {row['low_hour']}
        """

        # Selected Area = Blue STAR Icon
        if selected_area != "All Areas" and selected_area == row["area_name"]:
            folium.Marker(
                location=[row["lat"], row["lon"]],
                popup=popup_data,
                tooltip=row["area_name"],
                icon=folium.Icon(color="blue", icon="star")
            ).add_to(m)

            m.location = [row["lat"], row["lon"]]
            m.zoom_start = 14
        else:
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=10,
                color=color,
                fill=True,
                fill_color=color,
                popup=popup_data,
                tooltip=row["area_name"]
            ).add_to(m)

    # HEATMAP
    heat_data = [[r["lat"], r["lon"], r["volume"]] for _, r in pdf.iterrows()]
    HeatMap(heat_data, radius=25, blur=18).add_to(m)

    # FIXED LEGEND
    legend_html = """
    <div style="position: fixed; 
         bottom: 50px; left: 30px; width:180px;
         background:white; padding:10px; 
         border-radius:10px; border:1px solid black;
         z-index:9999; font-size:14px;">
    <b>Legend</b><br>
    <span style="color:red;">●</span> High Congestion <br>
    <span style="color:orange;">●</span> Medium Congestion<br>
    <span style="color:green;">●</span> Low Congestion<br>
    <span style="color:blue;">★</span> Selected Area<br>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=1200, height=600)

# =========================================================
# ======================== HEATMAP =========================
# =========================================================
if page == "Heatmap":

    st.title("📊 Hourly Traffic Heatmap")

    pivot = hourly.pivot_table(index="area_name", columns="hour", values="volume", fill_value=0)

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.astype(str),
        y=pivot.index,
        colorscale="Turbo"
    ))

    # Highlight selected row
    if selected_area in pivot.index:
        idx = list(pivot.index).index(selected_area)
        fig.add_shape(
            type="rect",
            x0=-0.5, x1=len(pivot.columns)-0.5,
            y0=idx-0.5, y1=idx+0.5,
            line=dict(color="blue", width=3)
        )

    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# ======================== SYSTEM =========================
# =========================================================
if page == "System":

    st.title("⚙ System Status")

    st.success("PySpark Active")
    st.info("Model Used: KMeans Clustering")
    st.warning("Spark UI → http://localhost:4040")

    if st.button("Stop Spark"):
        spark.stop()
        st.error("Spark Stopped")
