# import streamlit as st
# import pandas as pd
# import joblib

# st.set_page_config(page_title="Customer Segmentation", layout="centered")

# @st.cache_data
# def load_artifacts():
#     kmeans = joblib.load('artifacts/kmeans_model.joblib')
#     scaler = joblib.load('artifacts/scaler.joblib')
#     rfm = pd.read_csv('artifacts/rfm_customers.csv')
#     return kmeans, scaler, rfm

# kmeans, scaler, rfm = load_artifacts()

# st.title("Retail Customer Segmentation — Demo")
# st.write("Lookup cluster for a CustomerID and see cluster profile.")
# customer_id = st.text_input("CustomerID lookup", value="")

# if st.button("Get Segment"):
#     try:
#         cid = float(customer_id)
#     except:
#         st.error("Enter numeric CustomerID.")
#         st.stop()

#     row = rfm[rfm['CustomerID'] == cid]
#     if row.empty:
#         st.info("CustomerID not found in RFM table.")
#     else:
#         cluster = int(row['Cluster'].values[0])
#         st.success(f"Customer {int(cid)} → Cluster {cluster}")
#         st.write("RFM values (original):")
#         st.json({
#             "Recency": int(row['Recency'].values[0]),
#             "Frequency": int(row['Frequency'].values[0]),
#             "Monetary": float(row['Monetary'].values[0])
#         })

#         # Show cluster profile summary (aggregate)
#         cluster_profile = rfm[rfm['Cluster'] == cluster].agg({
#             'Recency':'median','Frequency':'median','Monetary':'median'
#         }).to_dict()
#         st.write("Cluster median RFM profile:")
#         st.json(cluster_profile)


# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import io

st.set_page_config(page_title="Retail Customer Segmentation", layout="centered")

st.title("Retail Customer Segmentation — Streamlit Demo")
st.write("Lookup a customer's segment or upload artifacts to enable live predictions.")

# -----------------------
# Helpers
# -----------------------
@st.cache_data
def load_rfm_from_file(path):
    return pd.read_csv(path)

@st.cache_data
def load_rfm_from_bytes(uploaded_file):
    return pd.read_csv(uploaded_file)

@st.cache_resource
def load_model_from_bytes(model_bytes):
    # joblib.load accepts a file-like object
    return joblib.load(model_bytes)

@st.cache_resource
def load_scaler_from_bytes(scaler_bytes):
    return joblib.load(scaler_bytes)

def get_cluster_by_customer_id(rfm_df, cid):
    # cid numeric or string convertible to numeric
    try:
        cnum = float(cid)
    except:
        return None, "Invalid CustomerID (not numeric)"
    row = rfm_df[rfm_df['CustomerID'] == cnum]
    if row.empty:
        return None, "CustomerID not found in RFM table"
    return row.iloc[0], None

def make_cluster_profile(rfm_df, cluster_id):
    prof = rfm_df[rfm_df['Cluster'] == cluster_id].agg({
        'Recency':'median','Frequency':'median','Monetary':'median'
    }).to_dict()
    return prof

# -----------------------
# Left-side: load data / artifacts
# -----------------------
st.sidebar.header("Load artifacts")
use_local_artifacts = st.sidebar.checkbox("Use artifacts from local `artifacts/` folder", value=True)

rfm_df = None
kmeans_model = None
scaler = None

if use_local_artifacts:
    st.sidebar.write("App expects these files in `artifacts/` folder:")
    st.sidebar.text("- rfm_customers.csv")
    st.sidebar.text("- (optional) kmeans_model.joblib")
    st.sidebar.text("- (optional) scaler.joblib")
    try:
        rfm_df = load_rfm_from_file("artifacts/rfm_customers.csv")
        st.sidebar.success("Loaded `artifacts/rfm_customers.csv`")
        # try loading model & scaler if present
        try:
            kmeans_model = joblib.load("artifacts/kmeans_model.joblib")
            st.sidebar.success("Loaded kmeans_model.joblib")
        except Exception:
            st.sidebar.info("kmeans_model.joblib not found (optional)")
        try:
            scaler = joblib.load("artifacts/scaler.joblib")
            st.sidebar.success("Loaded scaler.joblib")
        except Exception:
            st.sidebar.info("scaler.joblib not found (optional)")
    except Exception:
        st.sidebar.error("Could not load artifacts. Make sure ./artifacts/rfm_customers.csv exists.")
else:
    st.sidebar.write("Or upload artifacts (rfm CSV is required).")
    uploaded_rfm = st.sidebar.file_uploader("Upload rfm_customers.csv", type=["csv"])
    uploaded_model = st.sidebar.file_uploader("Upload kmeans_model.joblib (optional)", type=["joblib","pkl"])
    uploaded_scaler = st.sidebar.file_uploader("Upload scaler.joblib (optional)", type=["joblib","pkl"])

    if uploaded_rfm:
        try:
            rfm_df = load_rfm_from_bytes(uploaded_rfm)
            st.sidebar.success("Uploaded rfm_customers.csv")
        except Exception as e:
            st.sidebar.error(f"Error reading uploaded rfm CSV: {e}")

    if uploaded_model:
        try:
            # convert to BytesIO and pass to joblib
            model_bytes = io.BytesIO(uploaded_model.getbuffer())
            kmeans_model = load_model_from_bytes(model_bytes)
            st.sidebar.success("Uploaded kmeans model")
        except Exception as e:
            st.sidebar.error(f"Error loading model: {e}")

    if uploaded_scaler:
        try:
            scaler_bytes = io.BytesIO(uploaded_scaler.getbuffer())
            scaler = load_scaler_from_bytes(scaler_bytes)
            st.sidebar.success("Uploaded scaler")
        except Exception as e:
            st.sidebar.error(f"Error loading scaler: {e}")

# -----------------------
# Main UI: sample IDs and lookup
# -----------------------
if rfm_df is None:
    st.warning("No RFM table loaded yet. Upload or place `artifacts/rfm_customers.csv` in ./artifacts/")
    st.stop()

st.header("Sample CustomerIDs (first 20)")
sample_ids = rfm_df['CustomerID'].drop_duplicates().astype(int).head(20).tolist()
st.write(sample_ids)

st.subheader("Lookup by CustomerID")
input_cid = st.text_input("Enter CustomerID (numeric)", value=str(sample_ids[0]) if sample_ids else "")
if st.button("Get Segment"):
    row, err = get_cluster_by_customer_id(rfm_df, input_cid)
    if err:
        st.error(err)
    else:
        cluster = int(row['Cluster'])
        st.success(f"Customer {int(row['CustomerID'])} → Cluster {cluster}")
        st.write("RFM (original):")
        st.json({"Recency": int(row['Recency']), "Frequency": int(row['Frequency']), "Monetary": float(row['Monetary'])})
        st.write("Cluster median profile:")
        st.json(make_cluster_profile(rfm_df, cluster))
        st.write("Cluster size:")
        st.write(int(rfm_df[rfm_df['Cluster'] == cluster]['CustomerID'].nunique()))

# -----------------------
# Optional: predict cluster from new RFM inputs (requires model + scaler)
# -----------------------
st.markdown("---")
st.subheader("Predict cluster from new RFM values (optional)")
st.write("Provide Recency (days since last purchase), Frequency (# invoices), Monetary (total spend).")
recency = st.number_input("Recency (days)", min_value=0, value=30)
frequency = st.number_input("Frequency (# invoices)", min_value=1, value=3)
monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=100.0, format="%.2f")

if st.button("Predict cluster for these RFM values"):
    if kmeans_model is None or scaler is None:
        st.error("Model and scaler are required for prediction. Upload or enable artifacts with kmeans_model.joblib and scaler.joblib.")
    else:
        # replicate training transform: log1p then scaler
        x = np.array([[recency, frequency, monetary]])
        x_log = np.log1p(x)
        x_scaled = scaler.transform(x_log)
        pred = int(kmeans_model.predict(x_scaled)[0])
        st.success(f"Predicted cluster: {pred}")
        # show cluster profile if present in RFM table
        if pred in rfm_df['Cluster'].unique():
            st.write("Cluster median profile:")
            st.json(make_cluster_profile(rfm_df, pred))
# -----------------------