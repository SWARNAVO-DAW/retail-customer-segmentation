# 🛒 Retail Customer Segmentation using K-Means  
### A Complete End-to-End Machine Learning Project with Deployment on Streamlit

This project performs **Customer Segmentation** using the popular **Online Retail Dataset** and deploys the trained model through a **Streamlit web application**.  
The goal is to identify meaningful customer groups using **RFM analysis** (Recency, Frequency, Monetary) and **K-Means clustering**.

---

## 📌 **Project Objectives**

- Clean and preprocess the Online Retail dataset  
- Build RFM metrics for each customer  
- Apply feature transformation and scaling  
- Train K-Means and determine optimal clusters  
- Build customer segments with clear interpretation  
- Deploy the segmentation app using Streamlit  
- Allow users to:
  - Search for a customer’s segment  
  - Predict a segment from new RFM values  
  - Explore sample customer IDs and cluster profiles  

---

## 📦 **Dataset**
The dataset used is the **Online Retail Dataset** from UCI/Machine Learning repositories.

**Columns include:**
- `InvoiceNo`
- `StockCode`
- `Description`
- `Quantity`
- `InvoiceDate`
- `UnitPrice`
- `CustomerID`
- `Country`

Dataset is loaded inside the project under the `data/` folder (optional).

---

## 🧠 **Technologies & Tools Used**

| Component | Technology |
|----------|------------|
| Programming | Python |
| Web App | Streamlit |
| Machine Learning | Scikit-learn |
| Model Saving | Joblib |
| Visualization | Matplotlib, PCA |
| Deployment | Streamlit Cloud |
| Version Control | Git + GitHub |

---
## 📂 **Project Folder Structure**
Retail-Customer-Segmentation/
│
├── app.py # Streamlit application
├── requirements.txt # Dependencies for deployment
├── README.md # Project documentation
│
├── artifacts/ # ML artifacts used by the app
│ ├── kmeans_model.joblib
│ ├── scaler.joblib
│ └── rfm_customers.csv
│
├── data/ # Raw dataset (optional)
│ └── Online Retail.xlsx
│
├── output/ # Generated visualizations & reports
│ ├── elbow_silhouette.png
│ └── pca_clusters.png
│
└── notebooks/
└── model_training.ipynb # Full training workflow


---

## 🔍 **Machine Learning Workflow**

### **1. Data Cleaning**
- Removed cancelled orders (InvoiceNo starting with “C”)  
- Removed rows with missing `CustomerID`  
- Filtered out negative quantities and unit prices  
- Created `TotalPrice = Quantity × UnitPrice`

### **2. RFM Feature Engineering**
- **Recency:** Days since last purchase  
- **Frequency:** Count of invoices  
- **Monetary:** Total spending  

Stored in `artifacts/rfm_customers.csv`.

### **3. Feature Transformation**
- Applied `log1p` transformation  
- Standardized using `StandardScaler`

### **4. Finding Optimal K**
- Elbow Method  
- Silhouette Score  
- Visual analysis using PCA  

### **5. Final Model**
- K-Means (K selected based on silhouette score)  
- Saved as:
  - `kmeans_model.joblib`
  - `scaler.joblib`

---

## 🚀 **Running the Streamlit App Locally**

### **Install dependencies**
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
# The app includes:

✔ CustomerID lookup
✔ RFM-based prediction
✔ Cluster profile explorer
✔ File upload option for external artifacts
## 📂 **Project Folder Structure**

