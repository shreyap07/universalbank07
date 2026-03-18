
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

st.set_page_config(page_title="Universal Bank Loan Analytics", layout="wide")

st.title("Universal Bank Personal Loan Analytics Dashboard")

@st.cache_data
def load_data():
    return pd.read_csv("UniversalBank.csv")

df = load_data()

st.header("Dataset Overview")
st.write("Shape:", df.shape)
st.dataframe(df.head())

# Descriptive analytics
st.header("Descriptive Analytics")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    ax.hist(df["Income"], bins=30)
    ax.set_title("Income Distribution")
    st.pyplot(fig)
    st.write("Higher income customers tend to be more eligible for premium banking products like personal loans.")

with col2:
    fig, ax = plt.subplots()
    ax.hist(df["CCAvg"], bins=30)
    ax.set_title("Credit Card Spending Distribution")
    st.pyplot(fig)
    st.write("Customers with higher credit card spending may indicate higher purchasing capacity.")

st.header("Loan Acceptance Distribution")
fig, ax = plt.subplots()
counts = df["Personal Loan"].value_counts()
ax.bar(["No", "Yes"], counts.values)
st.pyplot(fig)
st.write("This chart shows how many customers accepted or rejected the loan in the previous campaign.")

# Modeling
st.header("Model Training")

X = df.drop(columns=["Personal Loan","ID"])
y = df["Personal Loan"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25,random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = []

fig_roc, ax_roc = plt.subplots()

for name, model in models.items():
    model.fit(X_train,y_train)
    
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1]
    
    acc = accuracy_score(y_test,preds)
    prec = precision_score(y_test,preds)
    rec = recall_score(y_test,preds)
    f1 = f1_score(y_test,preds)
    
    results.append([name,acc,prec,rec,f1])
    
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr,tpr)
    ax_roc.plot(fpr,tpr,label=name+" AUC="+str(round(roc_auc,3)))
    
    st.subheader(name + " Confusion Matrix")
    cm = confusion_matrix(y_test,preds)
    cm_df = pd.DataFrame(cm)
    st.dataframe(cm_df)
    
    total = cm.sum()
    st.write("Percentage Distribution:")
    st.dataframe((cm/total)*100)

results_df = pd.DataFrame(results, columns=["Model","Accuracy","Precision","Recall","F1"])

st.header("Model Performance Comparison")
st.dataframe(results_df)

ax_roc.plot([0,1],[0,1],'--')
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curve Comparison")
ax_roc.legend()

st.pyplot(fig_roc)

# Prediction upload
st.header("Predict Personal Loan Acceptance")

uploaded = st.file_uploader("Upload test CSV", type=["csv"])

if uploaded:
    test = pd.read_csv(uploaded)
    
    final_model = RandomForestClassifier()
    final_model.fit(X,y)
    
    preds = final_model.predict(test)
    test["Predicted Personal Loan"] = preds
    
    st.dataframe(test.head())
    
    csv = test.to_csv(index=False).encode('utf-8')
    st.download_button("Download Predictions", csv, "predictions.csv","text/csv")
