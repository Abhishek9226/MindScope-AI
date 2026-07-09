import os, pandas as pd
from datetime import datetime

REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

def generate_excel_report(df):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(REPORT_DIR, f"mindscope_report_{ts}.xlsx")
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Full Data", index=False)
            df.groupby("Depression_Risk_Level").agg(
                Count=("Student_ID","count"),
                Avg_Depression=("Depression_Score","mean"),
            ).round(2).to_excel(writer, sheet_name="Risk Summary")
            df.groupby("Department")["Depression_Score"].mean().round(2).to_excel(
                writer, sheet_name="Department Analytics")
        return path
    except Exception as e:
        return None

def generate_csv_export(df, subset="all"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(REPORT_DIR, f"export_{subset}_{ts}.csv")
    if subset == "critical":
        df = df[df["Depression_Risk_Level"] == "Critical"]
    elif subset == "intervention":
        df = df[df["Early_Intervention_Needed"] == "Yes"]
    df.to_csv(path, index=False)
    return path
