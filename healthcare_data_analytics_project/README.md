# AI-Based Healthcare Data Analytics & Educational Risk Prediction

A beginner-friendly portfolio project using **Python, Pandas, Scikit-learn, Streamlit, SQL, and Power BI**.

> **Important:** This project uses a fully synthetic dataset. Its model output is an educational demonstration only—not a diagnosis, screening result, or medical recommendation. Do not enter real patient information or use predictions to make healthcare decisions.

## Features
- Synthetic patient dataset generation (no real patient records)
- Exploratory healthcare analytics: age groups, BMI categories, glucose distribution, and outcome trends
- Educational diabetes-risk classification demo
- Model evaluation: accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC (where supported)
- Streamlit dashboard with summary metrics and interactive filters
- SQL schema and example analysis queries
- CSV files suitable for Power BI import

## Project structure
```text
healthcare_data_analytics_project/
├── app.py
├── generate_data.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── synthetic_healthcare_data.csv
├── models/
│   └── (model is created after training)
├── sql/
│   └── healthcare_queries.sql
└── src/
    └── utils.py
```

## 1. Requirements
- Windows 10/11
- Python 3.10 or newer
- VS Code (recommended)

## 2. Open the project
Extract the ZIP file, open the extracted folder in VS Code, then open Terminal.

## 3. Create and activate a virtual environment
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 4. Install libraries
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Generate the dataset (optional)
A synthetic CSV is already included. To regenerate it:
```powershell
python generate_data.py
```

## 6. Train the model
```powershell
python train_model.py
```
This creates `models/diabetes_demo_model.joblib` and `models/model_metrics.json`.

## 7. Run the dashboard
```powershell
streamlit run app.py
```
Streamlit will show a local URL, usually `http://localhost:8501`.

## 8. Use the dashboard
- Select age group, gender, and BMI category in the sidebar to filter the analytics.
- View the dataset overview and model evaluation.
- The demo prediction panel accepts example values and displays an educational model estimate.
- The app does not provide diagnosis or treatment advice.

## 9. Use the CSV in Power BI
1. Open Power BI Desktop.
2. Select **Get Data → Text/CSV**.
3. Import `data/synthetic_healthcare_data.csv`.
4. Create visuals such as:
   - Patient count by age group
   - Average BMI by gender
   - Outcome distribution
   - Average glucose by BMI category
   - Patient count by blood-pressure category
5. Suggested report title: **Healthcare Analytics & Educational Risk Insights**.

## 10. SQL practice
The file `sql/healthcare_queries.sql` contains table creation and example queries. You can use MySQL Workbench or another SQL database. The SQL script assumes the CSV has been imported into a table named `healthcare_records`.

## Resume description
**AI-Based Healthcare Data Analytics & Educational Risk Prediction**
- Built an interactive healthcare analytics dashboard using Python, Streamlit, and Power BI-ready data to explore synthetic patient demographics and health indicators.
- Trained and evaluated a Scikit-learn classification model for an educational diabetes-risk prediction demonstration, reporting precision, recall, F1-score, and confusion matrix.
- Designed SQL queries to summarize patient groups, BMI categories, glucose levels, and outcome trends.

## GitHub upload
Create a new GitHub repository, then upload the extracted project folder. Do not upload `.venv/` or personal/real patient data.
