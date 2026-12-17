# ⚽ Pro Football Match Outcome Prediction System

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-000000?style=for-the-badge&logo=xgboost&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

An end-to-end Machine Learning solution for estimating the probabilities of home wins, draws, and away wins. This project features a professional ML pipeline, advanced feature engineering, and a premium interactive dashboard designed for sports analysts and data professionals.
 
**🔗 [Live Demo - View the Platform](https://pl-match-prediction.streamlit.app/)**
 
## 🚀 Key Features

- **End-to-End Pipeline**: From raw CSV ingestion to production-ready inference.
- **Modular Architecture**: Decoupled prediction logic (`MatchPredictor` class) for easy integration and scalability.
- **Advanced Feature Engineering**: 
  - Rolling performance metrics (Goals, Shots, Corners).
  - Dynamic team form calculation (Points in last 5 matches).
  - Head-to-Head historical context.
- **Multi-Model Comparison**: Evaluates Random Forest, XGBoost, LightGBM, and Gradient Boosting.
- **Premium Dashboard**:
  - **Live Prediction Engine**: Input team names and adjust form parameters for real-time AI predictions.
  - **Interactive EDA**: Detailed visualizations of league trends and team performance using Plotly.
  - **Model Hub**: Transparency into model performance and feature importance.
- **Production-Ready**: Modular code structure, custom CSS styling, and model persistence.

## 📁 Project Structure

```text
/football_match_prediction
│
├── app.py                  # Main Streamlit Application
├── requirements.txt        # Project Dependencies
├── README.md               # Documentation
│
├── data/
│   ├── matches.csv             # Raw Match Data
│   └── engineered_matches.csv  # Processed Features
│
├── models/
│   ├── best_model.pkl          # Trained XGBoost Model
│   ├── feature_cols.pkl        # Column Mapping
│   └── model_metadata.pkl      # Performance Metrics
│
├── src/
│   ├── data_preprocessing.py   # Ingestion & Cleaning
│   ├── feature_engineering.py  # Advanced Feature Creation
│   ├── train_model.py          # Model Training & Comparison
│   └── predict.py              # Modular Prediction Engine
│
└── assets/
    └── styles.css              # Premium Dashboard Styling
```

## 🛠️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/mohammedrafeeq-dev/football-match-prediction.git
cd football-match-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Data Pipeline (Optional - Pre-generated data included)
```bash
python src/data_preprocessing.py
python src/feature_engineering.py
python src/train_model.py
```

### 4. Launch the Dashboard
```bash
streamlit run app.py
```

## 📊 Results

Rerunning the pipeline above selected **XGBoost**: **53.65% accuracy (235/438)**. The baseline predicted the most common outcome in the training set (home win) for every holdout match and scored **47.49% (208/438)**. The difference was **6.16 percentage points** on the same holdout.

The [Football-Data.co.uk](https://www.football-data.co.uk/) Premier League CSVs supplied 380 matches each for 2018/19, 2019/20, 2020/21, 2021/22, 2022/23 and 2023/24: 2,280 match rows, of which 2,190 had the required rolling features (330, 365, 370, 375, 375 and 375 per season, respectively). The chronological 80/20 split used 1,752 training matches through April 25, 2023 and 438 holdout matches from April 26, 2023 through May 19, 2024 (63 from 2022/23 and 375 from 2023/24).

This holdout was also used to pick the winner from four models, so the score is not an independent test of the selected model. The run used Python 3.10.12, pandas 2.3.3, NumPy 2.2.6, scikit-learn 1.5.2, XGBoost 3.2.0 and LightGBM 4.7.0; no hyperparameters were changed. `src.train_model.load_and_split_data` reproduces the split; the baseline is the share of `y_test` equal to `y_train.mode().iat[0]`.

## 🧠 Machine Learning Workflow

1. **Data Acquisition**: Download of Premier League season CSVs from Football-Data.co.uk.
2. **Preprocessing**: Handling missing values, date parsing, and chronological sorting.
3. **Engineering**: Creating "Team Perspective" datasets to calculate rolling averages and momentum.
4. **Training**: Fit models on the earliest 80% of engineered rows.
5. **Model Selection**: Compare the four configured classifiers on the latest 20% of rows.

## 🌟 Project Status

This project serves as a comprehensive showcase for production-level ML engineering, UI/UX design in data products, and advanced predictive analytics.

---
*Disclaimer: This tool is for educational and analytical purposes only. Sports betting involves risk.*
