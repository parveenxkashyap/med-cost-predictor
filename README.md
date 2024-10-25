# 🏥 med-cost-predictor

An end-to-end Machine Learning web application developed by [parveenxkashyap](https://github.com/parveenxkashyap) that predicts individual medical insurance charges. This tool uses a **Random Forest Regressor** to analyze demographic and lifestyle factors, providing real-time cost estimations through an intuitive **Streamlit** interface.

---

## 🚀 Model Workflow

To ensure high prediction accuracy, the project follows a structured data science pipeline:

1. **Exploratory Data Analysis (EDA)**: Identifying correlations between factors like Smoking habits, BMI, and total charges.
2. **Data Preprocessing**: Handling categorical variables (Sex, Smoker, Region) using Label Encoding and feature scaling.
3. **Model Training**: Utilizing the **Random Forest Regressor** algorithm to capture non-linear relationships in the insurance dataset.
4. **Serialization**: Saving the trained model using `pickle` for efficient deployment.
5. **Deployment**: Building a responsive UI with **Streamlit** for user interaction.



---

## 🛠️ Features

- ✅ **Interactive UI**: Input fields for Age, BMI, Children, Smoker status, and Region.
- ✅ **Instant Predictions**: Real-time cost estimation based on trained model weights.
- ✅ **Robust Backend**: Powered by Scikit-Learn's ensemble learning methods.
- ✅ **Data-Driven**: Trained on a diverse dataset of demographic health profiles.

---

## 📂 Installation & Usage

### 1. Clone the repository
git clone https://github.com/parveenxkashyap/med-cost-predictor.git
cd med-cost-predictor

### 2. Install dependencies
pip install streamlit pandas numpy scikit-learn seaborn matplotlib

### 3. Run the application
streamlit run app.py

---

## 🧠 Tech Stack

- **Python**: Core programming language.
- **Scikit-Learn**: Machine learning modeling and preprocessing.
- **Streamlit**: Web framework for the interactive dashboard.
- **Pandas & NumPy**: Data manipulation and numerical analysis.
- **Pickle**: Model persistence and loading.

---

## 📊 Key Inputs for Prediction

| Feature | Description |
| :--- | :--- |
| **Age** | Age of the primary beneficiary. |
| **BMI** | Body Mass Index (kg/m²) for health assessment. |
| **Children** | Number of dependents covered by insurance. |
| **Smoker** | Smoking status (the highest correlated factor to cost). |
| **Region** | Residential area in the US (Northeast, Southeast, etc.). |

---

🚀 *Developed by [parveenxkashyap](https://github.com/parveenxkashyap) — bridge the gap between Data Science and Healthcare.*