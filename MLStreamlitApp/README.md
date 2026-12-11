# Machine Learning Explorer: Hazelnut Contamination Detection

Portfolio Update 3 - Rowan Oswald

## Overview

This project is an interactive machine learning application developed using Python, Streamlit, and Scikit-learn. Users can explore supervised machine learning by training models on a sample dataset or uploading their own CSV files.

The sample dataset is the Hazelnut Contamination Detection Dataset from OpenML. The objective is to predict whether a hazelnut spread sample is contaminated based on its microwave measurement characteristics.

Users can select prediction targets, choose machine learning algorithms, adjust hyperparameters, and evaluate model performance through interactive metrics and visualizations. Every model is compared against a simple baseline and checked with cross-validation, so users can tell whether it is actually learning something useful.

## Dataset

**Source:** [OpenML - Hazelnut Contamination Detection](https://www.openml.org/d/46930)

- Observations: 2,400
- Input measurements: 30
- Target variable: `Contaminated`
- Problem type: Binary Classification

The application also allows users to upload their own CSV datasets for additional machine learning experiments.

## Application Features

- **Dataset Selection:** Load the OpenML hazelnut dataset or upload a custom CSV file.
- **Data Exploration:** Preview the data, see each column's type, missing values, and unique values, and view a correlation heatmap of the numeric columns.
- **Target Selection:** For uploaded CSVs, choose the variable the model will predict (the hazelnut dataset is set to `Contaminated` automatically). The app detects whether the task is classification or regression.
- **Class Balance Check:** For classification, a bar chart shows how common each class is, with a warning when one class makes up more than 70% of rows.
- **Feature Selection:** Select which input variables will be used for training.
- **Model Selection:** Choose from several supervised machine learning algorithms.
- **Training Settings:** Adjust the test set size (10–40%) and the random state for the train/test split.
- **Hyperparameter Adjustment:** Modify model settings and automatically retrain models.
- **Baseline Comparison:** Compare the model against a baseline that always predicts the most common class (classification) or the average value (regression).
- **Cross-Validation:** See the 5-fold cross-validation score (mean ± standard deviation) to check whether results hold up across different splits.
- **Performance Evaluation:** Compare model performance using multiple evaluation metrics.
- **Data Visualization:** View confusion matrices and ROC curves (classification), actual vs. predicted and residual plots (regression), and a preview of predictions.

## Machine Learning Models

The application supports the following algorithms:

| Model | Task | Adjustable Hyperparameters |
|---|---|---|
| Logistic Regression | Classification | Regularization strength (C), maximum iterations |
| K-Nearest Neighbors | Classification | Number of neighbors, neighbor weights (uniform or distance) |
| Decision Tree | Classification and Regression | Maximum depth, minimum samples to split, splitting criterion |
| Random Forest | Classification and Regression | Number of trees, maximum depth, minimum samples to split |
| Linear Regression | Regression | Fit intercept |

All hyperparameters are adjusted with Streamlit sliders, dropdowns, and checkboxes, and the model retrains automatically whenever a setting changes. Every model also uses the **test set size** and **random state** set in the Configure Training section.

### Preprocessing

Every model runs inside a scikit-learn `Pipeline`:

- **Numeric features:** missing values filled with the median, then standardized with `StandardScaler`.
- **Categorical features:** missing values filled with the most common value, then one-hot encoded.
- **Train/test split:** stratified by class for classification, so both sets keep the same class balance.

## Model Evaluation

For classification tasks, the application calculates:

- **Accuracy:** Percentage of predictions that are correct.
- **Precision:** Percentage of positive predictions that are correct.
- **Recall:** Percentage of actual positive cases correctly identified.
- **F1 Score:** Balance between precision and recall.

Classification results also include a **confusion matrix** and, for two-class targets, an **ROC curve** with its AUC score.

For regression tasks, the application calculates:

- **R² Score:** Measures how much variation in the target is explained by the model.
- **Mean Absolute Error (MAE):** Average absolute prediction error.
- **Root Mean Squared Error (RMSE):** Measures prediction error while penalizing larger errors.

## Deployed App

**Live app:** https://oswald-data-science-portfolio-bwqsprpbubx4jipcerpzjs.streamlit.app/

## Running the App Locally

1. **Install Python 3.11 or newer** from [python.org](https://www.python.org/downloads/) if it isn't already installed.

2. **Clone the repository** and move into the app folder:
   ```bash
   git clone [your GitHub repo URL]
   cd [your repo folder name]/MLStreamlitApp
   ```

3. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   ```
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`

4. **Install the required libraries:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Start the app:**
   ```bash
   streamlit run MLStreamlitMain.py
   ```
   The app opens in your browser at `http://localhost:8501`. The hazelnut dataset downloads from OpenML on first load, so an internet connection is required.

## Libraries and Versions

| Library | Version | Used for |
|---|---|---|
| [Streamlit](https://streamlit.io/) | 1.68.0 | Web app interface and widgets |
| [pandas](https://pandas.pydata.org/) | 3.1.2 | Loading and preparing data |
| [NumPy](https://numpy.org/) | 2.5.5 | Numerical operations |
| [Matplotlib](https://matplotlib.org/) | 3.11.2 | Heatmap, confusion matrix, ROC curve, and regression plots |
| [scikit-learn](https://scikit-learn.org/) | 1.10.0 | Models, preprocessing pipelines, metrics, cross-validation, and loading the OpenML dataset |

## References

1. [OpenML - Hazelnut Contamination Detection Dataset](https://www.openml.org/d/46930)
2. [Streamlit Documentation](https://docs.streamlit.io/)
3. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
4. [Pandas Documentation](https://pandas.pydata.org/docs/)
5. [Scikit-learn User Guide: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
6. [Scikit-learn User Guide: Dummy estimators (baselines)](https://scikit-learn.org/stable/modules/model_evaluation.html#dummy-estimators)
7. [Scikit-learn User Guide: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)