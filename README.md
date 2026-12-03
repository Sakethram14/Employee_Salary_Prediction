# Employee Salary Prediction

A machine learning application that estimates an employee's salary from
professional, educational, role-related, and work-related attributes.
The project combines a model-training workflow in Jupyter Notebook with
an interactive **Streamlit** interface for generating salary estimates.

## Overview

The application accepts employee details through a web interface,
applies the same feature-engineering and preprocessing steps used during
model training, and passes the processed input to a saved Random Forest
regression model.

The prediction is displayed as an estimated salary in Indian Rupees (₹).

> **Note:** Predictions are model estimates based on the dataset and
> training process in this repository. They should not be treated as
> verified market compensation or used as the sole basis for employment
> or compensation decisions.

## Internship Context

This project was developed as part of the **IBM SkillsBuild – Edunet Foundation Virtual Internship Program in Artificial Intelligence and Machine Learning**. It provided an opportunity to apply machine learning concepts to an end-to-end regression use case, from data preprocessing and model development to deploying an interactive prediction application.

## Features

-   Interactive Streamlit interface with grouped employee input fields.
-   Salary estimation using a pre-trained Random Forest regression
    model.
-   Inputs covering experience, education, age, certifications, job
    role, location, department, technology stack, employment type, work
    pattern, and performance.
-   Feature engineering to derive additional predictors.
-   One-hot encoding for categorical variables.
-   Standardization using a saved scaler.
-   Saved preprocessing artifacts to keep inference aligned with the
    training feature schema.
-   A Jupyter Notebook containing data preprocessing, model training,
    hyperparameter search, and evaluation workflows.

## Input Attributes

The application collects the following information:

  -----------------------------------------------------------------------
  Category                            Attributes
  ----------------------------------- -----------------------------------
  Professional background             Years of experience, education
                                      level, age, certifications,
                                      previous companies

  Role and organization               Job role, location, department,
                                      technology stack

  Work and performance                Performance rating, working hours,
                                      leaves taken, remote-work status

  Employment details                  Gender, employment type
  -----------------------------------------------------------------------

## Machine Learning Workflow

The training notebook implements the following workflow:

1.  **Data loading and inspection** -- reads the employee salary dataset
    and inspects its structure, descriptive statistics, and missing
    values.
2.  **Outlier handling** -- applies the Interquartile Range (IQR) method
    to cap outliers in numerical input columns.
3.  **Feature engineering** -- creates additional features:
    -   `Experience_Age_Ratio`
    -   `Total_Skills_Certifications`
    -   `Productivity_Score`
4.  **Categorical encoding** -- applies one-hot encoding to categorical
    variables.
5.  **Train-test split** -- separates the feature matrix and salary
    target into training and testing subsets.
6.  **Feature scaling** -- fits a `StandardScaler` on the training
    features and applies it to the test features.
7.  **Model training and comparison** -- explores multiple regression
    approaches, including Linear Regression, Random Forest, Gradient
    Boosting, XGBoost, LightGBM, and a feed-forward neural network.
8.  **Model selection and persistence** -- saves the model and
    preprocessing artifacts used by the Streamlit inference application.

The notebook uses `GridSearchCV` with K-Fold cross-validation for
hyperparameter search on selected tree-based models.

## Application Architecture

``` text
Employee details
      |
      v
Streamlit interface
      |
      v
Input DataFrame
      |
      v
Feature engineering
      |
      v
One-hot encoding and column alignment
      |
      v
Saved StandardScaler
      |
      v
Pre-trained Random Forest model
      |
      v
Estimated salary (₹)
```

The application loads the following artifacts at startup:

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `best_rf_model.pkl`                 Trained Random Forest regression
                                      model

  `scaler.pkl`                        Fitted feature scaler

  `train_columns.pkl`                 Expected training feature columns
                                      and their order

  `categorical_options_df.pkl`        Categorical values used to populate
                                      interface selections
  -----------------------------------------------------------------------

Keeping the training feature columns and scaler available is important:
inference inputs must use the same encoded feature schema and
preprocessing transformation expected by the trained model.

## Tech Stack

-   **Language:** Python
-   **Data processing:** Pandas, NumPy
-   **Machine Learning:** Scikit-learn
-   **Gradient boosting models explored:** XGBoost, LightGBM
-   **Deep learning model explored:** TensorFlow / Keras
-   **Visualization and analysis:** Matplotlib, Seaborn
-   **Web application:** Streamlit
-   **Model serialization:** Joblib
-   **Development environment:** Jupyter Notebook / Google Colab

## Repository Structure

``` text
Employee_Salary_Prediction/
│
├── esdproject.ipynb                 # Data preprocessing, model training and evaluation
├── streamlit_app.py                 # Interactive salary prediction application
├── employee_salary_large.csv        # Employee salary dataset
├── new_employees (1).csv            # Additional employee input data
│
├── best_rf_model.pkl                # Saved Random Forest model
├── scaler.pkl                       # Saved StandardScaler
├── train_columns.pkl                # Training feature-column schema
├── categorical_options_df.pkl       # Categorical options for the UI
│
├── requirements.txt                 # Python dependencies
├── LICENSE                          # Project license
└── README.md                        # Project documentation
```

## Getting Started

### 1. Clone the repository

``` bash
git clone https://github.com/Sakethram14/Employee_Salary_Prediction.git
cd Employee_Salary_Prediction
```

### 2. Create and activate a virtual environment (recommended)

**Windows**

``` bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

``` bash
streamlit run streamlit_app.py
```

Streamlit will display a local URL in the terminal. Open that URL in
your browser to use the application.

### 5. Generate a prediction

1.  Enter the employee's professional and educational details.
2.  Select the relevant role, location, department, technology stack,
    and employment type.
3.  Set work and performance-related values.
4.  Click **Calculate Salary Prediction**.
5.  View the estimated salary displayed in Indian Rupees.

## Running the Training Notebook

To inspect or rerun the model-development workflow:

1.  Open `esdproject.ipynb` in Jupyter Notebook or Google Colab.
2.  Ensure `employee_salary_large.csv` is available in the notebook's
    working directory.
3.  Install the notebook's required machine learning libraries if they
    are not already installed.
4.  Run the notebook cells in sequence to execute preprocessing, model
    training, hyperparameter tuning, and evaluation.

The Streamlit application uses the committed `.pkl` artifacts;
retraining the models is not required just to run the application.

## Important Implementation Details

-   The application creates the engineered features from the values
    entered by the user.
-   Categorical inputs are one-hot encoded and aligned to the saved
    training columns before prediction.
-   The saved scaler transforms the input before it is passed to the
    trained model.
-   The model and preprocessing artifacts must remain accessible at the
    paths expected by `streamlit_app.py`.
-   The training notebook and inference application should use
    consistent preprocessing logic. If the training pipeline changes,
    regenerate and replace the corresponding model and preprocessing
    artifacts together.

## Limitations

-   Predictions depend on the coverage, quality, and representativeness
    of the available dataset.
-   A model trained on one dataset may not generalize to every
    organization, industry, or labor market.
-   The displayed estimate is not a guaranteed salary offer or a
    substitute for current compensation research.
-   The repository does not establish that the model has been validated
    for real-world compensation decisions.

## License

This project is distributed under the license included in the
[`LICENSE`](LICENSE) file.

## Author

**Saketh Ram**

-   GitHub: [@Sakethram14](https://github.com/Sakethram14)
-   Repository: [Employee Salary
    Prediction](https://github.com/Sakethram14/Employee_Salary_Prediction)
