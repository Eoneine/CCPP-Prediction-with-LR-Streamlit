# CCPP Predictor

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

A Streamlit web app for predicting the net hourly electrical energy output (EP) of a Combined Cycle Power Plant (CCPP).

## Overview

This project uses a linear regression pipeline with preprocessing to predict plant power output based on ambient conditions:

- Temperature (AT)
- Exhaust Vacuum (V)
- Ambient Pressure (AP)
- Relative Humidity (RH)

The model is trained on the CCPP dataset containing 9,568 data points collected from 2006 to 2011.

## Features

- Interactive input form in the sidebar
- Instant power output prediction
- Model coefficient display
- 3D surface visualizations
- Modern dark-themed UI
- User input marker on the prediction surface

## Model Pipeline

The saved model uses the following steps:

1. `log1p` transformation
2. `RobustScaler`
3. `LinearRegression`

Mathematically:

$$
\hat{y} = \beta_0 + \sum_{j=1}^{4} \beta_j \cdot s(\log(1 + x_j))
$$

## 3D Surface Plots

The app includes three 3D surfaces to help visualize how pairs of features affect the predicted output:

- AT vs AP
- AT vs V
- AP vs RH

Two remaining features are fixed using sidebar sliders so the surface stays easy to interpret.

## Project Structure

```text
app.py
predictors_berganda.pkl
regresi_robust_berganda.pkl
requirements.txt
README.md
.gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

## Dataset Reference

Combined Cycle Power Plant dataset:
- 9,568 data points
- Full-load operation
- Ambient variables used to predict EP

## Citation

- Pınar Tüfekci, *Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods*, International Journal of Electrical Power & Energy Systems, 2014.
- Heysem Kaya, Pınar Tüfekci, Sadık Fikret Gürgen, *Local and Global Learning Methods for Predicting Power of a Combined Gas & Steam Turbine*, ICETCEE 2012.
