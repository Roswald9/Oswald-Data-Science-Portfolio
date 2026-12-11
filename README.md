# Oswald-Data-Science-Portfolio

## Major: Mechanical Engineering
## Minor: Data Science

# Overview
- This portfolio will be used to document my projects throughout "Intro to Data Science"
- This class was taken from August 2026 through December 2026

# At a Glance

| Project | Description | Link |
|---|---|---|
| **Portfolio Update 1: NHL Player Salary & Performance Dashboard** | A Streamlit dashboard comparing 2025-26 NHL skaters on age, scoring, and cap hit. A linear trend finds the best-value contracts, the players paid furthest below what their points predict. | [View project]([https://github.com/Roswald9/Oswald-Data-Science-Portfolio/tree/main/basic_streamlit_app]) |
| **Portfolio Update 2: Tidy Data Project** | A Jupyter notebook that reshapes the wide 2008 Olympic medalists dataset into tidy format with pandas, then explores medal counts by sport, gender, and medal type with charts and pivot tables. | [View project]([https://github.com/Roswald9/Oswald-Data-Science-Portfolio/tree/main/TidyData_Project]) |
| **Portfolio Update 3: Machine Learning Explorer** | A Streamlit app for supervised learning. Users train classification and regression models on the OpenML hazelnut contamination dataset or their own CSV, tune hyperparameters, and compare results to a baseline and cross-validation. | [View project]([https://oswald-data-science-portfolio-bwqsprpbubx4jipcerpzjs.streamlit.app/]) |
| **Final Project: Unsupervised Learning Explorer** | A Streamlit app that applies k-means, hierarchical clustering, and PCA to the Kaggle LEGO Database or an uploaded CSV, grouping sets by what they're made of without using any labels. | [View project]([https://oswald-data-science-portfolio-zxopxcmvb9immufe4tyuv5.streamlit.app/]) |

# Portfolio Update 1

NHL data analysis project including a basic streamlit app, comparing
- Cap Hit
- Cost per Point
- Goals 
- Assists
- Points
- Age

The main goals of the project
- Determine the best players based on cap hit, cost per point (Cap hit divided by points), goals, assists, points, age, etc
- Develop a strong metric to analyze NHL Skaters

Note that this data is using last full season data (2025-26), with goalies excluded

# Portfolio Update 2

This project applies tidy data principles to a dataset of 2008 Olympic
medalists using Python and pandas. The notebook transforms the original
dataset from wide to long format, separates combined variables, cleans
the data, and organizes different observational units into separate
tables. It then uses exploratory data analysis, visualizations, and pivot
tables to investigate medal distributions across sports, genders, and
medal types.

### How This Project Complements My Portfolio

This project complements my broader coding portfolio by demonstrating
my ability to clean, transform, organize, and analyze real-world data.
This project also highlights pandas data manipulation, exploratory analysis, and
data visualization.


## Portfolio Update 3: Interactive Machine Learning Application

### Machine Learning Explorer – Hazelnut Contamination Detection

For this portfolio update, I developed an interactive machine learning application using Python, Streamlit, and Scikit-learn. The application uses the Hazelnut Contamination Detection dataset from OpenML to predict whether a hazelnut spread sample is contaminated based on its microwave measurement characteristics.

Users can also upload their own CSV datasets, select target and input features, experiment with different supervised learning algorithms, and adjust model hyperparameters. The application evaluates model performance using accuracy, precision, recall, and F1 score, with visualizations such as confusion matrices to help interpret results.

### What I Learned

This project allowed me to build on my understanding of supervised machine learning and apply concepts from coursework in an interactive application. Specifically, I gained experience with:

- Implementing classification and regression models using Scikit-learn.
- Preparing datasets through feature selection, preprocessing, and train/test splitting.
- Adjusting hyperparameters and observing their effects on model performance.
- Evaluating models using appropriate performance metrics.
- Developing interactive Python applications using Streamlit.
- Deploying a machine learning application through Streamlit Community Cloud.

### Portfolio Integration

This project represents an expansion of my data science portfolio beyond traditional data analysis and visualization. By combining Python programming, machine learning, and interactive application development, I created a tool that allows users to experiment with predictive models and explore how different modeling decisions affect results.

It also provided practical experience deploying a Python application for public access, demonstrating how machine learning concepts can be translated into an accessible, interactive tool.

