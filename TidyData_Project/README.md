# Tidy Data Project: 2008 Olympic Medalists

Portfolio Update 2 - Rowan Oswald

## Overview

The goal of this project is to apply tidy data principles to the
`olympics_08_medalists.csv` dataset and perform exploratory data analysis
(EDA) on the 2008 Olympic medalists.

The original dataset is structured in a wide format, with separate columns
representing combinations of gender and sport. This structure makes it
more difficult to compare medal distributions and aggregate data across
categories.

Tidy data follows three main principles:

1. Each variable forms its own column.
2. Each observation forms its own row.
3. Each type of observational unit forms its own table.

The notebook uses pandas to reshape and clean the dataset into a tidy
format. Visualizations and pivot tables are then used to explore medal
distributions by medal type, sport, and gender.

With the notebook, users can:

- **See how a wide dataset is reshaped into tidy format** step by step using pandas `melt`.
- **Follow the cleaning process**: splitting combined gender/sport columns, standardizing text, and removing empty entries.
- **Check the cleaned data** with validation steps that confirm there are no missing values and only valid medal and gender values.
- **Explore medal distributions** through bar charts, a pivot table, a heatmap, and cross-tabulations by medal type, sport, and gender.

### Dataset

- **File:** `olympics_08_medalists.csv`
- **Original shape:** 1,875 medalists × 71 columns (a name column plus 70 `gender_sport` columns, such as `male_archery` and `female_swimming`)
- **Tidy shape:** 1,875 medal records × 4 columns (`medalist_name`, `gender`, `sport`, `medal`) covering 38 sports
- **Source:** [add where the dataset came from]

## Viewing the Notebook

**Notebook on GitHub:** [paste the link to TidyDataNotebook.ipynb in your repo here]

GitHub displays the notebook with all outputs and charts, so it can be viewed without installing anything.

## Running the Notebook Locally

1. **Install Python 3.11 or newer** from [python.org](https://www.python.org/downloads/) if it isn't already installed.

2. **Clone the repository** and move into the project folder:
   ```bash
   git clone [your GitHub repo URL]
   cd [your repo folder name]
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

5. **Make sure the data file is in place.** The notebook reads the CSV from the same folder:
   ```
   .
   ├── TidyDataNotebook.ipynb
   ├── olympics_08_medalists.csv
   ├── requirements.txt
   └── README.md
   ```

6. **Start Jupyter and open the notebook:**
   ```bash
   jupyter notebook TidyDataNotebook.ipynb
   ```
   Then run all cells from top to bottom (**Run → Run All Cells**, or **Kernel → Restart & Run All** in the classic interface).

## Libraries and Versions

| Library | Version | Used for |
|---|---|---|
| [pandas](https://pandas.pydata.org/) | 3.1.2 | Reshaping, cleaning, pivot tables, and cross-tabulations |
| [NumPy](https://numpy.org/) | 2.5.5 | Labeling team vs. individual sports |
| [Matplotlib](https://matplotlib.org/) | 3.11.2 | Plot layout and labels |
| [seaborn](https://seaborn.pydata.org/) | 0.13.2 | Bar charts, count plots, and heatmap |
| [Jupyter](https://jupyter.org/) | 1.1.1 | Running the notebook |

## Methods

This project focuses on data cleaning and exploratory analysis rather than modeling, so there are no adjustable hyperparameters. The main techniques are:

### Reshaping to Tidy Format

- **`pd.melt`** turns the 70 wide `gender_sport` columns into rows, so each row is one medalist's medal.
- **`str.split`** separates the combined `gender_sport` variable into separate `gender` and `sport` columns.
- **Text cleaning** (`str.strip`, `str.replace`, `str.title`) standardizes spacing and capitalization.
- Empty entries (athletes with no medal in a given column) are dropped.

### Validation

- Checks for missing values in the tidy table.
- `assert` statements confirm that medals are only Gold, Silver, or Bronze and that gender is only Male or Female.
- Confirms each athlete still appears once after reshaping.

### Exploratory Analysis

- **Medal distribution:** bar chart of gold, silver, and bronze counts.
- **Medals by gender:** count plot plus cross-tabulations (counts and row percentages) with `pd.crosstab`.
- **Team vs. individual sports:** a new `event_type` column created with `np.where`.
- **Top 10 sports:** horizontal bar chart of the sports with the most medal records.
- **Sport × medal type:** a pivot table (`pd.pivot_table`) and a heatmap of the 15 sports with the most medal records.

## References

1. Wickham, H. (2014). *Tidy Data*. Journal of Statistical Software, 59(10). https://www.jstatsoft.org/article/view/v059i10
2. pandas documentation, `melt`: reshaping wide data to long format. https://pandas.pydata.org/docs/reference/api/pandas.melt.html
3. pandas documentation, `pivot_table`: aggregating data by rows and columns. https://pandas.pydata.org/docs/reference/api/pandas.pivot_table.html
4. seaborn documentation, `countplot` and `heatmap`. https://seaborn.pydata.org/api.html