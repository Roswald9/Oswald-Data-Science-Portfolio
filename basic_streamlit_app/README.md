# NHL Player Salary & Performance Dashboard

Portfolio Update 1 - Rowan Oswald

## Overview
This Streamlit app compares NHL skaters from the 2025-26 season to see whether player pay matches on-ice production.

With the app, users can:

- **Filter players** by age, games played, cap hit, and position using the sidebar.
- **View summary metrics** for the filtered players: average cap hit, average points, and median cost per point.
- **Sort the player table** by name, age, games played, goals, assists, points, points per game, cap hit, or cost per point, in ascending or descending order.
- **See whether pay matches production** with a scatterplot of cap hit vs. points, a trend line, and the correlation between them.
- **Find the best value contracts**, the 10 players who earn the most below what their point total predicts.

### Stats Compared
- Age
- Games Played
- Goals
- Assists
- Points
- Points per Game
- Cap Hit
- Cost per Point (cap hit divided by points)


### Project Goals
- Determine the best players based on cap hit, cost per point (Cap hit divided by points), goals, assists, points, age, etc
- Develop a strong metric to analyze NHL Skaters

### Data Notes
- Using last full season data (2025-26)
- Goalies excluded
- Data pulled from CapWages

## Running the App Locally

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

5. **Make sure the data file is in place.** The app reads the player data from a `Data/` folder next to `main.py`:
   ```
   .
   ├── main.py
   ├── requirements.txt
   ├── README.md
   └── Data/
       └── PlayerData2526.csv
   ```

6. **Start the app:**
   ```bash
   streamlit run main.py
   ```

## Libraries and Versions

| Library | Version | Used for |
|---|---|---|
| [Streamlit](https://streamlit.io/) | 1.68.0 | Web app interface, filters, and metrics |
| [pandas](https://pandas.pydata.org/) | 3.1.2 | Loading, cleaning, filtering, and sorting data |
| [NumPy](https://numpy.org/) | 2.5.5 | Fitting the linear trend for value contracts |
| [Matplotlib](https://matplotlib.org/) | 3.11.2 | Plot layout and labels |
| [seaborn](https://seaborn.pydata.org/) | 0.13.2 | Regression scatterplot and bar chart |

## Methods and Adjustable Settings

All methods run on whichever players match the sidebar filters, so changing a filter updates every result.

### Correlation and Trend Line

The "Does Pay Match Production?" section plots each player's cap hit against their points, with a fitted regression line and a shaded confidence band (seaborn's `regplot`). The **Pearson correlation** shows how strongly the two move together: values near 1 mean higher scorers are paid more, and values near 0 mean pay and points are unrelated.

### Linear Regression for Value Contracts

The "Best Value Contracts" section fits a straight line (`numpy.polyfit`, degree 1) that predicts each player's **expected cap hit** from their points. Each player's value is their expected cap hit minus their actual cap hit. The 10 players paid furthest below their expected cap hit are shown as the best value contracts.

**Adjustable settings:**
- **Age, games played, and cap hit ranges** (sliders) and **position** (multiselect). These change which players the correlation and trend line are fitted on.
- **Sort column and sort order** (dropdowns) for the player table.

## References

1. Streamlit documentation: API reference for widgets, sliders, metrics, and layout. https://docs.streamlit.io/
2. seaborn documentation, `regplot`: scatterplots with a fitted regression line. https://seaborn.pydata.org/generated/seaborn.regplot.html
3. NumPy documentation, `numpy.polyfit`: least-squares polynomial (linear) fit. https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html
4. pandas documentation, `DataFrame.corr` and `Series.corr`: correlation between columns. https://pandas.pydata.org/docs/reference/api/pandas.Series.corr.html
5. CapWages https://capwages.com/players/active