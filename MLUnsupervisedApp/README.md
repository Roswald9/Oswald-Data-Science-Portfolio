# Unsupervised Learning Explorer

## Overview

The Unsupervised Learning Explorer is an interactive Streamlit app for finding patterns in data that has no labels. It applies three unsupervised learning methods to any dataset: **k-means clustering**, **hierarchical clustering**, and **principal component analysis (PCA)**.

With the app, users can:

- **Use the built-in sample dataset or upload their own CSV file.** The sample is the [LEGO Database](https://www.kaggle.com/datasets/rtatman/lego-database) from Kaggle, which covers every official LEGO set as of July 2017. The app joins its linked tables (sets, inventories, parts, colors, part categories, and themes) into one row per set that describes what the set is made of: its size, how many colors and part types it uses, its color mix, and its share of bricks, plates, tiles, Technic, minifig, and Duplo pieces.
- **Choose which columns to use as features.** Numeric columns are preselected, but the user has the final say.
- **Turn standardization on or off.** Standardization rescales every feature to mean 0 and standard deviation 1, so features measured in large units don't dominate the results.
- **Adjust each model's hyperparameters** with sliders and dropdowns. Results rerun and update immediately.
- **Read plain-language explanations** under every chart that describe what it shows and how to interpret it.
- **Compare clusters to a known grouping.** For example, the user can check whether LEGO sets from the same theme end up in the same cluster. The comparison column is never used for clustering, so any match means the algorithm found the pattern from the bricks alone.

## Deployed App

**Live app:** https://oswald-data-science-portfolio-zxopxcmvb9immufe4tyuv5.streamlit.app/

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

5. **Make sure the LEGO data files are in place.** The sample dataset should be in a `data/lego/` folder next to `app.py`:
   ```
   .
   ├── app.py
   ├── requirements.txt
   ├── README.md
   └── data/
       └── lego/
           ├── sets.csv
           ├── themes.csv
           ├── inventories.csv
           ├── inventory_parts.csv
           ├── colors.csv
           ├── parts.csv
           └── part_categories.csv
   ```
   These files come from the [Kaggle LEGO Database](https://www.kaggle.com/datasets/rtatman/lego-database).

6. **Start the app:**
   ```bash
   streamlit run app.py
   ```
   The app opens in your browser at `http://localhost:8501`.

## Libraries and Versions

| Library | Version | Used for |
|---|---|---|
| [Streamlit](https://streamlit.io/) | 1.68.0 | Web app interface and widgets |
| [pandas](https://pandas.pydata.org/) | 3.1.2 | Loading, joining, and summarizing data |
| [NumPy](https://numpy.org/) | 2.5.5 | Numerical arrays and math |
| [scikit-learn](https://scikit-learn.org/) | 1.10.0 | K-means, PCA, standardization, silhouette scores |
| [SciPy](https://scipy.org/) | 1.18.1 | Hierarchical clustering and dendrograms |
| [Matplotlib](https://matplotlib.org/) | 3.11.2 | All plots |

## Models and Adjustable Hyperparameters

All three models run on the features the user selects. Features are standardized first unless the user turns scaling off.

### K-means Clustering

K-means splits the data into **k** groups. It assigns each row to the nearest of k center points, moves each center to the middle of its group, and repeats until the groups stop changing.

- **Adjustable hyperparameter:** the number of clusters, **k** (slider, 2 to 10).
- **Plots:** a cluster scatterplot (drawn on the first two principal components) and a table of each cluster's average feature values.
- **Diagnostics for choosing k:** an **elbow plot** of inertia (within-cluster spread) against k, and a **silhouette score plot** showing how well separated the clusters are at each k.

### Hierarchical (Agglomerative) Clustering

Hierarchical clustering starts with every row as its own group and repeatedly merges the two closest groups, building a tree of merges called a dendrogram. Cutting the tree at a chosen height produces the clusters.

- **Adjustable hyperparameters:**
  - **Linkage method** (dropdown): ward, complete, average, or single. This controls how the distance between two groups is measured.
  - **Number of clusters** (slider, 2 to 10). This sets where the dendrogram is cut.
  - **Max rows to use** (slider, 200 to 3,000). Hierarchical clustering compares every pair of rows, so large datasets are randomly sampled to keep the app fast.
- **Plots:** a dendrogram with the cut line shown, a silhouette score plot, a cluster scatterplot, and a table of cluster averages.

### Principal Component Analysis (PCA)

PCA compresses many features into a few new ones, called principal components, that capture as much of the data's variation as possible. It helps visualize high-dimensional data and shows which features move together.

- **Adjustable hyperparameter:** the **number of components** (slider, 2 up to the number of selected features, capped at 10).
- **Plots:** an **explained-variance plot** (variance captured by each component, plus the running total), a **scatterplot** of the first two components that can be colored by k-means cluster or a comparison column, and a **loadings table** showing how much each original feature contributes to each component.

## References

1. Streamlit documentation: API reference for widgets, caching, and layout. https://docs.streamlit.io/
2. scikit-learn User Guide, Clustering: k-means, the elbow method, and silhouette scores. https://scikit-learn.org/stable/modules/clustering.html
3. scikit-learn User Guide, Decomposing signals in components (PCA). https://scikit-learn.org/stable/modules/decomposition.html#pca
4. SciPy documentation, Hierarchical clustering (`scipy.cluster.hierarchy`): `linkage`, `fcluster`, and `dendrogram`. https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html
5. Streamlit Community Cloud documentation: deploying an app from GitHub. https://docs.streamlit.io/deploy/streamlit-community-cloud
6. Tatman, R. *LEGO Database* [Dataset]. Kaggle. Sourced from Rebrickable. https://www.kaggle.com/datasets/rtatman/lego-database

LEGO is a trademark of the LEGO Group, which does not sponsor or endorse this project.