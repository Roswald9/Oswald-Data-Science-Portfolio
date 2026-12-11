from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import kagglehub
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Unsupervised Learning Explorer", layout="wide")

RANDOM_STATE = 42
NONE = "(none)"

# Keyword rules for grouping LEGO's ~135 colors and ~57 part categories 
# into a manageable number of features.
COLOR_FAMILIES = [
    ("brown", ["brown"]),
    ("gray", ["gray", "grey"]),
    ("black", ["black"]),
    ("white", ["white"]),
    ("tan", ["tan", "flesh", "nougat"]),
    ("red", ["red"]),
    ("orange", ["orange"]),
    ("yellow", ["yellow"]),
    ("green", ["green", "lime"]),
    ("blue", ["blue", "azure"]),
    ("purple", ["purple", "violet", "lavender"]),
    ("pink", ["pink", "magenta"]),
]
PART_GROUPS = [
    ("technic", ["technic"]),
    ("minifig", ["minifig"]),
    ("duplo", ["duplo"]),
    ("plates", ["plate"]),
    ("tiles", ["tile"]),
    ("bricks", ["brick"]),
]
LEGO_DEFAULT_EXCLUDE = {"year", "total_pieces", "unique_parts", "unique_colors"}

LEGO_DICTIONARY = """
| Feature | Meaning |
|---|---|
| `log_total_pieces` | Size of the set (log scale, so a few giant sets don't dominate) |
| `log_unique_parts` | How many different part types the set uses (log scale) |
| `log_unique_colors` | How many different colors the set uses (log scale) |
| `pieces_per_unique_part` | How repetitive the set is (high = many copies of the same parts) |
| `avg_brightness` | Average brightness of the set's pieces (0 = black, 1 = white) |
| `pct_spare` | Share of pieces that are spares |
| `pct_color_*` | Share of the set's pieces in each color family |
| `pct_parts_*` | Share of the set's pieces in each part group (bricks, plates, tiles, Technic, minifig, Duplo, other) |
| `total_pieces`, `unique_parts`, `unique_colors`, `year` | Raw versions, not selected by default but available |
"""


# Data loading
def _family(name, groups, default="other"):
    text = str(name).lower()
    for family, keywords in groups:
        if any(k in text for k in keywords):
            return family
    return default


def _hex_brightness(hex_code):
    h = str(hex_code).strip().lstrip("#")
    if len(h) != 6:
        return np.nan
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255

@st.cache_resource(show_spinner="Downloading the LEGO dataset from Kaggle (first run only)...")
def get_lego_dir():
    """Use a local data/lego/ folder if it exists, otherwise download from Kaggle."""
    local = Path(__file__).parent / "data" / "lego"
    if (local / "sets.csv").exists():
        return local
    path = Path(kagglehub.dataset_download("rtatman/lego-database"))
    return next(path.rglob("sets.csv")).parent

@st.cache_data(show_spinner="Building LEGO set features (first load only)...")
def load_lego_features():
    """Turn the relational LEGO tables into one row of numeric features per set."""
    def read(name):
        return pd.read_csv(get_lego_dir() / name)

    sets, themes, inventories = read("sets.csv"), read("themes.csv"), read("inventories.csv")
    inv_parts, colors = read("inventory_parts.csv"), read("colors.csv")
    parts, part_cats = read("parts.csv"), read("part_categories.csv")

    # Use the earliest inventory version for each set
    inv = (inventories.sort_values("version")
           .drop_duplicates("set_num")[["id", "set_num"]]
           .rename(columns={"id": "inventory_id"}))

    colors = colors.rename(columns={"id": "color_id", "name": "color_name"})
    colors["brightness"] = colors["rgb"].map(_hex_brightness).fillna(0.5)
    is_trans = colors["is_trans"].astype(str).str.lower().isin(["t", "true"])
    colors["color_family"] = [
        "transparent" if t else _family(n, COLOR_FAMILIES)
        for n, t in zip(colors["color_name"], is_trans)
    ]

    part_cats = part_cats.rename(columns={"id": "part_cat_id", "name": "category"})
    parts = parts[["part_num", "part_cat_id"]].merge(part_cats, on="part_cat_id", how="left")
    parts["part_group"] = parts["category"].map(lambda c: _family(c, PART_GROUPS))

    d = (inv_parts.merge(inv, on="inventory_id")
         .merge(colors[["color_id", "brightness", "color_family"]], on="color_id", how="left")
         .merge(parts[["part_num", "part_group"]], on="part_num", how="left"))
    d["color_family"] = d["color_family"].fillna("other")
    d["part_group"] = d["part_group"].fillna("other")
    d["brightness"] = d["brightness"].fillna(0.5)

    spare = d["is_spare"].astype(str).str.lower().isin(["t", "true"])
    all_qty = d.groupby("set_num")["quantity"].sum()
    spare_qty = d[spare].groupby("set_num")["quantity"].sum()
    d = d[~spare]

    g = d.groupby("set_num")
    feats = pd.DataFrame({
        "total_pieces": g["quantity"].sum(),
        "unique_parts": g["part_num"].nunique(),
        "unique_colors": g["color_id"].nunique(),
    })
    feats["log_total_pieces"] = np.log1p(feats["total_pieces"])
    feats["log_unique_parts"] = np.log1p(feats["unique_parts"])
    feats["log_unique_colors"] = np.log1p(feats["unique_colors"])
    feats["pieces_per_unique_part"] = feats["total_pieces"] / feats["unique_parts"]
    feats["avg_brightness"] = (
        (d["brightness"] * d["quantity"]).groupby(d["set_num"]).sum() / feats["total_pieces"]
    )
    feats["pct_spare"] = (spare_qty.reindex(feats.index).fillna(0)
                          / all_qty.reindex(feats.index))

    def shares(col, prefix):
        t = d.pivot_table(index="set_num", columns=col, values="quantity",
                          aggfunc="sum", fill_value=0)
        return t.div(t.sum(axis=1), axis=0).add_prefix(prefix)

    feats = feats.join(shares("color_family", "pct_color_")).join(shares("part_group", "pct_parts_"))

    # Theme names, including the top-level theme (e.g. "Star Wars" instead of "Star Wars Episode 4/5/6")
    names = themes.set_index("id")["name"].to_dict()
    parents = themes.set_index("id")["parent_id"].to_dict()

    def top_theme(tid):
        for _ in range(10):
            p = parents.get(tid)
            if pd.isna(p):
                break
            tid = int(p)
        return names.get(tid, "Unknown")

    meta = sets.set_index("set_num")[["name", "year", "theme_id"]].copy()
    meta["theme"] = meta["theme_id"].map(names)
    meta["top_theme"] = meta["theme_id"].map(top_theme)
    out = meta.drop(columns="theme_id").join(feats, how="inner").reset_index()

    num_cols = out.select_dtypes("number").columns.drop("year")
    out[num_cols] = out[num_cols].round(4)
    return out


# Modeling helpers
@st.cache_data(show_spinner="Computing elbow and silhouette diagnostics...")
def kmeans_diagnostics(X, k_max):
    rows = []
    sample = min(3000, len(X))
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=sample, random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Building the hierarchy...")
def hierarchical_linkage(X, method):
    return linkage(X, method=method)


@st.cache_data(show_spinner=False)
def hierarchical_silhouettes(Z, X, k_max):
    rows = []
    for k in range(2, k_max + 1):
        labels = fcluster(Z, k, criterion="maxclust")
        sil = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else np.nan
        rows.append({"k": k, "silhouette": sil})
    return pd.DataFrame(rows)


def int_slider(label, lo, hi, default, **kwargs):
    """Slider that still works when the data only allows one value."""
    if hi <= lo:
        st.caption(f"{label}: {lo} (the only option for this data)")
        return lo
    return st.slider(label, lo, hi, min(max(default, lo), hi), **kwargs)


def lump_top(series, n=10):
    top = series.value_counts().index[:n]
    return series.where(series.isin(top), "Other")


def cluster_profile(frame, features, labels, compare):
    labels = pd.Series(labels, index=frame.index, name="Cluster")
    prof = frame[features].groupby(labels).mean().round(3)
    prof.insert(0, "rows", labels.value_counts().sort_index())
    if compare is not None:
        comp = compare.loc[frame.index].groupby(labels).agg(
            lambda s: ", ".join(f"{v} ({c})" for v, c in s.value_counts().head(3).items()))
        prof.insert(1, f"top {compare.name} values", comp)
    return prof


# Plotting helpers
def show(fig):
    """Draw a matplotlib figure in Streamlit, then free its memory."""
    st.pyplot(fig)
    plt.close(fig)


def _group_sort_key(c):
    if c.isdigit():
        return (0, int(c), "")
    if c == "Other":
        return (2, 0, "")
    return (1, 0, c)


def scatter_by_group(coords, groups, title, legend_title="Cluster"):
    """Scatter of the first two columns of coords, one color per group."""
    fig, ax = plt.subplots(figsize=(7, 5))
    if groups is None:
        ax.scatter(coords[:, 0], coords[:, 1], s=12, alpha=0.6, color="tab:blue")
    else:
        groups = pd.Series(groups).astype(str).to_numpy()
        cats = sorted(pd.unique(groups), key=_group_sort_key)
        cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
        for i, c in enumerate(cats):
            mask = groups == c
            ax.scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.6,
                       color=cmap(i % cmap.N), label=c)
        ax.legend(title=legend_title, bbox_to_anchor=(1.02, 1), loc="upper left",
                  fontsize=8, markerscale=1.5, frameon=False)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def k_line_chart(df, y, title, y_title, k_selected):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["k"], df[y], marker="o")
    ax.axvline(k_selected, linestyle="--", color="gray")
    ax.set_xticks(df["k"])
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel(y_title)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# Sidebar: data and features
st.title("Unsupervised Learning Explorer")
st.markdown(
    "Find structure in data **without labels**. Pick a dataset and the columns to use, "
    "then explore three methods: **k-means**, **hierarchical clustering**, and **PCA**. "
    "Every chart updates as soon as you change a setting."
)

df = None
default_exclude, default_compare = set(), None
is_lego = False

with st.sidebar:
    st.header("1. Data")
    source = st.radio("Dataset", ["Sample: LEGO sets (Kaggle)", "Upload your own CSV"])

    if source.startswith("Sample"):
        is_lego = True
        try:
            df = load_lego_features()
        except Exception as err:
            st.error(f"Couldn't load the LEGO dataset from Kaggle: {err}")
            st.stop()
        min_pieces = st.slider("Minimum pieces per set", 0, 500, 50, 10,
                               help="Removes tiny sets (keychains, polybags, spare-part packs) "
                                    "that would otherwise form their own clusters.")
        y_lo, y_hi = int(df["year"].min()), int(df["year"].max())
        years = st.slider("Release years", y_lo, y_hi, (y_lo, y_hi))
        df = df[(df["total_pieces"] >= min_pieces) & df["year"].between(*years)].reset_index(drop=True)
        default_exclude = LEGO_DEFAULT_EXCLUDE
        default_compare = "top_theme"
    else:
        uploaded = st.file_uploader("Upload a CSV file", type="csv")
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
            except Exception as err:
                st.error(f"Couldn't read that file: {err}")
                st.stop()

if df is None:
    st.info("Upload a CSV in the sidebar, or switch to the sample LEGO dataset.")
    st.stop()

numeric_cols = df.select_dtypes(include="number").columns.tolist()
if len(numeric_cols) < 2:
    st.error("This dataset needs at least two numeric columns to cluster.")
    st.stop()

with st.sidebar:
    st.header("2. Features")
    features = st.multiselect(
        "Columns to use as features", numeric_cols,
        default=[c for c in numeric_cols if c not in default_exclude],
        help="Numeric columns are preselected. Add or remove any you like.")
    scale = st.checkbox(
        "Standardize features (recommended)", value=True,
        help="Rescales every feature to mean 0 and standard deviation 1, so columns measured "
             "in big units (like piece counts) don't drown out small ones (like percentages).")

    other_cols = df.columns.tolist()
    compare_idx = other_cols.index(default_compare) + 1 if default_compare in other_cols else 0
    compare_col = st.selectbox("Column to compare clusters against (optional)", [NONE] + other_cols,
                               index=compare_idx,
                               help="Not used for clustering. Shown next to each cluster so you can "
                                    "see whether the clusters line up with a known grouping.")

if len(features) < 2:
    st.warning("Pick at least two feature columns in the sidebar.")
    st.stop()

clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=features).reset_index(drop=True)
dropped = len(df) - len(clean)
if len(clean) < 10:
    st.error("Fewer than 10 complete rows remain after removing missing values.")
    st.stop()

X_raw = clean[features].to_numpy(dtype=float)
X = StandardScaler().fit_transform(X_raw) if scale else X_raw
compare = clean[compare_col].astype(str).rename(compare_col) if compare_col != NONE else None
k_max = min(10, len(clean) - 1)

# Fixed 2-D projection used to draw the clustering results
proj2 = PCA(n_components=2).fit_transform(X)

tab_data, tab_km, tab_hc, tab_pca = st.tabs(["Data", "K-means", "Hierarchical", "PCA"])


# Data tab
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows used", f"{len(clean):,}")
    c2.metric("Features selected", len(features))
    c3.metric("Rows dropped (missing values)", f"{dropped:,}")
    st.markdown("**Preview of the data** (first 200 rows):")
    st.dataframe(clean.head(200))
    if is_lego:
        st.markdown(
            "Each row is one official LEGO set. The features were built by joining the Kaggle tables "
            "(sets, inventories, inventory parts, colors, and part categories) and asking: *what is "
            "this set made of?* The clustering never sees the theme, so if sets from the same theme "
            "end up together, the algorithm found that pattern from the bricks alone.")
        with st.expander("What each LEGO feature means"):
            st.markdown(LEGO_DICTIONARY)
    if not scale:
        st.warning("Standardization is off, so features with larger numbers will dominate the results.")


# K-means tab
with tab_km:
    st.subheader("K-means clustering")
    st.markdown(
        "K-means splits the rows into **k** groups. It places k center points, assigns every row "
        "to its nearest center, moves each center to the middle of its group, and repeats until "
        "nothing changes. You choose k.")
    k = int_slider("Number of clusters (k)", 2, k_max, 4, key="k_km")
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    km_labels = km.labels_ + 1

    st.markdown("#### Choosing k")
    diag = kmeans_diagnostics(X, k_max)
    c1, c2 = st.columns(2)
    with c1:
        show(k_line_chart(diag, "inertia", "Elbow plot", "Inertia (within-cluster spread)", k))
        st.caption(
            "**Elbow plot:** inertia measures how spread out the points are inside their clusters "
            "(lower = tighter clusters). It always drops as k grows, so look for the **elbow**: the "
            "point where adding another cluster stops helping much. That k is a good candidate.")
    with c2:
        show(k_line_chart(diag, "silhouette", "Silhouette score", "Average silhouette", k))
        st.caption(
            "**Silhouette score:** for each point, compares how close it is to its own cluster versus "
            "the next-nearest cluster. It ranges from -1 to 1. Higher is better: near 1 means "
            "clearly separated clusters, near 0 means overlapping ones. The peak is a good choice of k.")
    current_sil = diag.loc[diag["k"] == k, "silhouette"].iloc[0]
    st.metric(f"Silhouette score at k = {k}", f"{current_sil:.3f}")

    st.markdown("#### Results")
    show(scatter_by_group(proj2, km_labels, f"K-means clusters (k = {k})"))
    st.caption(
        "**Cluster scatterplot:** every dot is one row. Your selected features are compressed into "
        "two axes (PC1 and PC2, see the PCA tab) just so they can be drawn on a flat chart. Colors "
        "show which cluster k-means assigned. Well-separated color blobs mean distinct groups. "
        "Overlap can happen because the clustering used all the features, not just these two axes.")
    st.markdown("**What's in each cluster** (average value of each feature):")
    st.dataframe(cluster_profile(clean, features, km_labels, compare))
    st.caption(
        "Compare rows to describe each cluster in plain words. For example, one cluster might have "
        "high `pct_parts_technic`, so that's the Technic-heavy group. The **top values** column "
        "shows the most common categories in each cluster from your comparison column.")


# Hierarchical tab
with tab_hc:
    st.subheader("Hierarchical (agglomerative) clustering")
    st.markdown(
        "Hierarchical clustering starts with every row as its own group, then repeatedly merges "
        "the two closest groups until everything is one big group. The result is a family tree "
        "(**dendrogram**). Cutting the tree at some height gives you clusters.")
    c1, c2, c3 = st.columns(3)
    with c1:
        method = st.selectbox(
            "Linkage method", ["ward", "complete", "average", "single"],
            help="How the distance between two groups is measured. "
                 "Ward: merge whichever pair adds the least spread (compact, even groups). "
                 "Complete: distance between the two farthest points. "
                 "Average: average distance between all pairs. "
                 "Single: distance between the two closest points (tends to make long chains).")
    with c2:
        k_hc = int_slider("Number of clusters", 2, k_max, 4, key="k_hc")
    with c3:
        max_rows = st.slider("Max rows to use", 200, 3000, 1500, 100,
                             help="Hierarchical clustering compares every pair of rows, so larger "
                                  "datasets are randomly sampled to keep the app fast.")

    m = min(max_rows, len(X))
    idx = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(X), size=m, replace=False))
    Xs = X[idx]
    if m < len(X):
        st.caption(f"Using a random sample of {m:,} of {len(X):,} rows.")

    Z = hierarchical_linkage(Xs, method)
    hc_labels = fcluster(Z, k_hc, criterion="maxclust")
    n_found = len(np.unique(hc_labels))
    if n_found < k_hc:
        st.warning(f"This tree can only be cut into {n_found} clusters here. "
                   "Single linkage often does this; try ward or average.")

    cut = (Z[-k_hc, 2] + Z[-(k_hc - 1), 2]) / 2 if k_hc <= len(Z) else 0
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=cut,
               above_threshold_color="lightgray", leaf_rotation=90, leaf_font_size=8)
    ax.axhline(cut, linestyle="--", color="black", linewidth=1)
    ax.set_ylabel("Merge distance")
    ax.set_xlabel("Branches (numbers in parentheses = rows inside that branch)")
    ax.set_title(f"Dendrogram ({method} linkage), cut into {k_hc} clusters")
    fig.tight_layout()
    show(fig)
    st.caption(
        "**Dendrogram:** read it from the bottom up. Each joint is a merge, and its height shows how "
        "different the two groups were. The dashed line is where the tree is cut. Each colored "
        "branch below it is one cluster. **Tall vertical gaps** mean the groups are genuinely "
        "different. If you can draw a horizontal line through a big gap, that's a natural number "
        "of clusters. Only the top 30 branches are drawn to keep it readable.")

    hc_diag = hierarchical_silhouettes(Z, Xs, k_max)
    c1, c2 = st.columns(2)
    with c1:
        show(k_line_chart(hc_diag, "silhouette", "Silhouette score by number of clusters",
                          "Average silhouette", k_hc))
        st.caption("Same idea as on the K-means tab: higher means cleaner, better-separated clusters.")
    with c2:
        show(scatter_by_group(proj2[idx], hc_labels, f"Hierarchical clusters (k = {k_hc})"))
        st.caption("The same 2-D view as the K-means tab, colored by hierarchical cluster. "
                   "Compare the two to see where the methods agree.")
    st.markdown("**What's in each cluster:**")
    st.dataframe(cluster_profile(clean.iloc[idx], features, hc_labels, compare))


# PCA tab
with tab_pca:
    st.subheader("Principal Component Analysis (PCA)")
    st.markdown(
        "PCA doesn't make clusters. It **compresses** many features into a few new ones, called "
        "principal components, that capture as much of the variation as possible. PC1 is the single "
        "direction along which the rows differ most, PC2 is the next-biggest direction (unrelated to "
        "PC1), and so on. It's useful for seeing high-dimensional data in 2-D and for finding "
        "which features move together.")
    max_comp = min(len(features), 10)
    n_comp = int_slider("Number of components", 2, max_comp, 3, key="n_pca")
    pca = PCA(n_components=n_comp).fit(X)
    scores = pca.transform(X)

    ev = pd.DataFrame({"Component": [f"PC{i + 1}" for i in range(n_comp)],
                       "Explained (%)": pca.explained_variance_ratio_ * 100})
    ev["Cumulative (%)"] = ev["Explained (%)"].cumsum()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(ev["Component"], ev["Explained (%)"], color="tab:blue", label="This component")
    ax.plot(ev["Component"], ev["Cumulative (%)"], marker="o", color="tab:orange", label="Cumulative")
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of total variation")
    ax.set_title("Explained variance")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    show(fig)
    st.caption(
        f"**Explained-variance plot:** each bar shows how much of the data's total variation one "
        f"component captures, and the line adds them up. Here, {n_comp} components keep "
        f"**{ev['Cumulative (%)'].iloc[-1]:.0f}%** of the information from {len(features)} original "
        f"features. A common rule of thumb is to keep enough components to reach 70-90%.")

    color_options = ["K-means clusters (from the K-means tab)", "None"]
    if compare is not None:
        color_options.insert(1, compare_col)
    color_by = st.radio("Color points by", color_options, horizontal=True)
    if color_by.startswith("K-means"):
        groups, legend_title = km_labels, "K-means cluster"
    elif color_by == compare_col:
        groups, legend_title = lump_top(compare).to_numpy(), compare_col
    else:
        groups, legend_title = None, ""
    show(scatter_by_group(scores, groups, "Rows plotted on the first two principal components",
                          legend_title=legend_title))
    st.caption(
        "**PCA scatterplot:** each dot is a row, placed by its scores on PC1 and PC2. Dots that are "
        "close together have similar feature values overall. Separate clumps suggest natural groups. "
        "When coloring by a category, only the 10 most common values are shown; the rest are 'Other'.")

    loadings = pd.DataFrame(pca.components_.T, index=features,
                            columns=[f"PC{i + 1}" for i in range(n_comp)]).round(3)
    st.markdown("**Loadings** (how much each original feature contributes to each component):")
    st.dataframe(loadings.style.background_gradient(cmap="RdBu", vmin=-1, vmax=1))
    st.caption(
        "**Loadings table:** large positive (blue) or negative (red) numbers mean that feature "
        "strongly drives the component. Features with the same sign in a column rise and fall "
        "together. Use the biggest loadings to name each component in plain words, like "
        "'big, colorful sets' or 'Technic-heavy vs. brick-heavy'.")