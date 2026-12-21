# ============================================================
# 💎 DIAMOND PRICE PREDICTION
# Application Streamlit avec chargement automatique GitHub
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Diamond Price Prediction",
    page_icon="💎",
    layout="wide"
)

st.title("💎 Diamond Price Prediction")

st.write(
    "Explore les données des diamants et estime leur prix "
    "à partir de leurs caractéristiques."
)

st.info(
    "Cette application fournit une estimation statistique à partir "
    "du jeu de données. Le résultat n'est pas une expertise "
    "professionnelle ni une garantie de prix de vente."
)


# ============================================================
# 2. CHARGEMENT AUTOMATIQUE DU DATASET DEPUIS GITHUB
# ============================================================

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/diamond-price-prediction/"
    "main/data/dataset.csv"
)

st.sidebar.header("📂 Données")

@st.cache_data
def load_data(url):
    """Charge et prépare le dataset CSV depuis GitHub."""

    df = pd.read_csv(url, low_memory=False)

    # Supprimer les colonnes inutiles
    df = df.drop(
        columns=["Unnamed: 0"],
        errors="ignore"
    )

    # Colonnes indispensables
    required_columns = [
        "price",
        "carat",
        "cut",
        "color",
        "clarity",
        "x",
        "y",
        "z",
        "depth",
        "table"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Colonnes absentes du fichier : "
            + ", ".join(missing_columns)
        )

    # Garder uniquement les variables utilisées
    df = df[required_columns].copy()

    # Convertir les variables numériques
    numeric_columns = [
        "price",
        "carat",
        "x",
        "y",
        "z",
        "depth",
        "table"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Supprimer les lignes incomplètes
    df = df.dropna().copy()

    if df.empty:
        raise ValueError(
            "Le dataset ne contient aucune ligne exploitable."
        )

    if (df["price"] < 0).any():
        raise ValueError(
            "Le dataset contient des prix négatifs. "
            "Vérifie les données avant l'entraînement."
        )

    return df


try:
    dataset = load_data(DATA_URL)

    st.sidebar.success(
        "Dataset GitHub chargé avec succès !"
    )

except Exception as error:
    st.error(
        "Impossible de charger le dataset depuis GitHub. "
        "Vérifie que le dépôt est public et que le fichier "
        "data/dataset.csv existe bien sur la branche main."
    )

    st.exception(error)
    st.stop()


# ============================================================
# 3. PRÉPARATION ET ENTRAÎNEMENT DES MODÈLES
# ============================================================

@st.cache_resource
def train_models(data):
    """Entraîne les modèles et optimise le Decision Tree."""

    # Variables explicatives et variable cible
    X = data.drop(columns=["price"])
    y = data["price"]

    if len(data) < 5:
        raise ValueError(
            "Le dataset doit contenir au moins 5 lignes "
            "pour effectuer l'entraînement et la validation croisée."
        )

    # Identifier les variables numériques et catégorielles
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    if not numeric_features and not categorical_features:
        raise ValueError(
            "Aucune variable explicative exploitable."
        )

    # Prétraitement des variables numériques
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Prétraitement des variables catégorielles
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combiner les prétraitements
    transformers = []

    if numeric_features:
        transformers.append(
            ("num", numeric_transformer, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("cat", categorical_transformer, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # Séparation entraînement / test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0
    )

    # Modèles à comparer
    models = {
        "Linear Regression": LinearRegression(),

        "K Neighbors Regressor": KNeighborsRegressor(),

        "Decision Tree Regressor": DecisionTreeRegressor(
            random_state=0
        )
    }

    results = []

    # Entraînement et évaluation des modèles
    for name, estimator in models.items():

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results.append({
            "Model": name,

            "RMSE": np.sqrt(
                mean_squared_error(y_test, predictions)
            ),

            "MAE": mean_absolute_error(
                y_test,
                predictions
            ),

            "R2": r2_score(
                y_test,
                predictions
            )
        })

    # Optimisation du Decision Tree
    tree_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),

        ("model", DecisionTreeRegressor(
            random_state=0
        ))
    ])

    parameters = {
        "model__criterion": [
            "squared_error",
            "friedman_mse",
            "absolute_error"
        ],

        "model__max_depth": range(5, 10)
    }

    # Adapter le nombre de folds aux observations disponibles
    cv_folds = min(4, len(X_train))

    if cv_folds < 2:
        raise ValueError(
            "Pas assez de données pour effectuer "
            "la validation croisée."
        )

    search = GridSearchCV(
        estimator=tree_pipeline,
        param_grid=parameters,
        cv=cv_folds,
        scoring="neg_mean_squared_error",
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    # Meilleur modèle
    best_model = search.best_estimator_

    # Évaluation du modèle optimisé
    final_predictions = best_model.predict(X_test)

    final_results = {
        "Model": "Optimized Decision Tree",

        "RMSE": np.sqrt(
            mean_squared_error(
                y_test,
                final_predictions
            )
        ),

        "MAE": mean_absolute_error(
            y_test,
            final_predictions
        ),

        "R2": r2_score(
            y_test,
            final_predictions
        )
    }

    results.append(final_results)

    return (
        pd.DataFrame(results),
        best_model,
        search.best_params_
    )


# ============================================================
# 4. LANCEMENT DE L'ENTRAÎNEMENT
# ============================================================

with st.spinner(
    "Entraînement des modèles en cours... "
    "Cela peut prendre quelques minutes."
):

    try:
        results, best_model, best_params = train_models(dataset)

    except Exception as error:
        st.error(
            f"Erreur pendant l'entraînement des modèles : {error}"
        )
        st.stop()

st.sidebar.success("Modèles entraînés avec succès !")
st.success("Les modèles sont prêts !")


# ============================================================
# 5. TABLEAU DE BORD
# ============================================================

st.header("📊 Tableau de bord")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Nombre de diamants",
    f"{len(dataset):,}"
)

col2.metric(
    "Nombre de variables",
    len(dataset.columns)
)

col3.metric(
    "Prix moyen",
    f"${dataset['price'].mean():,.2f}"
)

st.write("### Aperçu des données")

st.dataframe(
    dataset.head(10),
    use_container_width=True
)

st.write("### Statistiques descriptives")

st.dataframe(
    dataset.describe().T,
    use_container_width=True
)


# ============================================================
# 6. ONGLETS DE L'APPLICATION
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🔎 Exploration",
    "📈 Visualisations",
    "🤖 Performance des modèles",
    "💎 Estimation du prix"
])


# ============================================================
# ONGLET 1 : EXPLORATION
# ============================================================

with tab1:

    st.subheader("Exploration des données")

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Dimensions du dataset**")

        st.write(f"Lignes : {dataset.shape[0]}")

        st.write(f"Colonnes : {dataset.shape[1]}")

    with col2:

        st.write("**Valeurs manquantes**")

        missing = dataset.isnull().sum()

        st.dataframe(
            missing.rename("Valeurs manquantes"),
            use_container_width=True
        )

    st.write("### Répartition des catégories")

    category = st.selectbox(
        "Choisir une caractéristique",
        ["cut", "color", "clarity"]
    )

    st.bar_chart(
        dataset[category].value_counts()
    )


# ============================================================
# ONGLET 2 : VISUALISATIONS
# ============================================================

with tab2:

    st.subheader("Analyse graphique des diamants")

    # Distribution des prix
    st.write("### Distribution des prix")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.histplot(
        dataset["price"],
        bins=40,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Prix ($)")
    ax.set_ylabel("Nombre de diamants")

    st.pyplot(fig)
    plt.close(fig)

    # Distribution du carat
    st.write("### Distribution du poids (carat)")

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.histplot(
        dataset["carat"],
        bins=30,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Carat")
    ax.set_ylabel("Nombre de diamants")

    st.pyplot(fig)
    plt.close(fig)

    # Dimensions par rapport au prix
    st.write("### Dimensions et prix")

    dimension = st.selectbox(
        "Choisir une dimension",
        ["x", "y", "z"]
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.scatterplot(
        data=dataset,
        x=dimension,
        y="price",
        alpha=0.4,
        ax=ax
    )

    ax.set_xlabel(f"{dimension} (mm)")
    ax.set_ylabel("Prix ($)")

    st.pyplot(fig)
    plt.close(fig)

    # Matrice de corrélation
    st.write("### Matrice de corrélation")

    numeric_data = dataset.select_dtypes(
        include=np.number
    )

    correlation = numeric_data.corr()

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# ONGLET 3 : PERFORMANCE DES MODÈLES
# ============================================================

with tab3:

    st.subheader("Comparaison des modèles de régression")

    st.dataframe(
        results.style.format({
            "RMSE": "{:,.2f}",
            "MAE": "{:,.2f}",
            "R2": "{:.3f}"
        }),
        use_container_width=True
    )

    st.caption(
        "RMSE et MAE mesurent l'erreur de prédiction : "
        "plus elles sont faibles, mieux c'est. "
        "R² mesure la part de variance expliquée : "
        "plus il est proche de 1, mieux c'est."
    )

    st.write("### Meilleurs hyperparamètres")

    st.json(best_params)

    # Comparaison des scores R²
    st.write("### Comparaison des scores R²")

    st.bar_chart(
        results.set_index("Model")["R2"]
    )

    # Télécharger les résultats
    csv_results = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Télécharger les résultats CSV",
        data=csv_results,
        file_name="diamond_model_results.csv",
        mime="text/csv"
    )


# ============================================================
# ONGLET 4 : PRÉDICTION DU PRIX
# ============================================================

with tab4:

    st.subheader("💎 Estimer le prix d'un diamant")

    st.write(
        "Renseigne les caractéristiques du diamant "
        "pour obtenir une estimation de son prix."
    )

    # Récupérer les catégories du dataset
    cut_options = sorted(
        dataset["cut"].astype(str).unique()
    )

    color_options = sorted(
        dataset["color"].astype(str).unique()
    )

    clarity_options = sorted(
        dataset["clarity"].astype(str).unique()
    )

    # Valeurs par défaut basées sur le dataset
    def default_value(column):
        return float(dataset[column].median())

    with st.form("diamond_form"):

        col1, col2 = st.columns(2)

        with col1:

            carat = st.number_input(
                "Poids (carat)",
                min_value=0.01,
                value=max(0.01, default_value("carat")),
                step=0.01
            )

            cut = st.selectbox(
                "Qualité de la taille",
                cut_options
            )

            color = st.selectbox(
                "Couleur",
                color_options
            )

            clarity = st.selectbox(
                "Clarté",
                clarity_options
            )

            x = st.number_input(
                "Longueur (mm)",
                min_value=0.01,
                value=max(0.01, default_value("x")),
                step=0.01
            )

        with col2:

            y = st.number_input(
                "Largeur (mm)",
                min_value=0.01,
                value=max(0.01, default_value("y")),
                step=0.01
            )

            z = st.number_input(
                "Profondeur (mm)",
                min_value=0.01,
                value=max(0.01, default_value("z")),
                step=0.01
            )

            depth = st.number_input(
                "Pourcentage de profondeur",
                min_value=0.01,
                value=max(0.01, default_value("depth")),
                step=0.1
            )

            table = st.number_input(
                "Largeur de la table (%)",
                min_value=0.01,
                value=max(0.01, default_value("table")),
                step=0.1
            )

        submitted = st.form_submit_button(
            "Calculer le prix estimé",
            use_container_width=True
        )

    if submitted:

        # Construire les données du nouveau diamant
        new_diamond = pd.DataFrame([{
            "carat": carat,
            "cut": cut,
            "color": color,
            "clarity": clarity,
            "x": x,
            "y": y,
            "z": z,
            "depth": depth,
            "table": table
        }])

        # Vérifier les dimensions
        if x <= 0 or y <= 0 or z <= 0:

            st.error(
                "Les dimensions doivent être supérieures à zéro."
            )

        else:

            # Prédiction avec le pipeline complet
            prediction = best_model.predict(
                new_diamond
            )[0]

            st.success(
                "Estimation calculée avec succès !"
            )

            st.metric(
                "Prix estimé du diamant",
                f"${max(0, prediction):,.2f}"
            )

            st.caption(
                "Cette estimation dépend du dataset et du modèle "
                "entraîné. Elle peut différer du prix réel du marché."
            )

            st.write("### Caractéristiques saisies")

            st.dataframe(
                new_diamond,
                use_container_width=True
            )


# ============================================================
# 7. TÉLÉCHARGEMENT DU MODÈLE
# ============================================================

st.sidebar.header("📥 Téléchargement du modèle")

# Sauvegarder le pipeline complet en mémoire
# Le pipeline contient le prétraitement et le modèle
model_buffer = io.BytesIO()

joblib.dump(
    best_model,
    model_buffer
)

model_buffer.seek(0)

st.sidebar.download_button(
    label="Télécharger le modèle entraîné",
    data=model_buffer.getvalue(),
    file_name="diamond_price_model.pkl",
    mime="application/octet-stream"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "💎 Diamond Price Prediction"
)

st.sidebar.caption(
    "Application de prédiction du prix des diamants."
)