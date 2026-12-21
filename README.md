# 💎 Diamond Price Prediction

Application Streamlit pour explorer un jeu de données de diamants et estimer leur prix à partir de leurs caractéristiques (carat, taille, couleur, clarté, dimensions).

Les données sont chargées automatiquement depuis GitHub :
`https://raw.githubusercontent.com/AlexAlkhatib/diamond-price-prediction/main/data/dataset.csv`

## Dépendances

Voir `requirements.txt` : streamlit, pandas, numpy, matplotlib, seaborn, scipy, scikit-learn, joblib.

## Lancer l'application

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Déploiement (Streamlit Community Cloud)

1. Colle le contenu de `streamlit_app.py` dans le fichier `streamlit_app.py` du dépôt GitHub.
2. Colle le contenu de `requirements.txt` dans le fichier `requirements.txt` du dépôt GitHub.
3. Le fichier `data/dataset.csv` doit rester présent sur la branche `main` du dépôt.
