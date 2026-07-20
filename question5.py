"""
Question 5 - Etude complete d'un jeu de donnees
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 1. Chargement des donnees
df = pd.read_csv("ventes.csv")

# 2. Analyse exploratoire
print("=== Dimensions du jeu de donnees ===")
print(df.shape)

print("\n=== Valeurs manquantes par colonne ===")
print(df.isna().sum())

print("\n=== Statistiques descriptives ===")
print(df.describe())

# 3. Matrice de correlation entre les variables numeriques
matrice_corr = df.select_dtypes(include="number").corr()
print("\n=== Matrice de correlation ===")
print(matrice_corr)

# 4. Affichage graphique de la matrice de correlation
plt.figure(figsize=(6, 5))
plt.imshow(matrice_corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Coefficient de correlation")
plt.xticks(range(len(matrice_corr.columns)), matrice_corr.columns, rotation=45, ha="right")
plt.yticks(range(len(matrice_corr.columns)), matrice_corr.columns)
for i in range(len(matrice_corr.columns)):
    for j in range(len(matrice_corr.columns)):
        plt.text(j, i, f"{matrice_corr.iloc[i, j]:.2f}", ha="center", va="center", color="black")
plt.title("Matrice de correlation")
plt.tight_layout()
plt.savefig("matrice_correlation.png")
plt.show()

# 5. Modele de regression lineaire : ventes ~ temperature + budget_publicitaire
X = df[["temperature", "budget_publicitaire"]]
y = df["ventes"]

modele = LinearRegression()
modele.fit(X, y)

# 6. Evaluation du modele (score R^2)
y_pred = modele.predict(X)
r2 = r2_score(y, y_pred)

# 7. Coefficients associes aux variables explicatives
coefficients = pd.Series(modele.coef_, index=X.columns)

# 8. Resume des resultats
print("\n=== Resultats du modele de regression lineaire ===")
print(f"Score R^2                      : {r2:.3f}")
print("Coefficients :")
print(coefficients)
print(f"Ordonnee a l'origine (intercept): {modele.intercept_:.2f}")

print("\n=== Interpretation ===")
sens_temp = "positif" if coefficients["temperature"] > 0 else "negatif"
sens_budget = "positif" if coefficients["budget_publicitaire"] > 0 else "negatif"
print(
    f"Le modele explique environ {r2*100:.1f}% de la variance des ventes.\n"
    f"La temperature a un effet {sens_temp} sur les ventes, "
    f"et le budget publicitaire a un effet {sens_budget}.\n"
    f"Le budget publicitaire semble avoir le plus fort impact sur les ventes "
    f"si son coefficient est le plus eleve en valeur absolue."
)
