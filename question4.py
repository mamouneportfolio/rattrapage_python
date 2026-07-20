"""
Question 4 - Regression lineaire avec Scikit-Learn
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# 1. Chargement des donnees
df = pd.read_csv("clients.csv")

# 2. Variable explicative (age) et variable cible (montant d'achat)
X = df[["age"]]
y = df["montant_achat"]

# 3. Division du jeu de donnees (80% entrainement / 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Entrainement de la regression lineaire
modele = LinearRegression()
modele.fit(X_train, y_train)

# 5. Evaluation du modele
y_pred = modele.predict(X_test)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("=== Evaluation du modele ===")
print(f"Coefficient de determination (R^2) : {r2:.3f}")
print(f"Erreur quadratique moyenne (MSE)   : {mse:.2f}")

# 6. Affichage des donnees reelles et de la droite de regression
plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, color="darkorange", label="Donnees reelles")
plt.plot(X_test, y_pred, color="blue", linewidth=2, label="Droite de regression")
plt.title("Regression lineaire : montant d'achat en fonction de l'age")
plt.xlabel("Age")
plt.ylabel("Montant d'achat (euros)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("regression_age_montant.png")
plt.show()
