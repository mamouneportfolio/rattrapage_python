"""
Question 3 - Visualisation des donnees avec Matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt

# Chargement des donnees
df = pd.read_csv("clients.csv")

# 1. Histogramme de la distribution des ages
plt.figure(figsize=(8, 5))
plt.hist(df["age"], bins=10, color="skyblue", edgecolor="black")
plt.title("Distribution des ages des clients")
plt.xlabel("Age")
plt.ylabel("Nombre de clients")
plt.grid(True)
plt.tight_layout()
plt.savefig("hist_ages.png")
plt.show()

# 2. Nuage de points age vs montant d'achat
plt.figure(figsize=(8, 5))
plt.scatter(df["age"], df["montant_achat"], color="darkorange", alpha=0.7)
plt.title("Montant d'achat en fonction de l'age")
plt.xlabel("Age")
plt.ylabel("Montant d'achat (euros)")
plt.grid(True)
plt.tight_layout()
plt.savefig("scatter_age_montant.png")
plt.show()

# 3. Graphique en barres du montant moyen par ville
montant_moyen_par_ville = df.groupby("ville")["montant_achat"].mean().sort_values(ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(montant_moyen_par_ville.index, montant_moyen_par_ville.values, color="seagreen")
plt.title("Montant moyen des achats par ville")
plt.xlabel("Ville")
plt.ylabel("Montant moyen (euros)")
plt.grid(True, axis="y")
plt.tight_layout()
plt.savefig("bar_montant_par_ville.png")
plt.show()

print("Les 3 graphiques ont ete generes et enregistres.")
