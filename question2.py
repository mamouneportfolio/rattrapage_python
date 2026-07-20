"""
Question 2 - Manipulation de donnees avec Pandas
"""

import pandas as pd

# 1. Chargement du fichier CSV
df = pd.read_csv("clients.csv")

# 2. Affichages demandes
print("=== Nombre total de clients ===")
print(len(df))

print("\n=== 5 premieres lignes ===")
print(df.head())

print("\n=== Statistiques descriptives (variables numeriques) ===")
print(df.describe())

# 3. Montant moyen des achats par ville
montant_moyen_par_ville = df.groupby("ville")["montant_achat"].mean()
print("\n=== Montant moyen des achats par ville ===")
print(montant_moyen_par_ville)

# 4. Clients avec montant d'achat superieur a 500 euros
clients_premium = df[df["montant_achat"] > 500]
print("\n=== Clients avec montant d'achat > 500 euros ===")
print(clients_premium)

# 5. Sauvegarde de l'extraction
clients_premium.to_csv("clients_premium.csv", index=False)
print("\nFichier 'clients_premium.csv' sauvegarde avec succes.")
