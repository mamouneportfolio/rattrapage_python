"""
Question 1 - Analyse numerique avec NumPy
"""

import numpy as np

# 1. Creation du tableau NumPy a partir de la liste des ventes
ventes = [12, 15, 14, 10, 18, 20, 17, 16, 13, 19, 22, 21, 18, 17, 23]
ventes_np = np.array(ventes)

# 2. Moyenne, mediane et ecart-type
moyenne = np.mean(ventes_np)
mediane = np.median(ventes_np)
ecart_type = np.std(ventes_np)

# 3. Ventes superieures a la moyenne
ventes_superieures = ventes_np[ventes_np > moyenne]

# 4. Normalisation (z-score) : (A - moyenne) / ecart-type
ventes_normalisees = (ventes_np - moyenne) / ecart_type

# 5. Affichage lisible des resultats
print("=== Analyse des ventes journalieres ===")
print(f"Tableau des ventes       : {ventes_np}")
print(f"Moyenne                  : {moyenne:.2f}")
print(f"Mediane                  : {mediane:.2f}")
print(f"Ecart-type               : {ecart_type:.2f}")
print(f"Ventes > moyenne         : {ventes_superieures}")
print(f"Ventes normalisees       : {np.round(ventes_normalisees, 2)}")
