"""Intervalles Hugin utilises par le bloc B et le bloc C.

Base : table intervalles_reservoir (S8a). Correction propre au bloc B : le puits 15/9-F-15 D est un drain
horizontal de geosteering dans la Hugin superieure (rapport petrophysique d'Equinor) ; sa base n'est pas
la fin du log (qui est dans la Heather) mais la sortie dans la Heather a 4572 m MD (sommet 'Heather Fm. Top #2').
Les etapes S8 et S9 du bloc A gardent l'intervalle d'origine.
"""
import pandas as pd

CORRECTIONS = {
    "15/9-F-15 D": (3483.2, 4572.0, "sommets Equinor : toit Hugin -> sortie Heather (4572 m) ; drain horizontal, zone mixte"),
}


def intervalles_b(con):
    iv = pd.read_sql("select * from intervalles_reservoir", con)
    for puits, (a, b, regle) in CORRECTIONS.items():
        m = iv["well"] == puits
        iv.loc[m, ["top_m", "base_m", "regle", "a_valider"]] = [a, b, regle, 0]
        iv.loc[m, "longueur_m"] = round(b - a, 1)
    return iv
