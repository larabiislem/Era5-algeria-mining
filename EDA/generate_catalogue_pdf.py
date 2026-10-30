#!/usr/bin/env python3
"""
Genere un catalogue de donnees professionnel en PDF (en francais)
pour le jeu de donnees ERA5 Climat.

Usage:
    pip install fpdf2
    python generate_catalogue_pdf.py
"""
import os
from fpdf import FPDF
from fpdf.enums import XPos, YPos


class CataloguePDF(FPDF):
    """PDF personnalise avec en-tete / pied de page."""

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "Catalogue de Donnees - ERA5 Climat",
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="R")
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    # ── helpers ──
    def section_title(self, title):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(25, 60, 120)
        self.cell(0, 10, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(2)

    def sub_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(50, 50, 50)
        self.cell(0, 8, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def body_text(self, txt):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, txt)
        self.ln(2)

    def table_header(self, cols, widths):
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(25, 60, 120)
        self.set_text_color(255, 255, 255)
        for c, w in zip(cols, widths):
            self.cell(w, 7, c, border=1, align="C", fill=True)
        self.ln()

    def table_row(self, vals, widths, fill=False):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(30, 30, 30)
        if fill:
            self.set_fill_color(235, 240, 250)
        for v, w in zip(vals, widths):
            self.cell(w, 6.5, str(v), border=1, align="C", fill=fill)
        self.ln()


def build_pdf(output_path: str):
    pdf = CataloguePDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # ================================================================
    # PAGE 1 : Couverture
    # ================================================================
    pdf.add_page()
    pdf.ln(40)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(25, 60, 120)
    pdf.cell(0, 15, "Catalogue de Donnees", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 18)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 12, "Jeu de donnees ERA5 - Climat", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, "Region : Afrique du Nord / Maghreb (Algerie)", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 8, "Periode : Janvier 2015 - Septembre 2026", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 8, "Source : ECMWF ERA5 Reanalysis", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(30)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 8, "Genere automatiquement pour le Projet Data Mining 2026-2027",
             align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ================================================================
    # PAGE 2 : Description generale
    # ================================================================
    pdf.add_page()
    pdf.section_title("1. Description Generale")
    pdf.body_text(
        "Ce catalogue decrit le jeu de donnees ERA5 (ECMWF Reanalysis v5), "
        "un produit de reanalyse atmospherique global a haute resolution. "
        "Les donnees utilisees sont des moyennes mensuelles couvrant la region "
        "de l'Afrique du Nord (Maghreb), avec un accent particulier sur l'Algerie."
    )

    pdf.sub_title("Fichier source")
    pdf.body_text("Nom : data_stream-moda.nc\nFormat : NetCDF4\nTaille : ~258 Mo")

    pdf.sub_title("Dimensions")
    w = [45, 25, 120]
    pdf.table_header(["Dimension", "Taille", "Description"], w)
    rows = [
        ("valid_time", "141", "Pas de temps mensuels (Jan 2015 - Sep 2026)"),
        ("latitude", "183", "Points de grille (37.1N a 18.9N, pas de 0.1)"),
        ("longitude", "208", "Points de grille (-8.7E a 12.0E, pas de 0.1)"),
    ]
    for i, r in enumerate(rows):
        pdf.table_row(r, w, fill=(i % 2 == 1))

    pdf.ln(4)
    pdf.sub_title("Coordonnees")
    pdf.body_text(
        "- valid_time : datetime64, de 2015-01-01 a 2026-09-01\n"
        "- latitude : float64, de 37.1 (nord) a 18.9 (sud)\n"
        "- longitude : float64, de -8.7 (ouest) a 12.0 (est)\n"
        "- number : scalaire (0), identifiant d'ensemble\n"
        "- expver : '0001' (ERA5 final) ou '0005' (ERA5T provisoire)"
    )

    # ================================================================
    # PAGE 3 : Dictionnaire des variables
    # ================================================================
    pdf.add_page()
    pdf.section_title("2. Dictionnaire des Variables")
    pdf.body_text(
        "Le jeu de donnees contient 12 variables climatiques, "
        "toutes de type float32 avec la forme (141, 183, 208)."
    )

    variables = [
        ("t2m", "Temperature a 2m", "K",
         "Temperature de l'air a 2m au-dessus de la surface"),
        ("d2m", "Point de rosee a 2m", "K",
         "Temperature du point de rosee a 2m"),
        ("u10", "Vent U a 10m", "m/s",
         "Composante zonale (est-ouest) du vent a 10m"),
        ("v10", "Vent V a 10m", "m/s",
         "Composante meridionale (nord-sud) du vent a 10m"),
        ("sp", "Pression de surface", "Pa",
         "Pression atmospherique a la surface"),
        ("tp", "Precipitations totales", "m",
         "Precipitations cumulees sur le mois"),
        ("e", "Evaporation", "m eq. eau",
         "Evaporation cumulee (negatif = perte)"),
        ("ro", "Ruissellement", "m",
         "Ruissellement de surface + souterrain"),
        ("ssr", "Rayonnement solaire net", "J/m2",
         "Rayonnement solaire net a la surface (cumule)"),
        ("str", "Rayonnement thermique net", "J/m2",
         "Rayonnement thermique net (toujours negatif)"),
        ("slhf", "Flux de chaleur latente", "J/m2",
         "Flux de chaleur latente (negatif = perte)"),
        ("sshf", "Flux de chaleur sensible", "J/m2",
         "Flux de chaleur sensible (negatif = perte)"),
    ]

    w_var = [15, 40, 20, 115]
    pdf.table_header(["Code", "Nom", "Unite", "Description"], w_var)
    for i, (code, nom, unite, desc) in enumerate(variables):
        pdf.table_row([code, nom, unite, desc], w_var, fill=(i % 2 == 1))

    # ================================================================
    # PAGE 4 : Statistiques descriptives
    # ================================================================
    pdf.add_page()
    pdf.section_title("3. Statistiques Descriptives")
    pdf.body_text(
        "Statistiques calculees sur l'ensemble des moyennes spatiales mensuelles "
        "(141 pas de temps). Les temperatures ont ete converties K -> C."
    )

    stats_data = [
        ("t2m", "23.95", "7.57", "10.20", "34.97"),
        ("d2m", "2.09", "3.94", "-5.08", "12.72"),
        ("u10", "-0.98", "0.70", "-2.75", "1.18"),
        ("v10", "-0.62", "0.40", "-1.63", "0.20"),
        ("sp", "95272", "308", "94818", "96279"),
        ("tp", "0.0003", "0.0002", "0.00006", "0.001"),
        ("e", "-0.0003", "0.0001", "-0.001", "-0.0001"),
        ("ro", "0.00001", "0.00001", "0.0", "0.00005"),
        ("ssr", "13.6M", "3.9M", "4.9M", "18.7M"),
        ("str", "-9.4M", "2.2M", "-12.2M", "-3.9M"),
        ("slhf", "-597K", "274K", "-1.43M", "-122K"),
        ("sshf", "-3.49M", "1.65M", "-5.68M", "-502K"),
    ]

    w_stats = [20, 35, 35, 35, 35]
    pdf.table_header(["Variable", "Moyenne", "Ecart-type", "Min", "Max"], w_stats)
    for i, r in enumerate(stats_data):
        pdf.table_row(r, w_stats, fill=(i % 2 == 1))

    pdf.ln(4)
    pdf.body_text(
        "Note : 'M' = millions, 'K' = milliers. "
        "Les valeurs de radiation/flux sont des cumuls mensuels."
    )

    # ================================================================
    # PAGE 5 : Donnees manquantes + notes
    # ================================================================
    pdf.add_page()
    pdf.section_title("4. Qualite des Donnees")
    pdf.body_text(
        "Aucune donnee manquante n'a ete detectee dans le jeu de donnees. "
        "Toutes les 12 variables ont un taux de completude de 100% "
        "sur les 141 pas de temps mensuels."
    )
    pdf.body_text(
        "Le champ 'expver' indique la version de l'experience :\n"
        "- '0001' : ERA5 final (donnees validees)\n"
        "- '0005' : ERA5T (donnees provisoires, ~2 derniers mois)\n"
        "Les donnees ERA5T sont generalement tres proches des donnees finales."
    )

    pdf.section_title("5. Conventions et Notes")
    pdf.body_text(
        "- Les temperatures (t2m, d2m) sont en Kelvin dans le fichier brut. "
        "Dans l'EDA, elles sont converties en degres Celsius (K - 273.15).\n\n"
        "- Les flux (slhf, sshf) et radiations (ssr, str) sont des cumuls mensuels "
        "en Joules/m2, pas des taux instantanes.\n\n"
        "- L'evaporation (e) est negative (convention ERA5 : valeurs negatives = "
        "perte d'eau de la surface vers l'atmosphere).\n\n"
        "- La vitesse du vent est calculee a partir des composantes u10 et v10 : "
        "wind_speed = sqrt(u10^2 + v10^2).\n\n"
        "- La region couvre l'Algerie et une partie du Maghreb "
        "(lat 18.9-37.1N, lon -8.7-12.0E)."
    )

    pdf.section_title("6. References")
    pdf.body_text(
        "- Hersbach, H. et al. (2020). The ERA5 global reanalysis. "
        "Quarterly Journal of the Royal Meteorological Society, 146(730).\n\n"
        "- Copernicus Climate Change Service (C3S). "
        "ERA5 monthly averaged data on single levels. "
        "https://cds.climate.copernicus.eu\n\n"
        "- ECMWF. Parameter database. "
        "https://apps.ecmwf.int/codes/grib/param-db"
    )

    # ── Save ──
    pdf.output(output_path)
    print(f"PDF genere avec succes : {output_path}")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "Data", "catalogue_de_donnees.pdf")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    build_pdf(os.path.abspath(out))
