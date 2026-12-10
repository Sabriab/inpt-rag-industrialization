"""Generate the synthetic heterogeneous files for Session 3 (native PDF, scanned PDF, DOCX, CSV).

Run once (idempotent):
  uv run python scripts/build_heterogeneous_data.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import docx
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
STRUCTURED = ROOT / "data" / "structured"


def make_obsolete_revision() -> None:
    text = """---
doc_id: PC200-MAN
title: Manuel d'exploitation — pompe centrifuge PC-200
version: B
status: obsolete
date: 2022-06-10
lang: fr
equipment: PC-200
---
# Manuel d'exploitation — pompe centrifuge PC-200 (révision B — OBSOLÈTE)

## 1. Caractéristiques nominales

La pompe PC-200 (ancienne configuration 2022) a une pression maximale au refoulement de 14 bar et un débit nominal de 110 m³/h.

## 3. Maintenance préventive

Le graissage des paliers est réalisé toutes les 1000 heures avec la graisse lithium référence GR-LI1, à raison de 30 g par palier.
"""
    (CORPUS / "PC200-MAN-revB.md").write_text(text.strip() + "\n", encoding="utf-8")


def make_native_pdf() -> None:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        "TB400-MAN | Manuel d'exploitation — Soufflante TB-400 (rev. A)\n\n"
        "1. Specifications nominales\n"
        "La soufflante centrifuge TB-400 alimente le bassin d'aeration de la station Atlas.\n"
        "Debit nominal : 450 Nm3/h. Pression differentielle maximale : 0,8 bar.\n"
        "Puissance moteur : 18,5 kW. Vitesse nominale : 2920 tr/min.\n\n"
        "2. Surveillance vibratoire\n"
        "Le seuil d'alarme vibratoire de la soufflante TB-400 est fixe a 4,5 mm/s RMS.\n"
        "Au-dela de 7,1 mm/s RMS, l'arret d'urgence automatique est declenche.\n",
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 60),
        "3. Maintenance preventive TB-400\n"
        "Le filtre d'entree d'air est inspecte chaque mois et remplace toutes les 1500 heures.\n"
        "Les courroies d'entrainement sont retendues tous les 6 mois et remplacees tous les 24 mois.\n"
        "Code erreur S-04 : surpression au refoulement. Verifier le clapet anti-retour et la vanne de decharge.\n",
        fontsize=11,
    )
    doc.set_metadata({"title": "Manuel d'exploitation — Soufflante TB-400", "subject": "TB-400"})
    doc.save(CORPUS / "TB400-MAN.pdf")
    doc.close()


def make_scanned_pdf() -> None:
    """Create a real image-only PDF (zero extractable text layer) so Tesseract OCR is required."""
    tmp = pymupdf.open()
    page = tmp.new_page(width=595, height=420)
    page.insert_text(
        (45, 70),
        "NOTE TECHNIQUE NT-2024-09 (ARCHIVE SCANNEE)\n\n"
        "Objet : Rehaussement du seuil de controle vanne VR-12\n\n"
        "A compter du 1er septembre 2024, le test d'etancheite de la vanne VR-12\n"
        "doit etre effectue tous les 6 mois (et non plus tous les 12 mois).\n"
        "La pression d'air instrument doit rester strictement comprise entre 4 et 6 bar.\n"
        "En cas de fuite interne superieure a 50 mL/min, remplacer le siege de vanne.\n",
        fontsize=13,
    )
    pix = page.get_pixmap(dpi=200)
    tmp.close()

    scanned = pymupdf.open()
    sp = scanned.new_page(width=595, height=420)
    sp.insert_image(sp.rect, stream=pix.tobytes("png"))
    scanned.set_metadata({"title": "Note technique NT-2024-09 (scan)", "subject": "VR-12"})
    scanned.save(CORPUS / "NT-2024-09-SCAN.pdf", deflate=True)
    scanned.close()


def make_docx() -> None:
    d = docx.Document()
    d.add_heading("Procédure d'essai hydraulique — PROC-HYDRO (rév. A)", level=1)
    d.add_paragraph(
        "Cette procédure définit les pressions d'épreuve à appliquer après remplacement d'une tuyauterie "
        "ou d'une garniture mécanique sur la station Atlas. Attention aux unités : toutes les consignes "
        "site sont en bar (1 bar = 14,50 psi)."
    )
    d.add_heading("Pressions d'épreuve par équipement", level=2)
    table = d.add_table(rows=4, cols=4)
    rows = [
        ("Équipement", "Pression service max", "Pression épreuve (bar)", "Durée maintien"),
        ("PC-200", "16 bar", "24 bar (348 psi)", "30 min"),
        ("AC-55", "10 bar", "15 bar (217 psi)", "30 min"),
        ("VR-12", "25 bar", "37,5 bar (544 psi)", "20 min"),
    ]
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            table.cell(r_idx, c_idx).text = val
    d.add_heading("Critère d'acceptation", level=2)
    d.add_paragraph(
        "Aucune chute de pression supérieure à 0,2 bar sur la durée de maintien et aucune fuite visible aux brides."
    )
    d.save(CORPUS / "PROC-HYDRO.docx")


def make_incidents_csv() -> None:
    STRUCTURED.mkdir(parents=True, exist_ok=True)
    rows = [
        ("INC-2024-001", "2024-01-12", "PC-200", "E-07", 95, "medium", "Atlas"),
        ("INC-2024-004", "2024-01-28", "AC-55", "T-95", 60, "low", "Atlas"),
        ("INC-2024-009", "2024-02-14", "TB-400", "S-04", 45, "low", "Atlas"),
        ("INC-2024-012", "2024-02-22", "PC-200", "E-12", 180, "high", "Atlas"),
        ("INC-2024-018", "2024-03-05", "VR-12", "AIR-LOW", 35, "low", "Atlas"),
        ("INC-2024-021", "2024-03-19", "AC-55", "T-95", 80, "medium", "Atlas"),
        ("INC-2024-027", "2024-03-30", "PC-200", "E-21", 25, "low", "Atlas"),
        ("INC-2024-031", "2024-04-09", "PC-200", "E-07", 260, "high", "Atlas"),
        ("INC-2024-035", "2024-04-21", "TB-400", "VIB-HI", 110, "medium", "Atlas"),
        ("INC-2024-039", "2024-05-03", "AC-55", "T-95", 75, "medium", "Atlas"),
        ("INC-2024-042", "2024-05-17", "PC-200", "E-07", 140, "medium", "Atlas"),
        ("INC-2024-047", "2024-06-18", "AC-55", "T-95", 125, "high", "Atlas"),
        ("INC-2024-051", "2024-07-02", "VR-12", "STICK", 50, "low", "Atlas"),
        ("INC-2024-056", "2024-07-19", "TB-400", "S-04", 90, "medium", "Atlas"),
        ("INC-2024-060", "2024-08-08", "PC-200", "E-12", 210, "high", "Atlas"),
        ("INC-2024-063", "2024-08-25", "AC-55", "T-95", 95, "medium", "Atlas"),
        ("INC-2024-068", "2024-09-11", "PC-200", "E-07", 115, "medium", "Atlas"),
        ("INC-2024-072", "2024-10-04", "TB-400", "VIB-HI", 155, "high", "Atlas"),
    ]
    with open(STRUCTURED / "incidents.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["incident_id", "date", "equipment", "error_code", "downtime_min", "severity", "site"])
        w.writerows(rows)


def main() -> None:
    make_obsolete_revision()
    make_native_pdf()
    make_scanned_pdf()
    make_docx()
    make_incidents_csv()
    print("Generated heterogeneous corpus files and data/structured/incidents.csv")


if __name__ == "__main__":
    main()
