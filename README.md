# Réalité augmentée : principes (marqueurs, calibration, SLAM)

**Module** Traitement numérique d'images — Licence Informatique Appliquée (Digitalisation), 2026/2027
**Sujet 11 — Groupe G3** · Binôme : **EL HAJJOUI Khadija** et **OURAHOU Hanane** · Enseignant : Pr. O. Farhaoui

## Objectif
Superposer un objet virtuel (un cube 3D) à une scène réelle en restant aligné avec elle : calibrer une caméra avec un damier, détecter un marqueur ArUco, estimer sa pose (PnP), dessiner axes et cube, mesurer l'erreur de reprojection et étudier l'effet de cinq paramètres (nombre de vues, distance, inclinaison, bruit, résolution).

## Installation
```bash
pip install -r requirements.txt        # Python 3.9+
```

## Utilisation
| Commande | Effet |
|---|---|
| `python ra_demo.py` | Démonstration complète sur **images de synthèse** (≈ 1 min). `--rapide` : version courte. |
| `python ra_images_reelles.py --damiers photos/damier --scenes photos/marqueur` | Même chaîne sur **vos photos réelles** (options : `--coins 9 6 --case-mm 25 --marqueur-cm 5 --id 23`). |

Les résultats sont écrits dans `resultats/` (figures, tableaux CSV, `journal_execution.txt`, vidéo `demo_cube_ra.mp4` = **plan B**) et `resultats_reels/`.

**Pourquoi des images de synthèse ?** Elles donnent la vérité terrain (vraie matrice K, vraie pose) et permettent donc de mesurer l'erreur réelle de la méthode. Pour des photos réelles : imprimer un damier 9×6 coins (cases de 25 mm) et un marqueur ArUco 6×6 (`images/marqueur_aruco_id23.png`, carré noir de 5 cm), prendre 10 à 20 photos du damier sous des angles variés, sans changer le zoom.

## Résultats principaux (images de synthèse)
- Calibration : fx = 800,0 px (vrai : 800), erreur de reprojection moyenne 0,06 px (23 damiers détectés sur 30).
- ArUco : erreur de position médiane 3,8 mm à 0,5 m et 164 mm à 3 m ; reprojection ≈ 0,2 px dans tous les cas.
- Vidéo : marqueur détecté sur 120/120 images, erreur médiane 3,2 mm et 0,6°.
- La dérive du suivi sans marqueur est un **modèle jouet** (pas un vrai SLAM).

## Contenu
`ra_demo.py` · `ra_images_reelles.py` · `images/` (images d'essai) · `resultats/` · `requirements.txt` · `references.md`

## Sources
Zhang (2000), Hartley & Zisserman (2004), Garrido-Jurado et al. (2014), Mur-Artal et al. (2015), Azuma (1997), Milgram & Kishino (1994), documentation OpenCV — voir `references.md`.

**Dépôt GitHub : https://github.com/VOTRE-COMPTE/RA-Sujet11**  *(à remplacer par votre lien avant la remise)*
