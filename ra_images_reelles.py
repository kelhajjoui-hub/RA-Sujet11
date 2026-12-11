#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sujet 11 — Réalité augmentée : même chaîne que ra_demo.py, mais sur VOS PHOTOS RÉELLES.
Binôme : EL HAJJOUI Khadija, OURAHOU Hanane (G3)

Étape A  Calibration : photos d'un damier imprimé  ->  K, distorsion, erreur de reprojection,
         + étude de l'effet du nombre de vues (paramètre varié).
Étape B  Pose :       photos d'un marqueur ArUco (dictionnaire 6x6_250) -> détection, axes, cube 3D,
         position (distance caméra-marqueur) et erreur de reprojection des 4 coins.

Exemple :
    python ra_images_reelles.py --damiers photos/damier --scenes photos/marqueur \
                                --coins 9 6 --case-mm 25 --marqueur-cm 5 --id 23
Sorties dans  resultats_reels/  (images annotées, calibration_reelle.npz, rapport.csv, rapport.txt).

Conseils de prise de vue : 10 à 20 photos du damier (bien à plat), sous des angles et des distances variés,
sans changer le zoom ni la mise au point ; mêmes réglages pour les photos du marqueur.
Le nombre de coins est celui des coins INTÉRIEURS (un damier de 10 x 7 cases a 9 x 6 coins).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def lister(dossier):
    return sorted(p for p in Path(dossier).iterdir() if p.suffix.lower() in EXT)


def lire_gris(chemin, largeur_max=1600):
    img = cv2.imread(str(chemin))
    if img is None:
        return None, None
    # on réduit les très grandes photos de smartphone ; la même échelle est appliquée à toutes les images
    h, w = img.shape[:2]
    if w > largeur_max:
        f = largeur_max / w
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def calibrer(dossier, coins, case_mm, sortie):
    fichiers = lister(dossier)
    if len(fichiers) < 3:
        sys.exit(f"Il faut au moins 3 photos de damier dans {dossier} (10 à 20 recommandées).")
    objp = np.zeros((coins[0] * coins[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:coins[0], 0:coins[1]].T.reshape(-1, 2) * (case_mm / 1000.0)
    p3, p2, noms, taille = [], [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    for f in fichiers:
        img, gris = lire_gris(f)
        if gris is None:
            continue
        if taille is None:
            taille = gris.shape[::-1]
        elif gris.shape[::-1] != taille:
            print(f"  ignorée (taille différente) : {f.name}")
            continue
        ok, c = cv2.findChessboardCorners(gris, coins, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            print(f"  damier non détecté : {f.name}")
            continue
        c = cv2.cornerSubPix(gris, c, (11, 11), (-1, -1), crit)
        p3.append(objp); p2.append(c); noms.append(f.name)
        cv2.drawChessboardCorners(img, coins, c, True)
        cv2.imwrite(str(sortie / f"calib_{f.stem}.jpg"), img)
    print(f"Calibration : {len(noms)} damiers détectés sur {len(fichiers)} photos.")
    if len(noms) < 3:
        sys.exit("Trop peu de damiers détectés : vérifiez --coins, l'éclairage et la netteté.")
    DRAP = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3      # modèle k1, k2 : plus stable avec peu de vues
    def une_passe(p3, p2):
        rms, K, dist, rv, tv = cv2.calibrateCamera(p3, p2, taille, None, None, flags=DRAP)
        err = []
        for x, y, r, t in zip(p3, p2, rv, tv):
            proj, _ = cv2.projectPoints(x, r, t, K, dist)
            err.append(float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - y.reshape(-1, 2), axis=1))))
        return rms, K, dist, err

    rms, K, dist, err = une_passe(p3, p2)
    # Les vues aberrantes (coins mal détectés, flou) faussent K : on retire celles dont l'erreur dépasse
    # 3 fois la médiane (et 0,5 px), puis on recalibre. Au plus 1/3 des vues sont retirées.
    seuil = max(3 * float(np.median(err)), 0.5)
    garder = [i for i, e in enumerate(err) if e <= seuil]
    retirees = [noms[i] for i in range(len(noms)) if i not in garder]
    if retirees and len(garder) >= max(3, int(len(noms) * 2 / 3)):
        p3 = [p3[i] for i in garder]; p2 = [p2[i] for i in garder]; noms = [noms[i] for i in garder]
        rms, K, dist, err = une_passe(p3, p2)
        print(f"  vues aberrantes retirées : {retirees}")
    else:
        retirees = []
    lignes = [f"Calibration sur {len(noms)} vues (retirées : {len(retirees)}), image {taille[0]}x{taille[1]}",
              f"fx={K[0,0]:.1f}  fy={K[1,1]:.1f}  cx={K[0,2]:.1f}  cy={K[1,2]:.1f}",
              f"distorsion (k1,k2,p1,p2,k3) = {np.round(dist.ravel(), 4).tolist()}",
              f"RMS OpenCV = {rms:.3f} px ; erreur de reprojection moyenne = {np.mean(err):.3f} px"]
    with open(sortie / "erreur_reprojection_par_vue.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["photo", "erreur_px"]); w.writerows(zip(noms, np.round(err, 4)))
    # paramètre varié : nombre de vues
    rng = np.random.default_rng(0)
    lignes.append("Effet du nombre de vues (moyenne de 10 tirages) : fx estimée / centre optique")
    for n in sorted({3, 5, 8, len(noms)}):
        if n > len(noms):
            continue
        fx, cx = [], []
        for _ in range(10 if n < len(noms) else 1):
            idx = rng.choice(len(noms), n, replace=False)
            _, Kn, _, _, _ = cv2.calibrateCamera([p3[i] for i in idx], [p2[i] for i in idx], taille, None, None, flags=DRAP)
            fx.append(Kn[0, 0]); cx.append((Kn[0, 2], Kn[1, 2]))
        lignes.append(f"  {n:2d} vues : fx = {np.mean(fx):.1f} ± {np.std(fx):.1f} px ; centre = ({np.mean([c[0] for c in cx]):.1f}, {np.mean([c[1] for c in cx]):.1f})")
    np.savez(sortie / "calibration_reelle.npz", K=K, dist=dist, rms=rms, taille=taille)
    return K, dist, taille, lignes


def poser(dossier, K, dist, taille, cote_cm, ident, sortie):
    dico = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    det = cv2.aruco.ArucoDetector(dico, cv2.aruco.DetectorParameters())
    c = cote_cm / 200.0                                   # demi-côté en mètres
    obj = np.array([[-c, c, 0], [c, c, 0], [c, -c, 0], [-c, -c, 0]], np.float32)
    cube = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 2], [1, -1, 2], [1, 1, 2], [-1, 1, 2]], np.float32) * c
    aretes = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    lignes, lignes_txt = [], []
    for f in lister(dossier):
        img, gris = lire_gris(f)
        if gris is None or gris.shape[::-1] != taille:
            print(f"  ignorée (illisible ou taille différente de la calibration) : {f.name}")
            continue
        coins, ids, _ = det.detectMarkers(gris)
        if ids is None or ident not in ids.ravel():
            print(f"  marqueur {ident} non détecté : {f.name}")
            lignes.append([f.name, "non", "", "", "", ""]); continue
        k = int(np.where(ids.ravel() == ident)[0][0])
        ok, rv, tv = cv2.solvePnP(obj, coins[k].reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - coins[k].reshape(4, 2), axis=1)))
        pts, _ = cv2.projectPoints(cube, rv, tv, K, dist)
        pts = pts.reshape(-1, 2).astype(int)
        cv2.aruco.drawDetectedMarkers(img, [coins[k]], np.array([[ident]]))
        for a, b in aretes:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), (0, 190, 255), 3, cv2.LINE_AA)
        cv2.drawFrameAxes(img, K, dist, rv, tv, c * 1.8, 3)
        d = float(np.linalg.norm(tv))
        incl = float(np.degrees(np.arccos(abs(cv2.Rodrigues(rv)[0][2, 2]))))
        cv2.putText(img, f"distance {d*100:.0f} cm | inclinaison {incl:.0f} deg | reproj {err:.2f} px", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(sortie / f"pose_{f.stem}.jpg"), img)
        lignes.append([f.name, "oui", round(d * 100, 1), round(incl, 1), round(err, 3), ""])
        lignes_txt.append(f"  {f.name}: distance {d*100:.1f} cm, inclinaison {incl:.0f}°, erreur de reprojection {err:.2f} px")
    with open(sortie / "rapport.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["photo", "detecte", "distance_cm", "inclinaison_deg", "erreur_reproj_px", ""])
        w.writerows(lignes)
    return lignes_txt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--damiers", required=True, help="dossier des photos du damier")
    ap.add_argument("--scenes", help="dossier des photos contenant le marqueur ArUco")
    ap.add_argument("--coins", type=int, nargs=2, default=[9, 6], metavar=("COLS", "LIGNES"))
    ap.add_argument("--case-mm", type=float, default=25.0, help="côté d'une case du damier (mm)")
    ap.add_argument("--marqueur-cm", type=float, default=5.0, help="côté du carré noir du marqueur (cm)")
    ap.add_argument("--id", type=int, default=23, help="identifiant du marqueur ArUco")
    ap.add_argument("--sortie", default="resultats_reels")
    a = ap.parse_args()
    out = Path(a.sortie); out.mkdir(exist_ok=True)
    K, dist, taille, txt = calibrer(a.damiers, tuple(a.coins), a.case_mm, out)
    if a.scenes:
        txt += ["Pose des marqueurs :"] + poser(a.scenes, K, dist, taille, a.marqueur_cm, a.id, out)
    (out / "rapport.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))
    print(f"\nRésultats dans {out}/")
