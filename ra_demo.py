#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Traitement numérique d'images — Sujet 11 : Réalité augmentée (marqueurs, calibration, SLAM)
Binôme : EL HAJJOUI Khadija, OURAHOU Hanane  (groupe G3)

Ce script reproduit, de bout en bout, la chaîne de RA par marqueurs :

  0. Illustration : projection pas à pas d'un point 3D (modèle sténopé), vérifiée avec NumPy
  1. Calibration d'une caméra avec un damier (cv2.calibrateCamera) + erreur de reprojection
  2. Détection de marqueurs ArUco, estimation de pose (PnP), axes 3D et cube virtuel
  3. Étude de paramètres : distance, inclinaison, bruit, résolution (précision et latence)
  4. Vidéo courte (plan B) : le cube « colle » au marqueur quand la caméra tourne autour
  5. Mini-simulation de la dérive d'un suivi sans marqueur (SLAM) et de la fermeture de boucle

Pourquoi des images SYNTHÉTIQUES ?
  Nous connaissons ainsi la « vérité terrain » (vraie matrice K, vraie pose) et pouvons mesurer
  l'erreur réelle de la méthode, ce qu'une photo ne permet pas. Les images sont générées par
  homographie d'un plan texturé (damier / marqueur) vu par une caméra sténopé avec distorsion
  radiale. Pour utiliser VOS photos, voir la section « Utiliser ses propres images » du README.

Utilisation :   python ra_demo.py            (tout, ~1 min)
                python ra_demo.py --rapide   (moins de répétitions)
Sorties : dossier  images/  (images d'essai)  et  resultats/  (figures, tableaux CSV, vidéo).
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RACINE = Path(__file__).resolve().parent
DOSSIER_IMG = RACINE / "images"
DOSSIER_RES = RACINE / "resultats"
DOSSIER_IMG.mkdir(exist_ok=True)
DOSSIER_RES.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------------------
# Caméra « vraie » (inconnue de l'algorithme de calibration) et constantes de la scène
# ----------------------------------------------------------------------------------------
LARGEUR, HAUTEUR = 640, 480
K_VRAIE = np.array([[800.0, 0.0, 320.0],
                    [0.0, 800.0, 240.0],
                    [0.0, 0.0, 1.0]])
DIST_VRAIE = np.array([-0.25, 0.10, 0.0, 0.0, 0.0])      # k1, k2, p1, p2, k3

DAMIER_COINS = (9, 6)          # coins intérieurs (colonnes, lignes)
DAMIER_CASE = 0.025            # 25 mm
MARQUEUR_COTE = 0.05           # 5 cm (côté du carré noir)
DICO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
ID_MARQUEUR = 23

PALETTE = {"marine": "#0B2545", "turquoise": "#13A89E", "orange": "#F28C28",
           "gris": "#6B7A8F", "rouge": "#D64045"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
                     "axes.titlesize": 12, "axes.labelsize": 10, "figure.dpi": 150})


# ========================================================================================
# 0. Outils de rendu synthétique (plan texturé vu par une caméra sténopé)
# ========================================================================================
def rotation_depart():
    """Plan face à la caméra : x_plan = x_cam, y_plan(haut) = -y_cam, z_plan(vers l'observateur) = -z_cam."""
    return np.diag([1.0, -1.0, -1.0])


def rotation_axe(axe, angle_deg):
    axe = np.asarray(axe, float)
    axe /= np.linalg.norm(axe)
    R, _ = cv2.Rodrigues(axe * np.deg2rad(angle_deg))
    return R


def fond_texture(rng):
    """Fond de « bureau » : dégradé + texture floue, pour que la détection ne soit pas triviale."""
    x = np.linspace(0, 1, LARGEUR)[None, :]
    y = np.linspace(0, 1, HAUTEUR)[:, None]
    degrade = 105 + 45 * (0.6 * x + 0.4 * y)
    bruit = cv2.GaussianBlur(rng.normal(0, 1, (HAUTEUR, LARGEUR)).astype(np.float32), (0, 0), 6)
    bruit = 18 * bruit / (np.abs(bruit).max() + 1e-6)
    return np.clip(degrade + bruit, 0, 255).astype(np.uint8)


def rendre_plan(texture, ppm, centre_px, R, t, fond, K=K_VRAIE, dist=DIST_VRAIE,
                bruit=0.0, flou=0.7, rng=None):
    """Image d'un plan z=0 texturé. texture : image grise ; ppm : pixels de texture par mètre ;
    centre_px : pixel de la texture qui est l'origine du repère plan (x vers la droite, y vers le haut)."""
    rng = rng or np.random.default_rng(0)
    ox, oy = centre_px
    T = np.array([[1 / ppm, 0, -ox / ppm], [0, -1 / ppm, oy / ppm], [0, 0, 1.0]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], np.asarray(t, float).ravel()]) @ T
    img = cv2.warpPerspective(texture, H, (LARGEUR, HAUTEUR), flags=cv2.INTER_LINEAR)
    masque = cv2.warpPerspective(np.full(texture.shape, 255, np.uint8), H, (LARGEUR, HAUTEUR))
    img = np.where(masque > 250, img, fond).astype(np.uint8)
    # lissage léger (optique) puis distorsion radiale/tangentielle (inverse de undistort)
    img = cv2.GaussianBlur(img, (0, 0), flou)
    if np.any(dist):
        u, v = np.meshgrid(np.arange(LARGEUR, dtype=np.float32), np.arange(HAUTEUR, dtype=np.float32))
        pts = np.stack([u, v], -1).reshape(-1, 1, 2)
        ideal = cv2.undistortPoints(pts, K, dist, P=K).reshape(HAUTEUR, LARGEUR, 2)
        img = cv2.remap(img, ideal[..., 0], ideal[..., 1], cv2.INTER_LINEAR, borderValue=120)
    if bruit > 0:
        img = np.clip(img.astype(np.float32) + rng.normal(0, bruit, img.shape), 0, 255).astype(np.uint8)
    return img


def texture_damier(coins=DAMIER_COINS, case=DAMIER_CASE, ppm=2000):
    """Damier (coins+1) cases entouré d'une marge blanche d'une case."""
    nx, ny = coins[0] + 1, coins[1] + 1
    px = int(case * ppm)
    tex = np.full(((ny + 2) * px, (nx + 2) * px), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                tex[(j + 1) * px:(j + 2) * px, (i + 1) * px:(i + 2) * px] = 0
    centre = (tex.shape[1] / 2, tex.shape[0] / 2)
    return tex, ppm, centre


def texture_marqueur(identifiant=ID_MARQUEUR, cote=MARQUEUR_COTE, ppm=4000):
    """Marqueur ArUco centré sur une feuille blanche de 10 cm × 10 cm."""
    feuille = int(0.10 * ppm)
    cote_px = int(cote * ppm)
    marq = cv2.aruco.generateImageMarker(DICO, identifiant, cote_px, borderBits=1)
    tex = np.full((feuille, feuille), 255, np.uint8)
    o = (feuille - cote_px) // 2
    tex[o:o + cote_px, o:o + cote_px] = marq
    return tex, ppm, (feuille / 2, feuille / 2)


def pose_aleatoire(rng, d_min, d_max, incl_max, decal=0.06, rot_plan=180):
    """Pose plan→caméra : rotation (inclinaison + rotation dans le plan) et translation devant la caméra."""
    R = rotation_axe([0, 0, 1], rng.uniform(-rot_plan, rot_plan)) @ rotation_depart()  # rotation dans le plan
    axe = np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a), 0.0])
    R = rotation_axe(axe, rng.uniform(0, incl_max)) @ R
    t = np.array([rng.uniform(-decal, decal), rng.uniform(-decal, decal), rng.uniform(d_min, d_max)])
    return R, t


def erreur_rotation_deg(R1, R2):
    c = (np.trace(R1 @ R2.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ========================================================================================
# 0 bis. Illustration : projection pas à pas d'un point 3D
# ========================================================================================
def illustration_projection():
    """Exemple chiffré (celui de la présentation) : un point du monde → un pixel."""
    K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
    R = np.eye(3)                       # caméra alignée avec le repère monde
    t = np.array([0.0, 0.0, 0.5])       # le monde est 0,5 m devant la caméra
    P = np.array([0.10, 0.05, 0.0])     # point du monde (m)
    Pc = R @ P + t                      # étape 1 : repère caméra
    x, y = Pc[0] / Pc[2], Pc[1] / Pc[2]  # étape 2 : coordonnées normalisées
    u = K[0, 0] * x + K[0, 2]          # étape 3 : pixels
    v = K[1, 1] * y + K[1, 2]
    verif, _ = cv2.projectPoints(P.reshape(1, 3), np.zeros(3), t, K, None)
    lignes = ["Illustration — projection d'un point 3D (modèle sténopé)",
              f"  K = {K.tolist()}   R = I   t = {t.tolist()}   P = {P.tolist()}",
              f"  1) repère caméra  Pc = R·P + t = {Pc.tolist()}",
              f"  2) normalisé      (x, y) = (X/Z, Y/Z) = ({x:.3f}, {y:.3f})",
              f"  3) pixels         u = fx·x + cx = {u:.1f}   v = fy·y + cy = {v:.1f}",
              f"  Vérification OpenCV (cv2.projectPoints) : {verif.ravel().round(1).tolist()}"]
    assert np.allclose(verif.ravel(), [u, v])
    print("\n".join(lignes))
    (DOSSIER_RES / "illustration_projection.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")


# ========================================================================================
# 1. Calibration avec un damier
# ========================================================================================
def generer_vues_damier(n, rng):
    tex, ppm, centre = texture_damier()
    fond = fond_texture(rng)
    vues = []
    for k in range(n):
        R, t = pose_aleatoire(rng, 0.40, 0.80, 45, decal=0.08, rot_plan=25)
        img = rendre_plan(tex, ppm, centre, R, t, fond, bruit=2.0, rng=rng)
        vues.append(img)
    return vues


def detecter_coins(images):
    objp = np.zeros((DAMIER_COINS[0] * DAMIER_COINS[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:DAMIER_COINS[0], 0:DAMIER_COINS[1]].T.reshape(-1, 2) * DAMIER_CASE
    pts3d, pts2d, indices = [], [], []
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    for i, img in enumerate(images):
        ok, coins = cv2.findChessboardCorners(img, DAMIER_COINS,
                                              cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            coins = cv2.cornerSubPix(img, coins, (7, 7), (-1, -1), crit)
            pts3d.append(objp)
            pts2d.append(coins)
            indices.append(i)
    return pts3d, pts2d, indices


def calibrer(pts3d, pts2d):
    drapeaux = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3     # modèle k1, k2 (comme la vérité)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(pts3d, pts2d, (LARGEUR, HAUTEUR), None, None, flags=drapeaux)
    return rms, K, dist, rvecs, tvecs


def erreur_reprojection(pts3d, pts2d, rvecs, tvecs, K, dist):
    """Erreur moyenne par vue (px) = distance moyenne entre coins détectés et coins reprojetés."""
    par_vue = []
    for p3, p2, rv, tv in zip(pts3d, pts2d, rvecs, tvecs):
        proj, _ = cv2.projectPoints(p3, rv, tv, K, dist)
        par_vue.append(float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - p2.reshape(-1, 2), axis=1))))
    return par_vue


def experience_calibration(rapide):
    print("\n=== 1. Calibration par damier ===")
    rng = np.random.default_rng(11)
    vues = generer_vues_damier(30, rng)
    pts3d, pts2d, idx = detecter_coins(vues)
    print(f"  Damiers détectés : {len(idx)}/{len(vues)}")
    for i in (0, 1, 2):
        cv2.imwrite(str(DOSSIER_IMG / f"damier_{i + 1:02d}.png"), vues[idx[i]])

    # --- calibration finale avec toutes les vues -----------------------------------------
    rms, K, dist, rv, tv = calibrer(pts3d, pts2d)
    err_vues = erreur_reprojection(pts3d, pts2d, rv, tv, K, dist)
    print(f"  RMS OpenCV = {rms:.3f} px   erreur moyenne de reprojection = {np.mean(err_vues):.3f} px")
    print(f"  fx={K[0,0]:.1f} (vrai 800)  fy={K[1,1]:.1f}  cx={K[0,2]:.1f} (vrai 320)  cy={K[1,2]:.1f} (vrai 240)")
    print(f"  k1={dist[0,0]:.4f} (vrai -0.25)  k2={dist[0,1]:.4f} (vrai 0.10)")
    np.savez(DOSSIER_RES / "calibration.npz", K=K, dist=dist, rms=rms)

    # --- étude : nombre de vues utilisées ------------------------------------------------
    repet = 6 if rapide else 20
    tailles = [3, 5, 8, 12, 20]
    rng2 = np.random.default_rng(5)
    lignes = []
    for n in tailles:
        err_f, err_c, rms_l, err_k1 = [], [], [], []
        for _ in range(repet):
            choix = rng2.choice(len(idx), n, replace=False)
            r, Kn, dn, _, _ = calibrer([pts3d[i] for i in choix], [pts2d[i] for i in choix])
            err_f.append(abs(Kn[0, 0] - 800) / 800 * 100)
            err_c.append(np.hypot(Kn[0, 2] - 320, Kn[1, 2] - 240))
            err_k1.append(abs(dn[0, 0] + 0.25))
            rms_l.append(r)
        lignes.append(dict(vues=n, rms_px=np.mean(rms_l), err_fx_pct=np.mean(err_f), err_fx_std=np.std(err_f),
                           err_centre_px=np.mean(err_c), err_k1=np.mean(err_k1)))
        print(f"  {n:2d} vues : RMS={np.mean(rms_l):.3f}px  erreur fx={np.mean(err_f):.2f}±{np.std(err_f):.2f} %  "
              f"erreur centre={np.mean(err_c):.2f}px  |Δk1|={np.mean(err_k1):.3f}")
    with open(DOSSIER_RES / "calibration_nb_vues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=lignes[0].keys())
        w.writeheader()
        w.writerows(lignes)

    # --- figures ------------------------------------------------------------------------
    # (a) coins détectés + (b) avant/après correction de la distorsion
    ex = vues[idx[1]]
    ex_col = cv2.cvtColor(ex, cv2.COLOR_GRAY2BGR)
    cv2.drawChessboardCorners(ex_col, DAMIER_COINS, pts2d[1], True)
    cv2.imwrite(str(DOSSIER_RES / "damier_coins_detectes.png"), ex_col)
    corrige = cv2.undistort(ex, K, dist)
    # vue frontale pour rendre la distorsion visible : on rend un damier presque de face
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].imshow(cv2.cvtColor(ex_col, cv2.COLOR_BGR2RGB)); ax[0].set_title("Coins détectés (sous-pixel)")
    ax[1].imshow(corrige, cmap="gray"); ax[1].set_title("Après correction de la distorsion")
    for a in ax:
        a.axis("off")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_calibration_vue.png"); plt.close(fig)

    # (c) erreur vs nombre de vues
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    n = [l["vues"] for l in lignes]
    ax[0].errorbar(n, [l["err_fx_pct"] for l in lignes], yerr=[l["err_fx_std"] for l in lignes],
                   color=PALETTE["turquoise"], marker="o", capsize=3, lw=2)
    ax[0].set_xlabel("Nombre de vues du damier"); ax[0].set_ylabel("Erreur sur fx (%)")
    ax[0].set_title("Précision de la focale")
    ax[1].plot(n, [l["err_centre_px"] for l in lignes], color=PALETTE["orange"], marker="s", lw=2)
    ax[1].set_xlabel("Nombre de vues du damier"); ax[1].set_ylabel("Erreur sur le centre optique (px)")
    ax[1].set_title("Précision du point principal")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_calibration_nb_vues.png"); plt.close(fig)

    # (d) erreur de reprojection par vue
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(range(len(err_vues)), err_vues, color=PALETTE["turquoise"])
    ax.axhline(np.mean(err_vues), color=PALETTE["orange"], ls="--", label=f"moyenne = {np.mean(err_vues):.2f} px")
    ax.set_xlabel("Vue"); ax.set_ylabel("Erreur de reprojection (px)"); ax.legend(frameon=False)
    ax.set_title("Erreur de reprojection par vue")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_reprojection_par_vue.png"); plt.close(fig)

    # (e) effet visuel de la distorsion : grille avant/après
    grille = np.full((HAUTEUR, LARGEUR), 255, np.uint8)
    for x in range(0, LARGEUR, 40):
        cv2.line(grille, (x, 0), (x, HAUTEUR), 0, 1)
    for y in range(0, HAUTEUR, 40):
        cv2.line(grille, (0, y), (LARGEUR, y), 0, 1)
    u, v = np.meshgrid(np.arange(LARGEUR, dtype=np.float32), np.arange(HAUTEUR, dtype=np.float32))
    pts = np.stack([u, v], -1).reshape(-1, 1, 2)
    idl = cv2.undistortPoints(pts, K_VRAIE, DIST_VRAIE, P=K_VRAIE).reshape(HAUTEUR, LARGEUR, 2)
    gdist = cv2.remap(grille, idl[..., 0], idl[..., 1], cv2.INTER_LINEAR, borderValue=255)
    gcorr = cv2.undistort(gdist, K, dist)
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.9))
    for a, im, ti in zip(ax, (grille, gdist, gcorr), ("Scène idéale", "Image distordue (k1 = −0,25)", "Après calibration")):
        a.imshow(im, cmap="gray"); a.set_title(ti, fontsize=10); a.axis("off")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_distorsion_grille.png"); plt.close(fig)
    return K, dist, rms, float(np.mean(err_vues)), len(idx)


# ========================================================================================
# 2. ArUco : détection, pose, axes, cube
# ========================================================================================
def detecteur_aruco():
    return cv2.aruco.ArucoDetector(DICO, cv2.aruco.DetectorParameters())


OBJ_MARQUEUR = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], np.float32) * (MARQUEUR_COTE / 2)
CUBE = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
                 [-1, -1, 2], [1, -1, 2], [1, 1, 2], [-1, 1, 2]], np.float32) * (MARQUEUR_COTE / 2)
ARETES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def estimer_pose(coins, K, dist):
    """Pose du marqueur par PnP planaire (IPPE_SQUARE) puis raffinement."""
    ok, rvec, tvec = cv2.solvePnP(OBJ_MARQUEUR, coins.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return (ok, rvec, tvec)


def dessiner_cube(img, rvec, tvec, K, dist, couleur=(0, 190, 255), epaisseur=3, remplir=True):
    pts, _ = cv2.projectPoints(CUBE, rvec, tvec, K, dist)
    pts = pts.reshape(-1, 2).astype(int)
    if remplir:
        calque = img.copy()
        cv2.fillConvexPoly(calque, cv2.convexHull(pts), (200, 130, 20))
        img[:] = cv2.addWeighted(calque, 0.45, img, 0.55, 0)
    for a, b in ARETES:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), couleur, epaisseur, cv2.LINE_AA)
    return img


def traiter_image(gris, K, dist, detecteur, dessiner=True):
    """Détection + pose. Retourne (image annotée, résultat dict ou None)."""
    coins, ids, _ = detecteur.detectMarkers(gris)
    if ids is None or ID_MARQUEUR not in ids.ravel():
        return cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR), None
    k = int(np.where(ids.ravel() == ID_MARQUEUR)[0][0])
    c = coins[k].reshape(4, 2)
    ok, rvec, tvec = estimer_pose(c, K, dist)
    sortie = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    if not ok:
        return sortie, None
    if dessiner:
        cv2.aruco.drawDetectedMarkers(sortie, [coins[k]], np.array([[ID_MARQUEUR]]))
        dessiner_cube(sortie, rvec, tvec, K, dist)
        cv2.drawFrameAxes(sortie, K, dist, rvec, tvec, MARQUEUR_COTE * 0.9, 3)
    proj, _ = cv2.projectPoints(OBJ_MARQUEUR, rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - c, axis=1)))
    return sortie, dict(rvec=rvec, tvec=tvec, coins=c, err_reproj=err)


def comparer_pose(res, R_vraie, t_vraie):
    R_est, _ = cv2.Rodrigues(res["rvec"])
    return (float(np.linalg.norm(res["tvec"].ravel() - t_vraie) * 1000),   # mm
            erreur_rotation_deg(R_est, R_vraie))


def balayage(K, dist, rng, detecteur, libelle, valeurs, fabrique, n_rep):
    """Répète n_rep rendus pour chaque valeur du paramètre étudié et agrège les erreurs."""
    tex, ppm, centre = texture_marqueur()
    fond = fond_texture(rng)
    lignes = []
    for val in valeurs:
        d_min, d_max, incl, bruit, redim = fabrique(val)
        e_t, e_r, e_p, ok_n, tps = [], [], [], 0, []
        for _ in range(n_rep):
            R, t = pose_aleatoire(rng, d_min, d_max, incl, decal=0.04)
            img = rendre_plan(tex, ppm, centre, R, t, fond, bruit=bruit, rng=rng)
            Kuse = K
            if redim != 1.0:
                img = cv2.resize(img, None, fx=redim, fy=redim, interpolation=cv2.INTER_LINEAR)
                Kuse = K.copy(); Kuse[:2] *= redim
            t0 = time.perf_counter()
            _, res = traiter_image(img, Kuse, dist, detecteur, dessiner=False)
            tps.append((time.perf_counter() - t0) * 1000)
            if res is not None:
                ok_n += 1
                et, er = comparer_pose(res, R, t)
                e_t.append(et); e_r.append(er); e_p.append(res["err_reproj"])
        lignes.append({libelle: val, "detection_pct": 100 * ok_n / n_rep,
                       "err_position_mm": np.mean(e_t) if e_t else np.nan,
                       "err_position_med_mm": np.median(e_t) if e_t else np.nan,
                       "err_rotation_deg": np.mean(e_r) if e_r else np.nan,
                       "err_rotation_med_deg": np.median(e_r) if e_r else np.nan,
                       "err_reproj_px": np.mean(e_p) if e_p else np.nan,
                       "temps_ms": np.mean(tps)})
        print(f"  {libelle}={val}: détection {lignes[-1]['detection_pct']:.0f} %  "
              f"position {lignes[-1]['err_position_mm']:.1f} mm  rotation {lignes[-1]['err_rotation_deg']:.2f}°  "
              f"reproj {lignes[-1]['err_reproj_px']:.2f} px  temps {lignes[-1]['temps_ms']:.1f} ms")
    with open(DOSSIER_RES / f"aruco_{libelle}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=lignes[0].keys())
        w.writeheader()
        w.writerows(lignes)
    return lignes


def etude_gigue(K, dist, rng, detecteur, sigmas, n_rep):
    """Pose FIXE, bruit différent à chaque image : l'écart-type de la pose estimée mesure la gigue
    (tremblement) du cube virtuel que verrait l'utilisateur."""
    tex, ppm, centre = texture_marqueur()
    fond = fond_texture(rng)
    R = rotation_axe([1, 0.3, 0], 35) @ rotation_axe([0, 0, 1], 20) @ rotation_depart()
    t = np.array([0.01, -0.01, 0.5])
    lignes = []
    for sg in sigmas:
        T, ang, ok_n, tps = [], [], 0, []
        for _ in range(n_rep):
            img = rendre_plan(tex, ppm, centre, R, t, fond, bruit=float(sg), rng=rng)
            t0 = time.perf_counter()
            _, res = traiter_image(img, K, dist, detecteur, dessiner=False)
            tps.append((time.perf_counter() - t0) * 1000)
            if res is not None:
                ok_n += 1
                T.append(res["tvec"].ravel() * 1000)
                ang.append(erreur_rotation_deg(cv2.Rodrigues(res["rvec"])[0], R))
        T = np.array(T)
        lignes.append({"bruit_sigma": sg, "detection_pct": 100 * ok_n / n_rep,
                       "gigue_position_mm": float(np.sqrt(np.mean(np.var(T, axis=0)))) if len(T) > 2 else np.nan,
                       "err_rotation_med_deg": float(np.median(ang)) if ang else np.nan,
                       "err_position_med_mm": float(np.median(np.linalg.norm(T - t * 1000, axis=1))) if len(T) else np.nan,
                       "temps_ms": float(np.mean(tps))})
        l = lignes[-1]
        print(f"  σ={sg}: détection {l['detection_pct']:.0f} %  gigue {l['gigue_position_mm']:.2f} mm  "
              f"erreur position {l['err_position_med_mm']:.1f} mm  rotation {l['err_rotation_med_deg']:.2f}°  temps {l['temps_ms']:.1f} ms")
    with open(DOSSIER_RES / "aruco_bruit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=lignes[0].keys())
        w.writeheader(); w.writerows(lignes)
    return lignes


def tracer_gigue(lignes):
    x = [l["bruit_sigma"] for l in lignes]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
    ax[0].plot(x, [l["detection_pct"] for l in lignes], marker="o", color=PALETTE["marine"], lw=2)
    ax[0].set_ylim(-5, 105); ax[0].set_ylabel("Détection (%)"); ax[0].set_title("Taux de détection")
    ax[1].plot(x, [l["gigue_position_mm"] for l in lignes], marker="o", color=PALETTE["turquoise"], lw=2)
    ax[1].set_ylabel("Gigue de position (mm)"); ax[1].set_title("Tremblement du cube")
    ax[2].plot(x, [l["temps_ms"] for l in lignes], marker="o", color=PALETTE["orange"], lw=2)
    ax[2].set_ylabel("Temps de traitement (ms)"); ax[2].set_title("Coût de calcul par image")
    for a in ax:
        a.set_xlabel("Bruit gaussien (écart-type, niveaux de gris)")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_aruco_bruit.png"); plt.close(fig)


def tracer_balayage(lignes, cle, titre_x, nom, couleur_pos=PALETTE["turquoise"], log_x=False):
    x = [l[cle] for l in lignes]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
    ax[0].plot(x, [l["detection_pct"] for l in lignes], marker="o", color=PALETTE["marine"], lw=2)
    ax[0].set_ylim(-5, 105); ax[0].set_ylabel("Détection (%)"); ax[0].set_title("Taux de détection")
    ax[1].plot(x, [l["err_position_med_mm"] for l in lignes], marker="o", color=couleur_pos, lw=2)
    ax[1].set_ylabel("Erreur de position (mm)"); ax[1].set_title("Position (médiane)")
    ax[2].plot(x, [l["err_rotation_med_deg"] for l in lignes], marker="o", color=PALETTE["orange"], lw=2)
    ax[2].set_ylabel("Erreur d'orientation (°)"); ax[2].set_title("Orientation (médiane)")
    for a in ax:
        a.set_xlabel(titre_x)
        if log_x:
            a.set_xscale("log")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / nom); plt.close(fig)


def experience_aruco(K, dist, rapide):
    print("\n=== 2. ArUco : détection, pose, cube ===")
    rng = np.random.default_rng(2026)
    det = detecteur_aruco()
    n = 12 if rapide else 40
    # image du marqueur seul (pour le support)
    cv2.imwrite(str(DOSSIER_IMG / "marqueur_aruco_id23.png"),
                cv2.aruco.generateImageMarker(DICO, ID_MARQUEUR, 400, borderBits=1))

    # (a) quelques scènes annotées
    tex, ppm, centre = texture_marqueur()
    fond = fond_texture(rng)
    tuiles = []
    configs = [(0.40, 20, "d = 0,40 m • inclinaison 20°"), (0.60, 45, "d = 0,60 m • inclinaison 45°"),
               (0.30, 60, "d = 0,30 m • inclinaison 60°")]
    for k, (d, inc, leg) in enumerate(configs):
        R = rotation_axe([0, 0, 1], 25 + 40 * k) @ rotation_depart()
        R = rotation_axe([1, 0.4, 0], inc) @ R
        t = np.array([0.02 * (k - 1), -0.01, d])
        img = rendre_plan(tex, ppm, centre, R, t, fond, bruit=3.0, rng=rng)
        cv2.imwrite(str(DOSSIER_IMG / f"scene_aruco_{k + 1}.png"), img)
        ann, res = traiter_image(img, K, dist, det)
        # vérité terrain en rouge : cube projeté avec la vraie pose
        rv, _ = cv2.Rodrigues(R)
        pts, _ = cv2.projectPoints(CUBE, rv, t, K_VRAIE, DIST_VRAIE)
        pts = pts.reshape(-1, 2).astype(int)
        for a, b in ARETES:
            cv2.line(ann, tuple(pts[a]), tuple(pts[b]), (64, 64, 214), 1, cv2.LINE_AA)
        cv2.imwrite(str(DOSSIER_RES / f"aruco_annote_{k + 1}.png"), ann)
        tuiles.append((ann, leg, res))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7))
    for a, (im, leg, res) in zip(ax, tuiles):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a.axis("off")
        a.set_title(leg + (f"\nreproj. {res['err_reproj']:.2f} px" if res else "\nnon détecté"), fontsize=9.5)
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_aruco_scenes.png"); plt.close(fig)

    # (b) balayages de paramètres
    print(" -- distance au marqueur (inclinaison ≤ 25°)")
    L_dist = balayage(K, dist, rng, det, "distance_m", [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                      lambda v: (v, v, 25, 2.0, 1.0), n)
    tracer_balayage(L_dist, "distance_m", "Distance caméra–marqueur (m)", "fig_aruco_distance.png")
    print(" -- inclinaison du marqueur (d = 0,5 m)")
    L_inc = balayage(K, dist, rng, det, "inclinaison_deg", [0, 15, 30, 45, 60, 70, 78, 84],
                     lambda v: (0.5, 0.5, v if v else 0.001, 2.0, 1.0), n)
    tracer_balayage(L_inc, "inclinaison_deg", "Inclinaison du marqueur (°)", "fig_aruco_inclinaison.png")
    print(" -- bruit d'image : gigue (pose fixe, d = 0,5 m)")
    L_bruit = etude_gigue(K, dist, rng, det, [0, 10, 20, 40, 60, 80], 20 if rapide else 60)
    tracer_gigue(L_bruit)
    print(" -- résolution de l'image (latence) ")
    L_res = balayage(K, dist, rng, det, "echelle_resolution", [0.5, 1.0, 2.0],
                     lambda v: (0.5, 0.5, 30, 2.0, float(v)), max(n, 30))
    return L_dist, L_inc, L_bruit, L_res


# ========================================================================================
# 3. Vidéo courte (plan B) : le cube suit le marqueur
# ========================================================================================
def video_orbite(K, dist, rapide):
    print("\n=== 3. Vidéo : caméra en orbite autour du marqueur ===")
    rng = np.random.default_rng(7)
    det = detecteur_aruco()
    tex, ppm, centre = texture_marqueur()
    fond = fond_texture(rng)
    n_img = 60 if rapide else 120
    chemin_brut = DOSSIER_RES / "_brut.mp4"
    ecrivain = cv2.VideoWriter(str(chemin_brut), cv2.VideoWriter_fourcc(*"mp4v"), 20, (LARGEUR, HAUTEUR))
    detectees, err_t, err_r = 0, [], []
    traj = []
    for i in range(n_img):
        phi = 2 * np.pi * i / n_img
        incl = 38 + 22 * np.sin(2 * phi)
        d = 0.42 + 0.10 * np.cos(phi)
        R = rotation_axe([0, 0, 1], np.degrees(phi)) @ rotation_depart()
        R = rotation_axe([np.cos(phi + 1.2), np.sin(phi + 1.2), 0], incl) @ R
        t = np.array([0.03 * np.cos(phi), 0.02 * np.sin(phi), d])
        img = rendre_plan(tex, ppm, centre, R, t, fond, bruit=3.0, rng=rng)
        ann, res = traiter_image(img, K, dist, det)
        if res is not None:
            detectees += 1
            et, er = comparer_pose(res, R, t)
            err_t.append(et); err_r.append(er)
            txt = f"t = ({res['tvec'][0,0]*1000:+.0f}, {res['tvec'][1,0]*1000:+.0f}, {res['tvec'][2,0]*1000:.0f}) mm"
            cv2.putText(ann, txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(ann, f"erreur position {et:.1f} mm  |  orientation {er:.1f} deg", (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            traj.append((phi, et, er))
        else:
            cv2.putText(ann, "marqueur non detecte", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 2, cv2.LINE_AA)
            traj.append((phi, np.nan, np.nan))
        if i in (0, n_img // 4, n_img // 2, 3 * n_img // 4):
            cv2.imwrite(str(DOSSIER_RES / f"video_image_{i:03d}.png"), ann)
        ecrivain.write(ann)
    ecrivain.release()
    sortie = DOSSIER_RES / "demo_cube_ra.mp4"
    # ré-encodage H.264 si ffmpeg est disponible (lecture universelle), sinon on garde mp4v
    import shutil, subprocess
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(chemin_brut), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", str(sortie)], check=True)
        chemin_brut.unlink()
    else:
        chemin_brut.rename(sortie)
    print(f"  {detectees}/{n_img} images avec marqueur détecté ; erreur position médiane = {np.median(err_t):.1f} mm ; "
          f"orientation médiane = {np.median(err_r):.2f}°")
    arr = np.array(traj)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(np.degrees(arr[:, 0]), arr[:, 1], color=PALETTE["turquoise"], lw=2)
    ax[0].set_xlabel("Angle sur l'orbite (°)"); ax[0].set_ylabel("Erreur de position (mm)"); ax[0].set_title("Position")
    ax[1].plot(np.degrees(arr[:, 0]), arr[:, 2], color=PALETTE["orange"], lw=2)
    ax[1].set_xlabel("Angle sur l'orbite (°)"); ax[1].set_ylabel("Erreur d'orientation (°)"); ax[1].set_title("Orientation")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_video_erreurs.png"); plt.close(fig)
    return detectees, n_img, float(np.median(err_t)), float(np.median(err_r))


# ========================================================================================
# 4. Mini-simulation : dérive d'un suivi sans marqueur et fermeture de boucle
# ========================================================================================
def simulation_derive(rapide):
    """MODÈLE JOUET (pas ORB-SLAM) : un observateur parcourt un carré de 10 m de côté. À chaque pas, le cap
    et la longueur estimés sont légèrement faux (biais + bruit) : les erreurs s'additionnent, c'est la dérive.
    Quand le point de départ est reconnu (fermeture de boucle), on répartit l'écart de fermeture sur la
    trajectoire, ce qui est une version très simplifiée de l'optimisation de graphe des vrais SLAM."""
    print("\n=== 4. Dérive d'un suivi sans marqueur (modèle jouet) ===")
    rng = np.random.default_rng(3)
    cote, pas = 10.0, 0.25
    n_cote = int(cote / pas)
    caps = [0, 90, 180, 270]
    vraie = [(0.0, 0.0)]
    for c in caps:
        for _ in range(n_cote):
            x, y = vraie[-1]
            vraie.append((x + pas * np.cos(np.radians(c)), y + pas * np.sin(np.radians(c))))
    vraie = np.array(vraie)

    N = len(vraie) - 1
    caps_vrais = np.array([caps[k // n_cote] for k in range(N)], float)
    derive_cap = np.cumsum(0.02 + rng.normal(0, 0.10, N))        # dérive de cap : biais 0,02°/pas + bruit
    longueurs = pas * (1 + 0.003 + rng.normal(0, 0.01, N))       # erreur d'échelle de 0,3 % + bruit

    def integrer(cap_deg, lg):
        pos = [(0.0, 0.0)]
        for c, l in zip(cap_deg, lg):
            x, y = pos[-1]
            pos.append((x + l * np.cos(np.radians(c)), y + l * np.sin(np.radians(c))))
        return np.array(pos)

    est = integrer(caps_vrais + derive_cap, longueurs)
    ecart = est[-1] - vraie[-1]
    # Fermeture de boucle : on reconnaît le point de départ, donc on sait que le cap final doit être le cap initial.
    # On retire la dérive de cap de façon progressive, puis on répartit le petit écart restant.
    rampe = derive_cap[-1] * np.arange(1, N + 1) / N
    corr = integrer(caps_vrais + derive_cap - rampe, longueurs)
    reste = corr[-1] - vraie[-1]
    corr = corr - np.linspace(0, 1, len(corr))[:, None] * reste
    err_avant = np.linalg.norm(est - vraie, axis=1)
    err_apres = np.linalg.norm(corr - vraie, axis=1)
    longueur = 4 * cote
    print(f"  écart de fermeture = {np.linalg.norm(ecart):.2f} m sur {longueur:.0f} m parcourus "
          f"({100 * np.linalg.norm(ecart) / longueur:.1f} %) ; erreur max après correction = {err_apres.max():.2f} m")
    dist_parcourue = np.linspace(0, longueur, len(est))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.9), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax[0].plot(*vraie.T, color=PALETTE["gris"], lw=2, label="Trajectoire réelle")
    ax[0].plot(*est.T, color=PALETTE["rouge"], lw=2, label="Estimée (dérive)")
    ax[0].plot(*corr.T, color=PALETTE["turquoise"], lw=2, ls="--", label="Après fermeture de boucle")
    ax[0].scatter([0], [0], color=PALETTE["marine"], zorder=5, s=40)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax[0].set_title("Parcours d'un carré de 10 m")
    ax[1].plot(dist_parcourue, err_avant, color=PALETTE["rouge"], lw=2, label="Sans correction")
    ax[1].plot(dist_parcourue, err_apres, color=PALETTE["turquoise"], lw=2, label="Avec fermeture de boucle")
    ax[1].set_xlabel("Distance parcourue (m)"); ax[1].set_ylabel("Erreur de position (m)")
    ax[1].legend(frameon=False, fontsize=9); ax[1].set_title("L'erreur s'accumule avec la distance")
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_derive_slam_jouet.png"); plt.close(fig)
    return float(np.linalg.norm(ecart)), float(err_apres.max()), longueur


# ========================================================================================
# Figures pédagogiques (schéma sténopé, chaîne de la RA)
# ========================================================================================
def figure_schema_stenope():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(-1.2, 8.6); ax.set_ylim(-2.4, 2.6); ax.axis("off"); ax.set_aspect("equal")
    c = PALETTE
    # axes caméra
    ax.annotate("", (1.4, 0), (0, 0), arrowprops=dict(arrowstyle="->", color=c["marine"], lw=1.6))
    ax.text(1.45, -0.28, "Z (axe optique)", fontsize=9, color=c["marine"])
    ax.annotate("", (0, 1.4), (0, 0), arrowprops=dict(arrowstyle="->", color=c["marine"], lw=1.6))
    ax.text(-0.35, 1.5, "Y", fontsize=9, color=c["marine"])
    ax.plot(0, 0, "o", color=c["marine"], ms=7)
    ax.text(-1.0, -0.45, "centre\noptique O", fontsize=9, color=c["marine"])
    # plan image à f
    ax.plot([2.4, 2.4], [-1.3, 1.3], color=c["orange"], lw=3)
    ax.text(2.4, 1.5, "plan image", fontsize=9, color=c["orange"], ha="center")
    ax.annotate("", (2.4, -1.9), (0, -1.9), arrowprops=dict(arrowstyle="<->", color=c["gris"], lw=1.2))
    ax.text(1.2, -2.25, "f (focale)", fontsize=9, color=c["gris"], ha="center")
    # point 3D et rayon
    P = np.array([7.4, 1.9]); p = P * 2.4 / P[0]
    ax.plot([0, P[0]], [0, P[1]], color=c["turquoise"], lw=2)
    ax.plot(*P, "o", color=c["rouge"], ms=9)
    ax.text(P[0] - 0.1, P[1] + 0.3, "P = (X, Y, Z)", fontsize=10, color=c["rouge"], ha="center")
    ax.plot(*p, "o", color=c["orange"], ms=8)
    ax.text(p[0] + 0.12, p[1] + 0.12, "p = (x, y)", fontsize=10, color=c["orange"])
    ax.annotate("", (P[0], 0), (0, 0), arrowprops=dict(arrowstyle="-", color=c["gris"], lw=0.8, ls=":"))
    ax.plot([P[0], P[0]], [0, P[1]], color=c["gris"], lw=0.8, ls=":")
    ax.text(7.5, 0.7, "Y", fontsize=9, color=c["gris"])
    ax.text(3.8, -0.38, "Z", fontsize=9, color=c["gris"])
    ax.text(5.2, 1.3, "x = f·X/Z\ny = f·Y/Z", fontsize=11, color=c["marine"], ha="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.35", fc="#EAF6F5", ec=c["turquoise"]))
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_schema_stenope.png", transparent=False, facecolor="white"); plt.close(fig)


def figure_sorties_pnp():
    """Schéma du PnP : points 3D connus + points 2D mesurés → pose (R, t)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
    c = PALETTE
    def boite(x, y, w, h, txt, fc, ec, tc="#0B2545"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.6, joinstyle="round"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.5, color=tc)
    boite(0.2, 2.9, 2.8, 1.2, "4 coins 3D connus\n(marqueur 5 cm)", "#EAF6F5", c["turquoise"])
    boite(0.2, 0.5, 2.8, 1.2, "4 coins 2D détectés\n(pixels)", "#FFF1E0", c["orange"])
    boite(4.0, 1.7, 2.4, 1.3, "Résoudre\nPnP", c["marine"], c["marine"], "white")
    boite(7.4, 1.7, 2.4, 1.3, "Pose (R, t)\n6 degrés de liberté", "#EAF6F5", c["turquoise"])
    for (x0, y0, x1, y1) in [(3.0, 3.5, 4.0, 2.7), (3.0, 1.1, 4.0, 2.0), (6.4, 2.35, 7.4, 2.35)]:
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=c["marine"], lw=1.8))
    fig.tight_layout(); fig.savefig(DOSSIER_RES / "fig_schema_pnp.png", facecolor="white"); plt.close(fig)


# ========================================================================================
# 5. Images d'accroche et étapes du pipeline (pour la présentation)
# ========================================================================================
def annoter_texte(img, texte, couleur=(255, 255, 255), fond=(69, 37, 11)):
    """Les légendes sont ajoutées dans la présentation (la police d'OpenCV n'affiche pas les accents)."""
    return img


def figures_accroche_et_etapes(K, dist):
    """(1) Collage 2D figé vs RA (cube recalculé à chaque image) ; (2) les 4 étapes de la chaîne sur une image."""
    print("\n=== 5. Images d'accroche et étapes du pipeline ===")
    rng = np.random.default_rng(99)
    det = detecteur_aruco()
    tex, ppm, centre = texture_marqueur()
    fond = fond_texture(rng)
    R0 = rotation_depart()
    RA_ = rotation_axe([1, 0.3, 0], 25) @ rotation_axe([0, 0, 1], 10) @ R0
    tA = np.array([-0.02, 0.0, 0.40])
    RB = rotation_axe([0.3, 1, 0], 38) @ rotation_axe([0, 0, 1], 55) @ R0
    tB = np.array([0.045, 0.02, 0.46])
    imgA = rendre_plan(tex, ppm, centre, RA_, tA, fond, bruit=2.0, rng=rng)
    imgB = rendre_plan(tex, ppm, centre, RB, tB, fond, bruit=2.0, rng=rng)
    # a) collage 2D : le cube reste là où il était dans l'image A
    _, resA = traiter_image(imgA, K, dist, det, dessiner=False)
    naif = cv2.cvtColor(imgB, cv2.COLOR_GRAY2BGR)
    dessiner_cube(naif, resA["rvec"], resA["tvec"], K, dist, couleur=(64, 64, 214))
    annoter_texte(naif, "Collage 2D : l'objet reste fige a l'ecran")
    _, resB = traiter_image(imgB, K, dist, det, dessiner=False)
    ra = cv2.cvtColor(imgB, cv2.COLOR_GRAY2BGR)
    dessiner_cube(ra, resB["rvec"], resB["tvec"], K, dist)
    annoter_texte(ra, "Realite augmentee : pose recalculee a chaque image")
    cv2.imwrite(str(DOSSIER_RES / "accroche_collage2d.png"), naif)
    cv2.imwrite(str(DOSSIER_RES / "accroche_ra.png"), ra)
    # b) étapes : image brute → détection des coins → pose (axes) → cube
    R = rotation_axe([1, 0.4, 0], 32) @ rotation_axe([0, 0, 1], 70) @ R0
    t = np.array([0.0, 0.0, 0.45])
    img = rendre_plan(tex, ppm, centre, R, t, fond, bruit=2.0, rng=rng)
    cv2.imwrite(str(DOSSIER_RES / "etape_1_image.png"), annoter_texte(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), "1. Image de la camera"))
    coins, ids, _ = det.detectMarkers(img)
    e2 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.aruco.drawDetectedMarkers(e2, coins, ids, (0, 220, 120))
    for k, c in enumerate(coins[0].reshape(4, 2)):
        cv2.circle(e2, tuple(c.astype(int)), 6, (40, 140, 255), -1, cv2.LINE_AA)
        cv2.putText(e2, str(k), tuple((c + [8, -8]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 140, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(DOSSIER_RES / "etape_2_detection.png"), annoter_texte(e2, "2. Detection : 4 coins 2D + identifiant"))
    ok, rvec, tvec = estimer_pose(coins[0], K, dist)
    e3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawFrameAxes(e3, K, dist, rvec, tvec, MARQUEUR_COTE * 1.1, 4)
    cv2.imwrite(str(DOSSIER_RES / "etape_3_pose.png"), annoter_texte(e3, "3. Pose (R, t) : axes du repere du marqueur"))
    e4 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    dessiner_cube(e4, rvec, tvec, K, dist)
    cv2.imwrite(str(DOSSIER_RES / "etape_4_cube.png"), annoter_texte(e4, "4. Rendu : cube virtuel projete"))
    print("  images enregistrées dans resultats/ (accroche_*.png, etape_*.png)")


# ========================================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rapide", action="store_true", help="moins de répétitions (test rapide)")
    args = ap.parse_args()
    print(f"OpenCV {cv2.__version__} — NumPy {np.__version__}")
    t0 = time.time()
    illustration_projection()
    figure_schema_stenope()
    figure_sorties_pnp()
    K_est, dist_est, rms, err_moy, n_ok = experience_calibration(args.rapide)
    res_aruco = experience_aruco(K_est, dist_est, args.rapide)
    res_video = video_orbite(K_est, dist_est, args.rapide)
    res_derive = simulation_derive(args.rapide)
    figures_accroche_et_etapes(K_est, dist_est)
    print(f"\nTerminé en {time.time() - t0:.0f} s — résultats dans {DOSSIER_RES}")
