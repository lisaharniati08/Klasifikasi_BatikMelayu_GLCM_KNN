# -*- coding: utf-8 -*-
"""
Klasifikasi Motif Batik (Pucuk Rebung vs Tabir)
Ekstraksi fitur tekstur: GLCM (6 fitur)  |  Klasifikator: KNN
GUI: Tkinter  |  Output: grafik, confusion matrix, tahapan proses, Excel
"""
import os, re, sys, io, queue, threading, datetime
import numpy as np
import pandas as pd
import cv2
import joblib
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter as L

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from skimage.feature import graycomatrix, graycoprops
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------- konfigurasi
BASE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) \
    else os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE, "model_batik.joblib")
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMG, LEVELS = 128, 32
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
DISTS = [1]            # satu jarak
ANGLES = [0]           # satu sudut (0 derajat)
ANG_NAMES = ["0"]
GLCM_NAMES = [f"{p}_d{d}_a{a}" for p in PROPS for d in DISTS for a in ANG_NAMES]
METHOD = "GLCM + KNN"


# ------------------------------------------------------------ pengolahan citra
def read_img(path):
    data = np.fromfile(path, dtype=np.uint8)  # aman untuk path ber-spasi/unicode
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File bukan gambar yang valid")
    return img


def preprocess(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (3, 3), 0)
    return rgb, resized, gray, clahe, blur


def extract(blur):
    q = (blur // (256 // LEVELS)).astype(np.uint8)
    g = graycomatrix(q, DISTS, ANGLES, levels=LEVELS, symmetric=True, normed=True)
    f_glcm = np.concatenate([graycoprops(g, p).ravel() for p in PROPS])
    return {"glcm": f_glcm}, {"q": q, "glcm": g}


def build_models(k):
    knn = lambda: KNeighborsClassifier(n_neighbors=k)
    return {
        METHOD: ("glcm", Pipeline([("sc", StandardScaler()), ("knn", knn())])),
    }


# --------------------------------------------------------------------- training
def train_bundle(folder, k, test_size, log):
    classes = sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)))
    if len(classes) < 2:
        raise ValueError("Folder dataset harus berisi minimal 2 subfolder (satu per kelas).")
    F = {"glcm": []}
    y = []
    for ci, c in enumerate(classes):
        cdir = os.path.join(folder, c)
        files = [f for f in sorted(os.listdir(cdir)) if f.lower().endswith(EXT)]
        log(f"Kelas '{c}': {len(files)} gambar, mengekstrak fitur...")
        for f in files:
            try:
                _, _, _, _, blur = preprocess(read_img(os.path.join(cdir, f)))
                feats, _ = extract(blur)
            except Exception as e:
                log(f"  dilewati {f}: {e}")
                continue
            for key in F:
                F[key].append(feats[key])
            y.append(ci)
    y = np.array(y)
    F = {key: np.array(v) for key, v in F.items()}
    counts = np.bincount(y, minlength=len(classes))
    if counts.min() < 5:
        raise ValueError(f"Tiap kelas minimal 5 gambar. Jumlah saat ini: {dict(zip(classes, counts))}")

    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=42)
    log(f"Data latih: {len(tr)}, data uji: {len(te)}")
    ncv = int(min(5, counts.min()))
    res, models = {}, {}
    for name, (fk, pipe) in build_models(min(k, len(tr))).items():
        X = F[fk]
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        cv = cross_val_score(clone(pipe), X, y, cv=StratifiedKFold(ncv, shuffle=True, random_state=42)).mean()
        p, r, f1, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
        res[name] = {"acc": accuracy_score(y[te], pred), "cv": cv, "precision": p, "recall": r, "f1": f1,
                     "cm": confusion_matrix(y[te], pred, labels=range(len(classes)))}
        models[name] = (fk, pipe)
        log(f"{name}: akurasi uji={res[name]['acc']:.3f} | CV={cv:.3f}")

    return {"classes": classes, "models": models, "res": res, "y_tr": y[tr], "k": k,
            "n_train": len(tr), "n_test": len(te), "glcm_dim": len(GLCM_NAMES)}


def analyze(bundle, path):
    rgb, resized, gray, clahe, blur = preprocess(read_img(path))
    feats, vis = extract(blur)
    probs = {n: pipe.predict_proba(feats[fk].reshape(1, -1))[0] for n, (fk, pipe) in bundle["models"].items()}
    return {"path": path, "rgb": rgb, "resized": resized, "gray": gray, "clahe": clahe, "blur": blur,
            "feats": feats, "vis": vis, "probs": probs}


# ------------------------------------------------------------------- visualisasi
def draw_steps(fig, bundle, A, method):
    fig.clear()
    ax = fig.subplots(2, 4).ravel()
    cls = bundle["classes"]

    def show(a, img, title, cmap=None):
        a.imshow(img, cmap=cmap)
        a.set_title(title, fontsize=9)
        a.axis("off")

    show(ax[0], A["rgb"], "1. Citra asli")
    show(ax[1], A["resized"], f"2. Resize {IMG}x{IMG}")
    show(ax[2], A["gray"], "3. Grayscale", "gray")
    show(ax[3], A["blur"], "4. CLAHE + Gaussian blur", "gray")
    show(ax[4], A["vis"]["q"], f"5. Kuantisasi {LEVELS} level", "gray")
    show(ax[5], np.sqrt(A["vis"]["glcm"][:, :, 0, 0]), "6. Matriks GLCM (d=1, 0°)", "magma")
    ax[6].bar(PROPS, A["feats"]["glcm"].reshape(len(PROPS), -1).mean(1), color="#4c72b0")
    ax[6].set_title(f"7. Fitur GLCM ({len(GLCM_NAMES)} nilai)", fontsize=9)
    ax[6].tick_params(axis="x", labelrotation=60, labelsize=7)
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    p = A["probs"][method]
    bars = ax[7].bar(cls, p, color=[colors[i % 4] for i in range(len(cls))])
    for b in bars:
        ax[7].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.0%}",
                   ha="center", fontsize=8)
    ax[7].set_ylim(0, 1.15)
    ax[7].tick_params(axis="x", labelsize=8)
    ax[7].set_title("8. Probabilitas KNN per kelas", fontsize=9)
    fig.suptitle(f"Hasil ({method}): {cls[int(np.argmax(p))]}  ({p.max():.1%})", fontsize=12, fontweight="bold")


def draw_eval(fig, bundle):
    fig.clear()
    res, cls = bundle["res"], bundle["classes"]
    names = list(res)
    gs = fig.add_gridspec(2, len(names))
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.2, [res[n]["acc"] * 100 for n in names], 0.4, label="Akurasi data uji (hold-out)")
    b2 = ax.bar(x + 0.2, [res[n]["cv"] * 100 for n in names], 0.4, label="Akurasi cross-validation")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Akurasi (%)")
    ax.set_title(f"Akurasi Metode (K={bundle['k']}, latih={bundle['n_train']}, uji={bundle['n_test']})")
    ax.legend(loc="lower right", fontsize=8)
    for i, n in enumerate(names):
        a = fig.add_subplot(gs[1, i])
        cm = res[n]["cm"]
        a.imshow(cm, cmap="Blues")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                a.text(c, r, cm[r, c], ha="center", va="center",
                       color="white" if cm[r, c] > cm.max() / 2 else "black", fontsize=12)
        a.set_xticks(range(len(cls)))
        a.set_yticks(range(len(cls)))
        a.set_xticklabels(cls, fontsize=7, rotation=20)
        a.set_yticklabels(cls, fontsize=7)
        a.set_xlabel("Prediksi", fontsize=8)
        a.set_ylabel("Aktual", fontsize=8)
        a.set_title(f"Confusion Matrix\n{n}", fontsize=9)


# ---------------------------------------------------- ekspor Excel per tahapan
BOLD = Font(bold=True)
HEAD = PatternFill("solid", fgColor="DDEBF7")
GRAY = ("000000", "FFFFFF")


def put_row(ws, r, values, bold=False, c0=1):
    for j, v in enumerate(values):
        c = ws.cell(r, c0 + j, v.item() if hasattr(v, "item") else v)
        if bold:
            c.font = BOLD
            c.fill = HEAD


def put_matrix(ws, arr, r0=1, c0=1, heat=None, fmt=None):
    arr = np.asarray(arr)
    ws.cell(r0, c0, "baris\\kolom").font = BOLD
    for j in range(arr.shape[1]):
        c = ws.cell(r0, c0 + 1 + j, j)
        c.font, c.fill = BOLD, HEAD
    for i, row in enumerate(arr.tolist()):
        c = ws.cell(r0 + 1 + i, c0, i)
        c.font, c.fill = BOLD, HEAD
        for j, v in enumerate(row):
            cell = ws.cell(r0 + 1 + i, c0 + 1 + j, v)
            if fmt:
                cell.number_format = fmt
    if heat:
        ws.conditional_formatting.add(
            f"{L(c0 + 1)}{r0 + 1}:{L(c0 + arr.shape[1])}{r0 + arr.shape[0]}",
            ColorScaleRule(start_type="min", start_color=heat[0], end_type="max", end_color=heat[1]))
    ws.freeze_panes = ws.cell(r0 + 1, c0 + 1)


def put_explain(wb, title, rows):
    ws = wb.create_sheet("Penjelasan")
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 120
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=14)
    for n, (k, v) in enumerate(rows):
        a, b = ws.cell(3 + n, 1, k), ws.cell(3 + n, 2, v)
        a.font = BOLD
        a.alignment = b.alignment = Alignment(vertical="top", wrap_text=True)


def new_wb(title):
    wb = Workbook()
    ws = wb.active
    ws.title = title
    return wb, ws


def export_steps(bundle, A, outdir):
    """Simpan nilai tiap tahap ke file Excel sendiri, lengkap dengan sheet Penjelasan."""
    os.makedirs(outdir, exist_ok=True)
    rgb, resized, gray, clahe, blur = A["rgb"], A["resized"], A["gray"], A["clahe"], A["blur"]
    feats, q, g = A["feats"], A["vis"]["q"], A["vis"]["glcm"]
    h, w = rgb.shape[:2]
    files = []

    def save(wb, name):
        p = os.path.join(outdir, name)
        wb.save(p)
        files.append(p)

    # ---------- 01 citra asli
    wb, ws = new_wb("Info & Statistik")
    put_row(ws, 1, ["Properti", "Nilai"], True)
    put_row(ws, 2, ["Nama file", os.path.basename(A["path"])])
    put_row(ws, 3, ["Lebar (piksel)", w])
    put_row(ws, 4, ["Tinggi (piksel)", h])
    put_row(ws, 5, ["Jumlah kanal", 3])
    put_row(ws, 7, ["Kanal", "Min", "Maks", "Rata-rata", "Simpangan baku"], True)
    for ci, nm in enumerate("RGB"):
        ch = rgb[:, :, ci]
        put_row(ws, 8 + ci, [nm, int(ch.min()), int(ch.max()), float(ch.mean()), float(ch.std())])
    wh = wb.create_sheet("Histogram")
    put_row(wh, 1, ["Nilai intensitas k", "Jumlah piksel R", "Jumlah piksel G", "Jumlah piksel B"], True)
    hs = [np.bincount(rgb[:, :, c].ravel(), minlength=256) for c in range(3)]
    for k in range(256):
        put_row(wh, 2 + k, [k, hs[0][k], hs[1][k], hs[2][k]])
    for ci, (nm, col) in enumerate(zip("RGB", ["FF0000", "00B050", "0070C0"])):
        put_matrix(wb.create_sheet(f"Cuplikan {nm} (50x50)"), rgb[:50, :50, ci], heat=("000000", col))
    put_explain(wb, "Tahap 1 - Citra asli", [
        ("Tujuan tahap", "Membaca citra dari file menjadi larik angka. Komputer tidak 'melihat' gambar, "
                         "melainkan matriks angka intensitas 0-255 untuk tiap kanal warna."),
        ("Cara nilai didapat", "OpenCV membaca file dengan urutan kanal B-G-R, lalu diubah ke R-G-B. Tiap piksel "
                               "punya 3 nilai (R, G, B), masing-masing bilangan bulat 0 (gelap) sampai 255 (terang)."),
        ("Rumus rata-rata", "μ = (1/N) · Σ I(x,y),  dengan N = lebar × tinggi"),
        ("Rumus simpangan baku", "σ = √[ (1/N) · Σ (I(x,y) − μ)² ]"),
        ("Rumus histogram", "h(k) = jumlah piksel yang bernilai k, untuk k = 0..255 (sheet Histogram)."),
        ("Catatan", f"Citra asli berukuran {w}×{h} = {w * h} piksel. Matriks penuhnya terlalu besar untuk Excel, "
                    f"sehingga hanya cuplikan 50×50 (kiri-atas) yang disimpan. Matriks penuh versi {IMG}×{IMG} "
                    f"ada di file 02_resize.xlsx."),
    ])
    save(wb, "01_citra_asli.xlsx")

    # ---------- 02 resize
    wb, ws = new_wb("R")
    put_matrix(ws, resized[:, :, 0], heat=("000000", "FF0000"))
    put_matrix(wb.create_sheet("G"), resized[:, :, 1], heat=("000000", "00B050"))
    put_matrix(wb.create_sheet("B"), resized[:, :, 2], heat=("000000", "0070C0"))
    sx, sy = w / IMG, h / IMG
    put_explain(wb, f"Tahap 2 - Resize ke {IMG}×{IMG}", [
        ("Tujuan tahap", "Menyeragamkan ukuran semua citra supaya semuanya diproses pada skala yang sama."),
        ("Cara nilai didapat", "cv2.resize dengan interpolasi INTER_AREA: tiap piksel baru adalah rata-rata berbobot "
                               "dari piksel sumber yang tercakup di wilayahnya."),
        ("Rumus", "I'(x',y') = (1/|A|) · Σ w(x,y) · I(x,y), untuk (x,y) di wilayah A = [x'·sx, (x'+1)·sx) × [y'·sy, (y'+1)·sy); "
                  "w = proporsi luas piksel sumber yang masuk wilayah A."),
        ("Faktor skala", f"sx = lebar/{IMG} = {w}/{IMG} = {sx:.3f};  sy = tinggi/{IMG} = {h}/{IMG} = {sy:.3f}"),
        ("Contoh piksel (0,0)", f"R={int(resized[0, 0, 0])}, G={int(resized[0, 0, 1])}, B={int(resized[0, 0, 2])}: "
                                f"rata-rata wilayah sumber seluas {sx:.2f}×{sy:.2f} piksel di pojok kiri-atas citra asli."),
        ("Isi file", "Sheet R, G, B berisi matriks 128×128 masing-masing kanal."),
    ])
    save(wb, "02_resize.xlsx")

    # ---------- 03 grayscale
    wb, ws = new_wb("Nilai Grayscale")
    put_matrix(ws, gray, heat=GRAY)
    wc = wb.create_sheet("Contoh Hitung")
    put_row(wc, 1, ["Baris", "Kolom", "R", "G", "B", "Gray (rumus Excel)", "Gray (hasil program)"], True)
    for n, (r_, c_) in enumerate([(0, 0), (0, 1), (1, 0), (10, 10), (32, 32), (64, 64), (100, 50), (127, 127)]):
        rr = 2 + n
        put_row(wc, rr, [r_, c_, int(resized[r_, c_, 0]), int(resized[r_, c_, 1]), int(resized[r_, c_, 2])])
        wc.cell(rr, 6, f"=ROUND(0.299*C{rr}+0.587*D{rr}+0.114*E{rr},0)")
        wc.cell(rr, 7, int(gray[r_, c_]))
    put_explain(wb, "Tahap 3 - Grayscale", [
        ("Tujuan tahap", "Mengubah 3 kanal warna menjadi 1 kanal intensitas. Analisis tekstur (GLCM) bekerja pada intensitas, bukan warna."),
        ("Rumus", "Gray = 0.299·R + 0.587·G + 0.114·B   (standar ITU-R BT.601, dipakai cv2.cvtColor)"),
        ("Cara nilai didapat", "Setiap piksel dihitung dengan rumus di atas lalu dibulatkan ke bilangan bulat terdekat. Hijau diberi bobot terbesar karena mata paling sensitif terhadap hijau."),
        ("Contoh hitung", "Sheet 'Contoh Hitung' menghitung ulang beberapa piksel dengan rumus Excel hidup. Selisih ±1 dengan hasil program bisa terjadi karena OpenCV memakai aritmetika bilangan bulat."),
        ("Rentang nilai", "0 (hitam) sampai 255 (putih)."),
    ])
    save(wb, "03_greyscale.xlsx")

    # ---------- 04 CLAHE
    wb, ws = new_wb("Nilai CLAHE")
    put_matrix(ws, clahe, heat=GRAY)
    wh = wb.create_sheet("Histogram & CDF")
    hb, ha = np.bincount(gray.ravel(), minlength=256), np.bincount(clahe.ravel(), minlength=256)
    put_row(wh, 1, ["k (intensitas)", "h(k) sebelum CLAHE", "CDF(k) = Σ h", "Ekualisasi global s_k (rumus Excel)",
                    "h(k) sesudah CLAHE"], True)
    for k in range(256):
        r = 2 + k
        put_row(wh, r, [k, hb[k]])
        wh.cell(r, 3, f"=SUM($B$2:B{r})")
        wh.cell(r, 4, f"=MAX(0,ROUND((C{r}-$H$2)/($H$1-$H$2)*255,0))")
        wh.cell(r, 5, int(ha[k]))
    wh.cell(1, 7, "N (jumlah piksel)")
    wh.cell(1, 8, "=SUM(B2:B257)")
    wh.cell(2, 7, "CDF minimum (> 0)")
    wh.cell(2, 8, "=SMALL(C2:C257,COUNTIF(C2:C257,0)+1)")
    tile = IMG // 8
    clipv = max(int(2.0 * tile * tile / 256), 1)
    put_explain(wb, "Tahap 4 - CLAHE (Contrast Limited Adaptive Histogram Equalization)", [
        ("Tujuan tahap", "Menaikkan kontras lokal supaya tekstur/motif lebih jelas, tanpa memperkuat noise secara berlebihan."),
        ("Parameter", f"clipLimit = 2.0; tileGridSize = 8×8 sehingga tiap tile = {tile}×{tile} piksel."),
        ("Langkah 1", "Citra grayscale dibagi menjadi grid 8×8 tile."),
        ("Langkah 2", "Tiap tile: hitung histogram h(k), k = 0..255."),
        ("Langkah 3 (clipping)", f"Batas per bin c = max(1, int(clipLimit × {tile}×{tile} / 256)) = {clipv}. "
                                 "Bin yang melebihi c dipotong; kelebihannya dibagi rata ke semua bin."),
        ("Langkah 4 (CDF)", "CDF(k) = Σ_{j=0..k} h_clip(j)"),
        ("Langkah 5 (pemetaan)", f"s_k = round( 255 · CDF(k) / N_tile ),  N_tile = {tile * tile}"),
        ("Langkah 6 (interpolasi)", "Nilai tiap piksel diinterpolasi bilinear dari tabel pemetaan 4 tile terdekat agar tidak ada batas tile yang terlihat."),
        ("Sheet 'Histogram & CDF'", "Kolom C dan D memakai rumus Excel hidup untuk ekualisasi histogram GLOBAL "
                                    "s_k = (CDF(k) − CDFmin)/(N − CDFmin) × 255 sebagai ilustrasi dasar. "
                                    "CLAHE berbeda karena dilakukan per tile dengan clipping, jadi kolom D bukan hasil akhir CLAHE. "
                                    "Kolom E adalah histogram hasil CLAHE yang sebenarnya."),
    ])
    save(wb, "04_clahe.xlsx")

    # ---------- 05 Gaussian blur
    wb, ws = new_wb("Nilai Gaussian Blur")
    put_matrix(ws, blur, heat=GRAY)
    wk = wb.create_sheet("Contoh Hitung")
    r0 = c0 = IMG // 2
    wk["A1"] = f"Contoh: piksel (baris={r0}, kolom={c0}); masukan = hasil CLAHE"
    wk["A3"], wk["F3"] = "Patch 3×3 masukan (CLAHE)", "Kernel Gaussian K"
    ker = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    for i in range(3):
        for j in range(3):
            wk.cell(4 + i, 1 + j, int(clahe[r0 - 1 + i, c0 - 1 + j]))
            wk.cell(4 + i, 6 + j, float(ker[i, j]))
    wk["A8"], wk["B8"] = "Hasil rumus Excel", "=ROUND(SUMPRODUCT(A4:C6,F4:H6),0)"
    wk["A9"], wk["B9"] = "Hasil program", int(blur[r0, c0])
    put_explain(wb, "Tahap 5 - Gaussian blur 3×3", [
        ("Tujuan tahap", "Menghaluskan noise kecil sebelum ekstraksi fitur supaya fitur lebih stabil."),
        ("Kernel", "K = (1/16) · [[1,2,1],[2,4,2],[1,2,1]]  (OpenCV memakai kernel tetap [1/4, 1/2, 1/4] untuk ksize=3, sigma=0)."),
        ("Rumus", "I'(x,y) = Σ_{i=−1..1} Σ_{j=−1..1} K(i,j) · I(x+i, y+j)"),
        ("Cara nilai didapat", "Kernel digeser ke setiap piksel; 9 piksel tetangga dikalikan bobot kernel lalu dijumlahkan dan dibulatkan."),
        ("Tepi citra", "Piksel di luar citra diganti dengan pantulan (BORDER_REFLECT_101)."),
        ("Contoh hitung", "Sheet 'Contoh Hitung' menghitung satu piksel dengan SUMPRODUCT dan membandingkannya dengan hasil program."),
    ])
    save(wb, "05_gaussian_blur.xlsx")

    # ---------- 06 kuantisasi
    step = 256 // LEVELS
    wb, ws = new_wb("Nilai Kuantisasi")
    put_matrix(ws, q, heat=GRAY)
    wm = wb.create_sheet("Pemetaan Level")
    cnt = np.bincount(q.ravel(), minlength=LEVELS)
    put_row(wm, 1, ["Level q", "Intensitas min", "Intensitas maks", "Jumlah piksel di level ini"], True)
    for lv in range(LEVELS):
        put_row(wm, 2 + lv, [lv, lv * step, lv * step + step - 1, cnt[lv]])
    wc = wb.create_sheet("Contoh Hitung")
    put_row(wc, 1, ["Intensitas I", f"q = INT(I/{step}) (rumus Excel)", "q (program)"], True)
    for n, v in enumerate([0, 7, 8, 100, 173, 255]):
        wc.cell(2 + n, 1, v)
        wc.cell(2 + n, 2, f"=INT(A{2 + n}/{step})")
        wc.cell(2 + n, 3, v // step)
    put_explain(wb, f"Tahap 6 - Kuantisasi ke {LEVELS} level", [
        ("Tujuan tahap", f"GLCM berukuran L×L. Dengan 256 level matriksnya 256×256 dan sangat jarang terisi, jadi intensitas dikurangi menjadi {LEVELS} level."),
        ("Rumus", f"q = floor( I / (256/{LEVELS}) ) = floor( I / {step} )"),
        ("Cara nilai didapat", f"Setiap intensitas dibagi {step} lalu dibulatkan ke bawah. Hasilnya 0..{LEVELS - 1}. Contoh: I=173 → floor(173/{step}) = {173 // step}."),
        ("Isi file", "Sheet 'Pemetaan Level' menunjukkan rentang intensitas tiap level dan jumlah pikselnya."),
    ])
    save(wb, "06_kuantisasi.xlsx")

    # ---------- 07 matriks GLCM
    raw = graycomatrix(q, DISTS, ANGLES, levels=LEVELS, symmetric=True, normed=False)
    wb = Workbook()
    wb.remove(wb.active)
    for di, d in enumerate(DISTS):
        for ai, a in enumerate(ANG_NAMES):
            put_matrix(wb.create_sheet(f"d{d}_a{a}"), g[:, :, di, ai], heat=("FFFFFF", "7030A0"), fmt="0.00000")
    last = LEVELS + 1
    rg = f"'d1_a0'!$B$2:${L(last)}${last}"
    I_ = f"(ROW({rg})-ROW('d1_a0'!$B$2))"
    J_ = f"(COLUMN({rg})-COLUMN('d1_a0'!$B$2))"
    P = g[:, :, 0, 0]
    idx = np.arange(LEVELS)
    mi, mj = float((P.sum(1) * idx).sum()), float((P.sum(0) * idx).sum())
    si = float(np.sqrt((P.sum(1) * (idx - mi) ** 2).sum()))
    sj = float(np.sqrt((P.sum(0) * (idx - mj) ** 2).sum()))
    gl = feats["glcm"].reshape(len(PROPS), len(DISTS), len(ANGLES))
    pv = {p: float(gl[n, 0, 0]) for n, p in enumerate(PROPS)}
    wf = wb.create_sheet("Rumus Excel d1_a0")
    put_row(wf, 1, ["Properti", "Rumus Excel (hidup)", "Nilai program", "Rumus matematika"], True)
    tbl = [
        ("Contrast", f"=SUMPRODUCT({rg}*({I_}-{J_})^2)", pv["contrast"], "Σ P(i,j)·(i−j)²"),
        ("Dissimilarity", f"=SUMPRODUCT({rg}*ABS({I_}-{J_}))", pv["dissimilarity"], "Σ P(i,j)·|i−j|"),
        ("Homogeneity", f"=SUMPRODUCT({rg}/(1+({I_}-{J_})^2))", pv["homogeneity"], "Σ P(i,j) / (1+(i−j)²)"),
        ("ASM", f"=SUMPRODUCT({rg}^2)", pv["ASM"], "Σ P(i,j)²"),
        ("Energy", "=SQRT(B5)", pv["energy"], "√ASM"),
        ("μ_i", f"=SUMPRODUCT({rg}*{I_})", mi, "Σ i·P(i,j)"),
        ("μ_j", f"=SUMPRODUCT({rg}*{J_})", mj, "Σ j·P(i,j)"),
        ("σ_i", f"=SQRT(SUMPRODUCT({rg}*({I_}-B7)^2))", si, "√[ Σ (i−μ_i)²·P(i,j) ]"),
        ("σ_j", f"=SQRT(SUMPRODUCT({rg}*({J_}-B8)^2))", sj, "√[ Σ (j−μ_j)²·P(i,j) ]"),
        ("Correlation", f"=SUMPRODUCT({rg}*({I_}-B7)*({J_}-B8))/(B9*B10)", pv["correlation"],
         "Σ P(i,j)·(i−μ_i)(j−μ_j) / (σ_i·σ_j)"),
    ]
    for n, (nm, f, v, tx) in enumerate(tbl):
        wf.cell(2 + n, 1, nm)
        wf.cell(2 + n, 2, f)
        wf.cell(2 + n, 3, v)
        wf.cell(2 + n, 4, tx)
    for col, wd in zip("ABCD", (18, 24, 18, 45)):
        wf.column_dimensions[col].width = wd
    wr = wb.create_sheet("Frekuensi d1_a0")
    put_matrix(wr, raw[:, :, 0, 0], heat=("FFFFFF", "C00000"))
    tr_ = last + 2
    wr.cell(tr_, 1, "Total ΣC")
    wr.cell(tr_, 2, f"=SUM(B2:{L(last)}{last})")
    wr.cell(tr_ + 2, 1, "Contoh P(0,0)")
    wr.cell(tr_ + 2, 2, f"=B2/B{tr_}")
    wr.cell(tr_ + 2, 3, float(g[0, 0, 0, 0]))
    wr.cell(tr_ + 3, 1, "(kolom B = rumus Excel C(0,0)/ΣC; kolom C = nilai program)")
    put_explain(wb, "Tahap 7 - Matriks GLCM (Gray Level Co-occurrence Matrix)", [
        ("Tujuan tahap", "Mencatat seberapa sering pasangan piksel dengan level keabuan (i, j) berada bersebelahan pada jarak d dan arah θ. Dari sinilah tekstur diukur."),
        ("Frekuensi", "C(i,j) = jumlah posisi (x,y) dengan q(x,y)=i dan q(x+dx, y+dy)=j"),
        ("Offset arah", "θ=0°: (dx,dy)=(d,0);  θ=45°: (d,−d);  θ=90°: (0,−d);  θ=135°: (−d,−d)   (dy negatif = ke atas)"),
        ("Simetris", "C_sym = C + Cᵀ, agar pasangan (i,j) dan (j,i) dihitung sama."),
        ("Normalisasi", "P(i,j) = C_sym(i,j) / Σ C_sym(i,j)  sehingga Σ P = 1 (dipakai pada semua sheet d*_a*)."),
        ("Jumlah matriks", f"{len(DISTS)} jarak × {len(ANGLES)} sudut = {len(DISTS) * len(ANGLES)} matriks {LEVELS}×{LEVELS}; satu sheet untuk tiap kombinasi (d{{jarak}}_a{{sudut}})."),
        ("Sheet 'Frekuensi d1_a0'", "Matriks frekuensi mentah C_sym untuk d=1, 0° beserta contoh pembagian ke P."),
        ("Sheet 'Rumus Excel d1_a0'", "Menghitung 6 properti tekstur langsung dari matriks d1_a0 dengan rumus Excel hidup, lalu dibandingkan dengan nilai program. Ini bukti bahwa nilai fitur berasal dari rumus tersebut."),
    ])
    save(wb, "07_glcm_matriks.xlsx")

    # ---------- 08 fitur GLCM
    NF, nD, nA = len(GLCM_NAMES), len(DISTS), len(ANGLES)
    wb, ws = new_wb("Fitur GLCM")
    put_row(ws, 1, ["Nama fitur", "Properti", "Jarak d", "Sudut (°)", "Nilai"], True)
    for pi, p in enumerate(PROPS):
        for di, d in enumerate(DISTS):
            for ai, a in enumerate(ANG_NAMES):
                put_row(ws, 2 + pi * nD * nA + di * nA + ai,
                        [f"{p}_d{d}_a{a}", p, d, int(a), float(gl[pi, di, ai])])
    wsum = wb.create_sheet("Rata-rata per Properti")
    put_row(wsum, 1, ["Properti", "Rata-rata (rumus Excel)"], True)
    for n, p in enumerate(PROPS):
        wsum.cell(2 + n, 1, p)
        wsum.cell(2 + n, 2, f"=AVERAGEIF('Fitur GLCM'!$B$2:$B${NF + 1},A{2 + n},'Fitur GLCM'!$E$2:$E${NF + 1})")
    put_explain(wb, f"Tahap 8 - Fitur GLCM (vektor {NF} nilai)", [
        ("Tujuan tahap", "Meringkas setiap matriks GLCM menjadi beberapa angka (fitur) yang dipakai KNN."),
        ("Jumlah fitur", f"{len(PROPS)} properti × {len(DISTS)} jarak × {len(ANGLES)} sudut = {NF} fitur."),
        ("Contrast", "Σ P(i,j)·(i−j)²  : ukuran variasi intensitas lokal. Besar bila tekstur kasar/kontras tinggi."),
        ("Dissimilarity", "Σ P(i,j)·|i−j|  : mirip contrast tetapi bobot linear."),
        ("Homogeneity", "Σ P(i,j) / (1+(i−j)²)  : besar bila piksel bertetangga mirip (tekstur halus)."),
        ("ASM", "Σ P(i,j)²  : keseragaman/keteraturan pola."),
        ("Energy", "√ASM"),
        ("Correlation", "Σ P(i,j)·(i−μ_i)(j−μ_j) / (σ_i·σ_j)  : keterkaitan linear intensitas piksel bertetangga (−1..1)."),
        ("Cara nilai didapat", "Tiap rumus dihitung dari matriks P pada sheet d*_a* di file 07_glcm_matriks.xlsx (skimage.feature.graycoprops). Rumus Excel hidup untuk d=1, 0° ada di file tersebut."),
        ("Standardisasi", "Sebelum masuk KNN, tiap fitur distandarkan: z = (x − μ_latih)/σ_latih, supaya fitur berskala besar tidak mendominasi jarak."),
    ])
    save(wb, "08_fitur_glcm.xlsx")

    # ---------- 09 KNN
    cls = bundle["classes"]
    wb, wsum = new_wb("Ringkasan")
    put_row(wsum, 1, ["Metode", "Prediksi", "Keyakinan"] + [f"P({c})" for c in cls], True)
    for n, (nm, pr_) in enumerate(A["probs"].items()):
        put_row(wsum, 2 + n, [nm, cls[int(np.argmax(pr_))], float(pr_.max())] + [float(v) for v in pr_])
    wsum.column_dimensions["A"].width = 34
    for nm, (fk, pipe) in bundle["models"].items():
        knn = pipe.named_steps["knn"]
        zt = pipe[:-1].transform(feats[fk].reshape(1, -1))
        dist, nid = knn.kneighbors(zt)
        labs = bundle["y_tr"][nid[0]]
        kk = len(labs)
        wk = wb.create_sheet("KNN " + nm.replace(" + KNN", "").replace(" + ", "+"))
        put_row(wk, 1, ["Peringkat", "Indeks data latih", "Jarak Euclidean", "Kelas tetangga"], True)
        for n in range(kk):
            put_row(wk, 2 + n, [n + 1, int(nid[0, n]), float(dist[0, n]), cls[int(labs[n])]])
        put_row(wk, 1, ["Kelas", "Jumlah suara (rumus Excel)", "Probabilitas = suara/K (rumus Excel)"], True, c0=6)
        for n, c in enumerate(cls):
            wk.cell(2 + n, 6, c)
            wk.cell(2 + n, 7, f"=COUNTIF($D$2:$D${kk + 1},F{2 + n})")
            wk.cell(2 + n, 8, f"=G{2 + n}/{kk}")
        wk.cell(3 + len(cls), 6, "Prediksi (suara terbanyak)")
        wk.cell(3 + len(cls), 7, f"=INDEX(F2:F{1 + len(cls)},MATCH(MAX(G2:G{1 + len(cls)}),G2:G{1 + len(cls)},0))")
        wk.column_dimensions["F"].width = 28
        wk.column_dimensions["G"].width = 28
        wk.column_dimensions["H"].width = 36
    try:
        sc_g = bundle["models"][METHOD][1].named_steps["sc"]
        knn_g = bundle["models"][METHOD][1].named_steps["knn"]
        zt = sc_g.transform(feats["glcm"].reshape(1, -1))
        dist, nid = knn_g.kneighbors(zt, n_neighbors=1)
        zn = knn_g._fit_X[nid[0, 0]]
        wj = wb.create_sheet("Hitung Jarak GLCM")
        put_row(wj, 1, ["Fitur", "Gambar uji (terstandar)", "Tetangga terdekat (terstandar)", "(selisih)² rumus Excel"], True)
        for n, nm in enumerate(GLCM_NAMES):
            put_row(wj, 2 + n, [nm, float(zt[0, n]), float(zn[n])])
            wj.cell(2 + n, 4, f"=(B{2 + n}-C{2 + n})^2")
        e = 2 + len(GLCM_NAMES)
        wj.cell(e + 1, 1, "Jarak (rumus Excel)")
        wj.cell(e + 1, 2, f"=SQRT(SUM(D2:D{e - 1}))")
        wj.cell(e + 2, 1, "Jarak (program)")
        wj.cell(e + 2, 2, float(dist[0, 0]))
        wj.column_dimensions["A"].width = 26
    except Exception:
        pass
    put_explain(wb, "Tahap 9 - Klasifikasi K-Nearest Neighbor (KNN)", [
        ("Tujuan tahap", "Menentukan kelas gambar uji berdasarkan kemiripannya dengan data latih."),
        ("Langkah 1", "Fitur GLCM gambar uji distandarkan dengan μ dan σ dari data latih, seperti pada data latih."),
        ("Langkah 2: jarak", "d(a,b) = √[ Σ_i (a_i − b_i)² ]  (jarak Euclidean) ke seluruh data latih."),
        ("Langkah 3: tetangga", f"Ambil K = {bundle['models'][METHOD][1].named_steps['knn'].n_neighbors} data latih dengan jarak terkecil (sheet KNN ...)."),
        ("Langkah 4: voting", "Probabilitas kelas c = (jumlah tetangga berkelas c) / K. Kelas dengan suara terbanyak menjadi prediksi."),
        ("Sheet 'Hitung Jarak GLCM'", f"Menghitung jarak ke tetangga terdekat dari {len(GLCM_NAMES)} fitur GLCM dengan rumus Excel hidup, lalu dibandingkan dengan nilai program."),
    ])
    save(wb, "09_knn_prediksi.xlsx")
    return files


# -------------------------------------------------------------------------- GUI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Klasifikasi Motif Batik - GLCM + KNN")
        self.geometry("1320x820")
        self.bundle, self.cur, self.history, self.result = None, None, [], None
        self.last_dir = None
        self.logq = queue.Queue()

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.t1, self.t2, self.t3 = ttk.Frame(self.nb), ttk.Frame(self.nb), ttk.Frame(self.nb)
        self.nb.add(self.t1, text="1. Latih Model")
        self.nb.add(self.t2, text="2. Prediksi & Tahapan Proses")
        self.nb.add(self.t3, text="3. Akurasi & Confusion Matrix")
        self.build_train_tab()
        self.build_predict_tab()
        self.fig_eval, self.cv_eval = self.make_canvas(self.t3, (13, 8))

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=6)
        ttk.Button(bar, text="Simpan Hasil ke Excel (.xlsx)", command=self.export_excel).pack(side="right")
        self.status = ttk.Label(bar, text="Siap.")
        self.status.pack(side="left")
        self.load_model()

    def make_canvas(self, parent, size):
        fig = Figure(figsize=size, constrained_layout=True)
        cv = FigureCanvasTkAgg(fig, master=parent)
        NavigationToolbar2Tk(cv, parent)
        cv.get_tk_widget().pack(fill="both", expand=True)
        return fig, cv

    # ---- tab 1
    def build_train_tab(self):
        f = self.t1
        self.var_folder = tk.StringVar()
        self.var_k, self.var_ts = tk.IntVar(value=5), tk.DoubleVar(value=0.2)
        ttk.Label(f, text="Folder dataset (isi: subfolder per kelas, mis. pucuk_rebung/ dan tabir/):").grid(
            row=0, column=0, columnspan=3, sticky="w", padx=10, pady=(12, 2))
        ttk.Entry(f, textvariable=self.var_folder, width=80).grid(row=1, column=0, padx=10, sticky="we")
        ttk.Button(f, text="Pilih...", command=lambda: self.var_folder.set(
            filedialog.askdirectory() or self.var_folder.get())).grid(row=1, column=1)
        opt = ttk.Frame(f)
        opt.grid(row=2, column=0, sticky="w", padx=10, pady=8)
        ttk.Label(opt, text="Nilai K (KNN):").pack(side="left")
        ttk.Spinbox(opt, from_=1, to=25, width=5, textvariable=self.var_k).pack(side="left", padx=(4, 16))
        ttk.Label(opt, text="Porsi data uji:").pack(side="left")
        ttk.Spinbox(opt, from_=0.1, to=0.5, increment=0.05, width=5, textvariable=self.var_ts).pack(side="left", padx=4)
        self.btn_train = ttk.Button(f, text="Mulai Latih & Evaluasi", command=self.start_train)
        self.btn_train.grid(row=3, column=0, sticky="w", padx=10)
        self.pb = ttk.Progressbar(f, mode="indeterminate")
        self.pb.grid(row=4, column=0, sticky="we", padx=10, pady=8)
        self.log = tk.Text(f, height=20, state="disabled")
        self.log.grid(row=5, column=0, columnspan=3, sticky="nsew", padx=10, pady=4)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(5, weight=1)

    def start_train(self):
        folder = self.var_folder.get()
        if not os.path.isdir(folder):
            return messagebox.showwarning("Dataset", "Pilih folder dataset terlebih dahulu.")
        self.btn_train.config(state="disabled")
        self.pb.start(12)
        self.result = None
        k, ts = self.var_k.get(), self.var_ts.get()

        def work():
            try:
                self.result = ("ok", train_bundle(folder, k, ts, self.logq.put))
            except Exception as e:
                self.result = ("err", str(e))

        threading.Thread(target=work, daemon=True).start()
        self.after(300, self.poll)

    def poll(self):
        while not self.logq.empty():
            self.write_log(self.logq.get())
        if self.result is None:
            return self.after(300, self.poll)
        self.pb.stop()
        self.btn_train.config(state="normal")
        kind, val = self.result
        if kind == "err":
            return messagebox.showerror("Gagal", val)
        self.bundle = val
        joblib.dump(val, MODEL_FILE)
        self.write_log(f"Model disimpan: {MODEL_FILE}")
        draw_eval(self.fig_eval, val)
        self.cv_eval.draw_idle()
        self.nb.select(self.t3)
        self.status.config(text="Model siap. Lanjut ke tab 'Prediksi'.")

    def write_log(self, s):
        self.log.config(state="normal")
        self.log.insert("end", s + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    # ---- tab 2
    def build_predict_tab(self):
        top = ttk.Frame(self.t2)
        top.pack(fill="x", padx=8, pady=6)
        ttk.Button(top, text="Upload Gambar & Analisis", command=self.pick_image).pack(side="left")
        ttk.Button(top, text="Buka Folder Excel Tahapan", command=self.open_dir).pack(side="right")
        self.lbl = ttk.Label(top, text="", font=("Segoe UI", 13, "bold"))
        self.lbl.pack(side="left", padx=16)
        self.tree = ttk.Treeview(self.t2, columns=("m", "p", "c"), show="headings", height=2)
        for c, t, w in (("m", "Metode", 220), ("p", "Prediksi", 160), ("c", "Keyakinan", 100)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w)
        self.tree.pack(fill="x", padx=8)
        self.fig_steps, self.cv_steps = self.make_canvas(self.t2, (13, 7))

    def pick_image(self):
        if not self.bundle:
            return messagebox.showinfo("Model", "Latih model dulu (tab 1) atau pastikan model_batik.joblib ada.")
        path = filedialog.askopenfilename(filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path:
            return
        try:
            self.cur = analyze(self.bundle, path)
        except Exception as e:
            return messagebox.showerror("Gagal analisis", str(e))
        cls = self.bundle["classes"]
        rec = {"Waktu": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "File": os.path.basename(path)}
        for n, p in self.cur["probs"].items():
            rec[f"Prediksi {n}"] = cls[int(np.argmax(p))]
            rec[f"Keyakinan {n}"] = round(float(p.max()), 4)
        rec["_glcm"] = dict(zip(GLCM_NAMES, self.cur["feats"]["glcm"]))
        self.history.append(rec)
        self.render()
        self.status.config(text="Menyimpan Excel tiap tahapan...")
        self.update_idletasks()
        try:
            stem = re.sub(r"[^\w\-]+", "_", os.path.splitext(os.path.basename(path))[0])
            self.last_dir = os.path.join(BASE, "hasil_excel", f"{stem}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
            files = export_steps(self.bundle, self.cur, self.last_dir)
            self.status.config(text=f"{len(files)} file Excel tahapan tersimpan di: {self.last_dir}")
        except Exception as e:
            self.status.config(text="Excel tahapan gagal disimpan.")
            messagebox.showwarning("Excel tahapan", f"Analisis selesai, tetapi Excel tahapan gagal disimpan:\n{e}")

    def open_dir(self):
        if self.last_dir and os.path.isdir(self.last_dir):
            os.startfile(self.last_dir)
        else:
            messagebox.showinfo("Folder", "Belum ada hasil. Upload dan analisis gambar dulu.")

    def render(self):
        if not (self.bundle and self.cur):
            return
        cls, m = self.bundle["classes"], METHOD
        p = self.cur["probs"][m]
        self.lbl.config(text=f"Hasil: {cls[int(np.argmax(p))]} ({p.max():.1%})")
        self.tree.delete(*self.tree.get_children())
        for n, pr in self.cur["probs"].items():
            self.tree.insert("", "end", values=(n, cls[int(np.argmax(pr))], f"{pr.max():.1%}"))
        draw_steps(self.fig_steps, self.bundle, self.cur, m)
        self.cv_steps.draw_idle()
        self.nb.select(self.t2)

    # ---- model & excel
    def load_model(self):
        if os.path.exists(MODEL_FILE):
            try:
                b = joblib.load(MODEL_FILE)
                if b.get("glcm_dim") != len(GLCM_NAMES) or list(b.get("models", {})) != [METHOD]:
                    self.status.config(
                        text="Model lama tidak cocok (bukan model GLCM saja). Latih ulang model.")
                    return
                self.bundle = b
                draw_eval(self.fig_eval, self.bundle)
                self.cv_eval.draw_idle()
                self.status.config(text="Model sebelumnya dimuat.")
            except Exception:
                self.bundle = None

    def export_excel(self):
        if not self.bundle:
            return messagebox.showinfo("Excel", "Belum ada model/hasil untuk disimpan.")
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")],
                                            initialfile="hasil_klasifikasi_batik.xlsx")
        if not path:
            return
        from openpyxl.drawing.image import Image as XLImage
        b, cls = self.bundle, self.bundle["classes"]
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as w:
                pd.DataFrame([{"Metode": n, "Akurasi uji": r["acc"], "Akurasi CV": r["cv"],
                               "Precision (macro)": r["precision"], "Recall (macro)": r["recall"],
                               "F1 (macro)": r["f1"]} for n, r in b["res"].items()]
                             ).to_excel(w, sheet_name="Akurasi", index=False)
                row = 0
                for n, r in b["res"].items():
                    df = pd.DataFrame(r["cm"], index=[f"Aktual: {c}" for c in cls],
                                      columns=[f"Prediksi: {c}" for c in cls])
                    df.to_excel(w, sheet_name="Confusion Matrix", startrow=row + 1)
                    w.sheets["Confusion Matrix"].cell(row=row + 1, column=1, value=n)
                    row += len(cls) + 3
                if self.history:
                    pd.DataFrame([{k: v for k, v in h.items() if k != "_glcm"} for h in self.history]
                                 ).to_excel(w, sheet_name="Riwayat Prediksi", index=False)
                    pd.DataFrame([{"File": h["File"], **h["_glcm"]} for h in self.history]
                                 ).to_excel(w, sheet_name="Fitur GLCM", index=False)
                ws, keep = w.book.create_sheet("Grafik"), []
                figs = [(self.fig_eval, "A1")] + ([(self.fig_steps, "A45")] if self.cur else [])
                for fig, anchor in figs:
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=90)
                    buf.seek(0)
                    keep.append(buf)
                    ws.add_image(XLImage(buf), anchor)
            messagebox.showinfo("Excel", f"Tersimpan:\n{path}")
        except PermissionError:
            messagebox.showerror("Excel", "File sedang dibuka di aplikasi lain. Tutup dulu lalu coba lagi.")
        except Exception as e:
            messagebox.showerror("Excel", str(e))


if __name__ == "__main__":
    App().mainloop()
