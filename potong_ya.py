import cv2
import numpy as np
import os
import re
import csv
import shutil

# ================= KONFIGURASI =================
FOLDER_OUTPUT = "hasil_crop_Ya"
FOLDER_CEK = "cek_kotak_merah"
NAMA_CSV = "kemunculan_Ya.csv"
NO_PUSTAHA = 1
# ===============================================

if os.path.exists(FOLDER_OUTPUT):
    shutil.rmtree(FOLDER_OUTPUT)
if os.path.exists(FOLDER_CEK):
    shutil.rmtree(FOLDER_CEK)

os.makedirs(FOLDER_OUTPUT, exist_ok=True)
os.makedirs(FOLDER_CEK, exist_ok=True)

def proses_abu(img_gray):
    # Pakai blur tipis saja tanpa CLAHE lokal agar pola kontras template kecil & halaman besar tidak berubah!
    return cv2.GaussianBlur(img_gray, (3, 3), 0)

# 1. Baca 7 template laklak asli (abaikan yang background putih)
file_templates = sorted([
    f for f in os.listdir(".")
    if re.match(r"^template_ya.*\.(png|jpg|jpeg)$", f, re.IGNORECASE)
])

raw_templates = []
for tf in file_templates:
    t_img = cv2.imread(tf, 0)
    if t_img is None or np.mean(t_img) > 205:
        continue
    th, tw = t_img.shape
    if th > 16 and tw > 16:
        t_img = t_img[2:th-2, 2:tw-2]
    raw_templates.append((tf, t_img))

if not raw_templates:
    print("ERROR: Template laklak tidak ditemukan!")
    exit()

daftar_halaman = sorted([
    f for f in os.listdir(".")
    if re.match(r"^page_\d+\.(jpg|jpeg|png)$", f, re.IGNORECASE)
])

# 2. AUTO-KALIBRASI SKALA: Cari tahu berapa % rasio ukuran screenshot-mu dibanding file JPG asli
print("Mencari skala ukuran asli huruf di naskah (tunggu ~10 detik)...")
sampel_hal = [daftar_halaman[i] for i in range(1, min(len(daftar_halaman), 30), 3)]
daftar_skala_uji = np.linspace(0.35, 2.20, 25)

skor_per_skala = {s: 0.0 for s in daftar_skala_uji}

for sh in sampel_hal:
    img_g = cv2.imread(sh, 0)
    if img_g is None:
        continue
    img_p = proses_abu(img_g)
    ih, iw = img_p.shape

    for (tf_name, t_raw) in raw_templates[:3]:  # Tes 3 template pertama untuk cari skala
        th, tw = t_raw.shape
        for s in daftar_skala_uji:
            nw, nh = int(tw * s), int(th * s)
            if nw < 12 or nh < 10 or nw >= iw // 4 or nh >= ih // 4:
                continue
            t_res = proses_abu(cv2.resize(t_raw, (nw, nh), interpolation=cv2.INTER_AREA))
            res = cv2.matchTemplate(img_p, t_res, cv2.TM_CCOEFF_NORMED)
            _, mval, _, _ = cv2.minMaxLoc(res)
            if mval > skor_per_skala[s]:
                skor_per_skala[s] = mval

skala_terbaik = max(skor_per_skala, key=skor_per_skala.get)
skor_puncak = skor_per_skala[skala_terbaik]

# Set threshold otomatis menyesuaikan skor puncak yang ditemukan di naskahmu
THRESHOLD = round(max(0.58, min(0.76, skor_puncak - 0.11)), 2)

print(f"-> Ketemu! Skala terbaik = {skala_terbaik:.2f}x (Skor puncak: {skor_puncak:.2f})")
print(f"-> Threshold otomatis diset ke: {THRESHOLD}\n")

# Buat variasi tipis di sekitar skala terbaik saja agar cepat & akurat
variasi_template = []
for (tf_name, t_raw) in raw_templates:
    th, tw = t_raw.shape
    for faktor in [0.92, 1.0, 1.08]:
        s = skala_terbaik * faktor
        nw, nh = max(12, int(tw * s)), max(10, int(th * s))
        t_res = proses_abu(cv2.resize(t_raw, (nw, nh), interpolation=cv2.INTER_AREA))
        variasi_template.append((t_res, nw, nh))

def gabung_kotak(boxes, overlapThresh=0.25):
    if not boxes:
        return []
    b = np.array(boxes, dtype=float)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    scores = b[:, 4]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(scores)
    pick = []

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / np.minimum(area[i], area[idxs[:last]])
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))

    return [[int(boxes[i][0]), int(boxes[i][1]), int(boxes[i][2]), int(boxes[i][3])] for i in pick]

data_csv = []

for idx_hal, filename in enumerate(daftar_halaman, start=1):
    halaman = int(re.findall(r"\d+", filename)[0])
    img_rgb = cv2.imread(filename)
    if img_rgb is None:
        continue

    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
    img_proc = proses_abu(img_gray)
    img_h, img_w = img_gray.shape

    kandidat = []
    skor_max = 0.0

    for (t_proc, tw, th) in variasi_template:
        if tw >= img_w or th >= img_h:
            continue
        res = cv2.matchTemplate(img_proc, t_proc, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        if max_val > skor_max:
            skor_max = max_val

        loc = np.where(res >= THRESHOLD)
        for pt in zip(*loc[::-1]):
            patch = img_gray[pt[1]:pt[1]+th, pt[0]:pt[0]+tw]
            if np.min(patch) < 115 and (np.mean(patch) - np.min(patch)) > 28:
                kandidat.append([pt[0], pt[1], tw, th, float(res[pt[1], pt[0]])])

    boxes = gabung_kotak(kandidat, overlapThresh=0.25)
    print(f"[{idx_hal:3d}/{len(daftar_halaman)}] {filename} -> skor max: {skor_max:.2f} | dapat: {len(boxes)} aksara Ya")

    if not boxes:
        continue

    _, mask_gelap = cv2.threshold(img_proc, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(mask_gelap > 0)
    margin_kiri = int(np.percentile(xs, 5)) if len(xs) > 0 else 0
    margin_atas = int(np.percentile(ys, 3)) if len(ys) > 0 else 0
    margin_bawah = int(np.percentile(ys, 97)) if len(ys) > 0 else img_h

    rata_w = int(np.mean([b[2] for b in boxes]))
    rata_h = int(np.mean([b[3] for b in boxes]))
    tinggi_baris = max(rata_h * 1.4, (margin_bawah - margin_atas) / 11.0)
    toleransi_y = int(rata_h * 0.75)

    boxes.sort(key=lambda b: b[1])
    daftar_baris = []
    for box in boxes:
        masuk = False
        for grup in daftar_baris:
            if abs(box[1] - grup[0][1]) <= toleransi_y:
                grup.append(box)
                masuk = True
                break
        if not masuk:
            daftar_baris.append([box])

    sudah_ada = set()
    img_cek = img_rgb.copy()

    for grup in daftar_baris:
        grup.sort(key=lambda b: b[0])
        for (x, y, bw, bh) in grup:
            no_baris = max(1, min(14, int(round((y - margin_atas) / tinggi_baris)) + 1))
            kolom = max(1, min(22, int(round((x - margin_kiri) / max(rata_w * 1.15, 1))) + 1))

            while (halaman, no_baris, kolom) in sudah_ada:
                kolom += 1
            sudah_ada.add((halaman, no_baris, kolom))

            y1, y2 = max(0, y - 3), min(img_h, y + bh + 3)
            x1, x2 = max(0, x - 3), min(img_w, x + bw + 3)

            nama_crop = f"{halaman}_baris{no_baris}_kolom{kolom}.png"
            cv2.imwrite(os.path.join(FOLDER_OUTPUT, nama_crop), img_rgb[y1:y2, x1:x2])

            cv2.rectangle(img_cek, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img_cek, f"B{no_baris}:K{kolom}", (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            data_csv.append([nama_crop, NO_PUSTAHA, halaman, no_baris, kolom, "Ya"])

    cv2.imwrite(os.path.join(FOLDER_CEK, f"cek_hal_{halaman}.jpg"), img_cek)

data_csv.sort(key=lambda r: (r[2], r[3], r[4]))

with open(NAMA_CSV, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file_gambar", "pustaha", "halaman", "baris", "urutan_karakter", "nama_aksara"])
    writer.writerows(data_csv)

print("=" * 60)
print(f"BERES! Total {len(data_csv)} aksara 'Ya' tersimpan di '{FOLDER_OUTPUT}' & '{NAMA_CSV}'!")
