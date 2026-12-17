import argparse
import csv
import json
import os
import re
import cv2
import numpy as np

FOLDER_OUTPUT = "hasil_crop_Ya"
FOLDER_CEK = "cek_kotak_merah"
NAMA_CSV = "kemunculan_Ya.csv"
NO_PUSTAHA = 1
CROP_W = 160
CROP_H = 95


def proses_abu(img_gray):
    return cv2.GaussianBlur(img_gray, (3, 3), 0)


def is_clean_template(img_bgr):
    """Tolak sampel yang terkena garis merah margin atas (seperti 3_baris1_kolom6.png)."""
    b, g, r = cv2.split(img_bgr)
    red_mask = (r.astype(int) - g.astype(int) > 55) & (r.astype(int) - b.astype(int) > 55)
    return float(np.mean(red_mask)) < 0.03


def load_templates(template_dir=FOLDER_OUTPUT, max_page=10):
    """Muat sampel valid bersih dari hasil_crop_Ya (halaman <= max_page) sebagai multi-template."""
    templates = []
    if not os.path.isdir(template_dir):
        raise FileNotFoundError(f"Folder template '{template_dir}' tidak ditemukan.")

    files = sorted(os.listdir(template_dir))
    for f in files:
        m = re.match(r"^(\d+)_baris\d+_kolom\d+\.png$", f, re.IGNORECASE)
        if not m:
            continue
        hal = int(m.group(1))
        if max_page is not None and hal > max_page:
            continue
        path = os.path.join(template_dir, f)
        img_bgr = cv2.imread(path)
        if img_bgr is None or not is_clean_template(img_bgr):
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        # Trim pinggir sedikit agar fokus ke bentuk inti aksara 'Ya' dan tidak terganggu huruf tetangga
        th, tw = img_gray.shape
        margin_y = min(10, th // 8)
        margin_x = min(14, tw // 8)
        core = img_gray[margin_y:th - margin_y, margin_x:tw - margin_x]
        templates.append((f, core))

    if not templates:
        raise RuntimeError("Tidak ada template bersih ditemukan di hasil_crop_Ya!")
    return templates


def build_scaled_templates(raw_templates, scales=(0.92, 1.0, 1.08), work_scale=0.5):
    variasi = []
    # Ambil maksimal 12 template paling merata agar cepat namun tetap mencakup variasi bentuk
    if len(raw_templates) > 12:
        idxs = np.linspace(0, len(raw_templates) - 1, 12, dtype=int)
        raw_templates = [raw_templates[i] for i in idxs]
    for name, core in raw_templates:
        ch, cw = core.shape
        for s in scales:
            eff_s = s * work_scale
            nw, nh = max(14, int(round(cw * eff_s))), max(10, int(round(ch * eff_s)))
            resized = proses_abu(cv2.resize(core, (nw, nh), interpolation=cv2.INTER_AREA))
            variasi.append((name, s, resized, nw, nh))
    return variasi


def nms_centers(candidates, min_dist_x=75, min_dist_y=55):
    """Non-maximum suppression berbasis jarak pusat kandidat."""
    if not candidates:
        return []
    candidates = sorted(candidates, key=lambda c: c["score"], reverse=True)
    kept = []
    for c in candidates:
        cx, cy = c["cx"], c["cy"]
        overlap = False
        for k in kept:
            if abs(cx - k["cx"]) < min_dist_x and abs(cy - k["cy"]) < min_dist_y:
                overlap = True
                break
        if not overlap:
            kept.append(c)
    return kept


def detect_text_lines(img_gray):
    """Deteksi posisi Y pusat tiap baris teks pada halaman laklak."""
    h, w = img_gray.shape
    # Area naskah utama (hindari tepi ekstrim)
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    # Tinta hitam jauh lebih gelap dari latar kulit kayu
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 61, 25
    )
    # Hapus noise kecil dan tepi 4%
    margin_x = int(w * 0.04)
    margin_y = int(h * 0.03)
    mask = np.zeros_like(thresh)
    mask[margin_y:h - margin_y, margin_x:w - margin_x] = thresh[margin_y:h - margin_y, margin_x:w - margin_x]

    proj = np.sum(mask > 0, axis=1).astype(float)
    # Haluskan proyeksi horizontal
    kernel_size = 41
    kernel = np.ones(kernel_size) / kernel_size
    smooth = np.convolve(proj, kernel, mode="same")

    # Cari puncak lokal yang signifikan
    peak_thresh = max(35.0, float(np.max(smooth)) * 0.22)
    peaks = []
    min_gap = 95
    i = margin_y
    while i < h - margin_y:
        if smooth[i] >= peak_thresh:
            # Cari puncak di jendela lokal
            j = i
            best_idx = i
            while j < h - margin_y and smooth[j] >= peak_thresh * 0.55:
                if smooth[j] > smooth[best_idx]:
                    best_idx = j
                j += 1
            if not peaks or (best_idx - peaks[-1]) >= min_gap:
                peaks.append(best_idx)
            elif smooth[best_idx] > smooth[peaks[-1]]:
                peaks[-1] = best_idx
            i = j
        else:
            i += 1
    return peaks, mask


def estimate_baris_kolom(cx, cy, line_ys, ink_mask):
    """Estimasi nomor baris (1-based) dan urutan karakter/kolom (1-based) dari kiri."""
    h, w = ink_mask.shape
    if line_ys:
        dists = [abs(cy - ly) for ly in line_ys]
        baris_idx = int(np.argmin(dists))
        baris = baris_idx + 1
        line_y = line_ys[baris_idx]
    else:
        baris = max(1, int(round(cy / 160.0)) + 1)
        line_y = cy

    # Ambil strip baris untuk menghitung urutan karakter ke kiri
    y1 = max(0, line_y - 55)
    y2 = min(h, line_y + 55)
    strip = ink_mask[y1:y2, :]
    col_proj = np.sum(strip > 0, axis=0)
    # Gabungkan celah sempit (<18px) dalam satu aksara
    has_ink = (col_proj > 3).astype(np.uint8)
    kernel = np.ones((1, 20), np.uint8)
    closed = cv2.morphologyEx(has_ink.reshape(1, -1), cv2.MORPH_CLOSE, kernel).flatten()

    # Temukan segmen aksara
    segments = []
    in_seg = False
    start = 0
    for x in range(len(closed)):
        if closed[x] and not in_seg:
            in_seg = True
            start = x
        elif not closed[x] and in_seg:
            in_seg = False
            if x - start >= 28:
                segments.append((start, x))
    if in_seg and len(closed) - start >= 28:
        segments.append((start, len(closed)))

    # Hitung berapa segmen yang pusatnya di sebelah kiri cx
    kolom = 1
    for s_start, s_end in segments:
        s_mid = (s_start + s_end) / 2.0
        if s_mid < cx - 45:
            kolom += 1
    return baris, kolom


def scan_pages(start_page, end_page, thresh, out_dir, max_per_page=25):
    os.makedirs(out_dir, exist_ok=True)
    work_scale = 0.5
    raw_templates = load_templates(FOLDER_OUTPUT, max_page=10)
    variasi = build_scaled_templates(raw_templates, scales=(0.92, 1.0, 1.08), work_scale=work_scale)
    print(f"Memuat {min(len(raw_templates), 12)} template bersih ({len(variasi)} variasi skala @ {work_scale}x) dari '{FOLDER_OUTPUT}'.", flush=True)

    all_candidates = []
    next_id = 1

    for hal in range(start_page, end_page + 1):
        fname = f"page_{hal:04d}.jpg"
        if not os.path.exists(fname):
            print(f"[SKIP] {fname} tidak ditemukan.", flush=True)
            continue

        img_bgr = cv2.imread(fname)
        if img_bgr is None:
            print(f"[SKIP] Gagal membaca {fname}.", flush=True)
            continue

        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        ih, iw = img_gray.shape
        small_gray = cv2.resize(img_gray, (int(iw * work_scale), int(ih * work_scale)), interpolation=cv2.INTER_AREA)
        img_proc = proses_abu(small_gray)

        line_ys, ink_mask = detect_text_lines(img_gray)

        raw_hits = []
        skor_max = 0.0
        for tname, scale, t_proc, tw, th in variasi:
            res = cv2.matchTemplate(img_proc, t_proc, cv2.TM_CCOEFF_NORMED)
            _, mval, _, _ = cv2.minMaxLoc(res)
            if mval > skor_max:
                skor_max = mval
            if mval < thresh:
                continue

            # Ambil puncak lokal saja agar sangat cepat (tidak memproses jutaan piksel bertetangga)
            dil = cv2.dilate(res, np.ones((21, 31), np.uint8))
            peaks_mask = (res >= thresh) & (res == dil)
            ys, xs = np.where(peaks_mask)
            for y, x in zip(ys, xs):
                cx = int(round((x + tw / 2.0) / work_scale))
                cy = int(round((y + th / 2.0) / work_scale))
                # Filter kontras minimal agar tidak mengambil latar kosong
                py1, py2 = max(0, cy - 40), min(ih, cy + 40)
                px1, px2 = max(0, cx - 70), min(iw, cx + 70)
                patch = img_gray[py1:py2, px1:px2]
                if patch.size == 0:
                    continue
                if np.min(patch) < 120 and (float(np.mean(patch)) - float(np.min(patch))) > 28.0:
                    raw_hits.append({
                        "page": hal,
                        "cx": cx,
                        "cy": cy,
                        "score": float(res[y, x]),
                        "template": tname,
                        "scale": scale,
                    })

        kept = nms_centers(raw_hits, min_dist_x=80, min_dist_y=55)
        kept = kept[:max_per_page]
        # Urutkan dari atas ke bawah, kiri ke kanan
        kept.sort(key=lambda c: (c["cy"] // 90, c["cx"]))

        for c in kept:
            baris, kolom = estimate_baris_kolom(c["cx"], c["cy"], line_ys, ink_mask)
            c["id"] = next_id
            c["est_baris"] = baris
            c["est_kolom"] = kolom
            c["crop_x1"] = max(0, min(iw - CROP_W, c["cx"] - CROP_W // 2))
            c["crop_y1"] = max(0, min(ih - CROP_H, c["cy"] - CROP_H // 2))
            c["crop_x2"] = c["crop_x1"] + CROP_W
            c["crop_y2"] = c["crop_y1"] + CROP_H
            all_candidates.append(c)
            next_id += 1

        print(f"page_{hal:04d}.jpg -> garis terdeteksi: {len(line_ys):2d} | skor max: {skor_max:.3f} | kandidat: {len(kept)}", flush=True)

    # Simpan JSON kandidat
    json_path = os.path.join(out_dir, f"kandidat_{start_page}_{end_page}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"start": start_page, "end": end_page, "thresh": thresh, "candidates": all_candidates},
            f,
            indent=2,
        )

    # Buat contact sheet (25 kandidat per gambar, grid 5x5)
    # Tiap sel menampilkan konteks 220x130 dengan kotak tipis pada area crop 160x95
    sheet_paths = create_contact_sheets(all_candidates, out_dir, start_page, end_page, per_sheet=25)
    print(f"Total kandidat: {len(all_candidates)} | JSON: {json_path}")
    for sp in sheet_paths:
        print(f"Sheet: {sp}")


def create_contact_sheets(candidates, out_dir, start_page, end_page, per_sheet=25):
    if not candidates:
        return []
    cols = 5
    ctx_w, ctx_h = 220, 130
    header_h = 28
    pad = 8
    cell_w = ctx_w + pad * 2
    cell_h = ctx_h + header_h + pad * 2

    page_cache = {}
    sheet_paths = []

    for s_idx in range(0, len(candidates), per_sheet):
        chunk = candidates[s_idx:s_idx + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        canvas = np.full((rows * cell_h, cols * cell_w, 3), 240, dtype=np.uint8)

        for idx, c in enumerate(chunk):
            hal = c["page"]
            if hal not in page_cache:
                page_cache[hal] = cv2.imread(f"page_{hal:04d}.jpg")
            img = page_cache[hal]
            ih, iw = img.shape[:2]

            cx, cy = c["cx"], c["cy"]
            x1 = max(0, min(iw - ctx_w, cx - ctx_w // 2))
            y1 = max(0, min(ih - ctx_h, cy - ctx_h // 2))
            patch = img[y1:y1 + ctx_h, x1:x1 + ctx_w].copy()

            # Gambar kotak tipis biru-cyan untuk batas crop 160x95
            rx1 = c["crop_x1"] - x1
            ry1 = c["crop_y1"] - y1
            rx2 = c["crop_x2"] - x1
            ry2 = c["crop_y2"] - y1
            cv2.rectangle(patch, (rx1, ry1), (rx2, ry2), (255, 220, 0), 1)

            r = idx // cols
            col = idx % cols
            ox = col * cell_w + pad
            oy = r * cell_h + pad

            # Header teks
            label = f"#{c['id']} P{hal} s={c['score']:.2f} B{c['est_baris']}:K{c['est_kolom']}"
            cv2.putText(
                canvas, label, (ox + 2, oy + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA
            )
            canvas[oy + header_h:oy + header_h + ctx_h, ox:ox + ctx_w] = patch

        sheet_num = (s_idx // per_sheet) + 1
        sp = os.path.join(out_dir, f"sheet_{start_page}_{end_page}_part{sheet_num}.png")
        cv2.imwrite(sp, canvas)
        sheet_paths.append(sp)

    return sheet_paths


def make_linecheck_images(json_path, valid_ids, out_dir):
    """Buat gambar halaman diperkecil (lebar 1200px) hanya untuk verifikasi nomor baris & kolom kandidat valid."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    by_id = {c["id"]: c for c in data["candidates"]}
    by_page = {}
    for vid in valid_ids:
        c = by_id[vid]
        by_page.setdefault(c["page"], []).append(c)

    out_paths = []
    for hal, items in sorted(by_page.items()):
        img = cv2.imread(f"page_{hal:04d}.jpg")
        ih, iw = img.shape[:2]
        for c in items:
            cv2.rectangle(img, (c["crop_x1"], c["crop_y1"]), (c["crop_x2"], c["crop_y2"]), (0, 0, 255), 5)
            cv2.putText(
                img, f"#{c['id']} B{c['est_baris']}:K{c['est_kolom']}",
                (c["crop_x1"], max(45, c["crop_y1"] - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA
            )
        scale = 1200.0 / iw
        small = cv2.resize(img, (1200, int(ih * scale)), interpolation=cv2.INTER_AREA)
        out_p = os.path.join(out_dir, f"linecheck_p{hal}.jpg")
        cv2.imwrite(out_p, small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        out_paths.append(out_p)
        print(f"Linecheck: {out_p}")
    return out_paths


def apply_decisions(json_path, decisions_path):
    """Simpan hasil valid ke hasil_crop_Ya + CSV, dan kotak merah ke cek_kotak_merah."""
    os.makedirs(FOLDER_OUTPUT, exist_ok=True)
    os.makedirs(FOLDER_CEK, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        cand_data = json.load(f)
    with open(decisions_path, "r", encoding="utf-8") as f:
        dec = json.load(f)

    by_id = {c["id"]: c for c in cand_data["candidates"]}
    valid_list = dec.get("valid", [])

    # Baca entri CSV yang sudah ada agar tidak duplikat
    existing_files = set()
    csv_exists = os.path.exists(NAMA_CSV)
    if csv_exists:
        with open(NAMA_CSV, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row:
                    existing_files.add(row[0].strip())

    # Kelompokkan per halaman
    pages_valid = {}
    for item in valid_list:
        c = by_id[item["id"]]
        hal = c["page"]
        baris = int(item.get("baris", c["est_baris"]))
        kolom = int(item.get("kolom", c["est_kolom"]))
        pages_valid.setdefault(hal, []).append((c, baris, kolom))

    new_csv_rows = []
    saved_valid = 0

    for hal in range(cand_data["start"], cand_data["end"] + 1):
        v_items = pages_valid.get(hal, [])
        if not v_items:
            continue

        img = cv2.imread(f"page_{hal:04d}.jpg")
        img_cek = img.copy()

        # Simpan valid
        v_items.sort(key=lambda x: (x[1], x[2]))
        for c, baris, kolom in v_items:
            x1, y1, x2, y2 = c["crop_x1"], c["crop_y1"], c["crop_x2"], c["crop_y2"]
            crop = img[y1:y2, x1:x2]
            nama_crop = f"{hal}_baris{baris}_kolom{kolom}.png"
            cv2.imwrite(os.path.join(FOLDER_OUTPUT, nama_crop), crop)
            saved_valid += 1

            cv2.rectangle(img_cek, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                img_cek, f"B{baris}:K{kolom}", (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA
            )

            if nama_crop not in existing_files:
                new_csv_rows.append([nama_crop, NO_PUSTAHA, hal, baris, kolom, "Ya"])
                existing_files.add(nama_crop)

        cv2.imwrite(os.path.join(FOLDER_CEK, f"cek_hal_{hal}.jpg"), img_cek)

    # Append ke CSV
    new_csv_rows.sort(key=lambda r: (r[2], r[3], r[4]))
    mode = "a" if csv_exists else "w"
    with open(NAMA_CSV, mode=mode, encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not csv_exists:
            writer.writerow(["file_gambar", "pustaha", "halaman", "baris", "urutan_karakter", "nama_aksara"])
        writer.writerows(new_csv_rows)

    print(f"SELESAI APPLY hal {cand_data['start']}-{cand_data['end']}: valid={saved_valid} (baru ke CSV={len(new_csv_rows)})")


def main():
    parser = argparse.ArgumentParser(description="Multi-template scanner & visual verifier untuk aksara Batak 'Ya'.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Scan rentang halaman dan buat contact sheet kandidat.")
    p_scan.add_argument("--start", type=int, required=True)
    p_scan.add_argument("--end", type=int, required=True)
    p_scan.add_argument("--thresh", type=float, default=0.50)
    p_scan.add_argument("--out-dir", type=str, default="_kandidat_ya")
    p_scan.add_argument("--max-per-page", type=int, default=25)

    p_lc = sub.add_parser("linecheck", help="Buat gambar diperkecil untuk cek baris & kolom kandidat valid.")
    p_lc.add_argument("--json", type=str, required=True)
    p_lc.add_argument("--ids", type=str, required=True, help="Daftar ID dipisah koma, misal 1,4,7")
    p_lc.add_argument("--out-dir", type=str, default="_kandidat_ya")

    p_app = sub.add_parser("apply", help="Terapkan keputusan visual (valid & ragu) ke folder dan CSV.")
    p_app.add_argument("--json", type=str, required=True)
    p_app.add_argument("--decisions", type=str, required=True)

    args = parser.parse_args()
    if args.cmd == "scan":
        scan_pages(args.start, args.end, args.thresh, args.out_dir, args.max_per_page)
    elif args.cmd == "linecheck":
        ids = [int(x.strip()) for x in args.ids.split(",") if x.strip()]
        make_linecheck_images(args.json, ids, args.out_dir)
    elif args.cmd == "apply":
        apply_decisions(args.json, args.decisions)


if __name__ == "__main__":
    main()
