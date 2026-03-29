#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Hey Pakize — Ses Ön İşleme (Trim + Pad/Crop)                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  İşlem Sırası:                                                              ║
║    1) librosa.load  → ses dosyasını 16 kHz mono olarak oku                  ║
║    2) librosa.effects.trim  → baştaki/sondaki sessizliği kırp               ║
║    3) Padding / Cropping    → tam 1.8 sn (28 800 örnek) yap                ║
║    4) soundfile.write       → 16-bit Mono WAV olarak kaydet                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

Kullanım:
  python ses_sabitle.py <girdi_klasoru> <cikti_klasoru>

  Örnek:
  python ses_sabitle.py Hey_Pakize_Positives Hey_Pakize_Positives_sabit
"""

import os
import sys
import glob

import numpy as np
import librosa
import soundfile as sf

# ── Windows konsolunda Türkçe karakter desteği ──────────────────────────────
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ═══════════════════════════════════════════════════════════════════════════
#  SABİTLER
# ═══════════════════════════════════════════════════════════════════════════

TARGET_SR          = 16_000                         # Örnekleme frekansı (Hz)
TARGET_DURATION    = 1.8                            # Hedef süre (saniye)
TARGET_NUM_SAMPLES = int(TARGET_SR * TARGET_DURATION)  # 28 800 örnek
TRIM_TOP_DB        = 20   # Bu dB eşiğinin altındaki sessizlik kırpılır
                          # (20 dB ≈ fısıltı altı sessizlikleri temizler)


# ═══════════════════════════════════════════════════════════════════════════
#  TEK DOSYA İŞLEME
# ═══════════════════════════════════════════════════════════════════════════

def tek_dosya_isle(giris_yolu: str, cikis_yolu: str) -> bool:
    """
    Tek bir .wav dosyasını okur, trim + pad/crop uygular ve kaydeder.

    Parametreler:
        giris_yolu : İşlenecek orijinal .wav dosyasının tam yolu.
        cikis_yolu : İşlenmiş dosyanın kaydedileceği tam yol.

    Döndürür:
        True  → başarıyla işlendi
        False → hata oluştu (dosya atlandı)
    """
    dosya_adi = os.path.basename(giris_yolu)

    try:
        # ── 1) Sesi yükle (16 kHz, mono) ────────────────────────────────
        y, _ = librosa.load(giris_yolu, sr=TARGET_SR, mono=True)
        ozgun_uzunluk = len(y)

        # ── 2) Baş/son sessizliği kırp (Trim) ───────────────────────────
        # top_db=20 → ses seviyesi maksimumdan 20 dB'den düşük olan
        # kısımlar (başta ve sonda) sessizlik sayılıp kırpılır.
        y_trimmed, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
        trim_sonrasi_uzunluk = len(y_trimmed)

        # ── 3) Sabitleme: Padding veya Cropping ─────────────────────────
        if trim_sonrasi_uzunluk < TARGET_NUM_SAMPLES:
            # Kısa ses → sonuna sıfır ekle (zero-padding)
            eksik = TARGET_NUM_SAMPLES - trim_sonrasi_uzunluk
            y_son = np.pad(y_trimmed, (0, eksik), mode='constant')
            islem = f"TRIM+PAD  (trim:{trim_sonrasi_uzunluk} → pad:{eksik} ekle)"

        elif trim_sonrasi_uzunluk > TARGET_NUM_SAMPLES:
            # Uzun ses → ilk 28 800 örneği al, fazlasını kırp
            y_son = y_trimmed[:TARGET_NUM_SAMPLES]
            islem = f"TRIM+CROP (trim:{trim_sonrasi_uzunluk} → {TARGET_NUM_SAMPLES}'e kırp)"

        else:
            # Tam uzunluk → değişiklik yok
            y_son = y_trimmed
            islem = f"TRIM+TAMAM (zaten {TARGET_NUM_SAMPLES} örnek)"

        # ── 4) 16-bit Mono WAV olarak kaydet ────────────────────────────
        sf.write(cikis_yolu, y_son, TARGET_SR, subtype='PCM_16')

        print(f"  [OK] {dosya_adi}")
        print(f"       Özgün: {ozgun_uzunluk} örnek → {islem}")
        return True

    except Exception as e:
        print(f"  [!!] {dosya_adi} — HATA: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════
#  TOPLU (BATCH) İŞLEME
# ═══════════════════════════════════════════════════════════════════════════

def klasoru_isle(giris_klasoru: str, cikis_klasoru: str) -> None:
    """
    Girdi klasöründeki tüm .wav dosyalarını işleyerek çıktı klasörüne kaydeder.

    Parametreler:
        giris_klasoru : İşlenecek .wav dosyalarının bulunduğu klasör.
        cikis_klasoru : İşlenmiş dosyaların kaydedileceği klasör.
    """
    # Girdi klasörünü kontrol et
    if not os.path.isdir(giris_klasoru):
        print(f"[HATA] Girdi klasörü bulunamadı: {giris_klasoru}")
        sys.exit(1)

    # Çıktı klasörü yoksa oluştur
    os.makedirs(cikis_klasoru, exist_ok=True)

    # Tüm .wav dosyalarını bul (büyük/küçük harf duyarsız)
    dosyalar = sorted(
        glob.glob(os.path.join(giris_klasoru, "*.wav")) +
        glob.glob(os.path.join(giris_klasoru, "*.WAV"))
    )

    if not dosyalar:
        print(f"[UYARI] '{giris_klasoru}' klasöründe hiç .wav dosyası bulunamadı.")
        return

    print()
    print("═" * 60)
    print(f"  Ses Ön İşleme — Trim + Sabitleme")
    print("═" * 60)
    print(f"  Girdi klasörü : {giris_klasoru}")
    print(f"  Çıktı klasörü : {cikis_klasoru}")
    print(f"  Hedef uzunluk : {TARGET_NUM_SAMPLES} örnek ({TARGET_DURATION} sn @ {TARGET_SR} Hz)")
    print(f"  Trim eşiği    : top_db={TRIM_TOP_DB}")
    print(f"  Dosya sayısı  : {len(dosyalar)}")
    print("─" * 60)

    basarili = 0
    basarisiz = 0

    for giris_yolu in dosyalar:
        dosya_adi  = os.path.basename(giris_yolu)
        cikis_yolu = os.path.join(cikis_klasoru, dosya_adi)

        if tek_dosya_isle(giris_yolu, cikis_yolu):
            basarili += 1
        else:
            basarisiz += 1

    print("─" * 60)
    print(f"  Tamamlandı → Başarılı: {basarili}  |  Hatalı: {basarisiz}")
    print("═" * 60)
    print()


# ═══════════════════════════════════════════════════════════════════════════
#  GİRİŞ NOKTASI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) != 3:
        print()
        print("Kullanım : python ses_sabitle.py <girdi_klasoru> <cikti_klasoru>")
        print()
        print("Örnek    : python ses_sabitle.py Hey_Pakize_Positives Hey_Pakize_Positives_sabit")
        print("           python ses_sabitle.py Not_Hey_Pakize       Not_Hey_Pakize_sabit")
        print()
        sys.exit(1)

    giris  = sys.argv[1]
    cikis  = sys.argv[2]
    klasoru_isle(giris, cikis)


if __name__ == "__main__":
    main()
