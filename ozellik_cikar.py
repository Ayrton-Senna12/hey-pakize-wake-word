#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Hey Pakize — MFCC Öznitelik Çıkarımı → dataset.csv                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  İşlem Sırası:                                                              ║
║    1) Pozitif klasörü tara → MFCC çıkar → etiket=1                         ║
║    2) Negatif klasörü tara → MFCC çıkar → etiket=0                         ║
║    3) Sonuçları birleştirip dataset.csv olarak kaydet                       ║
║                                                                             ║
║  Flatten Tercihi:                                                           ║
║    MFCC matrisi (13 × T) → .flatten() → (13*T,) tek boyutlu vektör         ║
║    Tüm sesler 28 800 örnek olduğundan T sabittir; bu yüzden her satır       ║
║    aynı uzunlukta olur ve SVM / Random Forest için uygun hale gelir.        ║
╚══════════════════════════════════════════════════════════════════════════════╝

Kullanım:
  python ozellik_cikar.py <pozitif_klasoru> <negatif_klasoru> [cikti_csv]

  Örnek:
  python ozellik_cikar.py Hey_Pakize_Positives_aug  Not_Hey_Pakize_sabit  dataset.csv
"""

import os
import sys
import glob

import numpy as np
import pandas as pd
import librosa

# ── Windows konsolunda Türkçe karakter desteği ──────────────────────────────
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ═══════════════════════════════════════════════════════════════════════════
#  SABİTLER
# ═══════════════════════════════════════════════════════════════════════════

SAMPLE_RATE = 16_000
N_MFCC      = 13


# ═══════════════════════════════════════════════════════════════════════════
#  TEK DOSYADAN MFCC ÇIKAR
# ═══════════════════════════════════════════════════════════════════════════

def mfcc_cikar(dosya_yolu: str) -> np.ndarray | None:
    """
    Tek bir .wav dosyasını okur ve MFCC vektörünü döndürür.

    İşlem:
        librosa.feature.mfcc → (13, T) matris
        .flatten()            → (13*T,) 1-D vektör

    Flatten tercih nedeni:
        Tüm sesler 28 800 örnekte sabitlendiğinden T her dosyada aynıdır.
        Bu nedenle flatten ile oluşan vektör uzunluğu da sabittir ve
        SVM / Random Forest gibi sabit-boyutlu girdi bekleyen modeller
        için uygundur. (Mean/std gibi özetleme bilgi kaybına yol açar.)

    Döndürür:
        np.ndarray (1-D) veya hata durumunda None.
    """
    try:
        y, _ = librosa.load(dosya_yolu, sr=SAMPLE_RATE, mono=True)
        mfcc_matris = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        return mfcc_matris.flatten()
    except Exception as e:
        print(f"  [!!] {os.path.basename(dosya_yolu)} — HATA: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════
#  KLASÖRÜ TARA VE ÖZNİTELİKLERİ TOPLA
# ═══════════════════════════════════════════════════════════════════════════

def klasoru_isle(klasor_yolu: str, etiket: int) -> list[dict]:
    """
    Klasördeki tüm .wav dosyalarından MFCC çıkarır.

    Parametreler:
        klasor_yolu : İşlenecek klasörün yolu.
        etiket      : 1 (pozitif) veya 0 (negatif).

    Döndürür:
        Her dosya için {"Dosya Adı": ..., "mfcc": np.ndarray, "etiket": int}
        içeren sözlük listesi.
    """
    if not os.path.isdir(klasor_yolu):
        print(f"[HATA] Klasör bulunamadı: {klasor_yolu}")
        return []

    dosyalar = sorted(
        glob.glob(os.path.join(klasor_yolu, "*.wav")) +
        glob.glob(os.path.join(klasor_yolu, "*.WAV"))
    )

    etiket_adi = "Pozitif (1)" if etiket == 1 else "Negatif (0)"
    print(f"\n  Klasör  : {klasor_yolu}")
    print(f"  Etiket  : {etiket_adi}")
    print(f"  Dosya   : {len(dosyalar)}")
    print("  " + "─" * 50)

    satirlar  = []
    basarili  = 0
    basarisiz = 0

    for i, yol in enumerate(dosyalar, start=1):
        dosya_adi = os.path.basename(yol)

        # İlerleme: her 50 dosyada bir veya son dosyada log bas
        if i % 50 == 0 or i == len(dosyalar):
            print(f"  [{i:>4}/{len(dosyalar)}] işlendi...")

        vektor = mfcc_cikar(yol)
        if vektor is not None:
            satirlar.append({
                "dosya_adi": dosya_adi,
                "mfcc"     : vektor,
                "etiket"   : etiket,
            })
            basarili += 1
        else:
            basarisiz += 1

    print(f"  Sonuç   : Başarılı={basarili}  Hatalı={basarisiz}")
    return satirlar


# ═══════════════════════════════════════════════════════════════════════════
#  SATIRLARI DATAFRAME'E DÖNÜŞTÜR VE KAYDET
# ═══════════════════════════════════════════════════════════════════════════

def kaydet(satirlar: list[dict], cikti_yolu: str) -> None:
    """
    Toplanan satırları DataFrame'e çevirir ve CSV olarak kaydeder.

    Sütun formatı:
        Dosya Adı | MFCC_1 | MFCC_2 | ... | MFCC_N | Etiket (Label)
    """
    if not satirlar:
        print("\n[UYARI] Hiç öznitelik toplanamadı, CSV oluşturulmadı.")
        return

    # MFCC boyutunu ilk satırdan al
    mfcc_boyut     = len(satirlar[0]["mfcc"])
    mfcc_sutunlari = [f"MFCC_{i+1}" for i in range(mfcc_boyut)]

    # Her satırı düz sözlüğe çevir
    kayitlar = []
    for s in satirlar:
        kayit = {"Dosya Adı": s["dosya_adi"]}
        for j, deger in enumerate(s["mfcc"]):
            kayit[f"MFCC_{j+1}"] = round(float(deger), 6)
        kayit["Etiket (Label)"] = s["etiket"]
        kayitlar.append(kayit)

    df = pd.DataFrame(kayitlar, columns=["Dosya Adı"] + mfcc_sutunlari + ["Etiket (Label)"])
    df.to_csv(cikti_yolu, index=False, encoding="utf-8")

    print(f"\n  CSV kaydedildi   : {os.path.abspath(cikti_yolu)}")
    print(f"  Toplam satır     : {len(df)}")
    print(f"  Öznitelik sayısı : {mfcc_boyut}  (MFCC_1 … MFCC_{mfcc_boyut})")
    print(f"  Pozitif (1)      : {int((df['Etiket (Label)'] == 1).sum())}")
    print(f"  Negatif (0)      : {int((df['Etiket (Label)'] == 0).sum())}")


# ═══════════════════════════════════════════════════════════════════════════
#  ANA PROGRAM
# ═══════════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 3:
        print()
        print("Kullanım : python ozellik_cikar.py <pozitif_klasoru> <negatif_klasoru[,klasor2,...]> [dataset.csv]")
        print()
        print("Örnek    : python ozellik_cikar.py Hey_Pakize_Positives_aug Not_Hey_Pakize_sabit,Not_Hey_Pakize_aug dataset.csv")
        print()
        sys.exit(1)

    pozitif_klasoru  = sys.argv[1]
    # Virgülle ayrılmış birden fazla negatif klasörü destekler
    negatif_klasorler = [k.strip() for k in sys.argv[2].split(",") if k.strip()]
    cikti_csv         = sys.argv[3] if len(sys.argv) >= 4 else "dataset.csv"

    print()
    print("═" * 60)
    print("  MFCC Öznitelik Çıkarımı — dataset.csv Oluşturucu")
    print("═" * 60)
    print(f"  SR          : {SAMPLE_RATE} Hz")
    print(f"  n_mfcc      : {N_MFCC}")
    print(f"  Flatten     : Evet  (sabit uzunluk → 13 × T)")
    print(f"  Çıktı       : {cikti_csv}")

    # Pozitif klasörü işle
    pozitif_satirlar = klasoru_isle(pozitif_klasoru, etiket=1)

    # Negatif klasörleri işle (tek veya birden fazla)
    negatif_satirlar = []
    for klasor in negatif_klasorler:
        negatif_satirlar += klasoru_isle(klasor, etiket=0)

    tum_satirlar = pozitif_satirlar + negatif_satirlar

    print()
    print("─" * 60)
    kaydet(tum_satirlar, cikti_csv)
    print("═" * 60)
    print()


if __name__ == "__main__":
    main()
