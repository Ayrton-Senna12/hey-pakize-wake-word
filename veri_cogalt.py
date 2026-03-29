#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Hey Pakize — Data Augmentation (Veri Çoğaltma)                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Her orijinal dosya için 6 varyasyon üretir:                                ║
║    1) _noise02   → %2 beyaz gürültü                                         ║
║    2) _noise05   → %5 beyaz gürültü                                         ║
║    3) _speed09   → 0.9x hız (yavaş)                                         ║
║    4) _speed11   → 1.1x hız (hızlı)                                         ║
║    5) _pitch_up  → +2 yarı ton (ince)                                       ║
║    6) _pitch_dn  → -2 yarı ton (kalın)                                      ║
║                                                                              ║
║  Tüm çıktılar kesinlikle 28 800 örnek (1.8 sn @ 16 kHz) uzunluğundadır.   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Kullanım:
  python veri_cogalt.py <girdi_klasoru> <cikti_klasoru>

  Örnek:
  python veri_cogalt.py Hey_Pakize_Positives_sabit Hey_Pakize_Positives_aug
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

TARGET_SR          = 16_000
TARGET_NUM_SAMPLES = int(TARGET_SR * 1.8)   # 28 800 örnek


# ═══════════════════════════════════════════════════════════════════════════
#  UZUNLUK SABITLEME YARDIMCISI
# ═══════════════════════════════════════════════════════════════════════════

def sabitle(y: np.ndarray) -> np.ndarray:
    """
    Herhangi bir augmentation sonrası ses dizisini kesinlikle
    TARGET_NUM_SAMPLES (28 800) uzunluğuna getirir.
      • Kısaysa → sonuna sıfır ekle (zero-padding)
      • Uzunsa  → ilk 28 800 örneği al (cropping)
    """
    if len(y) < TARGET_NUM_SAMPLES:
        return np.pad(y, (0, TARGET_NUM_SAMPLES - len(y)), mode='constant')
    return y[:TARGET_NUM_SAMPLES]


# ═══════════════════════════════════════════════════════════════════════════
#  AUGMENTATION FONKSİYONLARI
# ═══════════════════════════════════════════════════════════════════════════

def gurultu_ekle(y: np.ndarray, oran: float) -> np.ndarray:
    """
    Orijinal sese beyaz gürültü (Gaussian noise) ekler.
    oran=0.02 → %2, oran=0.05 → %5 gürültü.
    Gürültü, sesin RMS değeriyle orantılı ölçeklenir.
    """
    gurultu = np.random.normal(0, y.std() * oran, len(y)).astype(np.float32)
    return sabitle(y + gurultu)


def hiz_degistir(y: np.ndarray, oran: float) -> np.ndarray:
    """
    Sesin hızını değiştirir; süreyi değiştirir, perdeyi korur.
      oran=0.9 → %10 yavaş (ses uzar → cropping gerekebilir)
      oran=1.1 → %10 hızlı (ses kısalır → padding gerekebilir)
    time_stretch sonrası uzunluk değişebileceği için sabitle() zorunludur.
    """
    y_hizli = librosa.effects.time_stretch(y, rate=oran)
    return sabitle(y_hizli)


def perde_degistir(y: np.ndarray, adim: int) -> np.ndarray:
    """
    Sesin perdesini değiştirir; süreyi korur.
      adim=+2 → 2 yarı ton yukarı (ince ses)
      adim=-2 → 2 yarı ton aşağı (kalın ses)
    pitch_shift uzunluğu bozmaz, yine de sabitle() ile garanti altına alınır.
    """
    y_perde = librosa.effects.pitch_shift(y, sr=TARGET_SR, n_steps=adim)
    return sabitle(y_perde)


# ═══════════════════════════════════════════════════════════════════════════
#  TEK DOSYA İÇİN TÜM VARYASYONLARI ÜRET
# ═══════════════════════════════════════════════════════════════════════════

def dosyayi_cogalt(giris_yolu: str, cikis_klasoru: str) -> int:
    """
    Tek bir .wav dosyasını okur, 6 augmentation uygular ve kaydeder.

    Döndürür:
        Başarıyla kaydedilen varyasyon sayısı (0–6).
    """
    dosya_adi  = os.path.basename(giris_yolu)
    ad_koku    = os.path.splitext(dosya_adi)[0]   # uzantısız isim

    try:
        y, _ = librosa.load(giris_yolu, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  [!!] {dosya_adi} okunamadı: {e}")
        return 0

    # 6 varyasyon: (yeni_sonek, ses_dizisi)
    varyasyonlar = [
        ("_noise02",  gurultu_ekle(y, 0.02)),
        ("_noise05",  gurultu_ekle(y, 0.05)),
        ("_speed09",  hiz_degistir(y, 0.9)),
        ("_speed11",  hiz_degistir(y, 1.1)),
        ("_pitch_up", perde_degistir(y, +2)),
        ("_pitch_dn", perde_degistir(y, -2)),
    ]

    kaydedilen = 0
    for sonek, y_aug in varyasyonlar:
        cikis_dosyasi = os.path.join(cikis_klasoru, f"{ad_koku}{sonek}.wav")
        try:
            sf.write(cikis_dosyasi, y_aug, TARGET_SR, subtype='PCM_16')
            kaydedilen += 1
        except Exception as e:
            print(f"  [!!] {ad_koku}{sonek}.wav kaydedilemedi: {e}")

    return kaydedilen


# ═══════════════════════════════════════════════════════════════════════════
#  TOPLU (BATCH) İŞLEME
# ═══════════════════════════════════════════════════════════════════════════

def klasoru_cogalt(giris_klasoru: str, cikis_klasoru: str) -> None:
    """
    Girdi klasöründeki tüm .wav dosyalarına augmentation uygular.
    """
    if not os.path.isdir(giris_klasoru):
        print(f"[HATA] Girdi klasörü bulunamadı: {giris_klasoru}")
        sys.exit(1)

    os.makedirs(cikis_klasoru, exist_ok=True)

    dosyalar = sorted(
        glob.glob(os.path.join(giris_klasoru, "*.wav")) +
        glob.glob(os.path.join(giris_klasoru, "*.WAV"))
    )

    if not dosyalar:
        print(f"[UYARI] '{giris_klasoru}' klasöründe .wav dosyası bulunamadı.")
        return

    toplam_dosya    = len(dosyalar)
    toplam_beklenen = toplam_dosya * 6

    print()
    print("═" * 62)
    print("  Data Augmentation — Veri Çoğaltma")
    print("═" * 62)
    print(f"  Girdi   : {giris_klasoru}")
    print(f"  Çıktı   : {cikis_klasoru}")
    print(f"  Dosya   : {toplam_dosya}  →  beklenen çıktı: {toplam_beklenen}")
    print(f"  Hedef   : {TARGET_NUM_SAMPLES} örnek (1.8 sn @ {TARGET_SR} Hz)")
    print("─" * 62)

    toplam_uretilen = 0

    for i, giris_yolu in enumerate(dosyalar, start=1):
        dosya_adi = os.path.basename(giris_yolu)
        # İlerleme çubuğu: [===>    ] 3/10
        doluluk  = int((i / toplam_dosya) * 30)
        cubuk    = "=" * doluluk + ">" + " " * (29 - doluluk)
        print(f"  [{cubuk}] {i:>3}/{toplam_dosya}  {dosya_adi}")

        uretilen = dosyayi_cogalt(giris_yolu, cikis_klasoru)
        toplam_uretilen += uretilen

    print("─" * 62)
    print(f"  Tamamlandı!")
    print(f"  Üretilen dosya : {toplam_uretilen} / {toplam_beklenen}")
    print(f"  Çıktı klasörü  : {os.path.abspath(cikis_klasoru)}")
    print("═" * 62)
    print()


# ═══════════════════════════════════════════════════════════════════════════
#  GİRİŞ NOKTASI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) != 3:
        print()
        print("Kullanım : python veri_cogalt.py <girdi_klasoru> <cikti_klasoru>")
        print()
        print("Örnek    : python veri_cogalt.py Hey_Pakize_Positives_sabit Hey_Pakize_Positives_aug")
        print()
        sys.exit(1)

    klasoru_cogalt(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
