#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Hey Pakize — Model Karşılaştırma & Eğitim Pipeline'ı               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  4 model karşılaştırılır (RF, SVM, KNN, DT).                               ║
║  Her model için ayrı confusion matrix üretilir.                             ║
║  Tüm matrisler tek görsel olarak model_karsilastirma.png'ye kaydedilir.    ║
║  SVM her zaman best_model.joblib olarak kaydedilir.                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════════════════
#  SABİTLER
# ═══════════════════════════════════════════════════════════════════════════

RANDOM_STATE      = 42
PROJE_DIZINI      = os.path.dirname(os.path.abspath(__file__))
CSV_YOLU          = os.path.join(PROJE_DIZINI, "dataset.csv")
MODEL_CIKTI       = os.path.join(PROJE_DIZINI, "best_model.joblib")
SCALER_CIKTI      = os.path.join(PROJE_DIZINI, "scaler.joblib")
CM_PNG_CIKTI      = os.path.join(PROJE_DIZINI, "confusion_matrix.png")           # SVM tek kare
KARSILASTIRMA_PNG = os.path.join(PROJE_DIZINI, "model_karsilastirma.png")         # 4'lü grid

# Kaydedilecek model adı (bu model her zaman best_model.joblib olur)
KAYDEDILECEK_MODEL = "SVM (RBF)"


# ═══════════════════════════════════════════════════════════════════════════
#  YARDIMCI
# ═══════════════════════════════════════════════════════════════════════════

def baslik(metin: str) -> None:
    cizgi = "═" * 60
    print(f"\n{cizgi}\n  {metin}\n{cizgi}")


# ═══════════════════════════════════════════════════════════════════════════
#  ADIM 1 — VERİ YÜKLEME VE BÖLME
# ═══════════════════════════════════════════════════════════════════════════

def veri_yukle_ve_bol(csv_yolu: str):
    baslik("ADIM 1 — Veri Yükleme ve Bölme")

    df = pd.read_csv(csv_yolu)
    etiket_sutunu     = df.columns[-1]
    ozellik_sutunlari = [c for c in df.columns
                         if c not in ("Dosya Adı", etiket_sutunu)]

    X = df[ozellik_sutunlari].values
    y = df[etiket_sutunu].values

    print(f"  Toplam satır     : {len(df):,}")
    print(f"  Öznitelik sayısı : {X.shape[1]:,}  (MFCC flatten)")
    print(f"  Pozitif (1)      : {int(y.sum()):,}")
    print(f"  Negatif (0)      : {int((y == 0).sum()):,}")

    X_eg, X_gec, y_eg, y_gec = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_gec, y_gec, test_size=0.50, random_state=RANDOM_STATE, stratify=y_gec
    )

    print()
    print(f"  {'Set':<12} {'Toplam':>8} {'Pozitif':>9} {'Negatif':>9}")
    print(f"  {'─'*42}")
    for isim, yy in [("Eğitim", y_eg), ("Validasyon", y_val), ("Test", y_test)]:
        print(f"  {isim:<12} {len(yy):>8,} {int(yy.sum()):>9,} {int((yy==0).sum()):>9,}")

    return X_eg, X_val, X_test, y_eg, y_val, y_test


# ═══════════════════════════════════════════════════════════════════════════
#  ADIM 2 — ÖLÇEKLENDIRME
# ═══════════════════════════════════════════════════════════════════════════

def olceklendir(X_eg, X_val, X_test):
    baslik("ADIM 2 — Özellik Ölçeklendirme (StandardScaler)")

    scaler  = StandardScaler()
    X_eg_s  = scaler.fit_transform(X_eg)
    X_val_s = scaler.transform(X_val)
    X_te_s  = scaler.transform(X_test)

    print(f"  fit_transform → eğitim seti ({X_eg_s.shape[0]:,} örnek)")
    print(f"  transform     → validasyon  ({X_val_s.shape[0]:,} örnek)")
    print(f"  transform     → test        ({X_te_s.shape[0]:,} örnek)")

    return X_eg_s, X_val_s, X_te_s, scaler


# ═══════════════════════════════════════════════════════════════════════════
#  ADIM 3 — MODEL TANIMLAMA  (4 model)
# ═══════════════════════════════════════════════════════════════════════════

def modelleri_tanimla() -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "KNN (k=7)": KNeighborsClassifier(
            n_neighbors=7,
            metric="euclidean",
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  ADIM 4 — HEPSİNİ EĞİT, TEST ET, SONUÇLARI TOPLA
# ═══════════════════════════════════════════════════════════════════════════

def hepsini_egit(modeller: dict, X_eg, y_eg, X_val, y_val, X_test, y_test) -> dict:
    """
    Her modeli eğitir; val + test metriklerini ve y_pred'i kaydeder.
    Döndürür: {model_adi: {model, val_acc, test_acc, prec, rec, f1, y_pred}}
    """
    baslik("ADIM 3 — Model Eğitimi ve Karşılaştırma")

    sonuclar = {}
    for ad, model in modeller.items():
        print(f"\n  [{ad}] eğitiliyor...", end=" ", flush=True)
        model.fit(X_eg, y_eg)

        val_acc  = accuracy_score(y_val,  model.predict(X_val))
        y_pred   = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        prec     = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec      = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1       = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

        sonuclar[ad] = {
            "model"   : model,
            "val_acc" : val_acc,
            "test_acc": test_acc,
            "prec"    : prec,
            "rec"     : rec,
            "f1"      : f1,
            "y_pred"  : y_pred,
        }
        print(f"Val={val_acc:.4f}  Test={test_acc:.4f}  "
              f"Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")

    # ── Karşılaştırma tablosu ────────────────────────────────────────────
    print()
    print(f"  {'Model':<16} {'Val Acc':>8} {'Test Acc':>9} {'Precision':>10} "
          f"{'Recall':>8} {'F1':>8}")
    print(f"  {'─'*63}")
    for ad, s in sonuclar.items():
        isaretli = " ★" if ad == KAYDEDILECEK_MODEL else ""
        print(f"  {ad:<16} {s['val_acc']:>8.4f} {s['test_acc']:>9.4f} "
              f"{s['prec']:>10.4f} {s['rec']:>8.4f} {s['f1']:>8.4f}{isaretli}")
    print(f"  ★ = kaydedilecek model ({KAYDEDILECEK_MODEL})")

    return sonuclar


# ═══════════════════════════════════════════════════════════════════════════
#  ADIM 5 — DETAYLI RAPOR (Sadece SVM için)
# ═══════════════════════════════════════════════════════════════════════════

def detayli_rapor(sonuclar: dict, y_test: np.ndarray) -> None:
    baslik(f"ADIM 4 — Detaylı Test Raporu  [{KAYDEDILECEK_MODEL}]")

    s      = sonuclar[KAYDEDILECEK_MODEL]
    y_pred = s["y_pred"]
    acc    = s["test_acc"]

    print(f"  Test Accuracy : {acc:.4f}\n")
    print("  Classification Report:")
    print("  " + "─" * 52)
    rapor = classification_report(
        y_test, y_pred,
        target_names=["Negatif (0)", "Pozitif (1)"],
        digits=4,
    )
    for satir in rapor.splitlines():
        print("  " + satir)
    print("  " + "─" * 52)


# ═══════════════════════════════════════════════════════════════════════════
#  ADIM 6 — CONFUSION MATRİSLER
# ═══════════════════════════════════════════════════════════════════════════

def _cm_ciz(ax, y_test, y_pred, baslik_metin: str, vurgu: bool = False) -> None:
    """Tek bir axes üzerine confusion matrix çizer."""
    cm             = confusion_matrix(y_test, y_pred, labels=[1, 0])
    tp, fn, fp, tn = cm.ravel()

    acc  = (tp + tn) / (tp + tn + fp + fn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    renk = "Greens" if vurgu else "Blues"
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=renk,
        linewidths=0.8,
        linecolor="gray",
        xticklabels=["Tahmin: Pos", "Tahmin: Neg"],
        yticklabels=["Gerçek: Pos", "Gerçek: Neg"],
        annot_kws={"size": 16, "weight": "bold"},
        ax=ax,
        cbar=False,
    )
    yildiz = " ★" if vurgu else ""
    ax.set_title(
        f"{baslik_metin}{yildiz}\n"
        f"Acc={acc:.3f}  Prec={prec:.3f}  Rec={rec:.3f}  F1={f1:.3f}",
        fontsize=10, pad=8,
        fontweight="bold" if vurgu else "normal",
    )
    ax.set_xlabel("Tahmin", fontsize=9)
    ax.set_ylabel("Gerçek", fontsize=9)
    ax.tick_params(labelsize=8)


def confusion_matrisleri_kaydet(sonuclar: dict, y_test: np.ndarray) -> None:
    baslik("ADIM 5 — Confusion Matrix Görselleştirme")

    model_adlari = list(sonuclar.keys())

    # ── 4'lü karşılaştırma grid'i ────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Model Karşılaştırması — Confusion Matrices\n"
        f"(★ = Kaydedilen Model: {KAYDEDILECEK_MODEL})",
        fontsize=13, fontweight="bold", y=1.01,
    )
    axes_flat = axes.flatten()

    for i, ad in enumerate(model_adlari):
        _cm_ciz(
            axes_flat[i],
            y_test,
            sonuclar[ad]["y_pred"],
            ad,
            vurgu=(ad == KAYDEDILECEK_MODEL),
        )

    plt.tight_layout()
    plt.savefig(KARSILASTIRMA_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  4'lü karşılaştırma kaydedildi : {KARSILASTIRMA_PNG}")

    # ── SVM için ayrı tek PNG (confusion_matrix.png) ─────────────────────
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    _cm_ciz(ax2, y_test, sonuclar[KAYDEDILECEK_MODEL]["y_pred"],
            KAYDEDILECEK_MODEL, vurgu=True)
    plt.tight_layout()
    plt.savefig(CM_PNG_CIKTI, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  SVM tek kare kaydedildi       : {CM_PNG_CIKTI}")

    # Terminal çıktısı
    s              = sonuclar[KAYDEDILECEK_MODEL]
    cm_svm         = confusion_matrix(y_test, s["y_pred"], labels=[1, 0])
    tp, fn, fp, tn = cm_svm.ravel()
    print(f"  [{KAYDEDILECEK_MODEL}]  TP={tp}  FP={fp}  FN={fn}  TN={tn}")


# ═══════════════════════════════════════════════════════════════════════════
#  ADIM 7 — KAYIT
# ═══════════════════════════════════════════════════════════════════════════

def kaydet(sonuclar: dict, scaler) -> None:
    baslik(f"ADIM 6 — Model Kaydı  [{KAYDEDILECEK_MODEL}]")

    model = sonuclar[KAYDEDILECEK_MODEL]["model"]
    joblib.dump(model,  MODEL_CIKTI)
    joblib.dump(scaler, SCALER_CIKTI)

    print(f"  ✓ best_model.joblib  ({os.path.getsize(MODEL_CIKTI)/1024:.1f} KB)")
    print(f"  ✓ scaler.joblib      ({os.path.getsize(SCALER_CIKTI)/1024:.1f} KB)")


# ═══════════════════════════════════════════════════════════════════════════
#  ANA PROGRAM
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 60)
    print("  Hey Pakize — Model Karşılaştırma & Eğitim Pipeline'ı")
    print("═" * 60)
    print(f"  CSV              : {CSV_YOLU}")
    print(f"  Kaydedilecek     : {KAYDEDILECEK_MODEL}")

    X_eg, X_val, X_test, y_eg, y_val, y_test = veri_yukle_ve_bol(CSV_YOLU)
    X_eg_s, X_val_s, X_te_s, scaler          = olceklendir(X_eg, X_val, X_test)
    modeller                                  = modelleri_tanimla()

    sonuclar = hepsini_egit(
        modeller, X_eg_s, y_eg, X_val_s, y_val, X_te_s, y_test
    )

    detayli_rapor(sonuclar, y_test)
    confusion_matrisleri_kaydet(sonuclar, y_test)
    kaydet(sonuclar, scaler)

    print("\n" + "═" * 60)
    print("  TAMAMLANDI")
    print("═" * 60)
    print(f"  best_model.joblib        → {KAYDEDILECEK_MODEL}")
    print(f"  scaler.joblib            → canlı tahmin için hazır")
    print(f"  confusion_matrix.png     → SVM tek kare")
    print(f"  model_karsilastirma.png  → 4 model karşılaştırma")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
