#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        Hey Pakize — Canlı Tahmin Arayüzü  (Siri-style UI)                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  - Başlangıçta ball.png (statik) gösterilir.                                 ║
║  - Topa tıklanınca ball.gif kareleri Pillow ImageSequence ile döner.         ║
║  - Animasyon root.after() döngüsüyle çalışır.                                ║
║  - Tekrar tıklanınca animasyon durur, statik PNG geri gelir.                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import threading
import time
import collections
import tkinter as tk

import ctypes
import numpy as np
import librosa
import joblib
import sounddevice as sd
import customtkinter as ctk
from PIL import Image, ImageDraw, ImageSequence, ImageTk
import pyttsx3

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def _sesli_soyle(metin: str):
    """Verilen metni ayrı thread'de sesli olarak okur (GUI'yi bloklamaz)."""
    def _konus():
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)   # konuşma hızı
            engine.setProperty("volume", 1.0)
            engine.say(metin)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"[TTS] Hata: {e}")
    threading.Thread(target=_konus, daemon=True).start()


def _rubik_yukle():
    """Rubik variable font TTF'yi Windows'a geçici olarak kaydeder."""
    font_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "Rubik-Regular.ttf")
    if os.path.exists(font_path):
        ctypes.windll.gdi32.AddFontResourceW(font_path)
        # Tüm pencerelere font değişikliğini bildir
        ctypes.windll.user32.SendMessageW(0xFFFF, 0x001D, 0, 0)


# ═══════════════════════════════════════════════════════════════════════════
#  SABİTLER
# ═══════════════════════════════════════════════════════════════════════════

SAMPLE_RATE           = 16_000
DURATION              = 1.8
TARGET_SAMPLES        = int(SAMPLE_RATE * DURATION)   # 28 800

N_MFCC                = 13
BLOCK_SIZE            = int(SAMPLE_RATE * 0.3)

PREDICTION_INTERVAL   = 0.3
POZITIF_ESIK          = 0.65
CONSECUTIVE_THRESHOLD = 3
ALERT_DISPLAY_MS      = 3_000
SESSIZLIK_RMS_ESIGI   = 0.005
MIN_BUFFER_DOLULUK    = TARGET_SAMPLES

PROJE_DIZINI  = os.path.dirname(os.path.abspath(__file__))
MODEL_YOLU    = os.path.join(PROJE_DIZINI, "best_model.joblib")
SCALER_YOLU   = os.path.join(PROJE_DIZINI, "scaler.joblib")
BALL_PNG_YOLU = os.path.join(PROJE_DIZINI, "ball.png")
BALL_GIF_YOLU = os.path.join(PROJE_DIZINI, "ball.gif")

_WIN_BG     = "#190C40"   # panel arka plan rengi
_ORB_SIZE   = 560         # top boyutu (piksel) — 2x büyütme
_GIF_DELAY  = 55          # milisaniye / kare


# ═══════════════════════════════════════════════════════════════════════════
#  GÖRSEL YARDIMCILARI
# ═══════════════════════════════════════════════════════════════════════════

def _hex_to_rgba(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)


def _kare_kirp_ve_daire(pil_img: Image.Image, size: int) -> Image.Image:
    """
    PIL görüntüsünü:
      1) Kare kırpar (merkez)
      2) İstenen boyuta yeniden ölçeklendirir
      3) Daire maskesi uygular
      4) _WIN_BG arka plan üzerine yapıştırır
    Sonuç: tam 'size × size' piksel, RGB görüntü.
    """
    img = pil_img.convert("RGBA")
    w, h = img.size
    c = min(w, h)
    img = img.crop(((w - c) // 2, (h - c) // 2,
                    (w + c) // 2, (h + c) // 2))
    img = img.resize((size, size), Image.LANCZOS)

    # Daire maskesi
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)

    # Arka plan
    bg = Image.new("RGBA", (size, size), _hex_to_rgba(_WIN_BG))
    result = Image.composite(img, bg, mask)
    return result.convert("RGB")


def _yukle_gif_kareleri(path: str, size: int,
                         n_rotation: int = 36) -> list[ImageTk.PhotoImage]:
    """
    ball.gif dosyasını Pillow ile açar.

    • Gerçek çok-kareli GIF   → ImageSequence.Iterator ile her kareyi yükler.
    • Statik resim (JPEG/PNG) → n_rotation kadar döndürme efektiyle
                                 sentetik animasyon kareleri üretir.

    Her kare: daire maskeli + _WIN_BG üzerine yapıştırılmış PhotoImage.
    İlk kare (index 0) başlangıç (statik) görüntüsü olarak da kullanılır.
    """
    base = Image.open(path)

    # ── Gerçek çok-kareli GIF ─────────────────────────────────────────────
    if getattr(base, "n_frames", 1) > 1:
        kareler = []
        for frame in ImageSequence.Iterator(base):
            f = _kare_kirp_ve_daire(frame.copy(), size)
            kareler.append(ImageTk.PhotoImage(f))
        return kareler

    # ── Statik resim → rotasyon animasyonu üret ───────────────────────────
    base_sq  = _kare_kirp_ve_daire(base, size)
    base_sq  = base_sq.convert("RGBA")

    mask     = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    bg_color = _hex_to_rgba(_WIN_BG)

    kareler = []
    for i in range(n_rotation):
        angle   = (360.0 / n_rotation) * i
        rotated = base_sq.rotate(angle, resample=Image.BICUBIC, expand=False)
        bg      = Image.new("RGBA", (size, size), bg_color)
        comp    = Image.composite(rotated, bg, mask).convert("RGB")
        kareler.append(ImageTk.PhotoImage(comp))

    return kareler


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL YÜKLEME
# ═══════════════════════════════════════════════════════════════════════════

def _mikrofon_sec() -> int | None:
    """
    Sanal/Steam ses cihazlarını atlayarak fiziksel MME mikrofonunu döndürür.
    Bulamazsa None döner (sounddevice varsayılanı kullanır).
    """
    ATLA = ("steam", "sanal", "virtual", "mapper",
            "ses eşleştirici", "microsoft ses eşleştirici")
    cihazlar = sd.query_devices()

    # 1. tercih: Realtek MME (en kararlı)
    for i, dev in enumerate(cihazlar):
        if dev["max_input_channels"] < 1:
            continue
        ad = dev["name"].lower()
        if any(k in ad for k in ATLA):
            continue
        if "realtek" in ad:
            try:
                sd.check_input_settings(device=i, samplerate=SAMPLE_RATE, channels=1)
                print(f"[MIC] Secilen mikrofon: [{i}] {dev['name']}")
                return i
            except Exception:
                continue

    # 2. tercih: herhangi bir fiziksel giris cihazi
    for i, dev in enumerate(cihazlar):
        if dev["max_input_channels"] < 1:
            continue
        ad = dev["name"].lower()
        if any(k in ad for k in ATLA):
            continue
        try:
            sd.check_input_settings(device=i, samplerate=SAMPLE_RATE, channels=1)
            print(f"[MIC] Secilen mikrofon: [{i}] {dev['name']}")
            return i
        except Exception:
            continue

    print("[MIC] Uygun mikrofon bulunamadi, sistem varsayilani kullaniliyor.")
    return None


def model_yukle():
    for yol in (MODEL_YOLU, SCALER_YOLU):
        if not os.path.exists(yol):
            raise FileNotFoundError(f"Dosya bulunamadı: {yol}")
    model  = joblib.load(MODEL_YOLU)
    scaler = joblib.load(SCALER_YOLU)
    print(f"[✓] Model  yüklendi : {MODEL_YOLU}")
    print(f"[✓] Scaler yüklendi : {SCALER_YOLU}")
    return model, scaler


# ═══════════════════════════════════════════════════════════════════════════
#  IN-MEMORY TAHMİN
# ═══════════════════════════════════════════════════════════════════════════

def tahmin_et(ses: np.ndarray, model, scaler) -> float:
    mfcc   = librosa.feature.mfcc(y=ses, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    vektor = mfcc.flatten().reshape(1, -1)
    scaled = scaler.transform(vektor)
    return float(model.predict_proba(scaled)[0][1])


# ═══════════════════════════════════════════════════════════════════════════
#  TOP WİDGETI
# ═══════════════════════════════════════════════════════════════════════════

class OrbWidget:
    """
    Tıklanabilir top widget'i.

    Durum | Görsel
    ------|---------
    IDLE  | ball.png  (statik)
    PLAY  | ball.gif  (kare kare, Pillow ImageSequence)

    Tıklama toggle ile IDLE ↔ PLAY geçişi yapar.
    """

    def __init__(self, parent, size: int,
                 gif_path: str,
                 toggle_callback=None):

        self._size      = size
        self._gif_path  = gif_path
        self._toggle_cb = toggle_callback
        self._playing   = False
        self._frame_idx = 0
        self._after_id  = None
        self._frames    = []          # arka planda doldurulur
        self._yuklendi  = False

        # Yükleme sırasında gösterilecek placeholder (tek renk daire)
        placeholder = Image.new("RGB", (size, size), _WIN_BG)
        mask        = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).ellipse((2, 2, size - 3, size - 3), fill=60)
        placeholder.paste((50, 30, 100), mask=mask)
        self._placeholder = ImageTk.PhotoImage(placeholder)

        self._label = tk.Label(
            parent,
            image=self._placeholder,
            bg=_WIN_BG,
            cursor="hand2",
            borderwidth=0,
            highlightthickness=0,
        )
        self._label.bind("<Button-1>", self._on_click)

        # Kareleri arka plan thread'inde yükle — pencere anında açılır
        threading.Thread(target=self._arkaplanda_yukle, daemon=True).start()

    # ── Arka plan yükleme ─────────────────────────────────────────────────

    def _arkaplanda_yukle(self):
        """Kareleri ayrı thread'de hazırlar; hazır olunca ilk kareyi gösterir."""
        import time as _t
        t0 = _t.time()
        try:
            kareler = _yukle_gif_kareleri(self._gif_path, self._size)
        except Exception as e:
            print(f"  [OrbWidget] Kare yukleme hatasi: {e}")
            return
        print(f"  [OrbWidget] {len(kareler)} kare hazir ({_t.time() - t0:.1f}s)")
        self._frames   = kareler
        self._yuklendi = True
        # Ana thread'e ilk kareyi güvenli şekilde gönder
        def _goster():
            try:
                if self._frames:
                    self._label.configure(image=self._frames[0])
            except Exception:
                pass
        try:
            self._label.after(0, _goster)
        except Exception:
            pass

    # ── Kaplama arayüzü ───────────────────────────────────────────────────

    def pack(self, **kwargs):
        self._label.pack(**kwargs)

    # ── Dışarıdan durum değiştirme ────────────────────────────────────────

    def start_animation(self):
        if self._playing:
            return
        if not self._yuklendi:
            # Kareler hazır değilse 200ms sonra tekrar dene
            self._label.after(200, self.start_animation)
            return
        self._playing   = True
        self._frame_idx = 0
        self._oynat()

    def stop_animation(self):
        self._playing = False
        if self._after_id:
            try:
                self._label.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self._frame_idx = 0
        if self._frames:
            self._label.configure(image=self._frames[0])
        else:
            self._label.configure(image=self._placeholder)

    def stop(self):
        """Uygulama kapanırken çağrılır."""
        self.stop_animation()

    # ── Tıklama ───────────────────────────────────────────────────────────

    def _on_click(self, _event=None):
        if self._toggle_cb:
            self._toggle_cb()

    # ── Animasyon döngüsü (root.after tabanlı) ────────────────────────────

    def _oynat(self):
        if not self._playing:
            return
        try:
            if not self._frames:
                return
            self._label.configure(image=self._frames[self._frame_idx])
            self._frame_idx = (self._frame_idx + 1) % len(self._frames)
            self._after_id  = self._label.after(_GIF_DELAY, self._oynat)
        except Exception:
            self._playing = False


# ═══════════════════════════════════════════════════════════════════════════
#  ANA UYGULAMA
# ═══════════════════════════════════════════════════════════════════════════

class WakeWordApp:

    def __init__(self, root: ctk.CTk, model, scaler):
        self.root   = root
        self.model  = model
        self.scaler = scaler

        self._calisıyor       = False
        self._uyari_aktif     = False
        self._ardisik_pozitif = 0

        self._buffer      = collections.deque(maxlen=TARGET_SAMPLES)
        self._buffer_lock = threading.Lock()

        self._tahmin_thread: threading.Thread | None = None
        self._stream:        sd.InputStream    | None = None

        self._gui_kur()

    # ── GUI ───────────────────────────────────────────────────────────────

    def _gui_kur(self):
        self.root.title("Hey Pakize")
        self.root.geometry("450x750")
        self.root.resizable(False, False)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.root.configure(fg_color=_WIN_BG)

        frame = ctk.CTkFrame(self.root, fg_color=_WIN_BG, corner_radius=0)
        frame.pack(fill="both", expand=True)

        # ── Üst boşluk — başlığı GIF'in hemen üstüne iter ───────────────
        ctk.CTkLabel(frame, text="", height=80, fg_color=_WIN_BG).pack()

        # ── "Hey, Pakize" başlık — GIF'in hemen üstünde ──────────────────
        ctk.CTkLabel(
            frame,
            text="Hey, Pakize",
            font=ctk.CTkFont(family="Rubik", size=36, weight="bold"),
            text_color="white",
            fg_color="transparent",
        ).pack(pady=(0, 10))

        # ── Top widget ────────────────────────────────────────────────────
        self.orb = OrbWidget(
            frame,
            size=_ORB_SIZE,
            gif_path=BALL_GIF_YOLU,
            toggle_callback=self._toggle,
        )
        self.orb.pack()

        # ── "What can I help you with?" — asistan uyandığında görünür ────
        self.lbl_wake = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(family="Rubik", size=28, weight="bold"),
            text_color="white",
            fg_color="transparent",
        )
        self.lbl_wake.pack(pady=(14, 0))

        # ── Durum yazısı — topun ALTINDA ─────────────────────────────────
        self.lbl_durum = ctk.CTkLabel(
            frame,
            text="Tap to start",
            font=ctk.CTkFont(family="Rubik", size=16),
            text_color="#7B68B5",
            fg_color="transparent",
        )
        self.lbl_durum.pack(pady=(8, 3))

        # ── Ardışık / olasılık debug ──────────────────────────────────────
        self.lbl_ardisik = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(family="Rubik", size=12),
            text_color="#4A3B80",
            fg_color="transparent",
        )
        self.lbl_ardisik.pack(pady=2)

        # ── Alt bilgi ─────────────────────────────────────────────────────
        ctk.CTkLabel(
            frame,
            text=f"Threshold: {POZITIF_ESIK}  |  Consecutive: {CONSECUTIVE_THRESHOLD}x  |  SR: 16 kHz",
            font=ctk.CTkFont(family="Rubik", size=10),
            text_color="#2D1F5E",
            fg_color="transparent",
        ).pack(side="bottom", pady=8)

    # ── Toggle ────────────────────────────────────────────────────────────

    def _toggle(self):
        if not self._calisıyor:
            self._baslat()
        else:
            self._durdur()

    def _baslat(self):
        self._calisıyor       = True
        self._uyari_aktif     = False
        self._ardisik_pozitif = 0

        with self._buffer_lock:
            self._buffer.clear()

        self.orb.start_animation()
        self._durum_guncelle("Listening...", "#A08CD8")
        self.lbl_ardisik.configure(text="")

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            device=_mikrofon_sec(),
            callback=self._ses_callback,
        )
        self._stream.start()

        self._tahmin_thread = threading.Thread(
            target=self._tahmin_dongusu, daemon=True
        )
        self._tahmin_thread.start()
        print("[▶] Listening started.")

    def _durdur(self):
        self._calisıyor = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        self.orb.stop_animation()
        self.lbl_wake.configure(text="")
        self._durum_guncelle("Tap to start", "#7B68B5")
        self.lbl_ardisik.configure(text="")
        print("[■] Listening stopped.")

    def _ses_callback(self, indata: np.ndarray, frames: int, t, status):
        if status:
            print(f"[!] Audio status: {status}")
        with self._buffer_lock:
            self._buffer.extend(indata[:, 0].astype(np.float32))

    # ── Tahmin Döngüsü ────────────────────────────────────────────────────

    def _tahmin_dongusu(self):
        while self._calisıyor:
            time.sleep(PREDICTION_INTERVAL)
            if not self._calisıyor:
                break

            with self._buffer_lock:
                ses_ham = np.array(self._buffer, dtype=np.float32)

            if len(ses_ham) < MIN_BUFFER_DOLULUK:
                print(f"  [Buffer: {len(ses_ham)}/{TARGET_SAMPLES}] waiting...")
                continue

            rms = float(np.sqrt(np.mean(ses_ham ** 2)))
            if rms < SESSIZLIK_RMS_ESIGI:
                print(f"  [SILENT] RMS={rms:.4f} → skipped")
                if self._ardisik_pozitif > 0:
                    self._ardisik_pozitif = 0
                    self.root.after(0, self.lbl_ardisik.configure, {"text": ""})
                continue

            ses_budanmis, _ = librosa.effects.trim(ses_ham, top_db=20)
            if len(ses_budanmis) < TARGET_SAMPLES:
                eksik = TARGET_SAMPLES - len(ses_budanmis)
                ses = np.concatenate([ses_budanmis,
                                      np.zeros(eksik, dtype=np.float32)])
            else:
                ses = ses_budanmis[:TARGET_SAMPLES]

            try:
                olasilik = tahmin_et(ses, self.model, self.scaler)
            except Exception as e:
                print(f"[!] Prediction error: {e}")
                continue

            if olasilik >= POZITIF_ESIK:
                print(f"  RMS={rms:.4f}  {olasilik*100:.1f}%  ← THRESHOLD HIT! "
                      f"({self._ardisik_pozitif + 1}/{CONSECUTIVE_THRESHOLD})")
            else:
                print(f"  RMS={rms:.4f}  {olasilik*100:.1f}%")

            if olasilik >= POZITIF_ESIK:
                # Uyarı aktifken sayacı dondur — 4/3 göstermemek için
                if self._uyari_aktif:
                    continue
                self._ardisik_pozitif += 1
                self.root.after(
                    0, self.lbl_ardisik.configure,
                    {"text": f"Verifying: {self._ardisik_pozitif}/{CONSECUTIVE_THRESHOLD}"
                             f"  ({olasilik * 100:.0f}%)"},
                )
                if self._ardisik_pozitif >= CONSECUTIVE_THRESHOLD:
                    print("[★] WAKE WORD DETECTED!")
                    self._ardisik_pozitif = 0
                    self.root.after(0, self._uyari_goster)
            else:
                if self._ardisik_pozitif > 0:
                    print(f"  → Consecutive reset ({self._ardisik_pozitif} → 0)")
                self._ardisik_pozitif = 0
                self.root.after(0, self.lbl_ardisik.configure, {"text": ""})

    # ── GUI Yardımcıları ──────────────────────────────────────────────────

    def _durum_guncelle(self, metin: str, renk: str):
        self.lbl_durum.configure(text=metin, text_color=renk)

    def _uyari_goster(self):
        self._uyari_aktif = True
        self.lbl_wake.configure(text="What can I help you with?")
        self._durum_guncelle("", "#2ecc71")
        self.lbl_ardisik.configure(text="")
        _sesli_soyle("What can I help you with?")
        self.root.after(ALERT_DISPLAY_MS, self._uyaridan_don)

    def _uyaridan_don(self):
        self._uyari_aktif     = False
        self._ardisik_pozitif = 0
        self.lbl_wake.configure(text="")
        if self._calisıyor:
            self._durum_guncelle("Listening...", "#A08CD8")

    def kapat(self):
        self._calisıyor = False
        try:
            self.orb.stop()
        except Exception:
            pass
        try:
            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════
#  GİRİŞ NOKTASI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    import traceback

    # Log dosyasına da yaz (konsol görünmüyorsa)
    log_path = os.path.join(PROJE_DIZINI, "hata.log")
    try:
        _log = open(log_path, "w", encoding="utf-8")
    except Exception:
        _log = None

    def log(msg):
        print(msg)
        if _log:
            _log.write(msg + "\n")
            _log.flush()

    try:
        _rubik_yukle()

        log("=" * 60)
        log("  Hey Pakize — Canli Tahmin Arayuzu")
        log("=" * 60)
        log(f"  SR           : {SAMPLE_RATE} Hz  |  Pencere: {DURATION} sn")
        log(f"  Pozitif Esik : {POZITIF_ESIK}  |  Ardisik: {CONSECUTIVE_THRESHOLD}")
        log("=" * 60)

        if not os.path.exists(BALL_GIF_YOLU):
            log(f"[HATA] 'ball.gif' bulunamadi: {BALL_GIF_YOLU}")
            if _log:
                _log.close()
            return

        log("[*] Model yukleniyor...")
        try:
            model, scaler = model_yukle()
        except FileNotFoundError as e:
            log(f"\n[HATA] {e}\n")
            if _log:
                _log.close()
            return
        log("[OK] Model yuklendi.")

        log("[*] Pencere aciliyor...")
        root = ctk.CTk()
        log("[OK] CTk olusturuldu.")
        app  = WakeWordApp(root, model, scaler)
        log("[OK] App olusturuldu, mainloop basliyor.")
        if _log:
            _log.close()
        root.protocol("WM_DELETE_WINDOW", app.kapat)
        root.mainloop()

    except KeyboardInterrupt:
        pass  # Ctrl+C ile kapatma — normal cikis

    except Exception:
        err = traceback.format_exc()
        log(f"\n[KRITIK HATA]\n{err}")
        if _log:
            _log.close()
        import tkinter.messagebox as mb
        try:
            mb.showerror("Hey Pakize - Hata", err)
        except Exception:
            pass


if __name__ == "__main__":
    main()
