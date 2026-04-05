#!/usr/bin/env python3
"""
recorder.py – Hotkey-triggered bilingual audio recorder (openSUSE/KDE/X11).

Controls:
    Ctrl+Shift+R  →  Start / Stop recording
    Ctrl+C        →  Quit

Requirements:
    pip install faster-whisper sounddevice pynput python-xlib pyperclip numpy
    pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
"""

# ── 0. CUDA path fix ──────────────────────────────────────────────────────────
import os, sys, threading

def _setup_cuda():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    venv_dir = os.path.join(script_dir, ".venv")
    if not os.path.isdir(venv_dir):
        print("⚠️  Pasta .venv não encontrada.")
        return
    extra = []
    for lib_dir in ("lib", "lib64"):
        site_pkgs = os.path.join(venv_dir, lib_dir, "python3.13/site-packages")
        cublas = os.path.join(site_pkgs, "nvidia/cublas/lib")
        cudnn  = os.path.join(site_pkgs, "nvidia/cudnn/lib")
        if os.path.isdir(cublas):
            extra.append(cublas)
        if os.path.isdir(cudnn):
            extra.append(cudnn)
    if not extra:
        print("⚠️  Bibliotecas CUDA não encontradas.")
    else:
        os.environ["LD_LIBRARY_PATH"] = ":".join(extra) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        print(f"🔧  CUDA libs: {', '.join(extra)}")

_setup_cuda()

# ── 0.5 Forçar carga da libcublas ─────────────────────────────────────────────
import ctypes
def _force_load_cublas():
    # Procura em todos os diretórios adicionados ao LD_LIBRARY_PATH
    for path in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        lib_path = os.path.join(path, "libcublas.so.12")
        if os.path.exists(lib_path):
            try:
                ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                print(f"✅ libcublas carregada de {lib_path}")
                return
            except Exception as e:
                print(f"⚠️  Falha ao carregar {lib_path}: {e}")
    print("⚠️  libcublas.so.12 não encontrada ou não pôde ser carregada")
_force_load_cublas()

# ── 1. Imports ────────────────────────────────────────────────────────────────
import numpy as np
import sounddevice as sd
import pyperclip
from pynput import keyboard as kb
from faster_whisper import WhisperModel


# ── 2. Config ─────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16_000
TRIGGER_VK  = 82     # tecla R (invariante ao Shift)

# ── 3. Whisper ────────────────────────────────────────────────────────────────
print("⏳  Carregando modelo Whisper medium (GPU int8) …")
model = WhisperModel("medium", device="cuda", compute_type="int8")
print("✅  Modelo carregado.\n")

# ── 4. Beeps ──────────────────────────────────────────────────────────────────
def _beep(freq, dur=0.18, vol=0.35):
    t    = np.linspace(0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    wave = (vol * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    fl   = int(SAMPLE_RATE * 0.03)
    wave[-fl:] *= np.linspace(1.0, 0.0, fl)
    sd.play(wave, samplerate=SAMPLE_RATE); sd.wait()

def play_start(): _beep(660, 0.12); _beep(880, 0.15)
def play_stop():  _beep(880, 0.12); _beep(440, 0.20)

# ── 5. Recorder ───────────────────────────────────────────────────────────────
class Recorder:
    def __init__(self):
        self._chunks = []
        self._stream = None
        self.recording = False
        self._lock = threading.Lock()

    def _cb(self, indata, frames, t, status):
        if status: print(f"[áudio] {status}", file=sys.stderr)
        with self._lock:
            if self.recording:
                self._chunks.append(indata.copy())

    def start(self):
        if self.recording: return
        with self._lock:
            self._chunks.clear()
            self.recording = True
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=self._cb)
        self._stream.start()
        print("🔴  Gravando …")

    def stop(self):
        if not self.recording: return np.array([], dtype=np.float32)
        with self._lock: self.recording = False
        if self._stream:
            self._stream.stop(); self._stream.close(); self._stream = None
        with self._lock:
            if not self._chunks: return np.array([], dtype=np.float32)
            audio = np.concatenate(self._chunks, axis=0).flatten()
        print(f"⏹️   Parado. {len(audio)/SAMPLE_RATE:.1f}s capturados.")
        return audio

# ── 6. Transcrição ────────────────────────────────────────────────────────────
# ── 6. Transcrição ────────────────────────────────────────────────────────────
def transcribe(audio):
    if audio.size == 0:
        return ""
    print("🧠  Transcrevendo (português/inglês, sem VAD) …")
    segs, info = model.transcribe(
        audio,
        beam_size=5,
        task="transcribe",
        language=None,
        condition_on_previous_text=False,   # <--- NOVO: cada segmento é independente
        initial_prompt="The audio switches between Portuguese and English. Transcribe each sentence exactly as spoken. Examples: 'Olá, tudo bem?' -> keep Portuguese; 'Hello, how are you?' -> keep English. Never translate."
    )
    texts = []
    for s in segs:
        tag = f"[{s.language}] " if getattr(s, "language", None) else ""
        print(f"  {tag}{s.text.strip()}")
        texts.append(s.text.strip())
    print(f"\n📋  Idioma predominante no áudio: {info.language} ({info.language_probability:.0%})")
    return " ".join(texts)

# ── 7. Hotkey listener ────────────────────────────────────────────────────────
def _is_ctrl(k):  return k in (kb.Key.ctrl, kb.Key.ctrl_l, kb.Key.ctrl_r)
def _is_shift(k): return k in (kb.Key.shift, kb.Key.shift_l, kb.Key.shift_r)
def _is_r(k):     return isinstance(k, kb.KeyCode) and k.vk == TRIGGER_VK

def start_hotkey_listener(trigger_event):
    ctrl_held = shift_held = r_held = False

    def on_press(key):
        nonlocal ctrl_held, shift_held, r_held
        if _is_ctrl(key):   ctrl_held  = True
        elif _is_shift(key): shift_held = True
        elif _is_r(key):
            if not r_held:
                r_held = True
                if ctrl_held and shift_held:
                    trigger_event.set()

    def on_release(key):
        nonlocal ctrl_held, shift_held, r_held
        if _is_ctrl(key):    ctrl_held  = False
        elif _is_shift(key): shift_held = False
        elif _is_r(key):     r_held     = False

    lst = kb.Listener(on_press=on_press, on_release=on_release)
    lst.daemon = True
    lst.start()
    return lst

# ── 8. Main ───────────────────────────────────────────────────────────────────
def main():
    recorder = Recorder()
    trigger  = threading.Event()

    print("⌨️   Hotkey: Ctrl+Shift+R  →  iniciar / parar gravação")
    print("⌨️   Sair:   Ctrl+C\n")

    start_hotkey_listener(trigger)

    try:
        while True:
            trigger.wait()
            trigger.clear()

            if not recorder.recording:
                play_start()
                recorder.start()
            else:
                play_stop()
                audio = recorder.stop()
                if audio.size == 0:
                    print("⚠️   Nenhum áudio capturado.\n"); continue
                text = transcribe(audio)
                if not text:
                    print("⚠️   Transcrição vazia.\n"); continue
                pyperclip.copy(text)
                print(f"\n✅  Copiado:\n{'-'*60}\n{text}\n{'-'*60}\n")

    except KeyboardInterrupt:
        print("\n👋  Encerrando …")
        if recorder.recording: recorder.stop()
        sys.exit(0)

if __name__ == "__main__":
    main()