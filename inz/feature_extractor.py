# inz/feature_extractor.py
# ============================================================================
# 실시간 마이크 입력 → 10차원 조음 벡터
#
# 파이프라인:
#   raw audio (numpy) → F0, F1, F2, ZCR, RMS → Maeda 9차원 + source(0.0)
#   → 정규화 → 단위벡터 (torch.Tensor)
#
# NaN/에러에 강건하게 설계.
# ============================================================================

import numpy as np
import torch
import torch.nn.functional as F

try:
    import librosa

    _LIBROSA_OK = True
except ImportError:
    _LIBROSA_OK = False
    print("[InZ] librosa 없음 → 더미 특징 추출 모드")

SAMPLE_RATE = 22050
CHUNK_SIZE = 2048  # ~93ms (짧으면 F0 추정 불안정)
SILENCE_RMS = 1e-4  # 이 이하는 침묵으로 처리

# 정규화 범위
F0_MAX = 400.0  # Hz
F1_MAX = 900.0  # Hz
F1_MIN = 200.0  # Hz
F2_MAX = 2500.0  # Hz
F2_MIN = 700.0  # Hz
RMS_MAX = 0.30


def _safe_f0(chunk: np.ndarray, sr: int) -> float:
    """F0 추출. NaN 안전 처리."""
    try:
        f0_arr, _, _ = librosa.pyin(
            chunk, fmin=50, fmax=500, sr=sr, frame_length=CHUNK_SIZE
        )
        if f0_arr is None or np.all(np.isnan(f0_arr)):
            return 0.0
        val = float(np.nanmean(f0_arr))
        return 0.0 if np.isnan(val) else val
    except Exception:
        return 0.0


def _safe_formants(chunk: np.ndarray, sr: int) -> tuple[float, float]:
    """LPC로 F1, F2 추출. 에러 안전 처리."""
    try:
        lpc = librosa.lpc(chunk, order=10)
        roots = np.roots(lpc)
        roots = roots[np.imag(roots) > 0]
        freqs = np.sort(np.angle(roots) * sr / (2 * np.pi))
        freqs = freqs[freqs > 0]
        f1 = float(freqs[0]) if len(freqs) > 0 else 0.0
        f2 = float(freqs[1]) if len(freqs) > 1 else 0.0
        return f1, f2
    except Exception:
        return 0.0, 0.0


def extract(chunk: np.ndarray, sr: int = SAMPLE_RATE) -> torch.Tensor:
    """
    raw audio chunk → (10,) 단위벡터 (torch.Tensor)

    차원:
        0: jaw         (턱)
        1: t_dorsum    (혀등 위치)
        2: t_shape     (혀등 모양)
        3: t_tip       (혀끝)
        4: lip_open    (입술 개방)
        5: lip_prot    (입술 돌출)
        6: larynx      (후두 높이)
        7: voiced      (유성여부)
        8: intensity   (음량)
        9: source      (출처=0.0, 사용자)
    """
    chunk = chunk.flatten().astype(np.float32)

    # ── 기본 신호 특성 ────────────────────────────────────────────────────
    rms = float(np.sqrt(np.mean(chunk**2)))

    # 침묵 → 영벡터
    if rms < SILENCE_RMS:
        return torch.zeros(10)

    # ZCR → 유/무성 판별
    zcr = float(np.mean(np.abs(np.diff(np.sign(chunk)))) / 2)
    voiced = 1.0 if (zcr < 0.15 and rms > SILENCE_RMS * 3) else 0.0

    if not _LIBROSA_OK:
        # librosa 없을 때 더미
        vec = torch.tensor(
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.5, voiced, min(rms / RMS_MAX, 1.0), 0.0]
        )
        return F.normalize(vec, dim=0)

    # ── F0, F1, F2 ────────────────────────────────────────────────────────
    f0 = _safe_f0(chunk, sr)
    f1, f2 = _safe_formants(chunk, sr)

    # ── Maeda 9차원 매핑 ──────────────────────────────────────────────────

    # 0: 턱 (jaw) — F1이 높을수록(혀 낮을수록) jaw open
    jaw = float(np.clip((f1 - F1_MIN) / (F1_MAX - F1_MIN), 0.0, 1.0))

    # 1: 혀등 위치 — F2 높을수록 앞쪽
    t_dorsum = float(np.clip((f2 - F2_MIN) / (F2_MAX - F2_MIN), 0.0, 1.0))

    # 2: 혀등 모양 — 앞혀 고모음일수록 볼록
    t_shape = float(np.clip(t_dorsum * (1.0 - jaw), 0.0, 1.0))

    # 3: 혀끝 — 고F2 + 저F1 → 혀끝 관여 높음
    t_tip = float(np.clip(t_dorsum * 0.7 + (1.0 - jaw) * 0.3, 0.0, 1.0))

    # 4: 입술 개방 — jaw와 유사 (단 자음에서 독립적)
    lip_open = float(np.clip(jaw * 0.9, 0.0, 1.0))

    # 5: 입술 돌출 — 후설 원순모음 (F2 낮음, voiced)
    lip_prot = float(np.clip((1.0 - t_dorsum) * voiced, 0.0, 1.0))

    # 6: 후두 높이 — F0와 비례
    larynx = float(np.clip(f0 / F0_MAX, 0.0, 1.0))

    # 7: 유성 여부
    # (이미 계산됨)

    # 8: 음량
    intensity = float(np.clip(rms / RMS_MAX, 0.0, 1.0))

    # 9: 출처 = 0.0 (사용자 입력)
    source = 0.0

    vec = torch.tensor(
        [
            jaw,
            t_dorsum,
            t_shape,
            t_tip,
            lip_open,
            lip_prot,
            larynx,
            voiced,
            intensity,
            source,
        ],
        dtype=torch.float32,
    )

    norm = vec.norm()
    if norm < 1e-8:
        return torch.zeros(10)

    return vec / norm


# ============================================================================
# 실시간 마이크 스트림 (sounddevice)
# ============================================================================


class MicStream:
    """
    실시간 마이크 → 10차원 조음벡터 큐.

    사용:
        stream = MicStream()
        stream.start()
        vec = stream.latest()   # 최신 벡터 (non-blocking)
        stream.stop()
    """

    def __init__(self, sr: int = SAMPLE_RATE, chunk: int = CHUNK_SIZE):
        self.sr = sr
        self.chunk = chunk
        self._vec = torch.zeros(10)
        self._sd = None
        self._stream = None

    def _callback(self, indata, frames, time, status):
        """sounddevice 콜백 — 별도 스레드에서 호출됨."""
        self._vec = extract(indata, self.sr)

    def start(self):
        try:
            import sounddevice as sd

            self._stream = sd.InputStream(
                samplerate=self.sr,
                channels=1,
                blocksize=self.chunk,
                callback=self._callback,
            )
            self._stream.start()
            print("[InZ] 마이크 스트림 시작")
        except Exception as e:
            print(f"[InZ] 마이크 시작 실패: {e}")
            print("[InZ] 더미 입력 모드로 전환")

    def latest(self) -> torch.Tensor:
        """최신 벡터 반환 (non-blocking)."""
        return self._vec.clone()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            print("[InZ] 마이크 스트림 종료")
