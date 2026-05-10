#!/usr/bin/env python3
# main.py
# ============================================================================
# InZ (인지) 데모
#
# 실행:
#   python main.py             ← 마이크 실시간 입력
#   python main.py --dummy     ← 더미 입력 (마이크 없을 때)
#   python main.py --test      ← 자모음 임베딩 테스트
#
# 키 입력 (실행 중):
#   r  → reward  (보상: 이 패턴 강화)
#   p  → punish  (페널티: 이 패턴 약화)
#   q  → 종료
# ============================================================================

import sys
import time
import argparse
import threading
import torch
import torch.nn.functional as F

from inz.core import InZGraph, InZConfig
from inz.jamo import map_vector, JAMO_KEYS, JAMO_MATRIX, get_vector
from inz.feature_extractor import MicStream, extract

# ============================================================================
# 설정
# ============================================================================

CFG = InZConfig(
    n_input=10,
    n_process=200,
    n_output=10,
    dim=10,
    edge_density=0.05,
    trace_decay=0.90,
    lr_reward=0.01,
    lr_penalty=0.02,
    feedback_alpha=0.30,
    device="cpu",
)

STEP_INTERVAL = 0.023  # 약 23ms (실시간 23ms 청크와 동기화)
OUTPUT_THRESHOLD = 0.35  # 자모음 매핑 최소 유사도


# ============================================================================
# 테스트: 자모음 임베딩 확인
# ============================================================================


def test_embeddings():
    print("\n[InZ] 자모음 임베딩 테스트")
    print("─" * 50)

    # 모든 자모음 쌍 유사도 샘플
    test_pairs = [
        ("ㅏ", "ㅓ"),  # 비슷한 모음
        ("ㅏ", "ㅣ"),  # 다른 모음
        ("ㄱ", "ㅋ"),  # 평음/격음
        ("ㄱ", "ㄲ"),  # 평음/된소리
        ("ㄱ", "ㅏ"),  # 자음/모음
        ("ㅎ", "ㅅ"),  # 무성 마찰음
    ]

    for a, b in test_pairs:
        va = get_vector(a)
        vb = get_vector(b)
        sim = F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item()
        print(f"  cos({a}, {b}) = {sim:.3f}")

    print()

    # 각 자모음의 가장 가까운 이웃
    print("  가장 가까운 이웃:")
    for jamo in ["ㅏ", "ㅣ", "ㄱ", "ㅎ", "ㄴ"]:
        vec = get_vector(jamo)
        sims = F.cosine_similarity(vec.unsqueeze(0), JAMO_MATRIX, dim=1)
        sims[JAMO_KEYS.index(jamo)] = -1  # 자기 자신 제외
        best = JAMO_KEYS[sims.argmax().item()]
        print(f"    {jamo} → {best} ({sims.max().item():.3f})")

    print()


# ============================================================================
# 더미 입력 생성 (마이크 없을 때)
# ============================================================================

_DUMMY_SEQUENCE = [
    "ㅇ",
    "ㅏ",
    "ㄴ",  # 안
    "ㄴ",
    "ㅕ",
    "ㅇ",  # 녕
    "ㅎ",
    "ㅏ",
    "ㅅ",  # 하
    "ㅅ",
    "ㅔ",  # 세
    "ㅇ",
    "ㅛ",  # 요
    "<silence>",
    "<silence>",
]

_dummy_idx = 0


def get_dummy_signal() -> torch.Tensor:
    global _dummy_idx
    jamo = _DUMMY_SEQUENCE[_dummy_idx % len(_DUMMY_SEQUENCE)]
    _dummy_idx += 1

    vec = get_vector(jamo).clone()
    vec[9] = 0.0  # 출처 = 사용자
    vec = F.normalize(vec, dim=0)

    # 약간의 노이즈 추가 (실제 신호 모사)
    noise = torch.randn(10) * 0.05
    vec = F.normalize(vec + noise, dim=0)
    return vec


# ============================================================================
# 메인 루프
# ============================================================================


class InZDemo:
    def __init__(self, dummy: bool = False):
        self.graph = InZGraph(CFG)
        self.dummy = dummy
        self.running = False
        self.current_output = ""
        self.full_text = []

        if not dummy:
            self.mic = MicStream()
        else:
            self.mic = None
            print("[InZ] 더미 입력 모드")

        print(f"[InZ] 초기화 완료 | 뉴런: {self.graph.N} | 엣지: {self.graph.E}")

    def _get_signal(self) -> torch.Tensor:
        if self.dummy:
            return get_dummy_signal()
        else:
            return self.mic.latest()

    def _render(self, jamo: str):
        """실시간 텍스트 출력 (수정 가능한 형태)."""
        if jamo and jamo != "<silence>":
            self.current_output += jamo
            # 실시간으로 같은 줄에 업데이트
            print(f"\r  출력: {self.current_output}", end="", flush=True)

    def _run_loop(self):
        """메인 신호 전파 루프."""
        while self.running:
            t0 = time.perf_counter()

            # 신호 획득 → InZ step → 자모음 매핑
            signal = self._get_signal()
            output = self.graph.step(signal)
            jamo = map_vector(output, threshold=OUTPUT_THRESHOLD)

            self._render(jamo)

            # 스텝 간격 유지
            elapsed = time.perf_counter() - t0
            sleep = max(0.0, STEP_INTERVAL - elapsed)
            time.sleep(sleep)

    def start(self):
        self.running = True

        if self.mic:
            self.mic.start()

        print("\n[InZ] 실행 중... (r=보상 / p=페널티 / Enter=줄바꿈 / q=종료)")
        print("─" * 50)

        loop_thread = threading.Thread(target=self._run_loop, daemon=True)
        loop_thread.start()

        # 키 입력 처리 (메인 스레드)
        try:
            while self.running:
                cmd = input()
                if cmd == "q":
                    self.running = False
                elif cmd == "r":
                    self.graph.reward()
                    print("\n  [보상 ✓]", flush=True)
                elif cmd == "p":
                    self.graph.punish()
                    print("\n  [페널티 ✗]", flush=True)
                elif cmd == "":
                    # 줄바꿈 → 현재 출력 확정, 새 줄 시작
                    print(f"\n  확정: {self.current_output}")
                    self.full_text.append(self.current_output)
                    self.current_output = ""
                elif cmd == "s":
                    stats = self.graph.stats()
                    print(f"\n  stats: {stats}")
        except (KeyboardInterrupt, EOFError):
            self.running = False

        self.stop()

    def stop(self):
        self.running = False
        if self.mic:
            self.mic.stop()

        if self.full_text:
            print("\n  전체 출력:")
            for line in self.full_text:
                print(f"    {line}")

        print("\n[InZ] 종료")


# ============================================================================
# 진입점
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description="InZ (인지) 데모")
    parser.add_argument("--dummy", action="store_true", help="더미 입력 모드")
    parser.add_argument("--test", action="store_true", help="임베딩 테스트만 실행")
    args = parser.parse_args()

    print()
    print("  ██╗███╗   ██╗███████╗")
    print("  ██║████╗  ██║╚══███╔╝")
    print("  ██║██╔██╗ ██║  ███╔╝ ")
    print("  ██║██║╚██╗██║ ███╔╝  ")
    print("  ██║██║ ╚████║███████╗")
    print("  ╚═╝╚═╝  ╚═══╝╚══════╝")
    print("  인지  —  ZeroMind Research")
    print()

    if args.test:
        test_embeddings()
        return

    demo = InZDemo(dummy=args.dummy)
    demo.start()


if __name__ == "__main__":
    main()
