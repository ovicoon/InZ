# inz/core.py
# ============================================================================
# InZ (인지) — Non-Layered Signal Graph
#
# 설계 원칙:
#   - Python은 제어만, 계산은 전부 Tensor
#   - for 루프 없음 (hot path)
#   - Sparse 엣지 구조
#   - 벡터화된 신호 전파
#   - Eligibility Trace 기반 실시간 학습
# ============================================================================

import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class InZConfig:
    n_input: int = 10  # 입력 뉴런 수 (= 벡터 차원 수)
    n_process: int = 200  # 처리 뉴런 수
    n_output: int = 10  # 출력 뉴런 수 (= 벡터 차원 수)
    dim: int = 10  # 벡터 차원 (조음 파라미터 수)
    edge_density: float = 0.05  # process↔process 연결 밀도
    trace_decay: float = 0.90  # eligibility trace 감쇠율
    lr_reward: float = 0.01  # 보상 학습률
    lr_penalty: float = 0.02  # 페널티 학습률
    feedback_alpha: float = 0.30  # 피드백 루프 강도
    device: str = "cpu"


class InZGraph:
    """
    Non-Layered Signal Graph.

    뉴런 구성:
        [0      .. n_input)            ← 입력 뉴런
        [n_input .. n_input+n_process) ← 처리 뉴런
        [n_input+n_process .. N)       ← 출력 뉴런

    엣지:
        input → process
        process ↔ process  (sparse, 순환 허용)
        process → output

    모든 hot-path 연산은 Tensor 연산. for 루프 없음.
    """

    def __init__(self, cfg: InZConfig = InZConfig()):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        N = cfg.n_input + cfg.n_process + cfg.n_output
        self.N = N
        self.p0 = cfg.n_input  # process 시작 인덱스
        self.o0 = cfg.n_input + cfg.n_process  # output 시작 인덱스

        # ── 뉴런 활성화 벡터 (N, dim) ─────────────────────────────────────
        self.neuron_vecs: torch.Tensor = F.normalize(
            torch.randn(N, cfg.dim, device=self.device), dim=1
        )

        # process + output 뉴런만 업데이트 (input은 외부에서 직접 세팅)
        # (N, 1) bool mask
        self.update_mask: torch.Tensor = torch.zeros(
            N, 1, dtype=torch.bool, device=self.device
        )
        self.update_mask[self.p0 :] = True

        # ── 엣지 (sparse) ──────────────────────────────────────────────────
        self._build_edges()

        # ── Eligibility Trace (E,) ─────────────────────────────────────────
        self.traces: torch.Tensor = torch.zeros(self.E, device=self.device)

        # ── 피드백: 이전 출력벡터 (dim,) ──────────────────────────────────
        self.prev_output: torch.Tensor = torch.zeros(cfg.dim, device=self.device)

    # =========================================================================
    # 엣지 초기화 — 완전 벡터화 (루프 없음)
    # =========================================================================

    def _build_edges(self):
        cfg = self.cfg
        dev = self.device
        p0, o0, N = self.p0, self.o0, self.N

        # ── input → process ──────────────────────────────────────────────
        # 각 입력 뉴런이 process 뉴런의 20%에 연결
        k_ip = max(1, cfg.n_process // 5)
        # (n_input, n_process) 랜덤 순열 → 상위 k_ip 선택 (벡터화)
        rand_ip = torch.rand(cfg.n_input, cfg.n_process, device=dev)
        top_ip = rand_ip.argsort(dim=1)[:, :k_ip]  # (n_input, k_ip)
        ip_src = torch.arange(cfg.n_input, device=dev).repeat_interleave(k_ip)
        ip_dst = top_ip.flatten() + p0

        # ── process ↔ process ─────────────────────────────────────────────
        n_pp = max(1, int(cfg.n_process**2 * cfg.edge_density))
        pp_src = torch.randint(p0, o0, (n_pp,), device=dev)
        pp_dst = torch.randint(p0, o0, (n_pp,), device=dev)

        # ── process → output ──────────────────────────────────────────────
        # 각 출력 뉴런이 process 뉴런의 50%에서 입력 받음
        k_po = max(1, cfg.n_process // 2)
        rand_po = torch.rand(cfg.n_output, cfg.n_process, device=dev)
        top_po = rand_po.argsort(dim=1)[:, :k_po]  # (n_output, k_po)
        po_dst = torch.arange(o0, N, device=dev).repeat_interleave(k_po)
        po_src = top_po.flatten() + p0

        # ── 합치기 ────────────────────────────────────────────────────────
        self.edge_src: torch.Tensor = torch.cat([ip_src, pp_src, po_src])
        self.edge_dst: torch.Tensor = torch.cat([ip_dst, pp_dst, po_dst])
        self.E: int = self.edge_src.shape[0]

        # 엣지 단위벡터 (E, dim)
        self.edge_vecs: torch.Tensor = F.normalize(
            torch.randn(self.E, cfg.dim, device=dev), dim=1
        )

        # scatter_add_를 위한 인덱스 — 미리 계산 (E, dim)
        self.scatter_idx: torch.Tensor = self.edge_dst.unsqueeze(1).expand(-1, cfg.dim)

    # =========================================================================
    # 신호 전파 (forward step)
    # =========================================================================

    @torch.no_grad()
    def step(self, user_signal: torch.Tensor) -> torch.Tensor:
        """
        한 스텝 신호 전파.

        Args:
            user_signal: (dim,) 단위벡터, source 차원 = 0.0 (사용자)

        Returns:
            output: (dim,) 단위벡터, source 차원 = 1.0 (시스템)
        """
        cfg = self.cfg

        # ── 피드백 합성 ────────────────────────────────────────────────────
        # 사용자 신호 + 이전 출력 (피드백 루프 = "생각")
        combined = user_signal + cfg.feedback_alpha * self.prev_output
        norm = combined.norm()
        combined = combined / norm.clamp(min=1e-8)

        # 입력 뉴런 전체를 combined으로 세팅 (브로드캐스트, 루프 없음)
        self.neuron_vecs[: self.p0] = combined.unsqueeze(0).expand(cfg.n_input, -1)

        # ── 벡터화된 신호 전파 ────────────────────────────────────────────

        # 모든 엣지의 소스 뉴런 벡터: (E, dim)
        src_vecs = self.neuron_vecs[self.edge_src]

        # 코사인 유사도 → 신호 강도: (E,)
        strengths = F.cosine_similarity(self.edge_vecs, src_vecs, dim=1)

        # 가중 신호: (E, dim)
        weighted = strengths.unsqueeze(1) * src_vecs

        # 목적지 뉴런에 scatter_add: (N, dim)
        new_vecs = torch.zeros(self.N, cfg.dim, device=self.device)
        new_vecs.scatter_add_(0, self.scatter_idx, weighted)

        # 신호를 받은 뉴런만 정규화 후 업데이트
        recv_norm = new_vecs.norm(dim=1, keepdim=True)  # (N, 1)
        has_signal = recv_norm > 1e-8  # (N, 1) bool
        normalized = new_vecs / recv_norm.clamp(min=1e-8)

        # 입력 뉴런은 건드리지 않음
        should_update = has_signal & self.update_mask  # (N, 1) bool
        self.neuron_vecs = torch.where(
            should_update.expand(-1, cfg.dim), normalized, self.neuron_vecs
        )

        # ── Eligibility Trace 업데이트 ────────────────────────────────────
        # trace = trace * decay + |강도|  (절댓값: 억제도 기록)
        self.traces = self.traces * cfg.trace_decay + strengths.detach().abs()

        # ── 출력 계산 ─────────────────────────────────────────────────────
        # output 뉴런들의 벡터 평균 → 출력 벡터
        output = self.neuron_vecs[self.o0 :].mean(dim=0)  # (dim,)
        output_norm = output.norm()
        output = output / output_norm.clamp(min=1e-8)

        # 출처 차원(9)을 1.0으로 (시스템 출력)
        output = output.clone()
        output[9] = 1.0
        output = F.normalize(output, dim=0)

        self.prev_output = output.detach()
        return output

    # =========================================================================
    # 학습: 보상 / 페널티
    # =========================================================================

    @torch.no_grad()
    def reward(self):
        """
        보상: 엣지 벡터를 소스 신호 방향으로 당김.
        trace가 클수록 (최근에 많이 쓰인 엣지) 더 강하게 당김.
        """
        src_vecs = self.neuron_vecs[self.edge_src]
        delta = self.cfg.lr_reward * self.traces.unsqueeze(1) * src_vecs
        self.edge_vecs = F.normalize(self.edge_vecs + delta, dim=1)

    @torch.no_grad()
    def punish(self):
        """
        페널티: 엣지 벡터를 소스 신호 반대 방향으로 밀기.
        trace가 클수록 더 강하게 밀림.
        """
        src_vecs = self.neuron_vecs[self.edge_src]
        delta = self.cfg.lr_penalty * self.traces.unsqueeze(1) * src_vecs
        self.edge_vecs = F.normalize(self.edge_vecs - delta, dim=1)

    # =========================================================================
    # 유틸
    # =========================================================================

    @torch.no_grad()
    def reset(self):
        """뉴런 활성화 및 trace 초기화 (엣지 벡터는 유지 — 학습 보존)."""
        self.neuron_vecs = F.normalize(
            torch.randn(self.N, self.cfg.dim, device=self.device), dim=1
        )
        self.traces.zero_()
        self.prev_output.zero_()

    @torch.no_grad()
    def save(self, path: str):
        torch.save(
            {
                "edge_vecs": self.edge_vecs,
                "edge_src": self.edge_src,
                "edge_dst": self.edge_dst,
                "cfg": self.cfg,
            },
            path,
        )
        print(f"[InZ] Saved → {path}")

    @classmethod
    def load(cls, path: str) -> "InZGraph":
        data = torch.load(path, map_location="cpu")
        graph = cls(data["cfg"])
        graph.edge_vecs = data["edge_vecs"]
        graph.edge_src = data["edge_src"]
        graph.edge_dst = data["edge_dst"]
        graph.E = graph.edge_src.shape[0]
        graph.scatter_idx = graph.edge_dst.unsqueeze(1).expand(-1, graph.cfg.dim)
        print(f"[InZ] Loaded ← {path}")
        return graph

    def stats(self) -> dict:
        return {
            "neurons": self.N,
            "edges": self.E,
            "dim": self.cfg.dim,
            "trace_mean": self.traces.mean().item(),
            "trace_max": self.traces.max().item(),
        }
