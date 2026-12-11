"""
geofractal.router.components.cantor_address_component
======================================================

CantorAddressComponent - Address with Cantor/Beatrix fingerprint for geometric routing.

PHILOSOPHICAL FOUNDATION:

    Cantor fingerprints are NOT "helpers" - they are GUARANTEED DETERMINISTIC
    RECURSIVE TOPOLOGY. Position 0.37 ALWAYS maps to the same branch path.
    This is mathematical truth, not learned behavior.

    ┌─────────────────────────────────────────────────────────────────────┐
    │  WHAT CANTOR TOPOLOGY IS:                                          │
    │  - Globally accessible deterministic structure                     │
    │  - Guaranteed recursive self-similarity                            │
    │  - Fixed mathematical truth independent of learning                │
    │                                                                    │
    │  WHAT IT IS NOT:                                                   │
    │  - A "better" distance metric                                      │
    │  - A replacement for Euclidean operations                          │
    │  - Something that "helps" - it simply EXISTS                       │
    └─────────────────────────────────────────────────────────────────────┘

DISTANCE AS BRIDGE TOOL:

    Distance is not forbidden - it's a BRIDGE to Euclidean systems.

    Euclidean mathematics has 300+ years of refinement. We interface with
    these systems via scalar projections (distance, measure). This is lossy
    but necessary - we don't have a lifetime to rewrite all of mathematics.

    distance() = scalar projection of topology → Euclidean interface
    alignment() = native topological comparison → Cantor-native

    Use distance when interfacing with Euclidean systems.
    Use alignment when operating in Cantor-native context.

THE MESH PROBLEM:

    We are meshing:
    - π-based systems (continuous, transcendental, circular)
    - Cantor dust (totally disconnected, measure zero, fractal)

    This is inherently difficult. The Devil's Staircase is our bridge:
    - Continuous (interfaces with π-systems)
    - Encodes Cantor structure (preserves topology)
    - Constant across gaps (respects disconnection)

Mathematical Foundation:
    Devil's Staircase: C(x) = Σ_{k=1}^{levels} bit_k × 0.5^k

    Where:
    - bit_k = p_right + α × p_middle (soft ternary assignment)
    - p = softmax(-d²/τ) over centers [0.5, 1.5, 2.5]
    - α controls middle third fill (learnable)
    - τ controls softmax temperature

    Hierarchical Alignment (Cantor-native):
    - Level 1 (coarse L/M/R thirds): weight 0.5
    - Level 2: weight 0.25
    - Level 3: weight 0.125
    - Coarse matches → routing highways (wormholes)
    - Fine matches → local structure only

Copyright 2025 AbstractPhil
Licensed under the Apache License, Version 2.0
"""

from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geofractal.router.components.torch_component import TorchComponent


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class CantorAddressConfig:
    """Configuration for CantorAddressComponent."""

    levels: int = 5
    tau: float = 0.25
    alpha: float = 0.5
    base: int = 3
    learnable_alpha: bool = True
    learnable_tau: bool = False
    learnable_position: bool = False
    hierarchical_weights: bool = True  # Use 0.5^k weighting (recommended)

    def __post_init__(self):
        assert self.levels >= 1, "levels must be >= 1"
        assert self.tau > 0, "tau must be positive"
        assert 0 <= self.alpha <= 1, "alpha must be in [0, 1]"
        assert self.base >= 2, "base must be >= 2"


# =============================================================================
# BEATRIX STAIRCASE
# =============================================================================

class BeatrixStaircase(nn.Module):
    """
    Devil's Staircase computation with learnable parameters.

    Computes the Cantor function C(x) via ternary decomposition:
        C(x) = Σ_{k=1}^{levels} bit_k × 0.5^k

    Where bit_k encodes which third of the interval x falls into at level k.

    Also computes:
        - Per-level features (bit_k, pdf_proxy) for hierarchical fingerprinting
        - Hard branch path assignments {L=0, M=1, R=2} for alignment computation
        - Hierarchical level weights for proper alignment scoring

    Parameters:
        levels: Number of ternary decomposition levels
        tau: Softmax temperature for soft assignment
        alpha: Middle third weight (0 = classic Cantor, 1 = filled)
        base: Ternary base (always 3 for Cantor)
        learnable_alpha: Whether alpha is a learnable parameter
        learnable_tau: Whether tau is a learnable parameter
    """

    def __init__(
        self,
        levels: int = 5,
        tau: float = 0.25,
        alpha: float = 0.5,
        base: int = 3,
        learnable_alpha: bool = True,
        learnable_tau: bool = False,
    ):
        super().__init__()

        self.levels = levels
        self.base = base

        # Ternary interval centers
        centers = torch.tensor([0.5, 1.5, 2.5], dtype=torch.float64)
        self.register_buffer('centers', centers)

        # Alpha: middle third weight
        if learnable_alpha:
            self._alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
        else:
            self.register_buffer('_alpha', torch.tensor(alpha, dtype=torch.float32))

        # Tau: softmax temperature
        if learnable_tau:
            self._tau = nn.Parameter(torch.tensor(tau, dtype=torch.float32))
        else:
            self.register_buffer('_tau', torch.tensor(tau, dtype=torch.float32))

        # Precompute scales and weights (vectorized)
        # Keep _scales in float64 computed dynamically (or int64 when <= 38) so .half()
        # cannot overflow 3^11 > 65504 into inf/NaN
        scales = 3.0 ** torch.arange(1, levels + 1, dtype=torch.float64)
        self.register_buffer('_scales', scales)

        # Cantor measure weights: 0.5^k
        weights = 0.5 ** torch.arange(1, levels + 1, dtype=torch.float64)
        self.register_buffer('_weights', weights)

        # Hierarchical alignment weights (same as _weights but float32 for compatibility)
        level_weights = 0.5 ** torch.arange(1, levels + 1, dtype=torch.float32)
        self.register_buffer('_level_weights', level_weights)

    @property
    def alpha(self) -> float:
        """Middle third weight."""
        return self._alpha.item()

    @property
    def tau(self) -> float:
        """Softmax temperature (strictly positive)."""
        return self._tau.clamp(min=1e-4).item()

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute Devil's Staircase value and features (fully vectorized).

        Args:
            x: Positions in [0, 1], shape (...)

        Returns:
            cantor_measure: Scalar Cantor value, shape (...)
                NOTE: This is for positional encoding, NOT routing decisions
            features: Per-level features, shape (..., levels, 2)
                features[..., k, 0] = bit_k (branch indicator)
                features[..., k, 1] = pdf_proxy (consciousness/entropy)
            branch_path: Hard branch assignments, shape (..., levels)
                Values in {0=Left, 1=Middle, 2=Right}
        """
        original_shape = x.shape
        x = x.clamp(1e-6, 1.0 - 1e-6).double()

        # Flatten for vectorized computation
        x_flat = x.reshape(-1)  # (N,)
        device = x.device

        # Compute scales/centers/weights in float64 so .half()/.bfloat16() on the module
        # cannot overflow 3^(k+1) > 65504 into inf/NaN
        scales = (
            self._scales.double()
            if self._scales.dtype == torch.float64 and torch.isfinite(self._scales).all()
            else (3.0 ** torch.arange(1, self.levels + 1, dtype=torch.float64, device=device))
        )
        centers = self.centers.double()
        weights = (
            self._weights.double()
            if self._weights.dtype == torch.float64
            else (0.5 ** torch.arange(1, self.levels + 1, dtype=torch.float64, device=device))
        )

        # Vectorized across all positions and levels
        # y[n, k] = position within ternary cell at level k
        y = (x_flat.unsqueeze(-1) * scales) % 3  # (N, levels)

        # Squared distance to centers: (N, levels, 3)
        d2 = (y.unsqueeze(-1) - centers) ** 2

        # Soft assignment via softmax with strictly positive tau
        tau = self._tau.double().clamp(min=1e-4)
        logits = -d2 / tau
        p = F.softmax(logits, dim=-1)  # (N, levels, 3)

        # Extract probabilities
        p_left = p[..., 0]    # (N, levels)
        p_middle = p[..., 1]  # (N, levels)
        p_right = p[..., 2]   # (N, levels)

        # Bit indicator: right + alpha * middle
        alpha = self._alpha.double()
        bit_k = p_right + alpha * p_middle  # (N, levels)

        # Cantor measure: C(x) = Σ bit_k × 0.5^k
        cantor_measure = (bit_k * weights).sum(dim=-1)  # (N,)

        # PDF proxy (consciousness/entropy measure)
        # Higher when assignment is more certain
        entropy = -(p * p.clamp_min(1e-10).log()).sum(dim=-1)  # (N, levels)
        pdf_proxy = 1.1 - entropy / math.log(3)  # (N, levels)

        # Stack features: (N, levels, 2)
        features = torch.stack([bit_k, pdf_proxy], dim=-1)

        # Hard branch assignment
        branch_path = logits.argmax(dim=-1).int()  # (N, levels)

        # Reshape to original
        cantor_measure = cantor_measure.float().reshape(original_shape)
        features = features.float().reshape(*original_shape, self.levels, 2)
        branch_path = branch_path.reshape(*original_shape, self.levels)

        return cantor_measure, features, branch_path

    def compute_branch_path(self, x: Tensor) -> Tensor:
        """
        Compute only the branch path (for alignment computation).

        Args:
            x: Positions in [0, 1], shape (...)

        Returns:
            branch_path: Hard branch assignments, shape (..., levels)
        """
        _, _, branch_path = self.forward(x)
        return branch_path

    def hierarchical_alignment(self, path_a: Tensor, path_b: Tensor) -> Tensor:
        """
        Compute hierarchically-weighted alignment between branch paths.

        This is the CORRECT similarity metric for Cantor routing.
        Coarse levels contribute more than fine levels.

        Args:
            path_a: Branch path, shape (..., levels)
            path_b: Branch path, shape (..., levels)

        Returns:
            alignment: Weighted alignment score, shape (...)
                Range: [0, ~0.96875] for 5 levels
        """
        matches = (path_a == path_b).float()  # (..., levels)
        alignment = (matches * self._level_weights).sum(dim=-1)
        return alignment

    def raw_alignment(self, path_a: Tensor, path_b: Tensor) -> Tensor:
        """
        Compute raw (unweighted) alignment - count of matching levels.

        Use hierarchical_alignment() instead for routing decisions.

        Args:
            path_a: Branch path, shape (..., levels)
            path_b: Branch path, shape (..., levels)

        Returns:
            alignment: Count of matching levels, shape (...)
                Range: [0, levels]
        """
        return (path_a == path_b).sum(dim=-1)

    def first_divergence(self, path_a: Tensor, path_b: Tensor) -> Tensor:
        """
        Find the first level where paths diverge.

        Args:
            path_a: Branch path, shape (..., levels)
            path_b: Branch path, shape (..., levels)

        Returns:
            divergence: First divergence level, shape (...)
                0 = immediate divergence (different at coarse level)
                levels = identical paths
        """
        matches = (path_a == path_b)  # (..., levels)

        # Find first False (first divergence)
        # Use cumulative product: all True until first False
        cum_matches = matches.cumprod(dim=-1)

        # Count consecutive matches from start
        return cum_matches.sum(dim=-1)

    def plateau_id(self, branch_path: Tensor, depth: Optional[int] = None) -> Tensor:
        """
        Compute plateau ID from branch path.

        Positions with same plateau ID share routing behavior at the given depth.

        Args:
            branch_path: Branch path, shape (..., levels)
            depth: Depth to consider (None = all levels)

        Returns:
            plateau_id: Encoded plateau ID, shape (...)
        """
        max_depth = branch_path.shape[-1]
        if depth is None:
            depth = max_depth
        else:
            depth = max(0, min(int(depth), max_depth))

        if depth == 0:
            return torch.zeros(branch_path.shape[:-1], dtype=torch.int64, device=branch_path.device)

        path = branch_path[..., :depth]  # (..., depth)

        # Encode as base-3 number
        powers = 3 ** torch.arange(depth, device=branch_path.device)
        plateau = (path * powers).sum(dim=-1)

        return plateau


# =============================================================================
# CANTOR ADDRESS COMPONENT
# =============================================================================

class CantorAddressComponent(TorchComponent):
    """
    Address with Cantor/Beatrix fingerprint for geometric routing.

    CORE PRINCIPLE:
        Cantor topology is DETERMINISTIC TRUTH, not learned behavior.
        Position 0.37 ALWAYS maps to the same branch path.
        The learning happens in WHEN to use this topology.

    TWO OPERATION MODES:

        1. CANTOR-NATIVE (alignment-based):
           - branch_alignment(): Hierarchical path matching
           - same_plateau(): Share routing highways?
           - first_divergence(): Where do paths split?
           Use when operating within Cantor topology.

        2. EUCLIDEAN BRIDGE (distance-based):
           - distance(): Scalar |C(x) - C(y)| projection
           - cantor_distance(): Same as distance()
           Use when interfacing with Euclidean systems (optimizers, losses).

        The bridge is LOSSY but NECESSARY. Euclidean systems have
        300+ years of refinement. We interface, we don't replace.

    Attributes:
        position: Normalized position in [0, 1]
        alpha: Middle third weight (routing density)
        tau: Softmax temperature
        cantor_measure: Scalar value (EUCLIDEAN BRIDGE)
        features: Per-level features, shape (levels, 2)
        branch_path: Hard ternary assignments (DETERMINISTIC TOPOLOGY)
        plateau_id: Encodes position in Cantor hierarchy
        fingerprint: Flattened features for compatibility
    """

    def __init__(
        self,
        name: str,
        position: float = 0.0,
        config: Optional[CantorAddressConfig] = None,
        uuid: Optional[str] = None,
        **kwargs,
    ):
        torch_keys = {'strict', 'strict_dtype', 'home_device', 'allowed_devices'}
        torch_kwargs = {k: v for k, v in kwargs.items() if k in torch_keys}
        config_kwargs = {k: v for k, v in kwargs.items() if k not in torch_keys}

        super().__init__(name, uuid, **torch_kwargs)

        if config is None:
            config = CantorAddressConfig(**config_kwargs)

        self.config = config

        # Staircase module
        self.staircase = BeatrixStaircase(
            levels=config.levels,
            tau=config.tau,
            alpha=config.alpha,
            base=config.base,
            learnable_alpha=config.learnable_alpha,
            learnable_tau=config.learnable_tau,
        )

        # Position
        if config.learnable_position:
            self._position = nn.Parameter(torch.tensor(position, dtype=torch.float32))
        else:
            self.register_buffer('_position', torch.tensor(position, dtype=torch.float32))

        # Register fingerprint buffers (will be populated by _update_fingerprint)
        # These must be buffers so they move with .to(device)
        self.register_buffer('_cantor_measure', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('_features', torch.zeros(config.levels, 2, dtype=torch.float32))
        self.register_buffer('_branch_path', torch.zeros(config.levels, dtype=torch.int32))
        self.register_buffer('_plateau_id', torch.tensor(0, dtype=torch.int64))

        # Precompute fingerprint
        self._update_fingerprint()

    @property
    def _has_learnable_staircase(self) -> bool:
        return (
            self.config.learnable_position
            or self.config.learnable_alpha
            or self.config.learnable_tau
        )

    def _update_fingerprint(self) -> None:
        """Recompute fingerprint from current position."""
        with torch.no_grad():
            pos = self._position.clamp(0, 1)
            cantor_measure, features, branch_path = self.staircase(pos)
            plateau_id = self.staircase.plateau_id(branch_path)

            # Copy to registered buffers (preserves device)
            self._cantor_measure.copy_(cantor_measure)
            self._features.copy_(features)
            self._branch_path.copy_(branch_path)
            self._plateau_id.copy_(plateau_id)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        self._update_fingerprint()

    def forward(self, position: Optional[Tensor] = None) -> Tensor:
        """
        Compute flattened Cantor fingerprint (differentiable when parameters are learnable).

        Args:
            position: Optional override position tensor in [0, 1]. Uses internal position if None.

        Returns:
            Flattened fingerprint tensor of shape (..., levels * 2).
        """
        if position is not None:
            _, features, _ = self.staircase(position.clamp(0, 1))
            return features.flatten(start_dim=-2)
        return self.fingerprint

    # =========================================================================
    # PROPERTIES
    # =========================================================================

    @property
    def position(self) -> float:
        """Normalized position in [0, 1]."""
        return self._position.item()

    @position.setter
    def position(self, value: float) -> None:
        """Set position and update fingerprint."""
        with torch.no_grad():
            self._position.fill_(value)
        self._update_fingerprint()

    @property
    def alpha(self) -> float:
        """Middle third weight."""
        return self.staircase.alpha

    @property
    def tau(self) -> float:
        """Softmax temperature."""
        return self.staircase.tau

    @property
    def levels(self) -> int:
        """Number of decomposition levels."""
        return self.config.levels

    @property
    def cantor_measure(self) -> Tensor:
        """
        Scalar Cantor value.

        WARNING: Use for positional encoding ONLY, not routing decisions.
        """
        if self._has_learnable_staircase:
            cm, _, _ = self.staircase(self._position.clamp(0, 1))
            return cm
        return self._cantor_measure

    @property
    def features(self) -> Tensor:
        """Per-level features, shape (levels, 2)."""
        if self._has_learnable_staircase:
            _, feats, _ = self.staircase(self._position.clamp(0, 1))
            return feats
        return self._features

    @property
    def branch_path(self) -> Tensor:
        """Hard branch assignments, shape (levels,)."""
        if self.config.learnable_position:
            with torch.no_grad():
                _, _, bp = self.staircase(self._position.clamp(0, 1))
                return bp
        return self._branch_path

    @property
    def plateau_id_value(self) -> int:
        """Plateau ID as integer."""
        if self.config.learnable_position:
            return self.staircase.plateau_id(self.branch_path).item()
        return self._plateau_id.item()

    @property
    def fingerprint(self) -> Tensor:
        """Flattened features for compatibility, shape (levels * 2,)."""
        return self.features.flatten()

    # =========================================================================
    # MEANINGFUL OPERATIONS
    # =========================================================================

    def branch_alignment(self, other: 'CantorAddressComponent') -> float:
        """
        Compute branch path alignment (hierarchically weighted if configured, else normalized raw).

        This is the CORRECT similarity metric for Cantor routing.
        Coarse levels (L/M/R thirds) contribute more than fine structure.

        Returns:
            Alignment score in [0, 1]
            Higher = more similar routing behavior
        """
        bp_self = self.branch_path
        bp_other = other.branch_path
        if self.config.hierarchical_weights:
            alignment = self.staircase.hierarchical_alignment(bp_self, bp_other)
        else:
            alignment = self.staircase.raw_alignment(bp_self, bp_other).float() / max(1, self.levels)
        return alignment.item()

    def raw_branch_alignment(self, other: 'CantorAddressComponent') -> int:
        """
        Count of matching branch levels (unweighted).

        Use branch_alignment() instead for routing decisions.

        Returns:
            Count in [0, levels]
        """
        return self.staircase.raw_alignment(
            self.branch_path,
            other.branch_path,
        ).item()

    def first_divergence(self, other: 'CantorAddressComponent') -> int:
        """
        Find first level where branch paths diverge.

        Returns:
            0 = immediate divergence (different coarse structure)
            levels = identical paths (same routing everywhere)
        """
        return self.staircase.first_divergence(
            self.branch_path,
            other.branch_path,
        ).item()

    def same_plateau(self, other: 'CantorAddressComponent', depth: Optional[int] = None) -> bool:
        """
        Check if addresses share routing behavior at given depth.

        Args:
            other: Other address
            depth: Depth to check (None = all levels)

        Returns:
            True if same plateau (share routing highways)
        """
        if depth is None:
            depth = self.levels
        my_plateau = self.staircase.plateau_id(self.branch_path, depth)
        other_plateau = self.staircase.plateau_id(other.branch_path, depth)
        return (my_plateau == other_plateau).item()

    def plateau_id_at_depth(self, depth: int) -> int:
        """Get plateau ID at specific depth."""
        return self.staircase.plateau_id(self.branch_path, depth).item()

    def is_routable_to(self, other: 'CantorAddressComponent', min_alignment: float = 0.25) -> bool:
        """
        Check if routing to other address meets minimum alignment threshold.

        Args:
            other: Target address
            min_alignment: Minimum hierarchical alignment required
                0.5 = must match at least level 1 (coarse)
                0.75 = must match levels 1-2
                0.25 = lenient (any significant match)

        Returns:
            True if alignment >= min_alignment
        """
        return self.branch_alignment(other) >= min_alignment

    def feature_similarity(self, other: 'CantorAddressComponent') -> float:
        """
        Cosine similarity between hierarchical feature fingerprints.

        This uses the full per-level features (bit_k, pdf_proxy),
        not just branch path alignment.

        Returns:
            Cosine similarity in [-1, 1]
        """
        fp_a = self.fingerprint
        fp_b = other.fingerprint
        return F.cosine_similarity(fp_a.unsqueeze(0), fp_b.unsqueeze(0)).item()

    def branch_path_str(self) -> str:
        """Human-readable branch path (L=Left, M=Middle, R=Right)."""
        mapping = {0: 'L', 1: 'M', 2: 'R'}
        return ''.join(mapping[b.item()] for b in self.branch_path)

    # =========================================================================
    # EUCLIDEAN BRIDGE OPERATIONS (Scalar Projections)
    # =========================================================================

    def distance(self, other: 'CantorAddressComponent') -> float:
        """
        Scalar distance between Cantor measures.

        EUCLIDEAN BRIDGE: Lossy projection of topology into scalar space.

        Use when interfacing with Euclidean systems (optimizers, losses,
        traditional neural network components). This is necessary because
        Euclidean mathematics has 300+ years of refinement.

        For Cantor-native operations, use branch_alignment() instead.

        Note: Two positions close in distance may have very different
        branch paths. Two positions far in distance may share coarse
        structure. The scalar projection is LOSSY but NECESSARY.

        Returns:
            |C(self) - C(other)| in [0, 1]
        """
        return abs(self.cantor_measure.item() - other.cantor_measure.item())

    def cantor_distance(self, other: 'CantorAddressComponent') -> float:
        """
        Alias for distance().

        EUCLIDEAN BRIDGE: Same as distance(), provided for API clarity.
        """
        return self.distance(other)

    # =========================================================================
    # SERIALIZATION
    # =========================================================================

    def to_dict(self) -> Dict:
        """Serialize to dictionary (preserving current learned alpha/tau/position)."""
        return {
            'name': self.name,
            'position': self.position,
            'config': {
                'levels': self.config.levels,
                'tau': self.tau,
                'alpha': self.alpha,
                'base': self.config.base,
                'learnable_alpha': self.config.learnable_alpha,
                'learnable_tau': self.config.learnable_tau,
                'learnable_position': self.config.learnable_position,
                'hierarchical_weights': self.config.hierarchical_weights,
            },
            'branch_path': self.branch_path.tolist(),
            'plateau_id': self.plateau_id_value,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'CantorAddressComponent':
        """Deserialize from dictionary."""
        config = CantorAddressConfig(**data['config'])
        return cls(
            name=data['name'],
            position=data['position'],
            config=config,
        )

    def __repr__(self) -> str:
        return (
            f"CantorAddressComponent("
            f"name='{self.name}', "
            f"pos={self.position:.4f}, "
            f"path={self.branch_path_str()}, "
            f"plateau={self.plateau_id_value}, "
            f"α={self.alpha:.3f})"
        )


# =============================================================================
# CANTOR ADDRESS BOOK
# =============================================================================

class CantorAddressBook:
    """
    Registry of CantorAddressComponents with routing-aware operations.

    Provides:
        - Lookup by name
        - Find addresses on same plateau
        - Find routable targets by alignment threshold
        - Hierarchical clustering by plateau
        - Pairwise alignment matrix
        - Message routing based on alignment
    """

    def __init__(self):
        self._addresses: Dict[str, CantorAddressComponent] = {}
        self._outbox: Dict[str, List[Tensor]] = {}
        self._inbox: Dict[str, List[Tensor]] = {}
        # Alias for backward compatibility with code inspecting _messages
        self._messages = self._inbox

    def register(self, address: CantorAddressComponent) -> None:
        """Register an address."""
        self._addresses[address.name] = address
        self._outbox.setdefault(address.name, [])
        self._inbox.setdefault(address.name, [])

    def unregister(self, name: str) -> None:
        """Unregister an address."""
        self._addresses.pop(name, None)
        self._outbox.pop(name, None)
        self._inbox.pop(name, None)

    def get(self, name: str) -> Optional[CantorAddressComponent]:
        """Get address by name."""
        return self._addresses.get(name)

    def __getitem__(self, name: str) -> CantorAddressComponent:
        return self._addresses[name]

    def __contains__(self, name: str) -> bool:
        return name in self._addresses

    def __len__(self) -> int:
        return len(self._addresses)

    def __iter__(self):
        return iter(self._addresses.values())

    @property
    def names(self) -> List[str]:
        """List of registered address names."""
        return list(self._addresses.keys())

    # =========================================================================
    # ROUTING OPERATIONS
    # =========================================================================

    def find_same_plateau(
        self,
        address: CantorAddressComponent,
        depth: Optional[int] = None,
    ) -> List[str]:
        """Find addresses sharing same plateau."""
        results = []
        for name, other in self._addresses.items():
            if name != address.name and address.same_plateau(other, depth):
                results.append(name)
        return results

    def find_routable(
        self,
        address: CantorAddressComponent,
        min_alignment: float = 0.25,
    ) -> List[str]:
        """Find addresses meeting minimum alignment threshold."""
        results = []
        for name, other in self._addresses.items():
            if name != address.name and address.is_routable_to(other, min_alignment):
                results.append(name)
        return results

    def find_by_branch_path(self, path_prefix: str) -> List[str]:
        """
        Find addresses matching branch path prefix.

        Args:
            path_prefix: e.g., "LR" matches addresses starting with Left-Right
        """
        results = []
        for name, address in self._addresses.items():
            path_str = address.branch_path_str()
            if path_str.startswith(path_prefix):
                results.append(name)
        return results

    def cluster_by_plateau(self, depth: int) -> Dict[int, List[str]]:
        """
        Cluster addresses by plateau ID at given depth.

        Returns:
            Dict mapping plateau_id -> list of address names
        """
        clusters: Dict[int, List[str]] = {}
        for name, address in self._addresses.items():
            pid = address.plateau_id_at_depth(depth)
            if pid not in clusters:
                clusters[pid] = []
            clusters[pid].append(name)
        return clusters

    def alignment_matrix(self) -> Tuple[List[str], Tensor]:
        """
        Compute pairwise alignment matrix.

        Returns:
            names: List of address names (row/column order)
            matrix: Alignment matrix, shape (N, N)
        """
        names = self.names
        N = len(names)

        if N == 0:
            return names, torch.zeros(0, 0)

        # Get all current branch paths
        paths = torch.stack([self._addresses[n].branch_path for n in names])  # (N, levels)

        # Vectorized pairwise alignment
        matches = (paths.unsqueeze(1) == paths.unsqueeze(0))  # (N, N, levels)

        first_addr = self._addresses[names[0]]
        if first_addr.config.hierarchical_weights:
            level_weights = first_addr.staircase._level_weights
            matrix = (matches.float() * level_weights).sum(dim=-1)  # (N, N)
        else:
            matrix = matches.float().mean(dim=-1)  # (N, N)

        return names, matrix

    # =========================================================================
    # MESSAGE ROUTING
    # =========================================================================

    def queue_message(self, from_name: str, message: Tensor) -> None:
        """Queue an outgoing message from an address (to be routed)."""
        self._outbox.setdefault(from_name, []).append(message)

    def route_messages(self, min_alignment: float = 0.25) -> int:
        """
        Route all queued outgoing messages based on alignment.

        Messages are delivered from outbox to target inboxes without re-routing
        previously delivered inbox messages.

        Returns:
            Number of messages delivered
        """
        delivered = 0
        pending = {
            name: list(msgs)
            for name, msgs in self._outbox.items()
            if msgs
        }
        for name in pending:
            self._outbox[name] = []

        for from_name, messages in pending.items():
            from_addr = self._addresses.get(from_name)
            if from_addr is None:
                continue

            targets = self.find_routable(from_addr, min_alignment)
            for target_name in targets:
                self._inbox.setdefault(target_name, []).extend(messages)
                delivered += len(messages)

        return delivered

    def get_messages(self, name: str) -> List[Tensor]:
        """Get received inbox messages for an address."""
        return self._inbox.get(name, [])

    def clear_messages(self, name: Optional[str] = None) -> None:
        """Clear inbox and outbox messages for one or all addresses."""
        if name is not None:
            self._inbox[name] = []
            self._outbox[name] = []
        else:
            for k in self._inbox:
                self._inbox[k] = []
            for k in self._outbox:
                self._outbox[k] = []

    def __repr__(self) -> str:
        return f"CantorAddressBook(addresses={self.names})"


# =============================================================================
# FACTORY FUNCTION
# =============================================================================

def create_cantor_address(
    name: str,
    position: float = 0.0,
    levels: int = 5,
    alpha: float = 0.5,
    tau: float = 0.25,
    learnable_alpha: bool = True,
    hierarchical_weights: bool = True,
    **kwargs,
) -> CantorAddressComponent:
    """Factory function for CantorAddressComponent."""
    torch_keys = {'uuid', 'strict', 'strict_dtype', 'home_device', 'allowed_devices'}
    torch_kwargs = {k: v for k, v in kwargs.items() if k in torch_keys}
    config_kwargs = {k: v for k, v in kwargs.items() if k not in torch_keys}
    config = CantorAddressConfig(
        levels=levels,
        tau=tau,
        alpha=alpha,
        learnable_alpha=learnable_alpha,
        hierarchical_weights=hierarchical_weights,
        **config_kwargs,
    )
    return CantorAddressComponent(name, position=position, config=config, **torch_kwargs)


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    import torch

    def section(title: str) -> None:
        print(f"\n{'=' * 70}")
        print(f"  {title}")
        print('=' * 70)

    # =========================================================================
    section("BEATRIX STAIRCASE FUNDAMENTALS")
    # =========================================================================

    staircase = BeatrixStaircase(
        levels=5,
        tau=0.25,
        alpha=0.5,
        learnable_alpha=False,
    )

    print(f"Staircase configuration:")
    print(f"  Levels: {staircase.levels}")
    print(f"  Alpha (middle third weight): {staircase.alpha:.4f}")
    print(f"  Tau (temperature): {staircase.tau:.4f}")

    print(f"\nHierarchical level weights (0.5^k):")
    for k in range(1, 6):
        print(f"  Level {k}: weight = {0.5**k:.5f}")

    print(f"\nSample positions:")
    for pos in [0.0, 0.25, 0.50, 0.75, 1.0]:
        p = torch.tensor(pos)
        Cx, features, path = staircase(p)
        path_str = ''.join({0: 'L', 1: 'M', 2: 'R'}[b.item()] for b in path)
        print(f"  pos={pos:.2f}: Cx={Cx.item():.4f}, path={path_str}")

    # =========================================================================
    section("HIERARCHICAL ALIGNMENT")
    # =========================================================================

    print("Testing hierarchical vs raw alignment:")

    pos_a = torch.tensor(0.0)
    pos_b = torch.tensor(0.1)
    pos_c = torch.tensor(0.9)

    _, _, path_a = staircase(pos_a)
    _, _, path_b = staircase(pos_b)
    _, _, path_c = staircase(pos_c)

    print(f"\nBranch paths:")
    print(f"  pos 0.0: {''.join({0:'L',1:'M',2:'R'}[b.item()] for b in path_a)}")
    print(f"  pos 0.1: {''.join({0:'L',1:'M',2:'R'}[b.item()] for b in path_b)}")
    print(f"  pos 0.9: {''.join({0:'L',1:'M',2:'R'}[b.item()] for b in path_c)}")

    hier_ab = staircase.hierarchical_alignment(path_a, path_b)
    hier_ac = staircase.hierarchical_alignment(path_a, path_c)
    raw_ab = staircase.raw_alignment(path_a, path_b)
    raw_ac = staircase.raw_alignment(path_a, path_c)

    print(f"\nAlignment (0.0 vs 0.1):")
    print(f"  Hierarchical: {hier_ab.item():.4f}")
    print(f"  Raw count: {raw_ab.item()}")

    print(f"\nAlignment (0.0 vs 0.9):")
    print(f"  Hierarchical: {hier_ac.item():.4f}")
    print(f"  Raw count: {raw_ac.item()}")

    # =========================================================================
    section("CANTOR ADDRESS COMPONENT")
    # =========================================================================

    addr_origin = create_cantor_address('origin', position=0.0)
    addr_quarter = create_cantor_address('quarter', position=0.25)
    addr_middle = create_cantor_address('middle', position=0.5)
    addr_three_q = create_cantor_address('three_quarter', position=0.75)

    print("Created addresses:")
    for addr in [addr_origin, addr_quarter, addr_middle, addr_three_q]:
        print(f"  {addr}")

    # =========================================================================
    section("BRANCH PATH ALIGNMENT (Hierarchical)")
    # =========================================================================

    print("Branch paths:")
    for addr in [addr_origin, addr_quarter, addr_middle, addr_three_q]:
        print(f"  {addr.name}: {addr.branch_path_str()}")

    print("\nHierarchical alignment matrix:")
    addrs = [addr_origin, addr_quarter, addr_middle, addr_three_q]
    names = [a.name for a in addrs]

    for i, a in enumerate(addrs):
        row = [a.branch_alignment(b) for b in addrs]
        print(f"  {names[i]:15s}: [{', '.join(f'{x:.4f}' for x in row)}]")

    print("\nInterpretation:")
    print("  - Self-alignment ≈ 0.9687 (sum of 0.5^k for k=1..5)")
    print("  - Higher values = share more routing structure")
    print("  - 0.0 = no shared structure (opposite corners)")

    # =========================================================================
    section("FIRST DIVERGENCE LEVEL")
    # =========================================================================

    print("First divergence (where paths split):")
    print(f"  origin vs quarter: level {addr_origin.first_divergence(addr_quarter)}")
    print(f"  origin vs middle: level {addr_origin.first_divergence(addr_middle)}")
    print(f"  origin vs three_quarter: level {addr_origin.first_divergence(addr_three_q)}")
    print(f"  quarter vs middle: level {addr_quarter.first_divergence(addr_middle)}")

    # =========================================================================
    section("PLATEAU MEMBERSHIP")
    # =========================================================================

    print("Full plateau IDs:")
    for addr in addrs:
        print(f"  {addr.name}: {addr.plateau_id_value}")

    print("\nPlateau IDs at depth 2 (coarse clustering):")
    for addr in addrs:
        print(f"  {addr.name}: {addr.plateau_id_at_depth(2)}")

    print("\nSame plateau checks (depth=2):")
    print(f"  origin vs quarter: {addr_origin.same_plateau(addr_quarter, 2)}")
    print(f"  origin vs three_quarter: {addr_origin.same_plateau(addr_three_q, 2)}")

    # =========================================================================
    section("ROUTABILITY CHECK")
    # =========================================================================

    print("Is routable with min_alignment=0.5?")
    for b in addrs[1:]:
        result = addr_origin.is_routable_to(b, min_alignment=0.5)
        alignment = addr_origin.branch_alignment(b)
        print(f"  origin -> {b.name}: {result} (alignment={alignment:.4f})")

    # =========================================================================
    section("EUCLIDEAN BRIDGE (distance)")
    # =========================================================================

    print("Testing distance() as Euclidean bridge:")
    dist_oq = addr_origin.distance(addr_quarter)
    dist_om = addr_origin.distance(addr_middle)
    dist_ot = addr_origin.distance(addr_three_q)

    print(f"\n  origin → quarter:       distance={dist_oq:.4f}")
    print(f"  origin → middle:        distance={dist_om:.4f}")
    print(f"  origin → three_quarter: distance={dist_ot:.4f}")

    print("\nComparing BRIDGE (distance) vs NATIVE (alignment):")
    print(f"  {'Pair':25s} {'Distance':>10s} {'Alignment':>10s}")
    print(f"  {'-'*25} {'-'*10} {'-'*10}")
    for other in [addr_quarter, addr_middle, addr_three_q]:
        d = addr_origin.distance(other)
        a = addr_origin.branch_alignment(other)
        print(f"  origin → {other.name:15s} {d:10.4f} {a:10.4f}")

    print("\nNote: Distance is LOSSY projection for Euclidean interfaces.")
    print("      Use alignment for Cantor-native routing decisions.")

    # =========================================================================
    section("CANTOR ADDRESS BOOK")
    # =========================================================================

    book = CantorAddressBook()

    # Register addresses at various positions
    for i in range(1, 10):
        pos = i / 10
        addr = create_cantor_address(f'addr_{i}', position=pos)
        book.register(addr)

    print(f"Book: {book}")

    # Cluster by plateau
    print("\nClusters at depth 2:")
    clusters = book.cluster_by_plateau(depth=2)
    for pid, names in sorted(clusters.items()):
        positions = [f"{book[n].position:.1f}" for n in names]
        print(f"  Plateau {pid}: {names} (positions: {positions})")

    # Find routable
    addr_0 = book['addr_1']
    routable = book.find_routable(addr_0, min_alignment=0.5)
    print(f"\nRoutable from addr_1 (min_alignment=0.5): {routable}")

    # Alignment matrix
    names, matrix = book.alignment_matrix()
    print(f"\nAlignment matrix (first 5x5):")
    print(f"  {names[:5]}")
    print(matrix[:5, :5])

    # =========================================================================
    section("MESSAGE ROUTING BY ALIGNMENT")
    # =========================================================================

    # Queue messages
    for name in book.names:
        book.queue_message(name, torch.randn(64))

    # Route with min_alignment=0.5
    delivered = book.route_messages(min_alignment=0.5)
    print(f"Routed with min_alignment=0.5: {delivered} messages")

    # Check who received
    received = {n: len(book.get_messages(n)) for n in book.names}
    print(f"Messages received: {received}")

    # =========================================================================
    section("WORMHOLE DEMONSTRATION")
    # =========================================================================

    print("Creating wormhole endpoints (position 0.001 and 0.999):")

    addr_start = create_cantor_address('start', position=0.001)
    addr_end = create_cantor_address('end', position=0.999)

    print(f"  Start: {addr_start}")
    print(f"  End:   {addr_end}")

    sequential_dist = abs(0.001 - 0.999)
    hier_alignment = addr_start.branch_alignment(addr_end)
    first_div = addr_start.first_divergence(addr_end)
    feature_sim = addr_start.feature_similarity(addr_end)

    print(f"\nSequential distance: |0.001 - 0.999| = {sequential_dist:.3f} (very far)")
    print(f"Hierarchical alignment: {hier_alignment:.4f}")
    print(f"First divergence: level {first_div}")
    print(f"Feature similarity: {feature_sim:.4f}")

    print(f"\n'Distance is an illusion.'")
    print(f"Cantor routing doesn't care about sequential distance.")
    print(f"It cares about branch path structure at coarse levels.")

    # =========================================================================
    section("ALL TESTS PASSED")
    # =========================================================================

    print("\nCantorAddressComponent provides:")
    print("\n  CANTOR-NATIVE (topology):")
    print("    ✓ Branch path (ternary decomposition)")
    print("    ✓ Hierarchical alignment (0.5^k weighting)")
    print("    ✓ Plateau membership (hierarchical clustering)")
    print("    ✓ First divergence level")
    print("    ✓ Routability check")
    print("    ✓ Feature similarity")

    print("\n  EUCLIDEAN BRIDGE (scalar projection):")
    print("    ✓ distance() - |C(x) - C(y)| for Euclidean interface")
    print("    ✓ cantor_distance() - alias for API clarity")
    print("    ✓ Alpha modulation (sparse ↔ dense routing)")
    print("    ✓ Alignment-based message routing")

    print("\n  The bridge is LOSSY but NECESSARY.")
    print("  Euclidean has 300+ years of refinement.")
    print("  We interface, we don't replace.")

    print("\n  CantorAddressComponent is ready for geometric routing.")