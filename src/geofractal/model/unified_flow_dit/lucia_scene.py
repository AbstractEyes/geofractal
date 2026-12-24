"""
Lucia Symbolic Scene Document Parser, Vision Extractor & Secondary Scene Conditioning
=====================================================================================

Captures Lucia v1.2's specific vision-language symbolic-image grammar (AbstractPhil /
qwen-symbolic-thinking, trained on 91,138 Apache-2.0 structured image & specification readings):
  - 16 ordered cognitive steps: see, name, place, count, relate, form, light, colour,
    mood, mean, intend, story, compare, change, check, say
  - 4 artist wording fields: caption, prompt, tags, critique
  - Epistemic verification Q&A: `question: key -> value [record | chain | unknown]`

This module provides a small, focused, modular stack that blind non-generative encoders (such as
T5) structurally cannot perform:
  1. `parse_lucia_document` / `LuciaSceneDocument`: exact parser & canonicalizer matching
     `qwen_symbolic_thinking/chain.py`, organizing every reading into a 5-facet Pentachoron
     Scene Frame (`ENTITY`, `LAYOUT`, `OPTICS`, `AFFECT`, `VERIFY`) while strictly abstaining
     on `[unknown]` uncertainty entries.
  2. `LuciaVisionDocumentExtractor`: runs Lucia v1.2 (`Qwen3.5-{0.8B,2B,4B,9B}` + merged
     `think-symbolic-image` LoRA, `enable_thinking=False`, greedy decoding, no system prompt)
     to next-token predict an organized scene document from a real image (or from a terse
     specification/prompt when no image is given), and extracts exact character-span-aligned
     penultimate hidden states per parsed section in ONE forward pass (zero BOS dilution).
  3. `LuciaSceneDocumentEncoder`: compact (~4M-param) 2-layer bidirectional Transformer with
     QK-norm + strict fp32 SDPA, role/facet/provenance embeddings, `[unknown]` abstention
     masking, 5 learned Pentachoron Facet summary tokens, and `compose_facets` for independent
     cross-scene facet swapping (e.g., Scene A's `ENTITY+LAYOUT` + Scene B's `OPTICS+AFFECT`).
  4. `ZeroBornSceneConditioningBlock`: zero-born secondary cross-attention + global scene
     modulation attachable to `UnifiedFlowDiT` with bit-exact 0.0 birth & toggle-off parity.
"""

from __future__ import annotations

import gc
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotary_find import RMSNorm, fp32_guard

# ------------------------------------------------------------------ Exact Lucia v1.2 Grammar Constants
LUCIA_STEPS: Tuple[str, ...] = (
    "see",
    "name",
    "place",
    "count",
    "relate",
    "form",
    "light",
    "colour",
    "mood",
    "mean",
    "intend",
    "story",
    "compare",
    "change",
    "check",
    "say",
)
LUCIA_WORDINGS: Tuple[str, ...] = ("caption", "prompt", "tags", "critique")
LUCIA_NEEDS: Tuple[str, ...] = ("record", "chain", "unknown")
LUCIA_QA_ROLES: Tuple[str, ...] = ("qa_record", "qa_chain", "qa_unknown")
UNNAMED_ROLE = "unnamed"

LUCIA_ROLES: Tuple[str, ...] = LUCIA_STEPS + LUCIA_WORDINGS + LUCIA_QA_ROLES + (UNNAMED_ROLE,)
ROLE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(LUCIA_ROLES)}

# 5-Vertex Pentachoron Scene Factorization (orthogonal cognitive facets of Lucia's language)
LUCIA_FACETS: Tuple[str, ...] = ("entity", "layout", "optics", "affect", "verify")
FACET_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(LUCIA_FACETS)}

ROLE_TO_FACET: Dict[str, str] = {
    # Vertex 0: ENTITY — what objects/subjects exist, their names, counts, and discrete tags
    "see": "entity",
    "name": "entity",
    "count": "entity",
    "tags": "entity",
    "unnamed": "entity",
    # Vertex 1: LAYOUT — where entities sit, spatial relations, and compositional form
    "place": "layout",
    "relate": "layout",
    "form": "layout",
    # Vertex 2: OPTICS — light, shadow, atmosphere, and colour palette
    "light": "optics",
    "colour": "optics",
    # Vertex 3: AFFECT — mood, meaning, intent, narrative story, and artistic critique
    "mood": "affect",
    "mean": "affect",
    "intend": "affect",
    "story": "affect",
    "critique": "affect",
    # Vertex 4: VERIFY — comparisons, dynamics, consistency checks, visible text, grounded Q&A
    "compare": "verify",
    "change": "verify",
    "check": "verify",
    "say": "verify",
    "caption": "verify",
    "prompt": "verify",
    "qa_record": "verify",
    "qa_chain": "verify",
    "qa_unknown": "verify",
}

PROVENANCE_TO_ID: Dict[str, int] = {
    "thought": 0,
    "record": 1,
    "chain": 2,
    "unknown": 3,
}

# 4-State Reasoning Strength Toggle (off/uncond, quick/low, medium/mid, deep/high)
REASONING_LEVELS: Tuple[str, ...] = ("off", "quick", "medium", "deep")
REASONING_DEPTH_TO_LEVEL: Dict[str, int] = {
    "off": 0,
    "none": 0,
    "uncond": 0,
    "quick": 1,
    "simple": 1,
    "low": 1,
    "medium": 2,
    "mid": 2,
    "closer": 2,
    "deep": 3,
    "high": 3,
    "long": 3,
}
REASONING_LEVEL_TO_STRENGTH: Tuple[float, ...] = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)

LUCIA_ADAPTER_SPECS: Dict[str, Dict[str, Any]] = {
    "lucia_08b_v12": {
        "base_model": "Qwen/Qwen3.5-0.8B",
        "lora_adapter": "AbstractPhil/qwen3.5-0.8b-think-symbolic-image",
        "hidden_dim": 1024,
    },
    "lucia_2b_v12": {
        "base_model": "Qwen/Qwen3.5-2B",
        "lora_adapter": "AbstractPhil/qwen3.5-2b-think-symbolic-image",
        "hidden_dim": 2048,
    },
    "lucia_4b_v12": {
        "base_model": "Qwen/Qwen3.5-4B",
        "lora_adapter": "AbstractPhil/qwen3.5-4b-think-symbolic-image",
        "hidden_dim": 2560,
    },
    "lucia_9b_v12": {
        "base_model": "Qwen/Qwen3.5-9B",
        "lora_adapter": "AbstractPhil/qwen3.5-9b-think-symbolic-image",
        "hidden_dim": 4096,
    },
}

LOOK_DEPTH: Dict[str, str] = {
    "simple": "a quick look",
    "medium": "a closer look",
    "deep": "a long look",
}
WORDINGS_DEPTH: Dict[str, str] = {
    "simple": "a caption",
    "medium": "a caption and a prompt or tags",
    "deep": "a caption, a prompt, tags and a critique",
}

# Exact regexes matching qwen_symbolic_thinking/chain.py (plus US/UK spelling alias "color" -> "colour")
_STEP_SET = set(LUCIA_STEPS)
_WORDING_SET = set(LUCIA_WORDINGS)
_LINE_RE = re.compile(r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?[*_#\s]*([A-Za-z]+)[*_\s]*(?::|[—–-]\s)\s*(.*\S)\s*$")
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_THINK_TOK_RE = re.compile(r"</?think>")
_STEP_HEAD_RE = re.compile(r"^(" + "|".join(LUCIA_STEPS) + r"|color)\b[:,.\s—–-]*(.*)$", re.I | re.S)
_QUESTION_RE = re.compile(r"^(.*?)\s*->\s*(.*?)\s*\[(record|chain|unknown)\]\s*$", re.I)
_GENERIC_LABELS = ("step", "thought")
_ECHOES = ("what you see or work out",)

# Spatial zone keywords for BBox-free spatial zone extraction from Lucia's layout/record lines
_SPATIAL_ZONES: Dict[str, Tuple[float, float, float, float]] = {
    # (x0, y0, x1, y1) normalized in [0, 1]
    "top left": (0.0, 0.0, 0.45, 0.45),
    "upper left": (0.0, 0.0, 0.45, 0.45),
    "top right": (0.55, 0.0, 1.0, 0.45),
    "upper right": (0.55, 0.0, 1.0, 0.45),
    "bottom left": (0.0, 0.55, 0.45, 1.0),
    "lower left": (0.0, 0.55, 0.45, 1.0),
    "bottom right": (0.55, 0.55, 1.0, 1.0),
    "lower right": (0.55, 0.55, 1.0, 1.0),
    "top center": (0.28, 0.0, 0.72, 0.42),
    "top centre": (0.28, 0.0, 0.72, 0.42),
    "bottom center": (0.28, 0.58, 0.72, 1.0),
    "bottom centre": (0.28, 0.58, 0.72, 1.0),
    "foreground": (0.10, 0.55, 0.90, 1.0),
    "background": (0.0, 0.0, 1.0, 0.45),
    "left": (0.0, 0.08, 0.45, 0.92),
    "right": (0.55, 0.08, 1.0, 0.92),
    "center": (0.25, 0.25, 0.75, 0.75),
    "centre": (0.25, 0.25, 0.75, 0.75),
    "middle": (0.25, 0.25, 0.75, 0.75),
    "top": (0.08, 0.0, 0.92, 0.42),
    "bottom": (0.08, 0.58, 0.92, 1.0),
}


# ------------------------------------------------------------------ Document Dataclasses & Native Parser
@dataclass
class LuciaThought:
    step: str
    text: str


@dataclass
class LuciaQuestion:
    key: str
    value: str
    needs: str  # "record" | "chain" | "unknown"


@dataclass
class LuciaSection:
    role: str
    role_id: int
    facet: str
    facet_id: int
    provenance: str
    provenance_id: int
    text: str
    key: str = ""


@dataclass
class LuciaSceneDocument:
    """Structured representation of one Lucia v1.2 symbolic-image reading."""

    thoughts: List[LuciaThought] = field(default_factory=list)
    wordings: Dict[str, str] = field(default_factory=dict)
    questions: List[LuciaQuestion] = field(default_factory=list)
    stray: List[str] = field(default_factory=list)
    thinking: str = ""
    raw_text: str = ""
    depth: str = "medium"

    @property
    def is_well_formed(self) -> bool:
        named = any(t.step in _STEP_SET for t in self.thoughts)
        return named and bool(self.wordings.get("caption"))

    @property
    def caption(self) -> str:
        return self.wordings.get("caption", "")

    def sections(
        self,
        include_unknown: bool = False,
        exclude_wordings: Sequence[str] = (),
        include_wordings: bool = True,
        include_questions: bool = True,
    ) -> List[LuciaSection]:
        """Flatten parsed Lucia reading into ordered role/facet/provenance-typed sections."""
        excl = {w.lower() for w in exclude_wordings}
        out: List[LuciaSection] = []

        for t in self.thoughts:
            role = t.step if t.step in ROLE_TO_ID else UNNAMED_ROLE
            facet = ROLE_TO_FACET.get(role, "entity")
            out.append(
                LuciaSection(
                    role=role,
                    role_id=ROLE_TO_ID[role],
                    facet=facet,
                    facet_id=FACET_TO_ID[facet],
                    provenance="thought",
                    provenance_id=PROVENANCE_TO_ID["thought"],
                    text=t.text.strip(),
                )
            )

        if include_wordings:
            for wname in LUCIA_WORDINGS:
                if wname in excl:
                    continue
                val = (self.wordings.get(wname) or "").strip()
                if not val:
                    continue
                facet = ROLE_TO_FACET[wname]
                out.append(
                    LuciaSection(
                        role=wname,
                        role_id=ROLE_TO_ID[wname],
                        facet=facet,
                        facet_id=FACET_TO_ID[facet],
                        provenance="thought",
                        provenance_id=PROVENANCE_TO_ID["thought"],
                        text=val,
                    )
                )

        if include_questions:
            for q in self.questions:
                needs = q.needs.lower() if q.needs.lower() in LUCIA_NEEDS else "unknown"
                if (not include_unknown) and (needs == "unknown" or q.value.strip().lower() == "unknown"):
                    continue
                role = f"qa_{needs}"
                facet = ROLE_TO_FACET[role]
                qtext = f"{q.key}: {q.value}" if q.key else q.value
                out.append(
                    LuciaSection(
                        role=role,
                        role_id=ROLE_TO_ID[role],
                        facet=facet,
                        facet_id=FACET_TO_ID[facet],
                        provenance=needs,
                        provenance_id=PROVENANCE_TO_ID[needs],
                        text=qtext.strip(),
                        key=q.key.strip(),
                    )
                )

        return out

    def facet_summary(self, include_unknown: bool = False) -> Dict[str, List[str]]:
        """Group section texts into the 5 Pentachoron scene facets."""
        groups: Dict[str, List[str]] = {f: [] for f in LUCIA_FACETS}
        for sec in self.sections(include_unknown=include_unknown):
            groups[sec.facet].append(f"{sec.role}: {sec.text}")
        return groups

    def to_dict(self) -> Dict[str, Any]:
        return {
            "depth": self.depth,
            "thoughts": [{"step": t.step, "text": t.text} for t in self.thoughts],
            "wordings": dict(self.wordings),
            "questions": [{"key": q.key, "value": q.value, "needs": q.needs} for q in self.questions],
            "stray": list(self.stray),
            "raw_text": self.raw_text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LuciaSceneDocument":
        thoughts = [
            LuciaThought(step=_normalize_label(str(t.get("step", UNNAMED_ROLE))), text=str(t.get("text", "")).strip())
            for t in (data.get("thoughts") or [])
            if str(t.get("text", "")).strip()
        ]
        wordings: Dict[str, str] = {}
        raw_w = data.get("wordings") or {}
        for k in LUCIA_WORDINGS:
            v = raw_w.get(k)
            if v:
                wordings[k] = ", ".join(str(x) for x in v) if isinstance(v, list) else str(v).strip()
        questions: List[LuciaQuestion] = []
        for q in (data.get("questions") or []):
            if isinstance(q, Mapping):
                needs = str(q.get("needs") or "unknown").lower()
                if needs not in LUCIA_NEEDS:
                    needs = "unknown"
                key = str(q.get("key") or "").strip()
                val = str(q.get("value") or q.get("text") or "").strip()
                if val:
                    questions.append(LuciaQuestion(key=key, value=val, needs=needs))
        doc = cls(
            thoughts=thoughts,
            wordings=wordings,
            questions=questions,
            stray=list(data.get("stray") or []),
            raw_text=str(data.get("raw_text") or ""),
            depth=str(data.get("depth") or "medium"),
        )
        if not doc.raw_text:
            doc.raw_text = render_lucia_document(doc)
        return doc

    @classmethod
    def from_dataset_row(cls, row: Mapping[str, Any]) -> "LuciaSceneDocument":
        """Load directly from a row of AbstractPhil/thought-symbolic-image-recaptioned."""
        return cls.from_dict(row)


def _normalize_label(label: str) -> str:
    low = label.strip().lower()
    if low == "color":
        return "colour"
    return low


def parse_lucia_document(text: str, depth: str = "medium") -> LuciaSceneDocument:
    """Parse raw Lucia v1.2 text into a structured `LuciaSceneDocument` (chain.py parity)."""
    raw_in = text or ""
    thinking = " ".join(m.group(0)[7:-8].strip() for m in _THINK_RE.finditer(raw_in))
    cleaned = _THINK_TOK_RE.sub("", _THINK_RE.sub("", raw_in))

    thoughts: List[LuciaThought] = []
    wordings: Dict[str, str] = {}
    questions: List[LuciaQuestion] = []
    stray: List[str] = []

    for raw in cleaned.splitlines():
        if not raw.strip():
            continue
        m = _LINE_RE.match(raw)
        label = _normalize_label(m.group(1)) if m else None
        body = m.group(2).strip().lstrip("*_ ").strip() if m else raw.strip()

        if label in _GENERIC_LABELS:
            if body.lower().rstrip(".") in _ECHOES:
                stray.append(raw.strip())
                continue
            h = _STEP_HEAD_RE.match(body)
            if h:
                label = _normalize_label(h.group(1))
                body = h.group(2).strip() or body
            else:
                label = UNNAMED_ROLE

        if label in _STEP_SET or label == UNNAMED_ROLE:
            thoughts.append(LuciaThought(step=label, text=body))
        elif label == "question":
            qm = _QUESTION_RE.match(body)
            if qm:
                questions.append(
                    LuciaQuestion(
                        key=qm.group(1).strip(),
                        value=qm.group(2).strip(),
                        needs=qm.group(3).lower(),
                    )
                )
            else:
                questions.append(LuciaQuestion(key="", value=body, needs="unknown"))
        elif label in _WORDING_SET:
            wordings[label] = body
        elif thoughts and not wordings and not questions:
            thoughts[-1].text = (thoughts[-1].text + " " + body).strip()
        else:
            stray.append(raw.strip())

    return LuciaSceneDocument(
        thoughts=thoughts,
        wordings=wordings,
        questions=questions,
        stray=stray,
        thinking=thinking,
        raw_text=raw_in,
        depth=depth,
    )


def render_lucia_document(
    doc: LuciaSceneDocument,
    include_unknown: bool = True,
    exclude_wordings: Sequence[str] = (),
) -> str:
    """Render a `LuciaSceneDocument` back into canonical Lucia line-by-line format."""
    excl = {w.lower() for w in exclude_wordings}
    lines: List[str] = [f"{t.step}: {t.text.strip()}" for t in doc.thoughts if t.text.strip()]
    for wname in LUCIA_WORDINGS:
        if wname in excl:
            continue
        val = (doc.wordings.get(wname) or "").strip()
        if val:
            lines.append(f"{wname}: {val}")
    for q in doc.questions:
        if (not include_unknown) and (q.needs == "unknown" or q.value.strip().lower() == "unknown"):
            continue
        if q.key:
            lines.append(f"question: {q.key} -> {q.value} [{q.needs}]")
        else:
            lines.append(f"question: {q.value}")
    return "\n".join(lines)


def render_with_section_spans(
    doc: LuciaSceneDocument,
    include_unknown: bool = False,
    exclude_wordings: Sequence[str] = (),
) -> Tuple[str, List[Tuple[LuciaSection, int, int]]]:
    """Render structured sections into one coherent document string with exact `(char_start, char_end)` spans.

    Crucial for single-pass hidden-state extraction: Lucia's language model processes the ENTIRE
    organized document coherently once, while we slice each section's exact content token span
    (skipping BOS and avoiding line-prefix noise).
    """
    secs = doc.sections(include_unknown=include_unknown, exclude_wordings=exclude_wordings)
    chunks: List[str] = []
    spans: List[Tuple[LuciaSection, int, int]] = []
    cursor = 0
    for idx, sec in enumerate(secs):
        if idx > 0:
            chunks.append("\n")
            cursor += 1
        prefix = "question: " if sec.role.startswith("qa_") else f"{sec.role}: "
        line = f"{prefix}{sec.text}"
        c_start = cursor + len(prefix)
        c_end = cursor + len(line)
        chunks.append(line)
        spans.append((sec, c_start, c_end))
        cursor += len(line)
    return "".join(chunks), spans


def format_lucia_image_prompt(
    depth: str = "medium",
    full: bool = True,
    include_lettering: bool = False,
    helper_caption: str = "",
    helper_tags: str = "",
) -> str:
    """Exact trained user prompt for Lucia v1.2 image-to-scene-document generation (no system prompt).

    Matches `qwen_symbolic_thinking.extract.with_helpers` when `helper_caption` and/or `helper_tags`
    are supplied: appends `Helper caption: ...` then `Helper tags: ...` on their own lines.
    """
    look = LOOK_DEPTH.get(depth, LOOK_DEPTH["medium"])
    if full:
        words = WORDINGS_DEPTH.get(depth, WORDINGS_DEPTH["medium"])
        p = (
            f"Look at this picture and think it through in writing, {look}; then write {words}, "
            f"and the questions a careful looker would still ask, each as `question: what -> answer [record, chain or unknown]`."
        )
    else:
        p = f"Look at this picture and think it through in writing, {look}, ending with a caption."
    if include_lettering:
        p = p + " Ensure you include visible text and the expression related to it into the rows."
    hc = (helper_caption or "").strip()
    ht = (helper_tags or "").strip()
    if hc:
        p = p + f"\nHelper caption: {hc}"
    if ht:
        p = p + f"\nHelper tags: {ht}"
    return p


def format_lucia_spec_prompt(
    spec_or_caption: Any,
    depth: str = "medium",
    full: bool = True,
) -> str:
    """Exact trained prompt for picture-free specification/prompt -> organized Lucia scene document.

    Used at text-to-image inference time when no reference image exists: Lucia next-token predicts
    a complete structured scene document from a concise caption or record dictionary.
    """
    if isinstance(spec_or_caption, Mapping):
        rec_lines: List[str] = []
        for sys_k, body in spec_or_caption.items():
            if sys_k == "relation" and isinstance(body, list):
                for r in body:
                    rec_lines.append(f"relation: {r.get('a')} {r.get('rel')} {r.get('b')}")
            elif isinstance(body, Mapping):
                for k, v in body.items():
                    if k != "from" and v:
                        rec_lines.append(f"{sys_k} {k}: {v}")
            elif body:
                rec_lines.append(f"{sys_k}: {body}")
        rec_block = "\n".join(rec_lines)
    else:
        rec_block = f"scene description: {str(spec_or_caption).strip()}"

    look = LOOK_DEPTH.get(depth, LOOK_DEPTH["medium"])
    if full:
        words = WORDINGS_DEPTH.get(depth, WORDINGS_DEPTH["medium"])
        tail = (
            f"think it through in writing, {look}; then write {words}, and the questions a careful looker "
            f"would still ask, each as `question: what -> answer [record, chain or unknown]`."
        )
    else:
        tail = f"think it through in writing, {look}, ending with a caption."
    return f"There is no picture to see. Here is a specification of one, as records:\n\n{rec_block}\n\nTreat the records as what the picture shows and {tail}"


def extract_spatial_zones(
    doc: LuciaSceneDocument,
    grid_size: int = 16,
) -> Dict[str, Any]:
    """Extract BBox-free spatial zone hints directly from Lucia's `place`, `relate`, `see`, and `[record]` lines.

    Maps spatial cues (`top left`, `center`, `foreground`, `background`, `left`, `right`, etc.)
    into normalized `[grid_size, grid_size]` patch masks so Lucia's words alone can optionally
    hint spatial layout regions without ground-truth bounding boxes.
    """
    sec_list = doc.sections(include_unknown=False)
    zone_hits: List[Dict[str, Any]] = []
    # Longest phrases first so "top left" matches before "left"
    ordered_keys = sorted(_SPATIAL_ZONES.keys(), key=len, reverse=True)
    zone_pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in ordered_keys) + r")\b")

    for sec_idx, sec in enumerate(sec_list):
        if sec.facet not in ("layout", "entity", "verify"):
            continue
        low = sec.text.lower()
        seen_in_sec = set()
        for m in zone_pat.finditer(low):
            matched_zone = m.group(1)
            if matched_zone in seen_in_sec:
                continue
            seen_in_sec.add(matched_zone)
            x0, y0, x1, y1 = _SPATIAL_ZONES[matched_zone]
            mask = torch.zeros((grid_size, grid_size), dtype=torch.bool)
            gx0 = max(0, min(grid_size - 1, int(math.floor(x0 * grid_size))))
            gy0 = max(0, min(grid_size - 1, int(math.floor(y0 * grid_size))))
            gx1 = max(gx0 + 1, min(grid_size, int(math.ceil(x1 * grid_size))))
            gy1 = max(gy0 + 1, min(grid_size, int(math.ceil(y1 * grid_size))))
            mask[gy0:gy1, gx0:gx1] = True
            zone_hits.append(
                {
                    "section_idx": sec_idx,
                    "role": sec.role,
                    "zone": matched_zone,
                    "bbox_norm": (x0, y0, x1, y1),
                    "patch_mask": mask.reshape(-1),
                    "text": sec.text,
                }
            )

    # Build a single [grid_size*grid_size] slot assignment grid (-1 = unbound, else index in zone_hits)
    slot_grid = torch.full((grid_size * grid_size,), -1, dtype=torch.long)
    for k, hit in enumerate(zone_hits):
        slot_grid[hit["patch_mask"]] = k
    return {"hits": zone_hits, "query_slot_ids": slot_grid}


# ------------------------------------------------------------------ Live Vision-to-Document & Span Extractor
class LuciaVisionDocumentExtractor:
    """Runs Lucia v1.2 (Qwen3.5 VLM + merged symbolic-image LoRA) to:
      1. Look at a real image (or picture-free specification) and next-token predict an organized
         `LuciaSceneDocument`.
      2. Extract exact span-aligned penultimate hidden states for every parsed section in ONE pass
         (combining content-span mean + final content token to eliminate BOS/sink dilution).
    """

    def __init__(
        self,
        model_key: str = "lucia_08b_v12",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        if model_key not in LUCIA_ADAPTER_SPECS:
            raise ValueError(f"Unknown Lucia key {model_key!r}; choose from {sorted(LUCIA_ADAPTER_SPECS)}")
        self.model_key = model_key
        self.spec = LUCIA_ADAPTER_SPECS[model_key]
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype

        import importlib
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        PeftModel = importlib.import_module("peft").PeftModel

        self.processor = AutoProcessor.from_pretrained(self.spec["lora_adapter"])
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForMultimodalLM.from_pretrained(
            self.spec["base_model"],
            dtype=self.dtype,
        )
        merged = PeftModel.from_pretrained(base, self.spec["lora_adapter"]).merge_and_unload()
        self.model = merged.to(self.device).eval()
        self.lm = getattr(self.model, "language_model", None) or getattr(self.model, "model", self.model)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def predict_document_from_image(
        self,
        image: Any,
        depth: str = "medium",
        full: bool = True,
        include_lettering: bool = False,
        max_new_tokens: int = 420,
    ) -> LuciaSceneDocument:
        """Show Lucia an image and let her next-token predict an organized symbolic scene document."""
        pil_im = image.convert("RGB")
        prompt = format_lucia_image_prompt(depth=depth, full=full, include_lettering=include_lettering)
        messages = [{"role": "user", "content": [{"type": "image", "image": pil_im}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        inputs = self.processor(text=[text], images=[pil_im], return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_ids = out[:, inputs["input_ids"].shape[1] :]
        raw = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        return parse_lucia_document(raw, depth=depth)

    @torch.no_grad()
    def predict_documents_from_images_batch(
        self,
        images: Sequence[Any],
        depth: str = "medium",
        full: bool = True,
        max_new_tokens: int = 380,
        batch_size: int = 8,
    ) -> List[LuciaSceneDocument]:
        """Batched greedy vision-to-scene-document generation (fast bulk extraction on GPU)."""
        prompt = format_lucia_image_prompt(depth=depth, full=full)
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        docs: List[LuciaSceneDocument] = []
        try:
            for s0 in range(0, len(images), batch_size):
                chunk = [im.convert("RGB") for im in images[s0 : s0 + batch_size]]
                texts = [
                    self.processor.apply_chat_template(
                        [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}],
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=False,
                    )
                    for im in chunk
                ]
                inputs = self.processor(text=texts, images=chunk, padding=True, return_tensors="pt").to(self.device)
                prompt_len = inputs["input_ids"].shape[1]
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                decoded = self.processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
                for raw in decoded:
                    docs.append(parse_lucia_document(raw.strip(), depth=depth))
        finally:
            self.tokenizer.padding_side = orig_side
        return docs

    @torch.no_grad()
    def predict_document_from_spec(
        self,
        spec_or_caption: Any,
        depth: str = "medium",
        full: bool = True,
        max_new_tokens: int = 420,
    ) -> LuciaSceneDocument:
        """Picture-free inference: Lucia expands a terse prompt/spec into a full organized scene document."""
        prompt = format_lucia_spec_prompt(spec_or_caption, depth=depth, full=full)
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        inputs = self.processor(text=[text], return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_ids = out[:, inputs["input_ids"].shape[1] :]
        raw = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        return parse_lucia_document(raw, depth=depth)

    @torch.no_grad()
    def predict_documents_from_specs_batch(
        self,
        specs: Sequence[Any],
        depth: str = "deep",
        full: bool = True,
        max_new_tokens: int = 420,
        batch_size: int = 16,
    ) -> List[LuciaSceneDocument]:
        """Batched picture-free T2I inference: Lucia expands terse captions/specs into full scene documents."""
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        docs: List[LuciaSceneDocument] = []
        try:
            for s0 in range(0, len(specs), batch_size):
                chunk = specs[s0 : s0 + batch_size]
                texts = [
                    self.processor.apply_chat_template(
                        [{"role": "user", "content": [{"type": "text", "text": format_lucia_spec_prompt(sp, depth=depth, full=full)}]}],
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=False,
                    )
                    for sp in chunk
                ]
                inputs = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
                prompt_len = inputs["input_ids"].shape[1]
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                decoded = self.processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
                for raw in decoded:
                    docs.append(parse_lucia_document(raw.strip(), depth=depth))
        finally:
            self.tokenizer.padding_side = orig_side
        return docs

    @torch.no_grad()
    def encode_documents_to_section_bundle(
        self,
        docs: Sequence[LuciaSceneDocument],
        max_sections: int = 24,
        max_doc_tokens: int = 512,
        exclude_wordings: Sequence[str] = ("caption",),
        include_unknown: bool = False,
        batch_size: int = 16,
    ) -> Dict[str, torch.Tensor]:
        """Single-pass span-aligned extraction of Lucia's penultimate hidden states per parsed section.

        Every document is read coherently in full by Lucia's LM (so later sections condition on
        earlier steps), then each section's exact character span is pooled via
        `0.5 * span_mean + 0.5 * span_last_token`, eliminating BOS/attention-sink dilution (P1b).
        """
        N = len(docs)
        D = int(self.spec["hidden_dim"])
        sec_embs = torch.zeros((N, max_sections, D), dtype=torch.bfloat16)
        role_ids = torch.zeros((N, max_sections), dtype=torch.long)
        facet_ids = torch.zeros((N, max_sections), dtype=torch.long)
        prov_ids = torch.full((N, max_sections), PROVENANCE_TO_ID["unknown"], dtype=torch.long)
        valid_mask = torch.zeros((N, max_sections), dtype=torch.bool)

        rendered: List[str] = []
        span_lists: List[List[Tuple[LuciaSection, int, int]]] = []
        for doc in docs:
            txt, sp = render_with_section_spans(
                doc, include_unknown=include_unknown, exclude_wordings=exclude_wordings
            )
            rendered.append(txt if txt.strip() else "see: empty scene")
            span_lists.append(sp[:max_sections])

        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        try:
            for s0 in range(0, N, batch_size):
                s1 = min(N, s0 + batch_size)
                chunk_txt = rendered[s0:s1]
                tok = self.tokenizer(
                    chunk_txt,
                    padding=True,
                    truncation=True,
                    max_length=max_doc_tokens,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                offsets = tok.pop("offset_mapping")  # [B, L, 2]
                ids = tok["input_ids"].to(self.device)
                am = tok["attention_mask"].to(self.device)
                out = self.lm(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[-2].float().cpu()  # [B, L, D]
                am_cpu = am.bool().cpu()

                for bi in range(s1 - s0):
                    g_idx = s0 + bi
                    offs = offsets[bi].tolist()
                    valid_len = int(am_cpu[bi].sum().item())
                    for si, (sec, c_start, c_end) in enumerate(span_lists[g_idx]):
                        tok_idxs = [
                            ti
                            for ti in range(valid_len)
                            if (offs[ti][1] > offs[ti][0]) and (offs[ti][1] > c_start) and (offs[ti][0] < c_end)
                        ]
                        if not tok_idxs:
                            continue
                        span_h = h[bi, tok_idxs]  # [T_span, D]
                        # Combine content-span mean + final content token (avoids BOS sink dilution)
                        vec = 0.5 * span_h.mean(dim=0) + 0.5 * span_h[-1]
                        sec_embs[g_idx, si] = vec.to(torch.bfloat16)
                        role_ids[g_idx, si] = sec.role_id
                        facet_ids[g_idx, si] = sec.facet_id
                        prov_ids[g_idx, si] = sec.provenance_id
                        valid_mask[g_idx, si] = (sec.provenance != "unknown")
        finally:
            self.tokenizer.padding_side = orig_side

        return {
            "section_embs": sec_embs,
            "role_ids": role_ids,
            "facet_ids": facet_ids,
            "prov_ids": prov_ids,
            "valid_mask": valid_mask,
        }

    def unload(self) -> None:
        del self.lm
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ Compact Bidirectional Document Encoder
@dataclass
class LuciaSceneDocumentEncoderConfig:
    """Configuration for the compact bidirectional Lucia Scene Document Encoder (~3.8M-5.8M params)."""

    input_dim: int = 1024          # Lucia penultimate state dim (1024 for 0.8B, 2048 for 2B)
    scene_dim: int = 512           # Output secondary conditioning dim
    num_layers: int = 2            # Lightweight bidirectional Transformer depth
    num_heads: int = 8
    mlp_ratio: float = 2.0
    num_roles: int = len(LUCIA_ROLES)       # 24 canonical Lucia grammar roles
    num_facets: int = len(LUCIA_FACETS)     # 5 Pentachoron facets (ENTITY/LAYOUT/OPTICS/AFFECT/VERIFY)
    num_provenances: int = len(PROVENANCE_TO_ID)  # 4 (thought/record/chain/unknown)
    use_facet_tokens: bool = True  # Prepend 5 learned Pentachoron facet summary query tokens
    use_reasoning_level: bool = False  # Optional zero-born 4-level (off/quick/medium/deep) reasoning toggle
    num_reasoning_levels: int = len(REASONING_LEVELS)  # 4 (0=off, 1=quick, 2=medium, 3=deep)


@dataclass
class LuciaSceneEncoding:
    """Structured output of `LuciaSceneDocumentEncoder` ready for secondary DiT conditioning."""

    scene_tokens: torch.Tensor     # (B, L_out, scene_dim) — [5 facet tokens | S section tokens]
    scene_mask: torch.Tensor       # (B, L_out) bool
    facet_tokens: torch.Tensor     # (B, 5, scene_dim) — Pentachoron facet vectors
    facet_mask: torch.Tensor       # (B, 5) bool — which facets were active in this document
    scene_global: torch.Tensor     # (B, scene_dim) — pooled global scene summary (0 if empty)
    section_facet_ids: Optional[torch.Tensor] = None  # (B, S) long — facet ID per section token
    reasoning_strength: Optional[torch.Tensor] = None  # (B,) float in [0, 1] when level/strength active


class _BidirectionalSceneBlock(nn.Module):
    """Pre-RMSNorm bidirectional self-attention block with QK-norm + strict fp32 or fast bf16 SDPA."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, fast_sdpa: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.fast_sdpa = bool(fast_sdpa)
        inner = max(32, int(round(dim * mlp_ratio)))

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = RMSNorm(dim)
        self.w1 = nn.Linear(dim, inner, bias=False)
        self.w2 = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]

        has_any = valid_mask.any(dim=-1, keepdim=True)  # [B, 1]
        safe_mask = torch.where(has_any, valid_mask, torch.ones_like(valid_mask))
        if self.fast_sdpa and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            attn_out = F.scaled_dot_product_attention(
                q.to(x.dtype),
                k.to(x.dtype),
                v.to(x.dtype),
                attn_mask=safe_mask[:, None, None, :].bool(),
                is_causal=False,
            )
        else:
            with fp32_guard(x.device):
                attn_bias = torch.zeros((B, 1, 1, L), device=x.device, dtype=torch.float32)
                attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], -1e9)
                attn_out = F.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), attn_mask=attn_bias, is_causal=False
                ).to(x.dtype)
        attn_out = self.proj(attn_out.transpose(1, 2).reshape(B, L, D))
        x = x + attn_out * valid_mask[..., None].to(x.dtype)

        mlp_out = self.w2(F.relu(self.w1(self.norm2(x))).square())
        x = x + mlp_out * valid_mask[..., None].to(x.dtype)
        return x


class LuciaSceneDocumentEncoder(nn.Module):
    """Compact bidirectional document encoder tailored to Lucia v1.2's 16-step symbolic-image grammar.

    Addresses causal-LLM multi-object conditioning bottlenecks:
      1. Full bidirectional cross-step contextualization across `see`, `place`, `relate`, `light`,
         `colour`, `mood`, `tags`, and grounded `[record]`/`[chain]` Q&A facts.
      2. Explicit epistemic abstention: `[unknown]` entries are hard-masked to 0.0 so uncertainty
         never injects hallucinated drift.
      3. Factorizes every scene document into a 5-vertex Pentachoron Facet representation
         (`ENTITY`, `LAYOUT`, `OPTICS`, `AFFECT`, `VERIFY`) with independent per-facet scaling,
         optional facet-only output masking (`facet_only_mask`, e.g. 30% training dropout to
         concentrate semantics into the 5 Pentachoron vertices), and both 5-token and full
         section-level cross-scene facet composition (`compose_facets`).
      4. Optional zero-born Reasoning Strength Toggle (`use_reasoning_level=True` or
         `enable_reasoning_strength()`): discrete `{0:off, 1:quick, 2:medium, 3:deep}` anchor
         embeddings + per-level Pentachoron facet gates with continuous `reasoning_strength in [0, 1]`
         interpolation and bit-exact `0.0` birth & toggle-off parity.
    """

    def __init__(self, config: LuciaSceneDocumentEncoderConfig):
        super().__init__()
        self.config = config
        D = config.scene_dim

        self.in_norm = RMSNorm(config.input_dim)
        self.in_proj = nn.Linear(config.input_dim, D, bias=False)

        # Named with `_emb` / `_gate` so `partition_scoped_weight_decay` keeps wd = 0.0
        self.role_emb = nn.Embedding(config.num_roles, D)
        self.facet_emb = nn.Embedding(config.num_facets, D)
        self.prov_emb = nn.Embedding(config.num_provenances, D)
        # Learnable epistemic provenance scalar gates: [thought=1.0, record=1.15, chain=0.85, unknown=0.0]
        self.prov_gate = nn.Parameter(torch.tensor([1.0, 1.15, 0.85, 0.0], dtype=torch.float32))
        self.facet_query_emb = nn.Parameter(torch.randn(config.num_facets, D) * 0.02)

        self.blocks = nn.ModuleList(
            [_BidirectionalSceneBlock(D, num_heads=config.num_heads, mlp_ratio=config.mlp_ratio) for _ in range(config.num_layers)]
        )
        self.out_norm = RMSNorm(D)

        nn.init.normal_(self.role_emb.weight, std=0.02)
        nn.init.normal_(self.facet_emb.weight, std=0.02)
        nn.init.normal_(self.prov_emb.weight, std=0.02)

        # Optional zero-born 4-level reasoning strength embeddings (created only when enabled
        # so pre-existing checkpoints retain exact state_dict compatibility).
        self.level_emb: Optional[nn.Embedding] = None
        self.level_facet_gate: Optional[nn.Parameter] = None
        if bool(getattr(config, "use_reasoning_level", False)):
            self.enable_reasoning_strength()

    def enable_reasoning_strength(self) -> "LuciaSceneDocumentEncoder":
        """Attach zero-born 4-level (`off/quick/medium/deep`) reasoning strength parameters.

        At birth, `level_emb == 0` and `level_facet_gate == 0` (`1 + 0.5*tanh(0) == 1.0`),
        preserving bit-exact `0.0` output parity on pre-existing checkpoints.
        """
        if self.level_emb is not None and self.level_facet_gate is not None:
            self.config.use_reasoning_level = True
            return self
        dev = self.in_proj.weight.device
        dt = self.in_proj.weight.dtype
        n_lvl = int(getattr(self.config, "num_reasoning_levels", len(REASONING_LEVELS)))
        self.level_emb = nn.Embedding(n_lvl, self.config.scene_dim, device=dev, dtype=dt)
        nn.init.zeros_(self.level_emb.weight)
        self.level_facet_gate = nn.Parameter(
            torch.zeros((n_lvl, self.config.num_facets), device=dev, dtype=torch.float32)
        )
        self.config.use_reasoning_level = True
        return self

    def _resolve_reasoning_conditioning(
        self,
        B: int,
        dev: torch.device,
        dtype: torch.dtype,
        reasoning_level: Optional[torch.Tensor | int | str],
        reasoning_strength: Optional[torch.Tensor | float],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Resolve discrete `reasoning_level` or continuous `reasoning_strength` -> `(active_mask, strength_f, lvl_emb, lvl_fgate)`."""
        if reasoning_level is None and reasoning_strength is None:
            return None, None, None, None

        n_lvl = int(getattr(self.config, "num_reasoning_levels", len(REASONING_LEVELS)))
        max_idx = max(1, n_lvl - 1)

        if reasoning_strength is not None:
            if isinstance(reasoning_strength, torch.Tensor):
                s = reasoning_strength.to(device=dev, dtype=torch.float32).reshape(-1)
                if s.numel() == 1 and B > 1:
                    s = s.expand(B)
            else:
                s = torch.full((B,), float(reasoning_strength), device=dev, dtype=torch.float32)
            s = s.clamp(0.0, 1.0)
            pos = s * float(max_idx)
        else:
            if isinstance(reasoning_level, str):
                lid = REASONING_DEPTH_TO_LEVEL.get(reasoning_level.strip().lower(), 2)
                pos = torch.full((B,), float(lid), device=dev, dtype=torch.float32)
            elif isinstance(reasoning_level, int):
                pos = torch.full((B,), float(max(0, min(max_idx, reasoning_level))), device=dev, dtype=torch.float32)
            else:
                pos = reasoning_level.to(device=dev, dtype=torch.float32).reshape(-1).clamp(0.0, float(max_idx))
                if pos.numel() == 1 and B > 1:
                    pos = pos.expand(B)
            s = pos / float(max_idx)

        active_mask = s > 0.0  # [B] bool (exact toggle-off at level=0 / strength=0.0)
        if self.level_emb is None or self.level_facet_gate is None:
            return active_mask, s, None, None

        lo = pos.floor().long().clamp(0, max_idx)
        hi = pos.ceil().long().clamp(0, max_idx)
        frac = (pos - lo.float()).clamp(0.0, 1.0)  # [B]

        e_lo = self.level_emb(lo).float()
        e_hi = self.level_emb(hi).float()
        lvl_emb = ((1.0 - frac[:, None]) * e_lo + frac[:, None] * e_hi).to(dtype)

        g_lo = self.level_facet_gate[lo].float()
        g_hi = self.level_facet_gate[hi].float()
        g_interp = (1.0 - frac[:, None]) * g_lo + frac[:, None] * g_hi
        # Exact 1.0 at birth (tanh(0) == 0), bounded in (0.5, 1.5)
        lvl_fgate = 1.0 + 0.5 * torch.tanh(g_interp)
        return active_mask, s, lvl_emb, lvl_fgate

    def set_fast_sdpa(self, enabled: bool) -> None:
        """Toggle QK-norm-guarded bf16 Flash/cuDNN SDPA across all scene encoder blocks."""
        for blk in self.blocks:
            blk.fast_sdpa = bool(enabled)

    def forward(
        self,
        section_embs: torch.Tensor,
        role_ids: torch.Tensor,
        facet_ids: torch.Tensor,
        prov_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        facet_scales: Optional[torch.Tensor] = None,
        facet_only_mask: Optional[torch.Tensor] = None,
        reasoning_level: Optional[torch.Tensor | int | str] = None,
        reasoning_strength: Optional[torch.Tensor | float] = None,
    ) -> LuciaSceneEncoding:
        """Encode a batch of Lucia structured scene documents into secondary conditioning tensors.

        Args:
            section_embs:       (B, S, input_dim) span-pooled Lucia hidden states per section.
            role_ids:           (B, S) long in [0, 23].
            facet_ids:          (B, S) long in [0, 4].
            prov_ids:           (B, S) long in [0, 3] (`3` = `unknown`, always strictly abstained).
            valid_mask:         (B, S) bool mask of present sections.
            facet_scales:       optional (5,) or (B, 5) float multipliers to dial or mute any of the
                                5 Pentachoron facets (`ENTITY`, `LAYOUT`, `OPTICS`, `AFFECT`, `VERIFY`).
            facet_only_mask:    optional (B,) bool mask. Where True, expose ONLY the 5 Pentachoron
                                facet summary tokens (masking out the section tail).
            reasoning_level:    optional discrete depth `{0:off, 1:quick, 2:medium, 3:deep}` (int, str, or [B] long).
            reasoning_strength: optional continuous strength dial in `[0.0, 1.0]` (float or [B] float);
                                takes precedence over `reasoning_level` when both are supplied.
        """
        B, S, _ = section_embs.shape
        dev = section_embs.device
        dtype = section_embs.dtype
        F_n = self.config.num_facets
        clamped_fids = facet_ids.clamp(0, F_n - 1)

        lvl_active, lvl_strength, lvl_emb, lvl_fgate = self._resolve_reasoning_conditioning(
            B, dev, dtype, reasoning_level=reasoning_level, reasoning_strength=reasoning_strength
        )

        # Strict epistemic abstention: provenance == unknown (3) is ALWAYS masked off!
        eff_valid = valid_mask.bool() & (prov_ids != PROVENANCE_TO_ID["unknown"])
        if lvl_active is not None:
            eff_valid = eff_valid & lvl_active[:, None]

        # Per-facet scaling / muting (if a facet scale is 0.0, mute its sections & facet token cleanly)
        if facet_scales is not None:
            fs = facet_scales.to(device=dev, dtype=torch.float32)
            if fs.ndim == 1:
                fs = fs[None, :].expand(B, -1)
            if lvl_fgate is not None:
                fs = fs * lvl_fgate
            sec_fscale = torch.gather(fs, dim=1, index=clamped_fids)  # [B, S]
            eff_valid = eff_valid & (sec_fscale.abs() > 0.0)
        elif lvl_fgate is not None:
            fs = lvl_fgate
            sec_fscale = torch.gather(fs, dim=1, index=clamped_fids)
            eff_valid = eff_valid & (sec_fscale.abs() > 0.0)
        else:
            fs = torch.ones((B, F_n), device=dev, dtype=torch.float32)
            sec_fscale = torch.ones((B, S), device=dev, dtype=torch.float32)

        # Project Lucia hidden states + inject role, facet, and provenance geometry
        x_sec = self.in_proj(self.in_norm(section_embs))
        x_sec = (
            x_sec
            + self.role_emb(role_ids.clamp(0, self.config.num_roles - 1))
            + self.facet_emb(clamped_fids)
            + self.prov_emb(prov_ids.clamp(0, self.config.num_provenances - 1))
        )
        # Apply provenance gate (unknown index hard-clamped to exact 0.0)
        pg = self.prov_gate.clone()
        pg = torch.cat((pg[:3], torch.zeros(1, device=pg.device, dtype=pg.dtype)), dim=0)
        sec_pg = pg[prov_ids.clamp(0, 3)].to(dtype)
        x_sec = x_sec * (sec_pg * sec_fscale.to(dtype) * eff_valid.to(dtype))[..., None]

        # Determine which of the 5 Pentachoron facets have at least one valid section
        any_valid = eff_valid.any(dim=-1, keepdim=True)  # [B, 1]
        facet_active = torch.zeros((B, F_n), device=dev, dtype=torch.bool)
        for fi in range(F_n):
            facet_active[:, fi] = (eff_valid & (clamped_fids == fi)).any(dim=-1)
        # Keep facet query active whenever document is non-empty AND facet scale != 0
        facet_mask = any_valid.expand(B, F_n) & (fs.abs() > 0.0)

        if self.config.use_facet_tokens:
            fq = self.facet_query_emb[None, :, :].expand(B, -1, -1).to(dtype)
            if lvl_emb is not None:
                fq = fq + lvl_emb[:, None, :]
            fq = fq * (fs.to(dtype) * facet_mask.to(dtype))[..., None]
            seq = torch.cat((fq, x_sec), dim=1)
            seq_mask = torch.cat((facet_mask, eff_valid), dim=1)
        else:
            seq = x_sec
            seq_mask = eff_valid

        for blk in self.blocks:
            seq = blk(seq, seq_mask)

        seq = self.out_norm(seq) * seq_mask[..., None].to(seq.dtype)

        if self.config.use_facet_tokens:
            facet_tokens = seq[:, :F_n, :] * fs.to(seq.dtype)[..., None]
            section_tokens = seq[:, F_n:, :]
            out_mask = seq_mask
            if facet_only_mask is not None:
                fo = facet_only_mask.to(device=dev, dtype=torch.bool)
                if fo.ndim == 0:
                    fo = fo.expand(B)
                keep_sec = eff_valid & (~fo[:, None])
                section_tokens = section_tokens * keep_sec[..., None].to(section_tokens.dtype)
                out_mask = torch.cat((facet_mask, keep_sec), dim=1)
            out_tokens = torch.cat((facet_tokens, section_tokens), dim=1)
        else:
            facet_tokens = torch.zeros((B, F_n, self.config.scene_dim), device=dev, dtype=seq.dtype)
            for fi in range(F_n):
                m_fi = (eff_valid & (clamped_fids == fi)).float()
                denom = m_fi.sum(dim=-1, keepdim=True).clamp_min(1.0)
                facet_tokens[:, fi, :] = ((seq.float() * m_fi[..., None]).sum(dim=1) / denom).to(seq.dtype)
            out_tokens = seq
            out_mask = seq_mask

        # Global scene summary = mean over active facet tokens + optional zero-born level_emb (exact 0 when empty)
        fm_f = facet_mask.float()[..., None]
        denom_g = fm_f.sum(dim=1).clamp_min(1.0)
        scene_global = (facet_tokens.float() * fm_f).sum(dim=1) / denom_g
        if lvl_emb is not None:
            scene_global = scene_global + lvl_emb.float()
        scene_global = scene_global * any_valid.float()

        return LuciaSceneEncoding(
            scene_tokens=out_tokens,
            scene_mask=out_mask,
            facet_tokens=facet_tokens,
            facet_mask=facet_active & facet_mask,
            scene_global=scene_global.to(seq.dtype),
            section_facet_ids=clamped_fids,
            reasoning_strength=lvl_strength,
        )

    @staticmethod
    def facet_only_view(enc: LuciaSceneEncoding) -> LuciaSceneEncoding:
        """Return a compact 5-token Pentachoron-only view of an encoded Lucia scene document."""
        F_n = enc.facet_tokens.shape[1]
        valid_f = enc.scene_mask[:, :F_n]
        return LuciaSceneEncoding(
            scene_tokens=enc.facet_tokens,
            scene_mask=valid_f,
            facet_tokens=enc.facet_tokens,
            facet_mask=enc.facet_mask,
            scene_global=enc.scene_global,
            section_facet_ids=None,
        )

    @staticmethod
    def facet_simplex_volume(facet_tokens: torch.Tensor) -> torch.Tensor:
        """Unit-circumradius 4-simplex (Pentachoron) volume proxy over the 5 scene facet vertices.

        Measures whether the 5 Lucia facets (`ENTITY`, `LAYOUT`, `OPTICS`, `AFFECT`, `VERIFY`)
        remain geometrically distinct on the unit shell S^{D-1} rather than collapsing together.
        """
        with fp32_guard(facet_tokens.device):
            v = F.normalize(facet_tokens.float(), dim=-1, eps=1e-6)  # [B, 5, D]
            edges = v[:, 1:, :] - v[:, :1, :]                        # [B, 4, D]
            gram = torch.bmm(edges, edges.transpose(1, 2))           # [B, 4, 4]
            eye = torch.eye(4, device=gram.device, dtype=torch.float32)[None]
            det = torch.linalg.det(gram + 1e-6 * eye).clamp_min(0.0)
            return torch.sqrt(det) / 24.0

    @staticmethod
    def compose_facets(
        enc_a: LuciaSceneEncoding,
        enc_b: LuciaSceneEncoding,
        from_b_facets: Sequence[str] = ("optics", "affect"),
        mode: str = "full",
    ) -> LuciaSceneEncoding:
        """Swap specific Pentachoron scene facets from Scene B onto Scene A (impossible with T5).

        Example: keep `ENTITY` + `LAYOUT` + `VERIFY` from Image A's Lucia reading while grafting
        `OPTICS` (`light`/`colour`) + `AFFECT` (`mood`/`story`/`critique`) from Image B's reading.

        Args:
            enc_a: base scene encoding (contributes non-swapped facets).
            enc_b: donor scene encoding (contributes `from_b_facets`).
            from_b_facets: facet names to take from `enc_b`.
            mode: `"full"` (default) swaps BOTH the 5 Pentachoron summary tokens AND the
                  corresponding facet-typed section tokens (masking out Scene A's old donor-facet
                  sections and splicing in Donor B's sections, with zero conflicting leakage);
                  `"facets_only"` outputs strictly the 5 composed Pentachoron summary tokens.
        """
        b_set = {FACET_TO_ID[f.lower()] for f in from_b_facets}
        F_n = len(LUCIA_FACETS)
        dev = enc_a.facet_tokens.device
        mask_b = torch.tensor([i in b_set for i in range(F_n)], device=dev, dtype=torch.bool)

        ft = torch.where(mask_b[None, :, None], enc_b.facet_tokens, enc_a.facet_tokens)
        fm = torch.where(mask_b[None, :], enc_b.facet_mask, enc_a.facet_mask)
        valid_f = torch.where(mask_b[None, :], enc_b.scene_mask[:, :F_n], enc_a.scene_mask[:, :F_n])
        denom = valid_f.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        sg = ((ft.float() * valid_f.float()[..., None]).sum(dim=1) / denom).to(ft.dtype)

        can_splice_sections = (
            mode == "full"
            and enc_a.section_facet_ids is not None
            and enc_b.section_facet_ids is not None
            and enc_a.scene_tokens.shape[1] > F_n
            and enc_b.scene_tokens.shape[1] > F_n
        )
        if not can_splice_sections:
            return LuciaSceneEncoding(
                scene_tokens=ft,
                scene_mask=valid_f,
                facet_tokens=ft,
                facet_mask=fm,
                scene_global=sg,
                section_facet_ids=None,
            )

        sec_a = enc_a.scene_tokens[:, F_n:, :]
        sec_m_a = enc_a.scene_mask[:, F_n:]
        fids_a = enc_a.section_facet_ids.clamp(0, F_n - 1)
        keep_a = sec_m_a & (~mask_b[fids_a])

        sec_b = enc_b.scene_tokens[:, F_n:, :]
        sec_m_b = enc_b.scene_mask[:, F_n:]
        fids_b = enc_b.section_facet_ids.clamp(0, F_n - 1)
        keep_b = sec_m_b & mask_b[fids_b]

        sec_a_clean = sec_a * keep_a[..., None].to(sec_a.dtype)
        sec_b_clean = sec_b * keep_b[..., None].to(sec_b.dtype)

        return LuciaSceneEncoding(
            scene_tokens=torch.cat((ft, sec_a_clean, sec_b_clean), dim=1),
            scene_mask=torch.cat((valid_f, keep_a, keep_b), dim=1),
            facet_tokens=ft,
            facet_mask=fm,
            scene_global=sg,
            section_facet_ids=torch.cat((fids_a, fids_b), dim=1),
        )


def format_avoid_prompt(prompt: str, avoid_terms: Sequence[str] | str) -> str:
    """Attach clean in-distribution `avoid:` negative constraints onto a plain prompt string.

    Checkpoint-neutral helper (preserves `len(LUCIA_ROLES) == 24` compatibility with all weights)
    for testing Layer-1 contrastive negative steering without modifying model state dicts.
    """
    base = str(prompt or "").strip()
    if isinstance(avoid_terms, str):
        terms = [t.strip() for t in avoid_terms.split(",") if t.strip()]
    else:
        terms = [str(t).strip() for t in avoid_terms if str(t).strip()]
    if not terms:
        return base
    avoid_line = "avoid: " + ", ".join(terms)
    return f"{base}\n{avoid_line}" if base else avoid_line


# ------------------------------------------------------------------ Zero-Born Secondary Scene Conditioning Adapter
class ZeroBornSceneConditioningBlock(nn.Module):
    """Zero-born secondary cross-attention + global scene modulation for `UnifiedFlowDiT`.

    Design invariants:
      - Zero-Birth: `out_proj` (weight & bias) and `global_ada` (weight & bias) are strictly
        zero-initialized -> exact `0.0` output delta at birth.
      - Bit-exact `0.0` toggle-off via true code-path skip whenever `scene_cond is None`,
        `scale == 0.0`, or all scene tokens are masked out (branchless `row_gate` with zero GPU-CPU sync).
      - Precision: QK-norm + strict fp32 or normalized bf16 SDPA attention logits.
      - Unit output scaling (no hidden gate damping).
      - Optional `precompute_kv` static cache eliminating per-ODE-step K/V projections.
    """

    def __init__(
        self,
        dim: int,
        scene_dim: int,
        num_heads: int = 8,
        time_dim: Optional[int] = None,
        fast_sdpa: bool = True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.scene_dim = scene_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.fast_sdpa = bool(fast_sdpa)

        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(scene_dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(scene_dim, dim, bias=False)
        self.v_proj = nn.Linear(scene_dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.out_proj = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Optional global scene modulation (time + scene_global -> zero-born shift/scale gate)
        mod_in = scene_dim + (time_dim or 0)
        self.global_ada = nn.Linear(mod_in, 2 * dim, bias=True)
        nn.init.zeros_(self.global_ada.weight)
        nn.init.zeros_(self.global_ada.bias)
        self.uses_time = time_dim is not None

    def effective_step_scale(self) -> float:
        return 1.0

    def precompute_kv(
        self,
        scene_cond: torch.Tensor,
        scene_valid_mask: Optional[torch.Tensor] = None,
        x_dtype: Optional[torch.dtype] = None,
    ) -> dict:
        """Precompute step-invariant K, V, safe attention mask, and `row_gate` once per ODE sample."""
        B, M, _ = scene_cond.shape
        dt = x_dtype if x_dtype is not None else scene_cond.dtype
        if scene_valid_mask is not None and (torch.compiler.is_compiling() or not bool(scene_valid_mask.all())):
            row_has = scene_valid_mask.any(dim=-1)
            safe_mask = torch.where(row_has[:, None], scene_valid_mask, torch.ones_like(scene_valid_mask))
            row_gate = row_has.to(dt)[:, None, None]
            bool_mask = safe_mask[:, None, None, :].bool()
            with fp32_guard(scene_cond.device):
                attn_bias = torch.zeros((B, 1, 1, M), device=scene_cond.device, dtype=torch.float32)
                attn_bias = attn_bias.masked_fill(~bool_mask, -1e9)
        else:
            row_gate = None
            bool_mask = None
            attn_bias = None

        kv_in = self.norm_kv(scene_cond)
        k = self.k_norm(self.k_proj(kv_in).view(B, M, self.num_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(kv_in).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        return {
            "k": k,
            "v": v,
            "kf": k.to(dt),
            "vf": v.to(dt),
            "row_gate": row_gate,
            "bool_mask": bool_mask,
            "attn_bias": attn_bias,
            "x_dtype": dt,
        }

    @staticmethod
    def slice_cached_kv(cached_kv: dict, start: int, end: int) -> dict:
        """Zero-copy batch slice of a `precompute_kv` dict."""
        out = {}
        for k, v in cached_kv.items():
            if isinstance(v, torch.Tensor):
                out[k] = v[start:end]
            else:
                out[k] = v
        return out

    def forward(
        self,
        x: torch.Tensor,
        scene_cond: Optional[torch.Tensor],
        scene_valid_mask: Optional[torch.Tensor] = None,
        scene_global: Optional[torch.Tensor] = None,
        t_emb: Optional[torch.Tensor] = None,
        scale: float = 1.0,
        cached_kv: Optional[dict] = None,
    ) -> torch.Tensor:
        # True code-path skip: exact 0.0 delta when disabled or absent
        if (scene_cond is None and cached_kv is None) or float(scale) == 0.0:
            return x

        B, N, D = x.shape
        hx = self.norm_q(x)
        q = self.q_norm(self.q_proj(hx).view(B, N, self.num_heads, self.head_dim).transpose(1, 2))

        use_fast = self.fast_sdpa and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
        if cached_kv is not None:
            row_gate = cached_kv["row_gate"]
            if row_gate is not None and row_gate.dtype != x.dtype:
                row_gate = row_gate.to(x.dtype)
            if use_fast:
                kf = cached_kv["kf"] if cached_kv["x_dtype"] == x.dtype else cached_kv["k"].to(x.dtype)
                vf = cached_kv["vf"] if cached_kv["x_dtype"] == x.dtype else cached_kv["v"].to(x.dtype)
                attn_out = F.scaled_dot_product_attention(
                    q.to(x.dtype), kf, vf, attn_mask=cached_kv["bool_mask"], is_causal=False
                )
            else:
                with fp32_guard(x.device):
                    attn_out = F.scaled_dot_product_attention(
                        q.float(),
                        cached_kv["k"].float(),
                        cached_kv["v"].float(),
                        attn_mask=cached_kv["attn_bias"],
                        is_causal=False,
                    ).to(x.dtype)
        else:
            M = scene_cond.shape[1]
            if scene_valid_mask is not None:
                row_has = scene_valid_mask.any(dim=-1)  # [B] — branchless, zero GPU->CPU sync!
                safe_mask = torch.where(row_has[:, None], scene_valid_mask, torch.ones_like(scene_valid_mask))
                row_gate = row_has.to(x.dtype)[:, None, None]
            else:
                safe_mask = None
                row_gate = None

            kv_in = self.norm_kv(scene_cond)
            k = self.k_norm(self.k_proj(kv_in).view(B, M, self.num_heads, self.head_dim).transpose(1, 2))
            v = self.v_proj(kv_in).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)

            if use_fast:
                # RMSNorm QK-norm guards logits; Flash/cuDNN SDPA accumulates softmax in fp32 internally
                bool_mask = safe_mask[:, None, None, :].bool() if safe_mask is not None else None
                attn_out = F.scaled_dot_product_attention(
                    q.to(x.dtype), k.to(x.dtype), v.to(x.dtype), attn_mask=bool_mask, is_causal=False
                )
            else:
                with fp32_guard(x.device):
                    attn_bias = None
                    if safe_mask is not None:
                        attn_bias = torch.zeros((B, 1, 1, M), device=x.device, dtype=torch.float32)
                        attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], -1e9)
                    attn_out = F.scaled_dot_product_attention(
                        q.float(), k.float(), v.float(), attn_mask=attn_bias, is_causal=False
                    ).to(x.dtype)

        delta = self.out_proj(attn_out.transpose(1, 2).reshape(B, N, D))

        if scene_global is not None:
            if self.uses_time and t_emb is not None:
                g_in = torch.cat((scene_global.to(x.dtype), F.silu(t_emb).to(x.dtype)), dim=-1)
            else:
                g_in = scene_global.to(x.dtype)
            g_shift, g_scale = self.global_ada(g_in).chunk(2, dim=-1)
            delta = delta + hx * g_scale[:, None, :] + g_shift[:, None, :]

        if row_gate is not None:
            delta = delta * row_gate
        return x + (float(scale) * delta)
