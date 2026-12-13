"""
Lucia Scene Causal Control, Per-Box Object Detector Grounding & 17-Keypoint Human Pose Audit
=============================================================================================

Provides automated, real-photo-calibrated evaluation beyond whole-image FID/CLIP:
  1. Wrong-Document Causal Control: compares generated images conditioned on photo A's own
     Lucia scene document vs photo B's scene document (same caption, boxes, and noise) via
     own-caption CLIP, wrong-doc CLIP steering shift, and mean L1 pixel difference.
  2. Per-Box Object Detector Grounding (`Faster R-CNN ResNet50-FPN v2`, COCO 80-class):
     measures exact requested-object hit rate, count MAE, inside-box mean IoU, and IoU>=0.50
     accuracy directly against guaranteed COCO GT boxes.
  3. Per-Box Crop Attribute CLIP: crops each generated image inside every GT bounding box and
     scores `"a photo of a <category>"` locally inside the box.
  4. 17-Keypoint Human Anatomy / Pose Sanity (`Keypoint R-CNN ResNet50-FPN`): evaluates person
     detection recall, face+shoulder keypoint coherence (catches faceless torsos and inverted
     anatomy), and overlapping duplicate-person rate on held-out person prompts.
"""

from __future__ import annotations

import collections
import gc
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Normalized COCO category name aliases between detection-datasets/coco and torchvision COCO 91
_COCO_NAME_ALIASES: Dict[str, str] = {
    "aeroplane": "airplane",
    "sofa": "couch",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "tvmonitor": "tv",
    "motorbike": "motorcycle",
    "hair drier": "hair drier",
    "hair dryer": "hair drier",
}

# Standard COCO 17 keypoint indices:
# 0:nose, 1:left_eye, 2:right_eye, 3:left_ear, 4:right_ear,
# 5:left_shoulder, 6:right_shoulder, 7:left_elbow, 8:right_elbow,
# 9:left_wrist, 10:right_wrist, 11:left_hip, 12:right_hip,
# 13:left_knee, 14:right_knee, 15:left_ankle, 16:right_ankle
_FACE_KPTS = (0, 1, 2, 3, 4)
_SHOULDER_KPTS = (5, 6)
_HIP_KPTS = (11, 12)

# Clean COCO-80 lexical map for parsing prompt-named objects and explicit counts (used in prompt-expansion evaluation)
_COCO_PROMPT_WORDS: Dict[str, str] = {
    "person": "person people persons man men woman women boy boys girl girls child children kid kids baby babies toddler toddlers lady ladies guy guys gentleman gentlemen player players skier skiers snowboarder snowboarders surfer surfers skateboarder skateboarders skater skaters rider riders cyclist cyclists bicyclist bicyclists motorcyclist motorcyclists biker bikers pedestrian pedestrians crowd spectator spectators batter batters catcher catchers umpire umpires chef chefs driver drivers passenger passengers worker workers officer officers policeman policemen soldier soldiers couple teenager teenagers bride groom farmer athlete athletes performer performers student students",
    "bicycle": "bicycle bicycles tricycle bike bikes",
    "car": "car cars automobile automobiles sedan sedans suv suvs jeep jeeps taxi taxis hatchback minivan minivans van vans limousine",
    "motorcycle": "motorcycle motorcycles motorbike motorbikes moped mopeds scooter scooters",
    "airplane": "airplane airplanes plane planes jet jets airliner airliners aircraft jetliner biplane biplanes seaplane aeroplane",
    "bus": "bus buses minibus double-decker",
    "train": "train trains locomotive locomotives tram trams streetcar subway caboose",
    "truck": "truck trucks pickup lorry lorries firetruck",
    "boat": "boat boats ship ships sailboat sailboats motorboat motorboats dinghy speedboat canoe canoes yacht yachts kayak kayaks catamaran rowboat rowboats ferry gondola gondolas barge tugboat",
    "traffic light": "traffic-light traffic-lights traffic-signal traffic-signals stoplight stoplights stop-light stop-lights",
    "fire hydrant": "fire-hydrant fire-hydrants hydrant hydrants fireplug",
    "stop sign": "stop-sign stop-signs",
    "parking meter": "parking-meter parking-meters",
    "bench": "bench benches pew pews",
    "bird": "bird birds seagull seagulls gull gulls goose geese duck ducks ducklings owl owls parrot parrots pigeon pigeons pelican pelicans heron swan swans flamingo flamingos ostrich crow crows sparrow sparrows parakeet hummingbird rooster peacock eagle hawk penguin penguins",
    "cat": "cat cats kitten kittens feline tabby kitty",
    "dog": "dog dogs puppy puppies pup beagle poodle retriever bulldog terrier chihuahua dachshund labrador husky collie pug canine",
    "horse": "horse horses pony ponies colt foal stallion mare",
    "sheep": "sheep lamb lambs ewe ewes",
    "cow": "cow cows cattle calf calves ox oxen bull bulls heifer bison buffalo",
    "elephant": "elephant elephants",
    "bear": "bear bears panda pandas",
    "zebra": "zebra zebras",
    "giraffe": "giraffe giraffes",
    "backpack": "backpack backpacks rucksack knapsack",
    "umbrella": "umbrella umbrellas parasol parasols",
    "handbag": "handbag handbags purse purses",
    "tie": "necktie neckties bow-tie bow-ties tie",
    "suitcase": "suitcase suitcases luggage baggage",
    "frisbee": "frisbee frisbees flying-disc flying-disk",
    "skis": "ski skis",
    "snowboard": "snowboard snowboards",
    "sports ball": "ball balls baseball basketball football volleyball soccer-ball tennis-ball",
    "kite": "kite kites",
    "baseball bat": "baseball-bat baseball-bats bat bats",
    "baseball glove": "baseball-glove baseball-gloves mitt mitts catcher's-mitt",
    "skateboard": "skateboard skateboards",
    "surfboard": "surfboard surfboards surf-board surf-boards",
    "tennis racket": "tennis-racket tennis-rackets tennis-racquet racket rackets racquet racquets",
    "bottle": "bottle bottles",
    "wine glass": "wine-glass wine-glasses wineglass wineglasses goblet goblets",
    "cup": "cup cups mug mugs teacup teacups",
    "fork": "fork forks",
    "knife": "knife knives",
    "spoon": "spoon spoons",
    "bowl": "bowl bowls",
    "banana": "banana bananas",
    "apple": "apple apples",
    "sandwich": "sandwich sandwiches hamburger hamburgers burger burgers cheeseburger panini",
    "orange": "oranges tangerine tangerines mandarin mandarins clementine clementines",
    "broccoli": "broccoli",
    "carrot": "carrot carrots",
    "hot dog": "hot-dog hot-dogs hotdog hotdogs frankfurter",
    "pizza": "pizza pizzas",
    "donut": "donut donuts doughnut doughnuts",
    "cake": "cake cakes cupcake cupcakes cheesecake",
    "chair": "chair chairs armchair armchairs recliner stool stools",
    "couch": "couch couches sofa sofas loveseat settee futon",
    "potted plant": "potted-plant potted-plants houseplant houseplants",
    "bed": "bed beds",
    "dining table": "table tables desk desks",
    "toilet": "toilet toilets urinal urinals commode",
    "tv": "tv tvs television televisions",
    "laptop": "laptop laptops macbook",
    "mouse": "mouse mice",
    "remote": "remote remotes remote-control remote-controls",
    "keyboard": "keyboard keyboards",
    "cell phone": "cell-phone cell-phones cellphone cellphones mobile-phone mobile-phones phone phones smartphone smartphones iphone",
    "microwave": "microwave microwaves",
    "oven": "oven ovens stove stoves stovetop",
    "toaster": "toaster toasters",
    "sink": "sink sinks",
    "refrigerator": "refrigerator refrigerators fridge fridges",
    "book": "book books",
    "clock": "clock clocks",
    "vase": "vase vases",
    "scissors": "scissors shears",
    "teddy bear": "teddy-bear teddy-bears teddy teddies stuffed-bear stuffed-bears",
    "hair drier": "hair-drier hair-dryer hair-dryers hairdryer blow-dryer",
    "toothbrush": "toothbrush toothbrushes",
}
_PROMPT_JOIN_PHRASES = (
    "traffic light", "traffic lights", "traffic signal", "traffic signals", "stop light", "stop lights",
    "fire hydrant", "fire hydrants", "stop sign", "stop signs", "parking meter", "parking meters",
    "bow tie", "bow ties", "flying disc", "flying disk", "baseball bat", "baseball bats",
    "baseball glove", "baseball gloves", "catcher's mitt", "surf board", "surf boards",
    "tennis racket", "tennis rackets", "tennis racquet", "tennis ball", "soccer ball",
    "wine glass", "wine glasses", "hot dog", "hot dogs", "potted plant", "potted plants",
    "remote control", "remote controls", "cell phone", "cell phones", "mobile phone", "mobile phones",
    "teddy bear", "teddy bears", "stuffed bear", "stuffed bears", "hair drier", "hair dryer",
    "hair dryers", "blow dryer", "double decker",
)
_PROMPT_NON_OBJECT_PHRASES = (
    "train track", "train tracks", "train station", "train yard", "train platform", "train car", "train cars",
    "car park", "bus stop", "bus station", "bus shelter", "boat dock", "boat house",
    "ski lift", "ski slope", "ski slopes", "ski resort", "ski pole", "ski poles", "ski jacket",
    "ski trail", "ski hill", "ski area", "ski boots", "ski helmet", "ski suit", "ski goggles",
    "flower bed", "flower beds", "truck bed", "bed of", "garden bed", "table lamp", "table top",
    "table tennis", "sheep dog", "horse racing", "cat food", "dog food", "dog park",
    "bird house", "bird feeder", "bird bath", "toilet paper", "book shelf", "book shelves",
    "book case", "pizza cutter", "pizza box", "cake stand", "orange juice", "apple juice",
    "banana tree", "dining room", "couple of", "subway car", "rail car", "cable car",
    "zebra stripes", "zebra crossing", "ball cap", "phone booth", "ball game", "ball park",
    "ball field", "ball player", "to tie", "sink into", "sinks into",
)
_PROMPT_NUMBERS: Dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
}
_PROMPT_NEGATIONS = frozenset({"no", "without", "not", "nor", "neither", "never", "absent"})
_PROMPT_ANIMALS = frozenset({"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"})
_PROMPT_WORD_TO_KINDS: Dict[str, Set[str]] = collections.defaultdict(set)
for _k_cat, _ws in _COCO_PROMPT_WORDS.items():
    for _w in _ws.split():
        _PROMPT_WORD_TO_KINDS[_w].add(_k_cat)
_PROMPT_JOIN_RES = [
    (re.compile(r"\b" + re.escape(p) + r"\b"), p.replace(" ", "-"))
    for p in sorted(_PROMPT_JOIN_PHRASES, key=len, reverse=True)
]
_PROMPT_DROP_RES = [
    re.compile(r"\b" + re.escape(p) + r"\b")
    for p in sorted(_PROMPT_NON_OBJECT_PHRASES, key=len, reverse=True)
]


def normalize_coco_category_name(name: str) -> str:
    low = " ".join((name or "").strip().lower().split())
    return _COCO_NAME_ALIASES.get(low, low)


def extract_prompt_coco_objects_and_counts(text: str) -> Tuple[Set[str], List[Tuple[int, str]]]:
    """Extract COCO-80 object categories and explicit numeric counts named in a natural-language prompt."""
    t = (text or "").lower().replace("’", "'")
    for pat in _PROMPT_DROP_RES:
        t = pat.sub(" , ", t)
    for pat, joined in _PROMPT_JOIN_RES:
        t = pat.sub(joined, t)
    tokens = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*|[.,;:!?\n]", t)

    kinds: Set[str] = set()
    counts: List[Tuple[int, str]] = []
    for i, tok in enumerate(tokens):
        matched = _PROMPT_WORD_TO_KINDS.get(tok)
        if not matched:
            continue
        back: List[str] = []
        for prev in reversed(tokens[max(0, i - 4) : i]):
            if prev in ".,;:!?\n":
                break
            back.append(prev)
        if any(w in _PROMPT_NEGATIONS for w in back[:3]):
            continue
        if tok == "baby" and i + 1 < len(tokens) and (_PROMPT_WORD_TO_KINDS.get(tokens[i + 1], set()) & _PROMPT_ANIMALS):
            continue
        kinds |= matched
        if len(matched) == 1:
            kind_one = next(iter(matched))
            is_plural_or_one = tok.endswith(("s", "en", "ple", "ce", "ep", "le")) or (back[:1] == ["one"] or back[:1] == ["1"])
            if is_plural_or_one:
                for prev in back[:3]:
                    if prev in _PROMPT_NUMBERS:
                        counts.append((_PROMPT_NUMBERS[prev], kind_one))
                        break
    return kinds, counts


def score_detections_against_prompt(
    det_names: Sequence[str],
    det_scores: Sequence[float],
    prompt_kinds: Set[str],
    prompt_counts: Sequence[Tuple[int, str]],
    score_thresh: float = 0.50,
) -> Dict[str, float]:
    """Score detected COCO categories against objects & explicit counts named in a typed prompt (box-free)."""
    det_counter = collections.Counter(
        normalize_coco_category_name(n)
        for n, s in zip(det_names, det_scores)
        if float(s) >= float(score_thresh)
    )
    det_kinds = set(det_counter.keys())
    hits = len(prompt_kinds & det_kinds)
    kinds_no_person = prompt_kinds - {"person"}
    hits_no_person = len(kinds_no_person & det_kinds)

    cnt_exact = 0.0
    cnt_abs_err = 0.0
    for req_n, kind in prompt_counts:
        got_n = int(det_counter.get(kind, 0))
        if got_n == int(req_n):
            cnt_exact += 1.0
        cnt_abs_err += abs(float(got_n) - float(req_n))

    return {
        "n_kinds": float(len(prompt_kinds)),
        "kind_hits": float(hits),
        "n_kinds_no_person": float(len(kinds_no_person)),
        "kind_hits_no_person": float(hits_no_person),
        "n_counts": float(len(prompt_counts)),
        "count_exact": cnt_exact,
        "count_abs_err": cnt_abs_err,
    }


def box_iou_xyxy(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-12 else 0.0


def score_detections_against_gt(
    det_boxes_norm: Sequence[Tuple[float, float, float, float]],
    det_names: Sequence[str],
    det_scores: Sequence[float],
    gt_boxes_norm: Sequence[Tuple[float, float, float, float]],
    gt_names: Sequence[str],
    score_thresh: float = 0.50,
) -> Dict[str, float]:
    """Match predicted object detections to one image's GT boxes and categories."""
    filt = [
        (b, normalize_coco_category_name(n), float(s))
        for b, n, s in zip(det_boxes_norm, det_names, det_scores)
        if float(s) >= float(score_thresh)
    ]
    n_gt = len(gt_names)
    if n_gt == 0:
        return {"n_gt": 0.0, "hits": 0.0, "iou_sum": 0.0, "iou50_hits": 0.0, "count_err": float(len(filt))}

    used = set()
    hits = 0.0
    iou_sum = 0.0
    iou50_hits = 0.0
    for gbox, gname in zip(gt_boxes_norm, gt_names):
        gn = normalize_coco_category_name(gname)
        best_j = -1
        best_iou = -1.0
        for j, (dbox, dname, _ds) in enumerate(filt):
            if j in used or dname != gn:
                continue
            ov = box_iou_xyxy(gbox, dbox)
            if ov > best_iou:
                best_iou = ov
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            hits += 1.0
            iou_sum += max(0.0, best_iou)
            if best_iou >= 0.50:
                iou50_hits += 1.0
    return {
        "n_gt": float(n_gt),
        "hits": hits,
        "iou_sum": iou_sum,
        "iou50_hits": iou50_hits,
        "count_err": abs(float(len(filt)) - float(n_gt)),
    }


def score_person_pose_anatomy(
    person_boxes: Sequence[Tuple[float, float, float, float]],
    person_scores: Sequence[float],
    keypoints_xyv: np.ndarray,
    keypoints_scores: Optional[np.ndarray] = None,
    det_thresh: float = 0.70,
    kpt_score_thresh: float = 0.0,
) -> Dict[str, float]:
    """Assess 17-keypoint human anatomy coherence for one image.

    A detected person passes the basic face+torso anatomy check if:
      - At least 2 of 5 face keypoints (`nose`, `eyes`, `ears`) are visible/confident, AND
      - Both shoulders (`5`, `6`) are visible/confident, AND
      - The mean face y-coordinate lies above (or at most marginally below) the shoulder midpoint
        plus 15% of box height (catches upside-down/missing heads while tolerating leaning poses).
    Also tracks overlapping duplicate-person detections (`IoU > 0.35`, catches fused/double-headed forms).
    """
    keep = [i for i, s in enumerate(person_scores) if float(s) >= float(det_thresh)]
    n_det = len(keep)
    if n_det == 0:
        return {"detected": 0.0, "n_persons": 0.0, "n_valid": 0.0, "has_dup_overlap": 0.0}

    n_valid = 0
    for idx in keep:
        box = person_boxes[idx]
        bh = max(1.0, float(box[3] - box[1]))
        kxy = keypoints_xyv[idx]  # [17, 3]
        if keypoints_scores is not None:
            ksc = keypoints_scores[idx]
            vis = (kxy[:, 2] > 0.0) & (ksc >= float(kpt_score_thresh))
        else:
            vis = kxy[:, 2] > 0.0

        face_vis = [k for k in _FACE_KPTS if bool(vis[k])]
        sh_vis = [k for k in _SHOULDER_KPTS if bool(vis[k])]
        if len(face_vis) >= 2 and len(sh_vis) == 2:
            face_y = float(np.mean([kxy[k, 1] for k in face_vis]))
            sh_y = float(np.mean([kxy[k, 1] for k in sh_vis]))
            if face_y <= sh_y + 0.15 * bh:
                n_valid += 1

    has_dup = 0.0
    for a in range(n_det):
        for b in range(a + 1, n_det):
            if box_iou_xyxy(person_boxes[keep[a]], person_boxes[keep[b]]) > 0.35:
                has_dup = 1.0
                break
        if has_dup > 0.0:
            break

    return {
        "detected": 1.0,
        "n_persons": float(n_det),
        "n_valid": float(n_valid),
        "has_dup_overlap": has_dup,
    }


@torch.no_grad()
def compute_per_box_crop_clip(
    images_u8: torch.Tensor,
    gt_boxes_norm_list: Sequence[Sequence[Tuple[float, float, float, float]]],
    gt_cat_names_list: Sequence[Sequence[str]],
    judge: Any,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Crop each image inside every GT bounding box and score local CLIP similarity to its class."""
    N, _, H, W = images_u8.shape
    crops: List[torch.Tensor] = []
    prompts: List[str] = []
    crop_img_idx: List[int] = []
    for i in range(N):
        im = images_u8[i]
        for (x0, y0, x1, y1), cname in zip(gt_boxes_norm_list[i], gt_cat_names_list[i]):
            px0 = max(0, min(W - 1, int(round(x0 * W))))
            py0 = max(0, min(H - 1, int(round(y0 * H))))
            px1 = max(px0 + 1, min(W, int(round(x1 * W))))
            py1 = max(py0 + 1, min(H, int(round(y1 * H))))
            if (px1 - px0) < 16 or (py1 - py0) < 16:
                continue
            crop = im[:, py0:py1, px0:px1].float().unsqueeze(0)
            crop_rs = F.interpolate(crop, size=(224, 224), mode="bilinear", align_corners=False).squeeze(0)
            crops.append(crop_rs.clamp(0.0, 255.0).round().to(torch.uint8))
            prompts.append(f"a photo of a {normalize_coco_category_name(cname)}")
            crop_img_idx.append(i)

    if not crops:
        return {"crop_clip_mean": None, "n_crops": 0, "per_image_crop_clip": [None] * N}

    unique_prompts = sorted(set(prompts))
    p_to_idx = {p: k for k, p in enumerate(unique_prompts)}
    e_txt = judge.embed_texts(unique_prompts)  # [U, D]
    e_txt = F.normalize(e_txt.float(), dim=-1)

    sims: List[float] = []
    for s0 in range(0, len(crops), batch_size):
        s1 = min(len(crops), s0 + batch_size)
        batch_u8 = torch.stack(crops[s0:s1], dim=0)
        e_im = F.normalize(judge.embed_images(batch_u8).float(), dim=-1)
        t_idx = torch.tensor([p_to_idx[p] for p in prompts[s0:s1]], dtype=torch.long)
        sc = (e_im * e_txt[t_idx]).sum(dim=-1) * 100.0
        sims.extend(sc.cpu().tolist())

    by_img: List[List[float]] = [[] for _ in range(N)]
    for im_i, val in zip(crop_img_idx, sims):
        by_img[im_i].append(float(val))
    per_img_mean: List[Optional[float]] = [
        round(float(np.mean(vs)), 4) if vs else None for vs in by_img
    ]
    return {
        "crop_clip_mean": round(float(np.mean(sims)), 3),
        "n_crops": len(sims),
        "per_image_crop_clip": per_img_mean,
    }


def _load_torchvision_detectors(device: torch.device) -> Tuple[Any, List[str], Any]:
    try:
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            KeypointRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn_v2,
            keypointrcnn_resnet50_fpn,
        )

        w_det = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        det_cats = list(w_det.meta["categories"])
        det_model = fasterrcnn_resnet50_fpn_v2(weights=w_det).to(device).eval()
        w_pose = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        pose_model = keypointrcnn_resnet50_fpn(weights=w_pose).to(device).eval()
        return det_model, det_cats, pose_model
    except Exception as exc:
        print(f"[LUCIA AUDIT] Pretrained torchvision detectors unavailable ({exc}); running CLIP/crop/causal audit only.", flush=True)
        return None, [], None


@torch.no_grad()
def evaluate_lucia_scene_and_anatomy(
    images_by_cond: Mapping[str, torch.Tensor],
    *,
    human_captions: Sequence[str],
    own_scene_captions: Sequence[str],
    wrong_scene_captions: Sequence[str],
    gt_boxes_norm_list: Sequence[Sequence[Tuple[float, float, float, float]]],
    gt_cat_names_list: Sequence[Sequence[str]],
    judge: Any,
    device: torch.device,
    right_doc_key: str = "vis_fused_cfg5",
    run_detectors: bool = True,
    det_batch_size: int = 8,
    alt_human_captions: Optional[Sequence[str]] = None,
    return_per_photo: bool = False,
) -> Any:
    """Run full Lucia scene causal control + per-box detector/crop CLIP + 17-keypoint pose audit.

    When `alt_human_captions` is provided, every condition is also scored against the held-out
    neutral second COCO human caption (`clip_alt_human`), unseen by every writer.
    When `return_per_photo=True`, returns `(results, per_photo)` for paired standard-error computation.
    """
    results: Dict[str, Dict[str, Any]] = {}
    per_photo: Dict[str, Dict[str, Any]] = {}

    e_human = F.normalize(judge.embed_texts(list(human_captions)).float(), dim=-1)
    e_own_sc = F.normalize(judge.embed_texts([c if c.strip() else " " for c in own_scene_captions]).float(), dim=-1)
    e_wrong_sc = F.normalize(judge.embed_texts([c if c.strip() else " " for c in wrong_scene_captions]).float(), dim=-1)
    e_alt_human = (
        F.normalize(judge.embed_texts([c if c.strip() else " " for c in alt_human_captions]).float(), dim=-1)
        if alt_human_captions is not None
        else None
    )

    ref_right_img = images_by_cond.get(right_doc_key)

    det_model, det_cats, pose_model = (None, [], None)
    if run_detectors:
        det_model, det_cats, pose_model = _load_torchvision_detectors(device)

    person_indices = [
        i for i, names in enumerate(gt_cat_names_list)
        if any(normalize_coco_category_name(n) == "person" for n in names)
    ]

    for cond_name, imgs_u8 in images_by_cond.items():
        N, _, H, W = imgs_u8.shape
        # 1. Whole-image CLIP to own human caption, neutral alt human caption, own scene caption, and WRONG caption
        e_im_chunks = []
        for s0 in range(0, N, 32):
            e_im_chunks.append(judge.embed_images(imgs_u8[s0 : s0 + 32]).float())
        e_im = F.normalize(torch.cat(e_im_chunks, dim=0), dim=-1)

        clip_own_vec = ((e_im * e_human).sum(dim=-1) * 100.0).cpu().tolist()
        clip_own_sc_vec = ((e_im * e_own_sc).sum(dim=-1) * 100.0).cpu().tolist()
        clip_wrong_sc_vec = ((e_im * e_wrong_sc).sum(dim=-1) * 100.0).cpu().tolist()

        clip_own = float(np.mean(clip_own_vec))
        clip_own_sc = float(np.mean(clip_own_sc_vec))
        clip_wrong_sc = float(np.mean(clip_wrong_sc_vec))

        row: Dict[str, Any] = {
            "clip_own": round(clip_own, 3),
            "clip_own_scene": round(clip_own_sc, 3),
            "clip_wrong_doc": round(clip_wrong_sc, 3),
            "scene_selectivity_margin": round(clip_own_sc - clip_wrong_sc, 3),
        }
        pp: Dict[str, Any] = {
            "clip_own": [round(float(v), 4) for v in clip_own_vec],
            "clip_own_scene": [round(float(v), 4) for v in clip_own_sc_vec],
            "clip_wrong_doc": [round(float(v), 4) for v in clip_wrong_sc_vec],
        }
        if e_alt_human is not None:
            clip_alt_vec = ((e_im * e_alt_human).sum(dim=-1) * 100.0).cpu().tolist()
            row["clip_alt_human"] = round(float(np.mean(clip_alt_vec)), 3)
            pp["clip_alt_human"] = [round(float(v), 4) for v in clip_alt_vec]

        if ref_right_img is not None and ref_right_img.shape == imgs_u8.shape:
            l1_vec = (imgs_u8.float() - ref_right_img.float()).abs().mean(dim=(1, 2, 3)).cpu().tolist()
            row["pixel_l1_vs_right_doc"] = round(float(np.mean(l1_vec)), 2)
            pp["pixel_l1_vs_right_doc"] = [round(float(v), 3) for v in l1_vec]

        # 2. Per-box crop CLIP inside every GT bounding box
        crop_res = compute_per_box_crop_clip(imgs_u8, gt_boxes_norm_list, gt_cat_names_list, judge)
        row["crop_clip_mean"] = crop_res["crop_clip_mean"]
        row["n_crops"] = crop_res["n_crops"]
        pp["crop_clip"] = crop_res["per_image_crop_clip"]

        # 3. Object detector hit rate, count MAE, and inside-box IoU
        if det_model is not None:
            tot_gt = tot_hits = tot_iou = tot_iou50 = tot_cerr = 0.0
            pp_gt: List[float] = []
            pp_hits: List[float] = []
            pp_iou: List[float] = []
            pp_iou50: List[float] = []
            pp_cerr: List[float] = []
            for s0 in range(0, N, det_batch_size):
                s1 = min(N, s0 + det_batch_size)
                batch_list = [(imgs_u8[k].to(device=device, dtype=torch.float32) / 255.0) for k in range(s0, s1)]
                preds = det_model(batch_list)
                for offset, pr in enumerate(preds):
                    gi = s0 + offset
                    boxes_px = pr["boxes"].detach().cpu().numpy()
                    labels = pr["labels"].detach().cpu().tolist()
                    scores = pr["scores"].detach().cpu().tolist()
                    boxes_norm = [
                        (float(b[0] / W), float(b[1] / H), float(b[2] / W), float(b[3] / H))
                        for b in boxes_px
                    ]
                    names = [det_cats[lb] if 0 <= lb < len(det_cats) else "unknown" for lb in labels]
                    sc = score_detections_against_gt(
                        boxes_norm, names, scores, gt_boxes_norm_list[gi], gt_cat_names_list[gi], score_thresh=0.50
                    )
                    tot_gt += sc["n_gt"]
                    tot_hits += sc["hits"]
                    tot_iou += sc["iou_sum"]
                    tot_iou50 += sc["iou50_hits"]
                    tot_cerr += sc["count_err"]
                    pp_gt.append(sc["n_gt"])
                    pp_hits.append(sc["hits"])
                    pp_iou.append(round(sc["iou_sum"], 4))
                    pp_iou50.append(sc["iou50_hits"])
                    pp_cerr.append(sc["count_err"])
            row["box_hit_rate"] = round(tot_hits / max(tot_gt, 1.0), 4)
            row["box_mean_iou"] = round(tot_iou / max(tot_gt, 1.0), 4)
            row["box_iou50_rate"] = round(tot_iou50 / max(tot_gt, 1.0), 4)
            row["count_mae"] = round(tot_cerr / max(float(N), 1.0), 3)
            row["n_gt_boxes"] = int(tot_gt)
            pp["box_n_gt"] = pp_gt
            pp["box_hits"] = pp_hits
            pp["box_iou_sum"] = pp_iou
            pp["box_iou50_hits"] = pp_iou50
            pp["count_err"] = pp_cerr

        # 4. 17-keypoint human anatomy sanity on person-containing prompts
        if pose_model is not None and person_indices:
            p_det_imgs = 0.0
            p_tot = 0.0
            p_valid = 0.0
            p_dup = 0.0
            pp_p_det: List[Optional[float]] = [None] * N
            pp_p_tot: List[Optional[float]] = [None] * N
            pp_p_val: List[Optional[float]] = [None] * N
            pp_p_dup: List[Optional[float]] = [None] * N
            for s0 in range(0, len(person_indices), det_batch_size):
                idxs = person_indices[s0 : s0 + det_batch_size]
                batch_list = [(imgs_u8[k].to(device=device, dtype=torch.float32) / 255.0) for k in idxs]
                preds = pose_model(batch_list)
                for im_idx, pr in zip(idxs, preds):
                    boxes_px = [tuple(float(v) for v in b) for b in pr["boxes"].detach().cpu().numpy()]
                    scores = pr["scores"].detach().cpu().tolist()
                    kpts = pr["keypoints"].detach().cpu().numpy()
                    ksc = pr["keypoints_scores"].detach().cpu().numpy() if "keypoints_scores" in pr else None
                    ps = score_person_pose_anatomy(boxes_px, scores, kpts, ksc, det_thresh=0.70, kpt_score_thresh=0.0)
                    p_det_imgs += ps["detected"]
                    p_tot += ps["n_persons"]
                    p_valid += ps["n_valid"]
                    p_dup += ps["has_dup_overlap"]
                    pp_p_det[im_idx] = ps["detected"]
                    pp_p_tot[im_idx] = ps["n_persons"]
                    pp_p_val[im_idx] = ps["n_valid"]
                    pp_p_dup[im_idx] = ps["has_dup_overlap"]
            row["n_person_prompts"] = len(person_indices)
            row["pose_person_recall"] = round(p_det_imgs / max(float(len(person_indices)), 1.0), 4)
            row["pose_valid_rate"] = round(p_valid / max(p_tot, 1.0), 4) if p_tot > 0 else 0.0
            row["pose_dup_overlap_rate"] = round(p_dup / max(float(len(person_indices)), 1.0), 4)
            pp["pose_detected"] = pp_p_det
            pp["pose_n_persons"] = pp_p_tot
            pp["pose_n_valid"] = pp_p_val
            pp["pose_has_dup_overlap"] = pp_p_dup

        results[cond_name] = row
        per_photo[cond_name] = pp
        print(f"  [LUCIA AUDIT:{cond_name}] {row}", flush=True)

    if det_model is not None:
        del det_model
    if pose_model is not None:
        del pose_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if return_per_photo:
        return results, per_photo
    return results


@torch.no_grad()
def evaluate_prompt_expansion_rows(
    images_by_cond: Mapping[str, torch.Tensor],
    *,
    prompts: Sequence[str],
    judge: Any,
    device: torch.device,
    alt_human_captions: Optional[Sequence[str]] = None,
    run_detectors: bool = True,
    det_batch_size: int = 8,
    return_per_photo: bool = False,
) -> Any:
    """Box-free evaluation for text-only prompt expansion (typed prompt vs Lucia alone vs Qwen->Lucia).

    Does NOT penalize against a reference photo's bounding boxes (since expanded details are imagined).
    Scores whether each generated image holds the COCO objects and numeric counts named by the typed
    prompt itself, alongside 17-keypoint human anatomy sanity and CLIP alignment to the typed prompt.
    """
    results: Dict[str, Dict[str, Any]] = {}
    per_photo: Dict[str, Dict[str, Any]] = {}

    e_prompt = F.normalize(judge.embed_texts([p if p.strip() else " " for p in prompts]).float(), dim=-1)
    e_alt = (
        F.normalize(judge.embed_texts([c if c.strip() else " " for c in alt_human_captions]).float(), dim=-1)
        if alt_human_captions is not None
        else None
    )

    parsed_kinds: List[Set[str]] = []
    parsed_counts: List[List[Tuple[int, str]]] = []
    person_prompt_indices: List[int] = []
    for i, ptxt in enumerate(prompts):
        ks, cs = extract_prompt_coco_objects_and_counts(ptxt)
        parsed_kinds.append(ks)
        parsed_counts.append(cs)
        if "person" in ks:
            person_prompt_indices.append(i)

    det_model, det_cats, pose_model = (None, [], None)
    if run_detectors:
        det_model, det_cats, pose_model = _load_torchvision_detectors(device)

    for cond_name, imgs_u8 in images_by_cond.items():
        N = int(imgs_u8.shape[0])
        e_im_chunks = []
        for s0 in range(0, N, 32):
            e_im_chunks.append(judge.embed_images(imgs_u8[s0 : s0 + 32]).float())
        e_im = F.normalize(torch.cat(e_im_chunks, dim=0), dim=-1)

        clip_p_vec = ((e_im * e_prompt).sum(dim=-1) * 100.0).cpu().tolist()
        row: Dict[str, Any] = {"clip_prompt": round(float(np.mean(clip_p_vec)), 3)}
        pp: Dict[str, Any] = {"clip_prompt": [round(float(v), 4) for v in clip_p_vec]}
        if e_alt is not None:
            clip_alt_vec = ((e_im * e_alt).sum(dim=-1) * 100.0).cpu().tolist()
            row["clip_alt_human"] = round(float(np.mean(clip_alt_vec)), 3)
            pp["clip_alt_human"] = [round(float(v), 4) for v in clip_alt_vec]

        if det_model is not None:
            tot_k = tot_kh = tot_knp = tot_khnp = tot_c = tot_ce = tot_ca = 0.0
            pp_k: List[float] = []
            pp_kh: List[float] = []
            pp_knp: List[float] = []
            pp_khnp: List[float] = []
            pp_c: List[float] = []
            pp_ce: List[float] = []
            pp_ca: List[float] = []
            for s0 in range(0, N, det_batch_size):
                s1 = min(N, s0 + det_batch_size)
                batch_list = [(imgs_u8[k].to(device=device, dtype=torch.float32) / 255.0) for k in range(s0, s1)]
                preds = det_model(batch_list)
                for offset, pr in enumerate(preds):
                    gi = s0 + offset
                    labels = pr["labels"].detach().cpu().tolist()
                    scores = pr["scores"].detach().cpu().tolist()
                    names = [det_cats[lb] if 0 <= lb < len(det_cats) else "unknown" for lb in labels]
                    sc = score_detections_against_prompt(
                        names, scores, parsed_kinds[gi], parsed_counts[gi], score_thresh=0.50
                    )
                    tot_k += sc["n_kinds"]
                    tot_kh += sc["kind_hits"]
                    tot_knp += sc["n_kinds_no_person"]
                    tot_khnp += sc["kind_hits_no_person"]
                    tot_c += sc["n_counts"]
                    tot_ce += sc["count_exact"]
                    tot_ca += sc["count_abs_err"]
                    pp_k.append(sc["n_kinds"])
                    pp_kh.append(sc["kind_hits"])
                    pp_knp.append(sc["n_kinds_no_person"])
                    pp_khnp.append(sc["kind_hits_no_person"])
                    pp_c.append(sc["n_counts"])
                    pp_ce.append(sc["count_exact"])
                    pp_ca.append(sc["count_abs_err"])
            row["prompt_obj_recall"] = round(tot_kh / max(tot_k, 1.0), 4)
            row["prompt_obj_recall_no_person"] = round(tot_khnp / max(tot_knp, 1.0), 4)
            row["n_prompt_objs"] = int(tot_k)
            row["n_prompt_objs_no_person"] = int(tot_knp)
            row["prompt_count_exact_rate"] = round(tot_ce / max(tot_c, 1.0), 4) if tot_c > 0 else None
            row["prompt_count_mae"] = round(tot_ca / max(tot_c, 1.0), 3) if tot_c > 0 else None
            row["n_prompt_counts"] = int(tot_c)
            pp.update(
                {
                    "n_kinds": pp_k,
                    "kind_hits": pp_kh,
                    "n_kinds_no_person": pp_knp,
                    "kind_hits_no_person": pp_khnp,
                    "n_counts": pp_c,
                    "count_exact": pp_ce,
                    "count_abs_err": pp_ca,
                }
            )

        if pose_model is not None and person_prompt_indices:
            p_det_imgs = p_tot = p_valid = p_dup = 0.0
            pp_p_det: List[Optional[float]] = [None] * N
            pp_p_tot: List[Optional[float]] = [None] * N
            pp_p_val: List[Optional[float]] = [None] * N
            pp_p_dup: List[Optional[float]] = [None] * N
            for s0 in range(0, len(person_prompt_indices), det_batch_size):
                idxs = person_prompt_indices[s0 : s0 + det_batch_size]
                batch_list = [(imgs_u8[k].to(device=device, dtype=torch.float32) / 255.0) for k in idxs]
                preds = pose_model(batch_list)
                for im_idx, pr in zip(idxs, preds):
                    boxes_px = [tuple(float(v) for v in b) for b in pr["boxes"].detach().cpu().numpy()]
                    scores = pr["scores"].detach().cpu().tolist()
                    kpts = pr["keypoints"].detach().cpu().numpy()
                    ksc = pr["keypoints_scores"].detach().cpu().numpy() if "keypoints_scores" in pr else None
                    ps = score_person_pose_anatomy(boxes_px, scores, kpts, ksc, det_thresh=0.70, kpt_score_thresh=0.0)
                    p_det_imgs += ps["detected"]
                    p_tot += ps["n_persons"]
                    p_valid += ps["n_valid"]
                    p_dup += ps["has_dup_overlap"]
                    pp_p_det[im_idx] = ps["detected"]
                    pp_p_tot[im_idx] = ps["n_persons"]
                    pp_p_val[im_idx] = ps["n_valid"]
                    pp_p_dup[im_idx] = ps["has_dup_overlap"]
            row["n_person_prompts"] = len(person_prompt_indices)
            row["pose_person_recall"] = round(p_det_imgs / max(float(len(person_prompt_indices)), 1.0), 4)
            row["pose_valid_rate"] = round(p_valid / max(p_tot, 1.0), 4) if p_tot > 0 else 0.0
            row["pose_dup_overlap_rate"] = round(p_dup / max(float(len(person_prompt_indices)), 1.0), 4)
            pp["pose_detected"] = pp_p_det
            pp["pose_n_persons"] = pp_p_tot
            pp["pose_n_valid"] = pp_p_val
            pp["pose_has_dup_overlap"] = pp_p_dup

        results[cond_name] = row
        per_photo[cond_name] = pp
        print(f"  [PROMPT EXPANSION AUDIT:{cond_name}] {row}", flush=True)

    if det_model is not None:
        del det_model
    if pose_model is not None:
        del pose_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if return_per_photo:
        return results, per_photo
    return results
