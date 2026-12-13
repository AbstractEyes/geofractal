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

import gc
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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


def normalize_coco_category_name(name: str) -> str:
    low = " ".join((name or "").strip().lower().split())
    return _COCO_NAME_ALIASES.get(low, low)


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

    if not crops:
        return {"crop_clip_mean": None, "n_crops": 0}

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

    return {"crop_clip_mean": round(float(np.mean(sims)), 3), "n_crops": len(sims)}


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
) -> Dict[str, Dict[str, Any]]:
    """Run full Lucia scene causal control + per-box detector/crop CLIP + 17-keypoint pose audit."""
    results: Dict[str, Dict[str, Any]] = {}

    e_human = F.normalize(judge.embed_texts(list(human_captions)).float(), dim=-1)
    e_own_sc = F.normalize(judge.embed_texts([c if c.strip() else " " for c in own_scene_captions]).float(), dim=-1)
    e_wrong_sc = F.normalize(judge.embed_texts([c if c.strip() else " " for c in wrong_scene_captions]).float(), dim=-1)

    ref_right_img = images_by_cond.get(right_doc_key)

    # Optional torchvision pretrained COCO object detector + 17-keypoint human pose detector
    det_model = None
    det_cats: List[str] = []
    pose_model = None
    if run_detectors:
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
        except Exception as exc:
            print(f"[LUCIA AUDIT] Pretrained torchvision detectors unavailable ({exc}); running CLIP/crop/causal audit only.", flush=True)
            det_model = None
            pose_model = None

    person_indices = [
        i for i, names in enumerate(gt_cat_names_list)
        if any(normalize_coco_category_name(n) == "person" for n in names)
    ]

    for cond_name, imgs_u8 in images_by_cond.items():
        N, _, H, W = imgs_u8.shape
        # 1. Whole-image CLIP to own human caption, own scene caption, and WRONG scene caption
        e_im_chunks = []
        for s0 in range(0, N, 32):
            e_im_chunks.append(judge.embed_images(imgs_u8[s0 : s0 + 32]).float())
        e_im = F.normalize(torch.cat(e_im_chunks, dim=0), dim=-1)

        clip_own = float(((e_im * e_human).sum(dim=-1) * 100.0).mean().item())
        clip_own_sc = float(((e_im * e_own_sc).sum(dim=-1) * 100.0).mean().item())
        clip_wrong_sc = float(((e_im * e_wrong_sc).sum(dim=-1) * 100.0).mean().item())

        row: Dict[str, Any] = {
            "clip_own": round(clip_own, 3),
            "clip_own_scene": round(clip_own_sc, 3),
            "clip_wrong_doc": round(clip_wrong_sc, 3),
            "scene_selectivity_margin": round(clip_own_sc - clip_wrong_sc, 3),
        }
        if ref_right_img is not None and ref_right_img.shape == imgs_u8.shape:
            l1_diff = float((imgs_u8.float() - ref_right_img.float()).abs().mean().item())
            row["pixel_l1_vs_right_doc"] = round(l1_diff, 2)

        # 2. Per-box crop CLIP inside every GT bounding box
        crop_res = compute_per_box_crop_clip(imgs_u8, gt_boxes_norm_list, gt_cat_names_list, judge)
        row["crop_clip_mean"] = crop_res["crop_clip_mean"]
        row["n_crops"] = crop_res["n_crops"]

        # 3. Object detector hit rate, count MAE, and inside-box IoU
        if det_model is not None:
            tot_gt = tot_hits = tot_iou = tot_iou50 = tot_cerr = 0.0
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
            row["box_hit_rate"] = round(tot_hits / max(tot_gt, 1.0), 4)
            row["box_mean_iou"] = round(tot_iou / max(tot_gt, 1.0), 4)
            row["box_iou50_rate"] = round(tot_iou50 / max(tot_gt, 1.0), 4)
            row["count_mae"] = round(tot_cerr / max(float(N), 1.0), 3)
            row["n_gt_boxes"] = int(tot_gt)

        # 4. 17-keypoint human anatomy sanity on person-containing prompts
        if pose_model is not None and person_indices:
            p_det_imgs = 0.0
            p_tot = 0.0
            p_valid = 0.0
            p_dup = 0.0
            for s0 in range(0, len(person_indices), det_batch_size):
                idxs = person_indices[s0 : s0 + det_batch_size]
                batch_list = [(imgs_u8[k].to(device=device, dtype=torch.float32) / 255.0) for k in idxs]
                preds = pose_model(batch_list)
                for pr in preds:
                    boxes_px = [tuple(float(v) for v in b) for b in pr["boxes"].detach().cpu().numpy()]
                    scores = pr["scores"].detach().cpu().tolist()
                    kpts = pr["keypoints"].detach().cpu().numpy()
                    ksc = pr["keypoints_scores"].detach().cpu().numpy() if "keypoints_scores" in pr else None
                    ps = score_person_pose_anatomy(boxes_px, scores, kpts, ksc, det_thresh=0.70, kpt_score_thresh=0.0)
                    p_det_imgs += ps["detected"]
                    p_tot += ps["n_persons"]
                    p_valid += ps["n_valid"]
                    p_dup += ps["has_dup_overlap"]
            row["n_person_prompts"] = len(person_indices)
            row["pose_person_recall"] = round(p_det_imgs / max(float(len(person_indices)), 1.0), 4)
            row["pose_valid_rate"] = round(p_valid / max(p_tot, 1.0), 4) if p_tot > 0 else 0.0
            row["pose_dup_overlap_rate"] = round(p_dup / max(float(len(person_indices)), 1.0), 4)

        results[cond_name] = row
        print(f"  [LUCIA AUDIT:{cond_name}] {row}", flush=True)

    if det_model is not None:
        del det_model
    if pose_model is not None:
        del pose_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results
