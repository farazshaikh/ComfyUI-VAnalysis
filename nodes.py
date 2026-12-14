"""ComfyUI custom node wrapping vanalysis-grade FaceNet 512-D identity verification.

Supports four JSON-driven modes behind MediaGen's ``vanalysis_identity_eval`` workflow:
  1. ``embed_portrait``: Extract 512-D FaceNet embedding, bbox, sharpness, and CIELAB skin reference.
  2. ``check_cast_orthogonality``: Pairwise N x N cosine matrix across cast portraits + conflict check.
  3. ``evaluate_frame``: Multi-face MTCNN + Hungarian 1-to-1 FaceNet assignment + RSI composite score
     (plus optional 2xK spatial slot verification).
  4. ``evaluate_ff_lf``: Evaluates last_frame against both canonical cast portraits AND first_frame
     crops for FF <-> LF video keyframe continuity lock.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

try:
    import folder_paths
except Exception:  # pragma: no cover - standalone import outside ComfyUI
    folder_paths = None

logger = logging.getLogger("ComfyUI-VAnalysis")

_MODEL_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _get_models(device_pref: str = "auto") -> Tuple[Any, Any, str]:
    if device_pref == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_pref == "cuda" and torch.cuda.is_available():
        dev = "cuda"
    else:
        dev = "cpu"

    if dev not in _MODEL_CACHE:
        from facenet_pytorch import InceptionResnetV1, MTCNN

        mtcnn = MTCNN(
            keep_all=True,
            image_size=160,
            margin=14,
            min_face_size=36,
            thresholds=[0.55, 0.65, 0.70],
            device=dev,
        )
        resnet = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
        _MODEL_CACHE[dev] = (mtcnn, resnet)
        logger.info("ComfyUI-VAnalysis loaded MTCNN + InceptionResnetV1(vggface2) on %s", dev)

    mtcnn, resnet = _MODEL_CACHE[dev]
    return mtcnn, resnet, dev


def _resolve_input_path(path_or_name: str) -> str:
    if not path_or_name:
        return ""
    if os.path.isabs(path_or_name) and os.path.exists(path_or_name):
        return path_or_name
    if folder_paths is not None:
        cand = os.path.join(folder_paths.get_input_directory(), path_or_name)
        if os.path.exists(cand):
            return cand
    if os.path.exists(path_or_name):
        return os.path.abspath(path_or_name)
    raise FileNotFoundError(f"VAnalysisIdentityEval: image not found: {path_or_name}")


def _crop_metrics(img_rgb: np.ndarray, box: np.ndarray) -> Tuple[float, np.ndarray, float]:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = img_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0, np.array([128.0, 128.0, 128.0]), 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharp_norm = min(1.0, lap_var / 140.0)
    ch, cw = crop.shape[:2]
    inner = crop[int(ch * 0.25):int(ch * 0.78), int(cw * 0.22):int(cw * 0.78)]
    if inner.size == 0:
        inner = crop
    lab = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_mean = lab.mean(axis=(0, 1))
    p5, p95 = np.percentile(gray, [5, 95])
    dyn_range = min(1.0, max(0.0, float(p95 - p5) / 140.0))
    return sharp_norm, lab_mean, dyn_range


@torch.no_grad()
def _detect_and_embed(
    img_path: str, mtcnn: Any, resnet: Any, dev: str, min_face_px: int = 36
) -> List[Dict[str, Any]]:
    pil_img = Image.open(img_path).convert("RGB")
    img_rgb = np.array(pil_img)
    boxes, probs = mtcnn.detect(pil_img)
    if boxes is None or len(boxes) == 0:
        return []
    faces_t = mtcnn.extract(pil_img, boxes, save_path=None)
    if faces_t is None:
        return []
    if faces_t.ndim == 3:
        faces_t = faces_t.unsqueeze(0)
    embs = resnet(faces_t.to(dev)).cpu().numpy()
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8
    embs = embs / norms

    results: List[Dict[str, Any]] = []
    for i, box in enumerate(boxes):
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        if max(bw, bh) < min_face_px:
            continue
        sharp, lab_mean, dyn = _crop_metrics(img_rgb, box)
        results.append(
            {
                "box": [round(float(v), 1) for v in box],
                "cx": round(float((box[0] + box[2]) * 0.5), 1),
                "cy": round(float((box[1] + box[3]) * 0.5), 1),
                "width": round(bw, 1),
                "height": round(bh, 1),
                "conf": round(float(probs[i]) if probs is not None and probs[i] is not None else 0.0, 4),
                "embedding": embs[i],
                "sharpness": round(sharp, 4),
                "lab_skin": [round(float(v), 2) for v in lab_mean],
                "dynamic_range": round(dyn, 4),
            }
        )
    return results


def _load_gallery(
    ref_images_json: str, gallery_json: str, mtcnn: Any, resnet: Any, dev: str
) -> Tuple[List[str], np.ndarray, Dict[str, np.ndarray]]:
    names: List[str] = []
    emb_list: List[np.ndarray] = []
    lab_map: Dict[str, np.ndarray] = {}

    if gallery_json and gallery_json.strip() not in ("", "{}", "null"):
        g = json.loads(gallery_json)
        for name, entry in g.items():
            vec = np.asarray(entry["embedding"], dtype=np.float32)
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            names.append(str(name))
            emb_list.append(vec)
            if "lab_skin" in entry:
                lab_map[str(name)] = np.asarray(entry["lab_skin"], dtype=np.float32)

    if ref_images_json and ref_images_json.strip() not in ("", "[]", "null"):
        refs = json.loads(ref_images_json)
        for item in refs:
            name = str(item["name"])
            if name in names:
                continue
            path = _resolve_input_path(str(item["image"]))
            dets = _detect_and_embed(path, mtcnn, resnet, dev, min_face_px=24)
            if not dets:
                raise ValueError(f"No face detected in reference portrait '{name}': {path}")
            best = max(dets, key=lambda d: d["width"] * d["height"])
            names.append(name)
            emb_list.append(best["embedding"])
            lab_map[name] = np.asarray(best["lab_skin"], dtype=np.float32)

    if not emb_list:
        return [], np.zeros((0, 512), dtype=np.float32), {}
    return names, np.stack(emb_list, axis=0), lab_map


def _evaluate_against_gallery(
    dets: List[Dict[str, Any]],
    names: List[str],
    gallery: np.ndarray,
    lab_map: Dict[str, np.ndarray],
    pass_threshold: float,
    expected_slots_json: str = "",
) -> Dict[str, Any]:
    n_det = len(dets)
    n_ref = len(names)
    if n_det == 0 or n_ref == 0:
        return {
            "detected": n_det,
            "expected_cast": n_ref,
            "pass_count": 0,
            "mean_id": 0.0,
            "min_id": 0.0,
            "min_swap_margin": 0.0,
            "sharpness": 0.0,
            "skin_lock": 0.0,
            "dynamic_range": 0.0,
            "rsi": 0.0,
            "per_char": {},
            "drifted_chars": list(names),
        }

    det_embs = np.stack([d["embedding"] for d in dets], axis=0)
    sim_matrix = det_embs @ gallery.T
    row_ind, col_ind = linear_sum_assignment(-sim_matrix)

    per_char: Dict[str, Dict[str, Any]] = {}
    id_scores: List[float] = []
    margins: List[float] = []
    sharps: List[float] = []
    skin_locks: List[float] = []
    dyns: List[float] = []

    det_to_char: Dict[int, str] = {}
    for r, c in zip(row_ind, col_ind):
        name = names[c]
        det_to_char[int(r)] = name
        cos = float(sim_matrix[r, c])
        other_cols = [sim_matrix[r, j] for j in range(n_ref) if j != c]
        second_best = float(max(other_cols)) if other_cols else 0.0
        margin = cos - second_best
        d = dets[r]
        if name in lab_map:
            delta_e = float(np.linalg.norm(np.asarray(d["lab_skin"], dtype=np.float32) - lab_map[name]))
            slock = max(0.0, 1.0 - delta_e / 45.0)
        else:
            slock = 1.0

        id_scores.append(cos)
        margins.append(margin)
        sharps.append(d["sharpness"])
        skin_locks.append(slock)
        dyns.append(d["dynamic_range"])

        per_char[name] = {
            "cos": round(cos, 4),
            "swap_margin": round(margin, 4),
            "passed": bool(cos >= pass_threshold),
            "box": d["box"],
            "cx": d["cx"],
            "cy": d["cy"],
            "width": d["width"],
            "height": d["height"],
            "conf": d["conf"],
            "sharpness": round(d["sharpness"], 4),
            "skin_lock": round(slock, 4),
            "dynamic_range": round(d["dynamic_range"], 4),
        }

    for name in names:
        if name not in per_char:
            id_scores.append(0.0)
            margins.append(0.0)
            per_char[name] = {
                "cos": 0.0,
                "swap_margin": 0.0,
                "passed": False,
                "box": None,
                "missing": True,
            }

    mean_id = float(np.mean(id_scores))
    min_id = float(np.min(id_scores))
    min_margin = float(np.min(margins))
    sharp_mean = float(np.mean(sharps)) if sharps else 0.0
    skin_mean = float(np.mean(skin_locks)) if skin_locks else 0.0
    dyn_mean = float(np.mean(dyns)) if dyns else 0.0

    rsi = (
        42.0 * max(0.0, mean_id)
        + 24.0 * max(0.0, min_id)
        + 14.0 * min(1.0, max(0.0, min_margin) / 0.55)
        + 10.0 * sharp_mean
        + 6.0 * skin_mean
        + 4.0 * dyn_mean
    )

    drifted = sorted(
        [n for n, info in per_char.items() if info["cos"] < pass_threshold],
        key=lambda n: per_char[n]["cos"],
    )

    out: Dict[str, Any] = {
        "detected": n_det,
        "expected_cast": n_ref,
        "pass_count": sum(1 for info in per_char.values() if info["passed"]),
        "pass_threshold": pass_threshold,
        "mean_id": round(mean_id, 4),
        "min_id": round(min_id, 4),
        "min_swap_margin": round(min_margin, 4),
        "sharpness": round(sharp_mean, 4),
        "skin_lock": round(skin_mean, 4),
        "dynamic_range": round(dyn_mean, 4),
        "rsi": round(rsi, 2),
        "per_char": per_char,
        "drifted_chars": drifted,
    }

    if expected_slots_json and expected_slots_json.strip() not in ("", "[]", "null"):
        slots_spec = json.loads(expected_slots_json)
        assigned_dets = [
            (r, det_to_char[r], dets[r])
            for r in sorted(det_to_char.keys())
        ]
        rows_count = max(int(s.get("row", 0)) for s in slots_spec) + 1
        assigned_dets.sort(key=lambda t: t[2]["cy"])
        per_row = max(1, len(slots_spec) // rows_count)
        slot_results = []
        exact_hits = 0
        for row_idx in range(rows_count):
            row_dets = sorted(
                assigned_dets[row_idx * per_row:(row_idx + 1) * per_row],
                key=lambda t: t[2]["cx"],
            )
            row_specs = sorted(
                [s for s in slots_spec if int(s.get("row", 0)) == row_idx],
                key=lambda s: int(s.get("col", 0)),
            )
            for spec, det_tuple in zip(row_specs, row_dets):
                _, assigned_name, _ = det_tuple
                is_exact = assigned_name == spec["expected"]
                if is_exact:
                    exact_hits += 1
                slot_results.append(
                    {
                        "slot": spec.get("slot", f"R{row_idx}C{spec.get('col', 0)}"),
                        "expected": spec["expected"],
                        "assigned": assigned_name,
                        "exact_slot": is_exact,
                        "cos": per_char.get(assigned_name, {}).get("cos", 0.0),
                    }
                )
        out["exact_slot_hits"] = exact_hits
        out["slots"] = slot_results

    return out


class VAnalysisIdentityEval:
    """Unified FaceNet 512-D identity verification & orthogonality node for MediaGen."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mode": (
                    [
                        "evaluate_frame",
                        "embed_portrait",
                        "check_cast_orthogonality",
                        "evaluate_ff_lf",
                    ],
                    {"default": "evaluate_frame"},
                ),
                "target_image": ("STRING", {"default": ""}),
                "ff_image": ("STRING", {"default": ""}),
                "ref_images_json": ("STRING", {"default": "[]", "multiline": True}),
                "gallery_json": ("STRING", {"default": "{}", "multiline": True}),
                "expected_slots_json": ("STRING", {"default": "[]", "multiline": True}),
                "pass_threshold": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_offdiag_cos": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_face_px": ("INT", {"default": 36, "min": 16, "max": 256, "step": 4}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result_json",)
    FUNCTION = "run"
    CATEGORY = "VMonad/VAnalysis"

    def run(
        self,
        mode: str,
        target_image: str,
        ff_image: str,
        ref_images_json: str,
        gallery_json: str,
        expected_slots_json: str,
        pass_threshold: float,
        max_offdiag_cos: float,
        min_face_px: int,
        device: str,
    ) -> Tuple[str]:
        mtcnn, resnet, dev = _get_models(device)

        if mode == "embed_portrait":
            img_path = _resolve_input_path(target_image)
            dets = _detect_and_embed(img_path, mtcnn, resnet, dev, min_face_px=min_face_px)
            if not dets:
                payload = {"mode": mode, "ok": False, "error": "No face detected", "detected": 0}
            else:
                best = max(dets, key=lambda d: d["width"] * d["height"])
                payload = {
                    "mode": mode,
                    "ok": True,
                    "detected": len(dets),
                    "box": best["box"],
                    "conf": best["conf"],
                    "sharpness": best["sharpness"],
                    "lab_skin": best["lab_skin"],
                    "dynamic_range": best["dynamic_range"],
                    "embedding": [round(float(x), 6) for x in best["embedding"].tolist()],
                }
            return (json.dumps(payload, indent=2),)

        names, gallery, lab_map = _load_gallery(ref_images_json, gallery_json, mtcnn, resnet, dev)

        if mode == "check_cast_orthogonality":
            n = len(names)
            sim = (gallery @ gallery.T).tolist() if n > 0 else []
            offdiag: List[float] = []
            conflicts: List[Dict[str, Any]] = []
            for i in range(n):
                for j in range(i + 1, n):
                    val = float(sim[i][j])
                    offdiag.append(val)
                    if val > max_offdiag_cos:
                        conflicts.append({"a": names[i], "b": names[j], "cos": round(val, 4)})
            payload = {
                "mode": mode,
                "cast_size": n,
                "names": names,
                "mean_offdiag_cos": round(float(np.mean(offdiag)), 4) if offdiag else 0.0,
                "max_offdiag_cos": round(float(np.max(offdiag)), 4) if offdiag else 0.0,
                "threshold": max_offdiag_cos,
                "orthogonal_ok": len(conflicts) == 0,
                "conflicts": conflicts,
                "matrix": [[round(float(v), 4) for v in row] for row in sim],
            }
            return (json.dumps(payload, indent=2),)

        if mode == "evaluate_frame":
            img_path = _resolve_input_path(target_image)
            dets = _detect_and_embed(img_path, mtcnn, resnet, dev, min_face_px=min_face_px)
            res = _evaluate_against_gallery(
                dets, names, gallery, lab_map, pass_threshold, expected_slots_json
            )
            res["mode"] = mode
            return (json.dumps(res, indent=2),)

        if mode == "evaluate_ff_lf":
            lf_path = _resolve_input_path(target_image)
            ff_path = _resolve_input_path(ff_image)
            ff_dets = _detect_and_embed(ff_path, mtcnn, resnet, dev, min_face_px=min_face_px)
            lf_dets = _detect_and_embed(lf_path, mtcnn, resnet, dev, min_face_px=min_face_px)
            ff_res = _evaluate_against_gallery(ff_dets, names, gallery, lab_map, pass_threshold)
            lf_res = _evaluate_against_gallery(lf_dets, names, gallery, lab_map, pass_threshold)

            ff_embs: Dict[str, np.ndarray] = {}
            if ff_dets and len(names) > 0:
                ff_mat = np.stack([d["embedding"] for d in ff_dets], axis=0) @ gallery.T
                r_i, c_i = linear_sum_assignment(-ff_mat)
                for r, c in zip(r_i, c_i):
                    ff_embs[names[c]] = ff_dets[r]["embedding"]

            lf_embs: Dict[str, np.ndarray] = {}
            if lf_dets and len(names) > 0:
                lf_mat = np.stack([d["embedding"] for d in lf_dets], axis=0) @ gallery.T
                r_i, c_i = linear_sum_assignment(-lf_mat)
                for r, c in zip(r_i, c_i):
                    lf_embs[names[c]] = lf_dets[r]["embedding"]

            ff_lf_cos: Dict[str, float] = {}
            for name in names:
                if name in ff_embs and name in lf_embs:
                    ff_lf_cos[name] = round(float(np.dot(ff_embs[name], lf_embs[name])), 4)

            payload = {
                "mode": mode,
                "first_frame": ff_res,
                "last_frame": lf_res,
                "ff_lf_consistency": ff_lf_cos,
                "min_ff_lf_cos": round(min(ff_lf_cos.values()), 4) if ff_lf_cos else 0.0,
            }
            return (json.dumps(payload, indent=2),)

        raise ValueError(f"Unsupported VAnalysisIdentityEval mode: {mode}")


NODE_CLASS_MAPPINGS = {
    "VAnalysisIdentityEval": VAnalysisIdentityEval,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VAnalysisIdentityEval": "VAnalysis Identity Eval (FaceNet 512-D)",
}
