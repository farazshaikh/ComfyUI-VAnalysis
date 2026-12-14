# ComfyUI-VAnalysis

ComfyUI custom node for FaceNet 512-D (VGGFace2) identity verification, cast orthogonality auditing, and First-Frame / Last-Frame (`ff` ↔ `lf`) continuity telemetry behind VMonad MediaGen (`vanalysis_identity_eval`).

## Node: `VAnalysisIdentityEval`

Modes:
- `embed_portrait` — Extract 512-D FaceNet embedding, bounding box, Laplacian sharpness, dynamic range, and CIELAB skin reference.
- `check_cast_orthogonality` — Pairwise N×N cosine matrix across cast portraits with conflict detection (`max_offdiag_cos`).
- `evaluate_frame` — Multi-face MTCNN + Hungarian 1-to-1 FaceNet assignment + composite RSI score (plus optional 2×K spatial slot verification).
- `evaluate_ff_lf` — Scores `last_frame` against both canonical portraits and `first_frame` crops for video keyframe continuity lock.
