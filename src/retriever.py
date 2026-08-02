from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.artist_report import build_artist_report
from src.anime_landmarks import AnimeLandmarkDetector
from src.compliance_hints import build_ood_advisory_hints, build_out_of_scope_hints
from src.config import load_config
from src.dataset import load_image
from src.encoder import ImageEncoder
from src.forensic_features import (
    evaluate_forensic_screening,
    forensic_metrics_to_dict,
    load_forensic_references,
)
from src.fusion import fuse_scores
from src.inference_schemes import DEFAULT_SCHEME, apply_scheme_to_config, get_scheme
from src.preprocess import letterbox_image
from src.scoring import combine_scores, score_centroid, score_knn_vote, score_max_gallery
from src.tag_profiles import fuzzy_attribute_match, load_profiles
from src.tag_rerank import detect_image_attributes
from src.ood import evaluate_ood
from src.ood_binary import load_ood_binary_head, predict_ood_binary
from src.ood_gallery import load_ood_gallery_index, nearest_ood_reference
from src.ood_classifier import load_finetuned_classifier, predict_ood_class
from src.selective_classification import evaluate_selective_classification
from src.regional_index import load_regional_centroids, score_regional_profiles
from src.segmentation import AnimeRegionSegmenter
from src.trigger_rules import (
    CharacterRegionalProfile,
    build_composite_hints,
    evaluate_composite_trigger,
)


@dataclass
class MatchResult:
    character_name: str
    character_id: int
    similarity: float
    visual_similarity: float | None = None


@dataclass
class DetectionResult:
    top_matches: list[MatchResult]
    risk_level: str
    hints: list[str]
    confidence_margin: float
    scoring_mode: str
    scheme: str
    fusion_mode: str
    low_confidence: bool
    detected_attributes: dict[str, str] | None = None
    visual_top_matches: list[MatchResult] | None = None
    attribute_warnings: list[str] | None = None
    nearest_reference: dict[str, Any] | None = None
    all_scores: list[MatchResult] | None = None
    composite_triggered: bool = False
    composite_mode: str = "none"
    composite_risk_level: str = "low"
    distinctive_feature_count: int = 0
    trigger_reasons: list[str] | None = None
    implicated_characters: list[dict[str, Any]] | None = None
    regional_hits: list[dict[str, Any]] | None = None
    distinctive_hits: list[dict[str, Any]] | None = None
    feature_risk_status: str = "safe"
    feature_risk_reasons: list[str] | None = None
    exceeded_features: list[dict[str, Any]] | None = None
    forensic_metrics: list[dict[str, Any]] | None = None
    core_exceeded_count: int = 0
    landmark_source: str = "none"
    generic_filter_passed: bool = True
    in_library: bool = True
    compliance_status: str = "in_scope"
    ood: dict[str, Any] | None = None
    disclaimer: str = "本结果为视觉相似度辅助提示，不构成法律意见或侵权认定。"
    screening_mode: str = "character_first"
    region_crops: dict[str, Image.Image] | None = field(default=None, repr=False)
    region_boxes: dict[str, tuple[int, int, int, int]] | None = field(default=None, repr=False)
    selective_reasons: list[str] | None = None


class CharacterRetriever:
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        artifacts_dir: Path | None = None,
        encoder: ImageEncoder | None = None,
        scheme: str | None = None,
    ):
        base_config = config or load_config()
        scheme_name = scheme or base_config.get("inference", {}).get("scheme", DEFAULT_SCHEME)
        scheme_cfg = get_scheme(scheme_name)
        self.config = apply_scheme_to_config(base_config, scheme_cfg)
        self.scheme_name = scheme_name
        self.fusion_mode = self.config.get("inference", {}).get("fusion", "none")
        self.scheme_params = self.config.get("inference", {}).get("scheme_params", {})

        self.artifacts_dir = artifacts_dir or Path(self.config.get("artifacts_dir", "artifacts"))
        if not self.artifacts_dir.is_absolute():
            from src.config import PROJECT_ROOT

            self.artifacts_dir = PROJECT_ROOT / self.artifacts_dir

        meta_path = self.artifacts_dir / "meta.json"
        centroids_path = self.artifacts_dir / "centroids.npy"
        labels_path = self.artifacts_dir / "character_labels.json"
        thresholds_path = self.artifacts_dir / "thresholds.json"

        if not meta_path.exists() or not centroids_path.exists():
            raise FileNotFoundError(
                f"Index not found under {self.artifacts_dir}. Run scripts/02_build_index.py first."
            )

        with meta_path.open("r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.centroids = np.load(centroids_path)
        self.character_labels: list[str] = json.loads(labels_path.read_text(encoding="utf-8"))
        self.thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        self.encoder = encoder or ImageEncoder(self.config)

        gallery_meta_path = self.artifacts_dir / "gallery_meta.json"
        if gallery_meta_path.exists():
            self.gallery_meta: list[dict[str, Any]] = json.loads(
                gallery_meta_path.read_text(encoding="utf-8")
            )
        else:
            self.gallery_meta = []

        self.index = None
        if self.meta.get("use_faiss"):
            import faiss

            index_path = self.artifacts_dir / "index.faiss"
            self.index = faiss.read_index(str(index_path))
            self.gallery_vectors = np.load(self.artifacts_dir / "gallery_vectors.npy")
        else:
            self.gallery_vectors = np.load(self.artifacts_dir / "gallery_vectors.npy")

        hints_path = Path(__file__).resolve().parents[1] / "configs" / "character_hints.json"
        self.character_hints = json.loads(hints_path.read_text(encoding="utf-8"))

        scoring_cfg = self.config.get("scoring", {})
        self.scoring_mode = str(scoring_cfg.get("mode", "hybrid"))
        self.hybrid_alpha = float(scoring_cfg.get("hybrid_alpha", 0.35))
        self.knn_neighbors = int(scoring_cfg.get("knn_neighbors", 30))
        self.low_confidence_margin = float(scoring_cfg.get("low_confidence_margin", 0.02))

        profiles_path = self.artifacts_dir / "character_tag_profiles.json"
        if not profiles_path.exists():
            profiles_path = Path(__file__).resolve().parents[1] / "artifacts" / "character_tag_profiles.json"
        self.tag_profiles = load_profiles(profiles_path) if profiles_path.exists() else {}

        self.gallery_character_ids = np.array(
            [int(row["character_id"]) for row in self.gallery_meta],
            dtype=np.int32,
        ) if self.gallery_meta else np.array([], dtype=np.int32)

        self.regional_data = load_regional_centroids(self.artifacts_dir)
        seg_cfg = self.config.get("segmentation", {})
        self.segmenter = AnimeRegionSegmenter(model_name=seg_cfg.get("model", "isnet-anime"))
        self.composite_cfg = self.config.get("composite_trigger", {})
        self.landmark_detector = AnimeLandmarkDetector()
        forensic_ref_path = Path(self.config.get("forensic_features", {}).get(
            "references_path",
            "artifacts/forensic/character_references.json",
        ))
        if not forensic_ref_path.is_absolute():
            from src.config import PROJECT_ROOT

            forensic_ref_path = PROJECT_ROOT / forensic_ref_path
        self.forensic_references = load_forensic_references(forensic_ref_path)
        self._ood_classifier, self._ood_class_labels, _ = load_finetuned_classifier(self.config)
        self._ood_binary, self._ood_binary_meta = load_ood_binary_head(self.config)
        self._ood_gallery_index, self._ood_gallery_meta, self._ood_gallery_summary = (
            load_ood_gallery_index(self.config)
        )

    def _score_regional(self, image: Image.Image) -> list[CharacterRegionalProfile]:
        if self.regional_data is None:
            return []
        centroids, labels, region_names = self.regional_data
        crops = self.segmenter.extract_regions(image)
        raw_profiles = score_regional_profiles(
            self.encoder, crops, centroids, labels, region_names
        )
        return [
            CharacterRegionalProfile(
                character_name=p["character_name"],
                character_id=p["character_id"],
                regions=p["regions"],
            )
            for p in raw_profiles
        ]

    def compute_character_scores(self, vector: np.ndarray) -> np.ndarray:
        centroid_scores = score_centroid(self.centroids, vector)
        if len(self.gallery_character_ids) == 0:
            return centroid_scores

        max_gallery_scores = score_max_gallery(
            self.gallery_vectors,
            self.gallery_character_ids,
            len(self.character_labels),
            vector,
        )
        knn_scores = score_knn_vote(
            self.gallery_vectors,
            self.gallery_character_ids,
            len(self.character_labels),
            vector,
            self.knn_neighbors,
        )
        return combine_scores(
            self.scoring_mode,
            centroid_scores,
            max_gallery_scores,
            knn_scores,
            self.hybrid_alpha,
        )

    def _matches_from_scores(
        self,
        scores: np.ndarray,
        visual_scores: np.ndarray | None = None,
    ) -> list[MatchResult]:
        order = np.argsort(scores)[::-1]
        visual = visual_scores if visual_scores is not None else scores
        return [
            MatchResult(
                character_name=self.character_labels[i],
                character_id=int(i),
                similarity=float(scores[i]),
                visual_similarity=float(visual[i]),
            )
            for i in order
        ]

    def _risk_level(self, visual_similarity: float, character_name: str) -> str:
        high = float(
            self.thresholds.get(character_name, {}).get(
                "high",
                self.config["risk"]["default_high"],
            )
        )
        medium = float(
            self.thresholds.get(character_name, {}).get(
                "medium",
                self.config["risk"]["default_medium"],
            )
        )
        if visual_similarity >= high:
            return "high"
        if visual_similarity >= medium:
            return "medium"
        return "low"

    def _hints_for(self, character_name: str, risk_level: str) -> list[str]:
        entry = self.character_hints.get(character_name, {})
        if risk_level == "low":
            return [
                "Overall similarity to the 11 reference characters is currently low; "
                "you may continue self-checking composition and colors."
            ]
        key = "high" if risk_level == "high" else "medium"
        return entry.get(
            key,
            entry.get(
                "medium",
                ["Consider adjusting hairstyle, outfit patterns, or colors to reduce similarity."],
            ),
        )

    def _nearest_reference(self, vector: np.ndarray) -> dict[str, Any] | None:
        if self.index is None or not self.gallery_meta:
            return None
        scores, indices = self.index.search(vector.reshape(1, -1), 1)
        idx = int(indices[0][0])
        if idx < 0 or idx >= len(self.gallery_meta):
            return None
        ref = self.gallery_meta[idx]
        return {
            "character_name": ref["character_name"],
            "post_id": ref["post_id"],
            "image_path": ref["image_path"],
            "similarity": float(scores[0][0]),
        }

    def _attribute_warnings(
        self,
        top_character: str,
        detected: dict[str, str],
    ) -> list[str]:
        if not detected or top_character not in self.tag_profiles:
            return []

        expected = self.tag_profiles[top_character].get("attribute_tags", {})
        warnings: list[str] = []
        for group, detected_tag in detected.items():
            expected_tag = expected.get(group)
            if expected_tag and not fuzzy_attribute_match(expected_tag, detected_tag):
                display = self.tag_profiles[top_character].get("display_name", top_character)
                warnings.append(
                    f"Input detected {group}={detected_tag}, but {display} library typical is {expected_tag}."
                )
        return warnings

    def detect(
        self,
        image_path: str | Path,
        top_k: int | None = None,
        show_all: bool = False,
    ) -> DetectionResult:
        top_k = top_k or int(self.config.get("index", {}).get("top_k", 3))
        image = load_image(image_path)
        vector = self.encoder.encode_image(image)

        visual_scores = self.compute_character_scores(vector)
        visual_matches = self._matches_from_scores(visual_scores)
        visual_margin = (
            visual_matches[0].similarity - visual_matches[1].similarity
            if len(visual_matches) > 1
            else visual_matches[0].similarity
        )
        low_confidence = visual_margin < self.low_confidence_margin

        detected_attributes: dict[str, str] | None = None
        detected_flat: dict[str, float] | None = None
        fusion_label = "visual_only"
        final_scores = visual_scores

        need_attributes = (
            self.tag_profiles
            and (
                self.fusion_mode != "none"
                or self.config.get("ood", {}).get("enabled", True)
            )
        )
        if need_attributes:
            detected = detect_image_attributes(self.encoder, image)
            detected_attributes = detected["groups"]
            detected_flat = detected.get("flat")

        if self.fusion_mode != "none" and self.tag_profiles and detected_attributes:
            final_scores, fusion_label = fuse_scores(
                self.fusion_mode,
                visual_scores,
                self.encoder,
                image,
                self.tag_profiles,
                self.character_labels,
                detected_attributes,
                self.scheme_params,
            )

        all_matches = self._matches_from_scores(final_scores, visual_scores=visual_scores)
        matches = all_matches[:top_k]
        top = matches[0]
        margin = top.similarity - matches[1].similarity if len(matches) > 1 else top.similarity

        top_visual = top.visual_similarity if top.visual_similarity is not None else top.similarity

        regional_profiles = self._score_regional(image)
        region_crops = self.segmenter.extract_regions(image)
        region_boxes = self.segmenter.region_bounding_boxes(image)
        if self.config.get("forensic_features", {}).get("enabled", True):
            screening = evaluate_forensic_screening(
                image,
                regional_profiles,
                self.config,
                self.encoder,
                self.landmark_detector,
                self.forensic_references,
                self.character_hints,
                region_crops=region_crops,
            )
            feature_risk = screening.regional
        else:
            from src.feature_risk import evaluate_feature_risk

            screening = None
            feature_risk = evaluate_feature_risk(
                regional_profiles,
                self.config,
                self.character_hints,
            )
        composite = evaluate_composite_trigger(
            visual_matches,
            regional_profiles,
            self.config,
        ) if self.composite_cfg.get("enabled", False) else None

        nearest_reference = self._nearest_reference(vector)
        nearest_sim = (
            float(nearest_reference["similarity"]) if nearest_reference is not None else None
        )

        ood_cls_result: dict[str, Any] | None = None
        if self._ood_classifier is not None:
            import torch

            tensor = self.encoder.preprocess(letterbox_image(image))
            if not isinstance(tensor, torch.Tensor):
                tensor = torch.tensor(tensor)
            ood_cls_result = predict_ood_class(
                self._ood_classifier,
                tensor,
                self._ood_class_labels,
                ood_class_name=self.config.get("ood_training", {}).get("class_name", "_ood"),
            )

        ood_binary_result: dict[str, Any] | None = None
        if self._ood_binary is not None:
            ood_binary_result = predict_ood_binary(self._ood_binary, vector)
            if self._ood_binary_meta:
                ood_binary_result["reject_threshold"] = self._ood_binary_meta.get(
                    "reject_threshold", 0.5
                )

        ood_gallery_result: dict[str, Any] | None = None
        if self._ood_gallery_index is not None:
            nearest_ood = nearest_ood_reference(
                self._ood_gallery_index,
                self._ood_gallery_meta,
                vector,
            )
            if nearest_ood is not None:
                ood_gallery_result = nearest_ood

        ood = evaluate_ood(
            visual_scores,
            self.character_labels,
            nearest_sim,
            self.config,
            detected_attributes=detected_attributes,
            tag_profiles=self.tag_profiles,
            encoder=self.encoder,
            image_vector=vector,
            detected_flat=detected_flat,
            nearest_character_name=(
                nearest_reference.get("character_name") if nearest_reference else None
            ),
            ood_classifier_result=ood_cls_result,
            ood_binary_result=ood_binary_result,
            ood_gallery_result=ood_gallery_result,
        )

        if composite is None:
            from src.trigger_rules import CompositeTriggerResult

            composite = CompositeTriggerResult(
                triggered=False,
                mode="disabled",
                risk_level="low",
                reasons=["Composite trigger is disabled (product policy: precision-first)."],
                implicated_characters=[],
                regional_hits=[],
                distinctive_hits=[],
                generic_hits=[],
                distinctive_feature_count=0,
            )

        composite_triggered = composite.triggered
        composite_mode = composite.mode
        composite_risk = composite.risk_level
        composite_reasons = list(composite.reasons)
        implicated = list(composite.implicated_characters)
        regional_hits = list(composite.regional_hits)
        distinctive_hits = list(composite.distinctive_hits)
        distinctive_count = composite.distinctive_feature_count

        feature_first_cfg = self.config.get("feature_first", {}) or {}
        feature_first = bool(feature_first_cfg.get("enabled", False))
        # feature_first 默认不拦截；关闭 feature_first 时保持旧行为（OOD 拦截特征）
        ood_gates = (
            bool(feature_first_cfg.get("ood_gates_features", False))
            if feature_first
            else True
        )

        if ood["is_unknown"] and ood_gates:
            composite_triggered = False
            composite_mode = "none"
            composite_risk = "low"
            composite_reasons = [
                "Out-of-library input: regional similarities do not count toward composite risk.",
                *composite_reasons[:2],
            ]
            implicated = []
            distinctive_count = composite.distinctive_feature_count

        compliance_status = ood.get("compliance_status", "in_scope")

        # 主路径：部位/几何独创特征 → risk + hints
        if self.config.get("forensic_features", {}).get("enabled", True) and screening is not None:
            risk_level = screening.risk_level
            hints = list(screening.hints)
            if screening.reasons:
                hints = screening.reasons + hints
        elif self.config.get("feature_risk", {}).get("enabled", True):
            risk_level = feature_risk.risk_level
            hints = list(feature_risk.hints)
            if feature_risk.reasons:
                hints = feature_risk.reasons + hints
        elif composite_triggered:
            risk_level = composite_risk
            hints = build_composite_hints(composite, self.character_hints)
        else:
            risk_level = "low"
            hints = [
                "[No risk] Not enough distinctive regional feature overlaps were detected.",
                "Overall character similarity is for reference only and does not alone trigger an alert.",
            ]
            if composite_reasons:
                hints = composite_reasons + hints

        has_feature_hits = bool(feature_risk.exceeded_features) or (
            screening is not None and screening.core_exceeded_count > 0
        )

        # 旧行为：OOD 强制 low + 替换 hints；特征优先：仅追加参考说明
        if ood["is_unknown"]:
            if ood_gates:
                risk_level = "low"
                hints = build_out_of_scope_hints(
                    ood,
                    visual_matches[0].character_name,
                    float(visual_matches[0].similarity),
                )
            else:
                hints.extend(
                    build_ood_advisory_hints(
                        ood,
                        visual_matches[0].character_name,
                        float(visual_matches[0].similarity),
                        has_feature_hits=has_feature_hits,
                    )
                )

        attribute_warnings = (
            self._attribute_warnings(top.character_name, detected_attributes or {})
            if (ood["in_library"] or feature_first)
            else []
        )

        forensic_status = screening.status if screening else feature_risk.status
        core_count = screening.core_exceeded_count if screening else 0
        landmark_src = screening.landmark_source if screening else "none"
        combo_unique = (
            screening.combination_unique if screening else feature_risk.combination_unique
        )
        selective_reasons: list[str] | None = None
        selective = evaluate_selective_classification(
            margin,
            low_confidence,
            forensic_status,
            combo_unique,
            ood["in_library"],
            self.config,
        )
        # 特征优先：库外也可因部位组合不唯一而 selective_reject
        apply_selective = ood["in_library"] or (
            feature_first and has_feature_hits and forensic_status in {"medium", "high"}
        )
        if not selective.accepted and apply_selective:
            risk_level = "low"
            compliance_status = "selective_reject"
            forensic_status = "selective_reject"
            selective_reasons = list(selective.reasons)
            hints = [
                "[Selective abstention] Automatic decision criteria not met; "
                "abstaining from automatic judgment (precision-first).",
                *selective.reasons,
                *hints,
            ]
        # 旧行为：库外跳过 forensic 状态展示；特征优先保留真实部位状态
        if ood["is_unknown"] and ood_gates:
            forensic_status = "skipped"
            core_count = 0
        mode_tag = "feature_first" if feature_first else "character_first"
        hints.insert(
            0,
            f"scheme={self.scheme_name} | mode={mode_tag} | compliance={compliance_status} "
            f"| in_library={ood['in_library']} | feature_risk={forensic_status} "
            f"| regions_over_threshold={len(feature_risk.exceeded_features)} "
            f"| core_geometry_over_threshold={core_count} | landmark={landmark_src} "
            f"| visual_anchor={visual_matches[0].character_name} ({visual_matches[0].similarity:.3f}) "
            f"| nearest_ref={(nearest_sim or 0.0):.3f} | composite={composite_triggered}",
        )
        if low_confidence and (ood["in_library"] or feature_first):
            hints.insert(
                1,
                "Visual Top1/Top2 margin is small; rely mainly on regional feature similarity "
                "(hair / upper outfit).",
            )
        if attribute_warnings:
            hints.extend(attribute_warnings)

        implicated_payload = [
            {
                "character_name": p.character_name,
                "character_id": p.character_id,
                "regions": p.regions,
            }
            for p in implicated
        ]
        regional_payload = [
            {
                "character_name": h.character_name,
                "region": h.region,
                "similarity": round(h.similarity, 4),
                "weighted_score": round(h.weighted_score, 4),
                "is_high_value": h.is_high_value,
                "is_generic": h.is_generic,
            }
            for h in regional_hits
        ]
        distinctive_payload = [
            {
                "character_name": h.character_name,
                "region": h.region,
                "similarity": round(h.similarity, 4),
            }
            for h in distinctive_hits
        ]

        exceeded_payload = [
            {
                "character_name": e.character_name,
                "character_id": e.character_id,
                "region": e.region,
                "region_label": e.region_label,
                "similarity": round(e.similarity, 4),
            }
            for e in feature_risk.exceeded_features
        ]
        forensic_payload = (
            forensic_metrics_to_dict(screening.forensic_metrics) if screening else None
        )

        return DetectionResult(
            top_matches=matches,
            risk_level=risk_level,
            hints=hints,
            confidence_margin=float(margin),
            scoring_mode=self.scoring_mode,
            scheme=self.scheme_name,
            fusion_mode=fusion_label,
            low_confidence=low_confidence,
            detected_attributes=detected_attributes,
            visual_top_matches=visual_matches[:top_k],
            attribute_warnings=attribute_warnings or None,
            nearest_reference=nearest_reference,
            all_scores=all_matches if show_all else None,
            in_library=bool(ood["in_library"]),
            compliance_status=compliance_status,
            ood=ood,
            screening_mode=mode_tag,
            composite_triggered=composite_triggered,
            composite_mode=composite_mode,
            composite_risk_level=composite_risk,
            distinctive_feature_count=distinctive_count,
            trigger_reasons=composite_reasons,
            implicated_characters=implicated_payload or None,
            regional_hits=regional_payload or None,
            distinctive_hits=distinctive_payload or None,
            feature_risk_status=forensic_status,
            feature_risk_reasons=(screening.reasons if screening else feature_risk.reasons) or None,
            exceeded_features=exceeded_payload or None,
            forensic_metrics=forensic_payload or None,
            core_exceeded_count=core_count,
            landmark_source=landmark_src,
            generic_filter_passed=(
                screening.generic_filter.passed if screening and screening.generic_filter else True
            ),
            region_crops=region_crops,
            region_boxes=region_boxes,
            selective_reasons=selective_reasons,
        )

    def to_dict(
        self,
        result: DetectionResult,
        image_path: str | Path | None = None,
        *,
        include_artist_report: bool = True,
    ) -> dict[str, Any]:
        def match_dict(m: MatchResult) -> dict[str, Any]:
            d = asdict(m)
            if m.visual_similarity is not None:
                d["visual_similarity"] = round(m.visual_similarity, 4)
            d["similarity"] = round(m.similarity, 4)
            return d

        payload: dict[str, Any] = {
            "scheme": result.scheme,
            "fusion_mode": result.fusion_mode,
            "top_matches": [match_dict(m) for m in result.top_matches],
            "risk_level": result.risk_level,
            "confidence_margin": round(result.confidence_margin, 4),
            "scoring_mode": result.scoring_mode,
            "low_confidence": result.low_confidence,
            "hints": result.hints,
            "disclaimer": result.disclaimer,
        }
        if image_path is not None:
            payload["image"] = str(image_path)
        if result.nearest_reference is not None:
            payload["nearest_reference"] = result.nearest_reference
        if result.detected_attributes is not None:
            payload["detected_attributes"] = result.detected_attributes
        if result.visual_top_matches is not None:
            payload["visual_top_matches"] = [match_dict(m) for m in result.visual_top_matches]
        if result.attribute_warnings:
            payload["attribute_warnings"] = result.attribute_warnings
        if result.all_scores is not None:
            payload["all_scores"] = [match_dict(m) for m in result.all_scores]
        payload["composite_triggered"] = result.composite_triggered
        payload["composite_mode"] = result.composite_mode
        payload["composite_risk_level"] = result.composite_risk_level
        payload["distinctive_feature_count"] = result.distinctive_feature_count
        payload["in_library"] = result.in_library
        payload["compliance_status"] = result.compliance_status
        payload["screening_mode"] = result.screening_mode
        if result.ood is not None:
            payload["ood"] = result.ood
        if result.trigger_reasons:
            payload["trigger_reasons"] = result.trigger_reasons
        if result.implicated_characters:
            payload["implicated_characters"] = result.implicated_characters
        if result.regional_hits is not None:
            payload["regional_hits"] = result.regional_hits
        if result.distinctive_hits is not None:
            payload["distinctive_hits"] = result.distinctive_hits
        payload["feature_risk_status"] = result.feature_risk_status
        if result.feature_risk_reasons:
            payload["feature_risk_reasons"] = result.feature_risk_reasons
        if result.exceeded_features:
            payload["exceeded_features"] = result.exceeded_features
        payload["core_exceeded_count"] = result.core_exceeded_count
        payload["landmark_source"] = result.landmark_source
        payload["generic_filter_passed"] = result.generic_filter_passed
        if result.forensic_metrics:
            payload["forensic_metrics"] = result.forensic_metrics
        if result.selective_reasons:
            payload["selective_reasons"] = result.selective_reasons
        if result.region_boxes:
            payload["region_boxes"] = {
                str(k): [int(v[0]), int(v[1]), int(v[2]), int(v[3])]
                for k, v in result.region_boxes.items()
            }
        if include_artist_report:
            query_image = load_image(image_path) if image_path else None
            payload["artist_report"] = build_artist_report(
                result_payload=payload,
                character_hints=self.character_hints,
                region_crops=result.region_crops,
                region_boxes=result.region_boxes,
                query_image=query_image,
            )
        return payload
