"""
Phase 2: 高精度 2D物理モンテカルロ検証モジュール v2.0
- 必須2分岐（Branch 1: 通常＋レプリカ9倍/クリスティーヌ10倍 vs Branch 2: SS＋継続守護獣/真獣神化アシスト）を明示検証
- 訓練場最強・現行プレイ可能最強・各アプローチA〜D・理論上限比較の95%CI/P90/P99/最大値・終了理由内訳を算出
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List

from physics_core import (
    CalibratedParams,
    SimulationConfig,
    load_databases,
    simulate_turn_2d,
)


def run_monte_carlo_for_record(
    rec: Dict[str, Any],
    calibrated_params: CalibratedParams,
    n_trials: int = 120,
    label_override: str | None = None,
) -> Dict[str, Any]:
    friendships, chars, quests, _ = load_databases()
    quest = quests[rec["quest_id"]]
    party = [chars[cid] for cid in rec["party_ids"]]

    totals: List[int] = []
    durations: List[float] = []
    end_reasons = {"enemy_wiped": 0, "speed_stopped": 0, "timeout_forced_stop": 0}
    clipped_frames_total = 0
    bd_accum = {
        "direct": [],
        "ss_aoe_and_clones": [],
        "vision_base": [],
        "friendship": [],
        "post_burst": [],
    }
    best_trial: Dict[str, Any] = {}

    for i in range(n_trials):
        angle = 30.0 + (32.0 * (i % 30) / 29.0)
        cfg = SimulationConfig(
            quest=quest,
            party=party,
            use_ss=rec["use_ss"],
            guardian_id=rec["guardian_id"],
            use_speed_berries=rec.get("use_speed_berries", True),
            allow_atk_speed_berries=rec.get("allow_atk_speed_berries", False),
            reverse_spec_mode=rec.get("reverse_spec_mode", "normal"),
            pre_bubbly_from_ally_ss=rec.get("pre_bubbly_from_ally_ss", False),
            pre_neo_accelerator_active=rec.get("pre_neo_accelerator_active", True),
            pre_friendship_bit_active=rec.get("pre_friendship_bit_active", False),
            initial_angle_deg=angle,
            seed=5000 + i * 17,
            params=calibrated_params,
        )
        res = simulate_turn_2d(cfg, friendships)
        totals.append(res["total_hits"])
        durations.append(res["active_seconds"])
        end_reasons[res["turn_end_reason"]] = end_reasons.get(res["turn_end_reason"], 0) + 1
        clipped_frames_total += res["frame_cap_clipped"]
        for k, v in res["breakdown"].items():
            bd_accum[k].append(v)
        if not best_trial or res["total_hits"] > best_trial["total_hits"]:
            best_trial = res

    sorted_t = sorted(totals)
    mean_v = statistics.mean(totals)
    stdev_v = statistics.stdev(totals) if len(totals) > 1 else 0.0
    ci95_half = 1.96 * stdev_v / math.sqrt(len(totals))

    return {
        "scenario_label": label_override or rec["approach_label"],
        "branch": rec.get("branch", "baseline"),
        "quest_name": quest["name"],
        "availability": quest["availability"],
        "parts_breakdown": quest["parts"],
        "party_names": [u["name"] for u in party],
        "use_ss": rec["use_ss"],
        "guardian_name": rec["guardian_name"],
        "assist_note": best_trial["assist_info"]["reason"],
        "berry_summary": best_trial["berry_info"]["synergy_note"],
        "equipped_berries": best_trial["berry_info"]["equipped_berries"],
        "effective_speed_kmh": best_trial["effective_speed_kmh"],
        "decel_reduction": best_trial["decel_reduction"],
        "n_trials": n_trials,
        "mean_hits": round(mean_v, 1),
        "ci95_range": [round(mean_v - ci95_half, 1), round(mean_v + ci95_half, 1)],
        "median_hits": round(statistics.median(totals), 1),
        "p90_hits": sorted_t[int(0.90 * (n_trials - 1))],
        "p99_hits": sorted_t[int(0.99 * (n_trials - 1))],
        "max_hits": max(totals),
        "min_hits": min(totals),
        "avg_active_seconds": round(statistics.mean(durations), 2),
        "turn_end_reason_pct": {k: round(v / n_trials * 100.0, 1) for k, v in end_reasons.items()},
        "avg_breakdown": {k: round(statistics.mean(v), 1) for k, v in bd_accum.items()},
        "best_trial_breakdown": best_trial["breakdown"],
        "avg_frame_cap_clipped": round(clipped_frames_total / n_trials, 1),
    }


def run_monte_carlo_suite(
    opt_results: Dict[str, Any],
    calibrated_params: CalibratedParams,
    n_trials: int = 120,
) -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []

    # 0) 基準ベンチマーク
    baseline_rec = {
        "approach_label": "【基準ベンチマーク】宇髄改＠訓練場アンチテーゼ（ステ5・標準適正・素ステ）",
        "branch": "baseline",
        "quest_id": "antithesis_st5",
        "party_ids": ["uzui_kai", "antithesis_standard_ally", "antithesis_standard_ally", "antithesis_standard_ally"],
        "use_ss": True,
        "guardian_id": "none",
        "guardian_name": "守護獣なし",
        "use_speed_berries": False,
        "allow_atk_speed_berries": False,
    }
    scenarios.append(run_monte_carlo_for_record(baseline_rec, calibrated_params, n_trials=n_trials))

    # 1) 訓練場 Branch 2（SS＋継続守護獣/マサムネ約束アシスト）最強
    if opt_results["branch_comparison_training"]["branch2_ss_plus_persistent_or_assist"]:
        rec = opt_results["branch_comparison_training"]["branch2_ss_plus_persistent_or_assist"][0]
        scenarios.append(
            run_monte_carlo_for_record(
                rec, calibrated_params, n_trials=n_trials,
                label_override="【訓練場・Branch 2 最強（SS＋継続/アシスト）】" + rec["approach_label"],
            )
        )

    # 2) 訓練場 Branch 1（通常殴り＋レプリカ9倍/クリスティーヌ10倍）最強
    if opt_results["branch_comparison_training"]["branch1_normal_plus_single_guardian"]:
        rec = opt_results["branch_comparison_training"]["branch1_normal_plus_single_guardian"][0]
        scenarios.append(
            run_monte_carlo_for_record(
                rec, calibrated_params, n_trials=n_trials,
                label_override="【訓練場・Branch 1 最強（通常＋単発超加速守護獣）】" + rec["approach_label"],
            )
        )

    # 3) 現行プレイ可能（定期含む）Branch 2 最強
    if opt_results["branch_comparison_playable"]["branch2_ss_plus_persistent_or_assist"]:
        rec = opt_results["branch_comparison_playable"]["branch2_ss_plus_persistent_or_assist"][0]
        scenarios.append(
            run_monte_carlo_for_record(
                rec, calibrated_params, n_trials=n_trials,
                label_override="【現行プレイ可能・Branch 2 最強（SS＋継続/アシスト）】" + rec["approach_label"],
            )
        )

    # 4) 現行プレイ可能（定期含む）Branch 1 最強
    if opt_results["branch_comparison_playable"]["branch1_normal_plus_single_guardian"]:
        rec = opt_results["branch_comparison_playable"]["branch1_normal_plus_single_guardian"][0]
        scenarios.append(
            run_monte_carlo_for_record(
                rec, calibrated_params, n_trials=n_trials,
                label_override="【現行プレイ可能・Branch 1 最強（通常＋単発超加速守護獣）】" + rec["approach_label"],
            )
        )

    # 5) 理論上限比較（非訓練場・宇宙壁加速含む）
    if opt_results["global_top_theoretical"]:
        rec = opt_results["global_top_theoretical"][0]
        scenarios.append(
            run_monte_carlo_for_record(
                rec, calibrated_params, n_trials=n_trials,
                label_override="【理論上限比較（非訓練場・宇宙壁加速）】" + rec["approach_label"],
            )
        )

    return scenarios
