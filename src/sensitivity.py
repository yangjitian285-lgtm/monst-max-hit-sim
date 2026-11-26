"""
Phase 2: 感度分析（寄与分解） & アプローチE（システム限界・99,999カンスト境界解析）v2.0
2025ネオ改（ネオリフレクションリング＋アクセラレータ）・マサムネ約束アシスト・厳格逆厳選（加撃速NG）・
1フレーム/1判定制約（同時弾数上限・フレーム間引き・タイムアウト秒数）の寄与を定量分解する。
"""
from __future__ import annotations

import copy
import statistics
from typing import Any, Dict

from physics_core import (
    CalibratedParams,
    SimulationConfig,
    load_databases,
    simulate_turn_2d,
)


def _avg_hits(cfg: SimulationConfig, friendships: Dict[str, Any], n_runs: int = 20) -> Dict[str, float]:
    vals = []
    max_v = 0
    secs = []
    clipped = []
    for i in range(n_runs):
        c2 = copy.copy(cfg)
        c2.initial_angle_deg = 32.0 + (28.0 * i / max(1, n_runs - 1))
        c2.seed = 9000 + i
        res = simulate_turn_2d(c2, friendships)
        vals.append(res["total_hits"])
        secs.append(res["active_seconds"])
        clipped.append(res["frame_cap_clipped"])
        if res["total_hits"] > max_v:
            max_v = res["total_hits"]
    return {
        "mean": round(statistics.mean(vals), 1),
        "max": max_v,
        "avg_sec": round(statistics.mean(secs), 2),
        "avg_clipped": round(statistics.mean(clipped), 1),
    }


def run_sensitivity_and_limits(calibrated_params: CalibratedParams) -> Dict[str, Any]:
    friendships, chars, quests, _ = load_databases()

    q_st5 = quests["antithesis_st5"]
    q_boss2 = quests["antithesis_boss2"]

    # 1) 宇髄天元＠訓練場アンチテーゼ アブレーション・ウォーターフォール（厳格逆厳選: 加撃速NG）
    step0 = _avg_hits(
        SimulationConfig(
            quest=q_st5,
            party=[chars["uzui_kai"], chars["antithesis_standard_ally"], chars["antithesis_standard_ally"], chars["antithesis_standard_ally"]],
            use_ss=True, guardian_id="none", use_speed_berries=False, allow_atk_speed_berries=False, params=calibrated_params,
        ),
        friendships,
    )
    step1 = _avg_hits(
        SimulationConfig(
            quest=q_st5,
            party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["mobius_shin"]],
            use_ss=True, guardian_id="none", use_speed_berries=False, allow_atk_speed_berries=False, params=calibrated_params,
        ),
        friendships,
    )
    step2 = _avg_hits(
        SimulationConfig(
            quest=q_st5,
            party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["mobius_shin"]],
            use_ss=True, guardian_id="none", use_speed_berries=True, allow_atk_speed_berries=False, params=calibrated_params,
        ),
        friendships,
    )
    step3 = _avg_hits(
        SimulationConfig(
            quest=q_boss2,
            party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["mobius_shin"]],
            use_ss=True, guardian_id="none", use_speed_berries=True, allow_atk_speed_berries=False, params=calibrated_params,
        ),
        friendships,
    )
    step4_pat = _avg_hits(
        SimulationConfig(
            quest=q_boss2,
            party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["mobius_shin"]],
            use_ss=True, guardian_id="patrasche_lv10", use_speed_berries=True, allow_atk_speed_berries=False, params=calibrated_params,
        ),
        friendships,
    )
    step4_masa = _avg_hits(
        SimulationConfig(
            quest=q_boss2,
            party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["masamune_yakusoku"]],
            use_ss=True, guardian_id="none", use_speed_berries=True, allow_atk_speed_berries=False, params=calibrated_params,
        ),
        friendships,
    )

    ablation_waterfall = [
        {"stage": "0. 基準（ステ5 / 標準適正3体 / 実なし / 守護獣なし）", **step0, "delta_mean": 0.0},
        {"stage": "1. +2025-26最新味方（ネオ改リング&加速＋弁財天改＋メビウス追従）", **step1, "delta_mean": round(step1["mean"] - step0["mean"], 1)},
        {"stage": "2. +厳格逆厳選わくわく（加撃速NG：純加速/加速命ELのみ）", **step2, "delta_mean": round(step2["mean"] - step1["mean"], 1)},
        {"stage": "3. +ステージ最適化（ステ5→ボス2/3：11部位判定＆密集）", **step3, "delta_mean": round(step3["mean"] - step2["mean"], 1)},
        {"stage": "4A. +パトラッシュ4T前発動（減速率25%緩和バブリー）", **step4_pat, "delta_mean": round(step4_pat["mean"] - step3["mean"], 1)},
        {"stage": "4B. [代替]マサムネ約束を4Pに編成（アシストは自身のみ→1Pに効果なし）", **step4_masa, "delta_mean": round(step4_masa["mean"] - step3["mean"], 1)},
    ]

    # 2) 1フレーム/1判定物理変数スイープ（ボス部位判定数・タイムアウト秒数・フレーム間引き閾値）
    hitbox_sweep = []
    for n_mobs in [2, 5, 7, 10, 14]:
        q_mod = copy.deepcopy(q_boss2)
        q_mod["parts"]["mob"] = n_mobs
        q_mod["hitbox_count"] = sum(q_mod["parts"].values())
        res = _avg_hits(
            SimulationConfig(
                quest=q_mod,
                party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["mobius_shin"]],
                use_ss=True, guardian_id="patrasche_lv10", use_speed_berries=True, allow_atk_speed_berries=False, params=calibrated_params,
            ),
            friendships, n_runs=14,
        )
        hitbox_sweep.append({"total_hitboxes": q_mod["hitbox_count"], "parts": q_mod["parts"], **res})

    timeout_sweep = []
    q_space = quests["space_stage_invincible_theoretical"]
    for t_sec in [10.0, 15.0, 20.0, 25.0, 30.0]:
        p_mod = copy.copy(calibrated_params)
        p_mod.timeout_sec = t_sec
        res = _avg_hits(
            SimulationConfig(
                quest=q_space,
                party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["mobius_shin"]],
                use_ss=True, guardian_id="patrasche_lv10", use_speed_berries=True, allow_atk_speed_berries=False, params=p_mod,
            ),
            friendships, n_runs=12,
        )
        timeout_sweep.append({"timeout_sec": t_sec, **res})

    # 3) アプローチE: システム限界・99,999カンスト境界解析
    fps = calibrated_params.fps
    t_timeout = calibrated_params.timeout_sec
    hard_engine_ceiling = int(fps * t_timeout * calibrated_params.max_hits_per_frame)

    extreme_legit = _avg_hits(
        SimulationConfig(
            quest=q_space,
            party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["mobius_shin"]],
            use_ss=True, guardian_id="patrasche_lv10", use_speed_berries=True, allow_atk_speed_berries=False, params=calibrated_params,
        ),
        friendships, n_runs=25,
    )

    peak_training = max(step4_pat["max"], step4_masa["max"])
    sec_training = step4_pat["avg_sec"] if step4_pat["max"] >= step4_masa["max"] else step4_masa["avg_sec"]

    approach_e = {
        "engine_hard_ceiling_hits": hard_engine_ceiling,
        "timeout_sec": t_timeout,
        "fps": fps,
        "max_hits_per_frame": calibrated_params.max_hits_per_frame,
        "frame_decimation_threshold": calibrated_params.frame_decimation_threshold,
        "required_sustained_hits_per_sec_for_99999": round(99999 / t_timeout, 1),
        "required_sustained_hits_per_frame_for_99999": round(99999 / (t_timeout * fps), 2),
        "achieved_training_peak_hits": peak_training,
        "achieved_training_hits_per_sec": round(peak_training / max(0.1, sec_training), 1),
        "achieved_extreme_legit_peak_hits": extreme_legit["max"],
        "achieved_extreme_legit_hits_per_sec": round(extreme_legit["max"] / max(0.1, extreme_legit["avg_sec"]), 1),
        "can_reach_99999_legit_training": peak_training >= 99999,
        "can_reach_99999_legit_theoretical_no_bug": extreme_legit["max"] >= 99999,
        "gap_factor_to_99999_from_training": round(99999 / max(1, peak_training), 2),
        "gap_factor_to_99999_from_extreme_legit": round(99999 / max(1, extreme_legit["max"]), 2),
    }

    return {
        "ablation_waterfall": ablation_waterfall,
        "hitbox_part_sensitivity": hitbox_sweep,
        "timeout_sensitivity": timeout_sweep,
        "approach_E_system_limits": approach_e,
    }
