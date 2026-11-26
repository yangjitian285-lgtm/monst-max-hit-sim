"""
Phase 2: 制約付きパーティ・クエスト・守護獣・逆厳選 網羅探索エンジン v2.0
- EX-01: 必ず2分岐比較を実施
    Branch 1: 通常殴り（SS OFF）＋単発超加速守護獣（レプリカ9倍 / クリスティーヌ10倍）
    Branch 2: 分身/大号令SS（SS ON）＋複数T継続守護獣（パトラッシュ）or 真獣神化アシスト（マサムネ約束）
- EX-06: 厳格な逆厳選ルール（加撃速NG：純加速＋加速命6種ELのみ）を標準適用し、
         さらに非1ダメ環境では「通常育成 vs 不利属性0.66倍 vs Lv1未振り×不利属性」の3比較を実施。
"""
from __future__ import annotations

import copy
import itertools
import statistics
from typing import Any, Dict, List

from physics_core import (
    CalibratedParams,
    GUARDIAN_BEASTS,
    REVERSE_SPEC_MODES,
    SimulationConfig,
    load_databases,
    simulate_turn_2d,
    validate_hard_constraints,
)


def _score_candidate(
    cfg_template: SimulationConfig,
    friendships_db: Dict[str, Any],
    n_angles: int = 6,
    coarse_fps: int | None = None,
) -> Dict[str, Any]:
    totals = []
    early_kills = 0
    timed_outs = 0
    sample_res: Dict[str, Any] = {}
    sim_params = cfg_template.params
    if coarse_fps is not None and coarse_fps != sim_params.fps:
        sim_params = copy.copy(sim_params)
        ratio = sim_params.fps / float(coarse_fps)
        sim_params.base_frame_decel = sim_params.base_frame_decel ** ratio
        sim_params.max_hits_per_frame = int(round(sim_params.max_hits_per_frame * ratio))
        sim_params.frame_decimation_threshold = int(round(sim_params.frame_decimation_threshold * ratio))
        sim_params.fps = coarse_fps

    for k in range(n_angles):
        ang = 34.0 + (24.0 * k / max(1, n_angles - 1)) if n_angles > 1 else 45.0
        cfg = SimulationConfig(
            quest=cfg_template.quest,
            party=cfg_template.party,
            use_ss=cfg_template.use_ss,
            guardian_id=cfg_template.guardian_id,
            use_speed_berries=cfg_template.use_speed_berries,
            allow_atk_speed_berries=cfg_template.allow_atk_speed_berries,
            reverse_spec_mode=cfg_template.reverse_spec_mode,
            pre_bubbly_from_ally_ss=cfg_template.pre_bubbly_from_ally_ss,
            pre_neo_accelerator_active=cfg_template.pre_neo_accelerator_active,
            pre_friendship_bit_active=cfg_template.pre_friendship_bit_active,
            initial_angle_deg=ang,
            seed=2000 + k,
            params=sim_params,
        )
        res = simulate_turn_2d(cfg, friendships_db)
        if not res["valid"]:
            return {"valid": False, "error": res["error"]}
        totals.append(res["total_hits"])
        if res["early_kill_truncated"]:
            early_kills += 1
        if res["timed_out"]:
            timed_outs += 1
        if not sample_res or res["total_hits"] > sample_res["total_hits"]:
            sample_res = res

    return {
        "valid": True,
        "mean_hits": round(statistics.mean(totals), 1),
        "max_hits": max(totals),
        "min_hits": min(totals),
        "early_kill_rate": round(early_kills / n_angles, 3),
        "timeout_rate": round(timed_outs / n_angles, 3),
        "best_turn_end_reason": sample_res["turn_end_reason"],
        "best_breakdown": sample_res["breakdown"],
        "best_active_sec": sample_res["active_seconds"],
        "berry_info": sample_res["berry_info"],
        "assist_info": sample_res["assist_info"],
        "effective_speed_kmh": sample_res["effective_speed_kmh"],
        "decel_reduction": sample_res["decel_reduction"],
    }


def run_reverse_spec_comparison(calibrated_params: CalibratedParams) -> List[Dict[str, Any]]:
    """
    EX-06 逆厳選（不利属性0.66倍・Lv1/タス未振り0.185倍・加撃速NG）の
    非1ダメ環境（覇者40階・訓練場ディヴィジョン）における早期撃破回避効果を定量比較する。
    """
    friendships, chars, quests, _ = load_databases()
    comparisons: List[Dict[str, Any]] = []
    test_cases = [
        ("hasha_40_overlap", ["uzui_kai", "neo_resonance_kai", "masamune_yakusoku", "benzaiten_kai"], True, "none"),
        ("division_training", ["uzui_kai", "neo_resonance_kai", "masamune_yakusoku", "benzaiten_kai"], True, "none"),
        ("hasha_40_overlap", ["moses_kamika", "moses_kamika", "moses_kamika", "masamune_yakusoku"], True, "none"),
    ]
    for q_id, p_ids, use_ss, g_id in test_cases:
        quest = quests[q_id]
        party = [chars[cid] for cid in p_ids]
        for rev_mode in ["normal", "disadvantage_elem", "lv1_no_tas_disadv"]:
            cfg = SimulationConfig(
                quest=quest,
                party=party,
                use_ss=use_ss,
                guardian_id=g_id,
                use_speed_berries=True,
                allow_atk_speed_berries=False,  # 厳格逆厳選（加撃速NG）
                reverse_spec_mode=rev_mode,
                params=calibrated_params,
            )
            ev = _score_candidate(cfg, friendships, n_angles=8, coarse_fps=60)
            comparisons.append({
                "quest_id": q_id,
                "quest_name": quest["name"],
                "party_names": [u["name"] for u in party],
                "reverse_spec_mode": rev_mode,
                "reverse_spec_label": REVERSE_SPEC_MODES[rev_mode]["name"],
                "mean_hits": ev["mean_hits"],
                "max_hits": ev["max_hits"],
                "early_kill_rate": ev["early_kill_rate"],
                "best_turn_end_reason": ev["best_turn_end_reason"],
                "best_active_sec": ev["best_active_sec"],
            })
    return comparisons


def optimize_all_approaches(calibrated_params: CalibratedParams) -> Dict[str, Any]:
    friendships, chars, quests, _ = load_databases()

    # アプローチA〜D × 必須2分岐（Branch 1: 通常+レプリカ/クリスティーヌ vs Branch 2: SS+パトラッシュ/マサムネ約束）
    approach_specs = {
        "A_clone_ss_vision": {
            "label": "アプローチA：ギミック分身 × 分身SS × 最新2025-2026加速/リング/追従友情",
            "quests": ["antithesis_st5", "antithesis_boss2", "sabairu_training", "vira_kyukyoku", "space_stage_invincible_theoretical"],
            "attackers": ["uzui_kai", "bound_diffusion_ss"],
            "supports": ["neo_resonance_kai", "masamune_yakusoku", "mobius_shin", "benzaiten_kai", "toka_allrange", "cleopatra_kai"],
            "branch_pairs": [
                ("branch1_normal_single_guardian", False, "replica_lv10"),
                ("branch1_normal_single_guardian", False, "christine_lv10"),
                ("branch2_ss_persistent", True, "none"),
                ("branch2_ss_persistent", True, "patrasche_lv10"),
                # 検証用: 絶対制約ブロック確認のため違反組合せも投入しEX-01で確実に弾く
                ("invalid_test", True, "replica_lv10"),
            ],
            "pre_bit": False,
        },
        "B_dense_split_multi": {
            "label": "アプローチB：密集判定 × 多段・増殖・リング友情（2024-2026強制スキャン含む）",
            "quests": ["vira_kyukyoku", "hasha_40_overlap", "antithesis_boss2", "shoko_scorpion_dense"],
            "attackers": ["moses_kamika", "mana_snipe", "neo_resonance_kai"],
            "supports": ["neo_resonance_kai", "mobius_shin", "masamune_yakusoku", "high_cross_stinger_unit", "toka_allrange", "moses_kamika", "apollo_x_kai"],
            "branch_pairs": [
                ("branch1_normal_single_guardian", False, "replica_lv10"),
                ("branch1_normal_single_guardian", False, "christine_lv10"),
                ("branch2_ss_persistent", True, "none"),
                ("branch2_ss_persistent", True, "patrasche_lv10"),
            ],
            "pre_bit": True,
        },
        "C_physical_loop": {
            "label": "アプローチC：1ダメ不死敵 × 物理ループ（レプリカ9倍/クリスティーヌ10倍 vs 超スピードSS）",
            "quests": ["vira_kyukyoku", "division_training", "antithesis_boss2", "space_stage_invincible_theoretical"],
            "attackers": ["killua_loop_c", "bound_diffusion_ss", "benzaiten_kai"],
            "supports": ["neo_resonance_kai", "masamune_yakusoku", "benzaiten_kai", "cleopatra_kai"],
            "branch_pairs": [
                ("branch1_normal_single_guardian", False, "replica_lv10"),
                ("branch1_normal_single_guardian", False, "christine_lv10"),
                ("branch2_ss_persistent", True, "patrasche_lv10"),
                ("invalid_test", True, "christine_lv10"),
            ],
            "pre_bit": False,
        },
        "D_great_command_chain": {
            "label": "アプローチD：大号令 × 味方3体同時起動（リング・追従貫通・多弾連鎖）",
            "quests": ["antithesis_boss2", "vira_kyukyoku", "hasha_40_overlap"],
            "attackers": ["mana_snipe", "moses_kamika"],
            "supports": ["neo_resonance_kai", "mobius_shin", "masamune_yakusoku", "benzaiten_kai", "toka_allrange"],
            "branch_pairs": [
                ("branch1_normal_single_guardian", False, "replica_lv10"),
                ("branch2_ss_persistent", True, "none"),
                ("branch2_ss_persistent", True, "patrasche_lv10"),
            ],
            "pre_bit": True,
        },
    }

    results_by_approach: Dict[str, Any] = {}
    all_valid_records: List[Dict[str, Any]] = []
    constraint_rejections = 0

    for app_key, spec in approach_specs.items():
        records: List[Dict[str, Any]] = []
        support_combos = list(itertools.combinations_with_replacement(spec["supports"], 3))

        for q_id in spec["quests"]:
            quest = quests[q_id]
            for att_id in spec["attackers"]:
                for sup_ids in support_combos:
                    party = [chars[att_id]] + [chars[sid] for sid in sup_ids]
                    has_cleo = any(u["id"] == "cleopatra_kai" for u in party[1:])

                    for branch_tag, use_ss, g_id in spec["branch_pairs"]:
                        cfg = SimulationConfig(
                            quest=quest,
                            party=party,
                            use_ss=use_ss,
                            guardian_id=g_id,
                            use_speed_berries=True,
                            allow_atk_speed_berries=False,  # EX-06: 厳格な逆厳選（加撃速NG・純加速/加速命6種のみ）
                            reverse_spec_mode="normal",
                            pre_bubbly_from_ally_ss=has_cleo,
                            pre_neo_accelerator_active=True,
                            pre_friendship_bit_active=spec["pre_bit"],
                            params=calibrated_params,
                        )
                        ok, _ = validate_hard_constraints(cfg)
                        if not ok:
                            constraint_rejections += 1
                            continue

                        ev = _score_candidate(cfg, friendships, n_angles=2, coarse_fps=20)
                        if not ev["valid"]:
                            continue

                        rec = {
                            "approach": app_key,
                            "approach_label": spec["label"],
                            "branch": branch_tag,
                            "quest_id": q_id,
                            "quest_name": quest["name"],
                            "availability": quest["availability"],
                            "playable_now": quest["playable_now"],
                            "party_ids": [u["id"] for u in party],
                            "party_names": [u["name"] for u in party],
                            "use_ss": use_ss,
                            "guardian_id": g_id,
                            "guardian_name": GUARDIAN_BEASTS[g_id]["name"],
                            "allow_atk_speed_berries": False,
                            "reverse_spec_mode": "normal",
                            "pre_bubbly_from_ally_ss": has_cleo,
                            "pre_neo_accelerator_active": True,
                            "pre_friendship_bit_active": spec["pre_bit"],
                            **ev,
                        }
                        records.append(rec)

        # Stage 2: 全体・現行・訓練場・Branch 1・Branch 2 各上位候補をフル60FPS×8角度で精密再評価
        records.sort(key=lambda r: (r["max_hits"], r["mean_hits"]), reverse=True)
        refine_pool: List[Dict[str, Any]] = []
        seen_keys = set()
        for subset in (
            records[:14],
            [r for r in records if r["playable_now"]][:12],
            [r for r in records if r["playable_now"] and "訓練場" in r["availability"]][:10],
            [r for r in records if r["playable_now"] and r["branch"] == "branch1_normal_single_guardian"][:8],
            [r for r in records if r["playable_now"] and r["branch"] == "branch2_ss_persistent"][:8],
        ):
            for r in subset:
                key = (r["quest_id"], tuple(r["party_ids"]), r["use_ss"], r["guardian_id"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    refine_pool.append(r)

        for r in refine_pool:
            cfg_fine = SimulationConfig(
                quest=quests[r["quest_id"]],
                party=[chars[cid] for cid in r["party_ids"]],
                use_ss=r["use_ss"],
                guardian_id=r["guardian_id"],
                use_speed_berries=True,
                allow_atk_speed_berries=False,
                reverse_spec_mode="normal",
                pre_bubbly_from_ally_ss=r["pre_bubbly_from_ally_ss"],
                pre_neo_accelerator_active=True,
                pre_friendship_bit_active=r["pre_friendship_bit_active"],
                params=calibrated_params,
            )
            ev_fine = _score_candidate(cfg_fine, friendships, n_angles=8, coarse_fps=60)
            r.update(ev_fine)

        records.sort(key=lambda r: (r["max_hits"], r["mean_hits"]), reverse=True)
        all_valid_records.extend(records)

        playable_records = [r for r in records if r["playable_now"]]
        training_records = [r for r in records if r["playable_now"] and "訓練場" in r["availability"]]
        b1_playable = [r for r in playable_records if r["branch"] == "branch1_normal_single_guardian"]
        b2_playable = [r for r in playable_records if r["branch"] == "branch2_ss_persistent"]

        results_by_approach[app_key] = {
            "label": spec["label"],
            "evaluated_count": len(records),
            "top_overall": records[:5],
            "top_playable_now": playable_records[:5],
            "top_training_ground": training_records[:3],
            "top_branch1_normal_plus_replica_christine": b1_playable[:3],
            "top_branch2_ss_plus_persistent_or_assist": b2_playable[:3],
        }

    all_valid_records.sort(key=lambda r: (r["max_hits"], r["mean_hits"]), reverse=True)
    top_playable = [r for r in all_valid_records if r["playable_now"]][:10]
    top_training = [r for r in all_valid_records if r["playable_now"] and "訓練場" in r["availability"]][:10]
    top_branch1_playable = [r for r in all_valid_records if r["playable_now"] and r["branch"] == "branch1_normal_single_guardian"][:5]
    top_branch2_playable = [r for r in all_valid_records if r["playable_now"] and r["branch"] == "branch2_ss_persistent"][:5]
    top_branch1_training = [r for r in all_valid_records if r["playable_now"] and "訓練場" in r["availability"] and r["branch"] == "branch1_normal_single_guardian"][:3]
    top_branch2_training = [r for r in all_valid_records if r["playable_now"] and "訓練場" in r["availability"] and r["branch"] == "branch2_ss_persistent"][:3]

    reverse_spec_comp = run_reverse_spec_comparison(calibrated_params)

    return {
        "total_valid_configurations_evaluated": len(all_valid_records),
        "constraint_rejections_blocked": constraint_rejections,
        "by_approach": results_by_approach,
        "global_top_training_ground": top_training,
        "global_top_playable_now": top_playable,
        "global_top_theoretical": all_valid_records[:10],
        "branch_comparison_playable": {
            "branch1_normal_plus_single_guardian": top_branch1_playable,
            "branch2_ss_plus_persistent_or_assist": top_branch2_playable,
        },
        "branch_comparison_training": {
            "branch1_normal_plus_single_guardian": top_branch1_training,
            "branch2_ss_plus_persistent_or_assist": top_branch2_training,
        },
        "reverse_spec_comparison": reverse_spec_comp,
    }
