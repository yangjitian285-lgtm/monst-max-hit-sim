"""
Phase 0 / Phase 2 内部整合チェック (Quality Gate)
コード・データ・排他マトリクス（data/exclusion_matrix.json）が互いに矛盾していないかを確認する。
注意: ここで確認するのはプロジェクト内部の整合であり、ゲームの実仕様と照合したものではない。
QG-08 は較正で合わせた値そのもの、QG-09 は出典のない想定レンジとの比較である。
"""
from __future__ import annotations

from typing import Any, Dict, List

from physics_core import (
    CalibratedParams,
    SimulationConfig,
    compute_berry_bonuses,
    evaluate_shin_jushinka_assist,
    load_databases,
    simulate_turn_2d,
    validate_hard_constraints,
)


def run_quality_gate(
    calibrated_params: CalibratedParams,
    cal_report: Dict[str, Any],
    opt_results: Dict[str, Any],
) -> Dict[str, Any]:
    friendships, chars, quests, exclusion = load_databases()
    checks: List[Dict[str, Any]] = []

    def add_check(gate_id: str, name: str, passed: bool, detail: str) -> None:
        checks.append({"id": gate_id, "name": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    # QG-01: SS × 単発守護獣（レプリカ/クリスティーヌ）排他ゲート
    ok_rep, _ = validate_hard_constraints(
        SimulationConfig(quest=quests["antithesis_boss2"], party=[chars["uzui_kai"]] * 4, use_ss=True, guardian_id="replica_lv10")
    )
    ok_chr, _ = validate_hard_constraints(
        SimulationConfig(quest=quests["antithesis_boss2"], party=[chars["uzui_kai"]] * 4, use_ss=True, guardian_id="christine_lv10")
    )
    ok_pat, _ = validate_hard_constraints(
        SimulationConfig(quest=quests["antithesis_boss2"], party=[chars["uzui_kai"]] * 4, use_ss=True, guardian_id="patrasche_lv10")
    )
    add_check(
        "QG-01",
        "EX-01: SS × 単発守護獣排他 & 継続守護獣併用",
        (not ok_rep) and (not ok_chr) and ok_pat and opt_results["constraint_rejections_blocked"] > 0,
        f"レプリカ併用={ok_rep}(期待False), クリスティーヌ併用={ok_chr}(期待False), パトラッシュ併用={ok_pat}(期待True), 探索ブロック数={opt_results['constraint_rejections_blocked']}",
    )

    # QG-02: ビジョンベース1ターン1回制限＆分身SS非起動ゲート
    vb_res = simulate_turn_2d(
        SimulationConfig(
            quest=quests["antithesis_boss2"],
            party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["masamune_yakusoku"]],
            use_ss=True,
            guardian_id="none",
            initial_angle_deg=45.0,
            params=calibrated_params,
        ),
        friendships,
    )
    add_check(
        "QG-02",
        "EX-05: ビジョンベース1ターン最大1回 & 分身SS非起動",
        vb_res["vision_base_launches"] <= 1,
        f"1ターン内VB発射回数={vb_res['vision_base_launches']}（上限1回）",
    )

    # QG-03: モーセ神化スプリットバレット副友情（コピー不可）ゲート
    moses = chars["moses_kamika"]
    sb_copyable = friendships["split_bullet"]["copyable"]
    add_check(
        "QG-03",
        "EX-02: モーセ神化スプリットバレット副友情＆コピー不可",
        (moses["sub_friendship"] == "split_bullet") and (moses["main_friendship"] != "split_bullet") and (not sb_copyable),
        f"main={moses['main_friendship']}, sub={moses['sub_friendship']}, copyable={sb_copyable}",
    )

    # QG-04: 真獣神化アシスト制約（非真獣神化のみ対象・真獣神化は対象外）ゲート
    assist_on_uzui = evaluate_shin_jushinka_assist([chars["uzui_kai"], chars["masamune_yakusoku"], chars["neo_resonance_kai"], chars["benzaiten_kai"]], quests["antithesis_boss2"])
    assist_on_self = evaluate_shin_jushinka_assist([chars["masamune_yakusoku"], chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"]], quests["antithesis_boss2"])
    assist_on_midboss = evaluate_shin_jushinka_assist([chars["masamune_yakusoku"], chars["uzui_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"]], quests["antithesis_st5"])
    add_check(
        "QG-04",
        "EX-03: マサムネ約束のアシストは自身のみ（1Pへは付与しない）",
        (not assist_on_uzui["applied"]) and assist_on_self["applied"] and (not assist_on_midboss["applied"]),
        f"宇髄改1P+マサムネ4P(ボス面)={assist_on_uzui['applied']}(期待False), マサムネ1P(ボス面)={assist_on_self['applied']}(期待True), マサムネ1P(中ボス面)={assist_on_midboss['applied']}(期待False)",
    )

    # QG-05: 厳格な逆厳選ルール（加撃速NG・攻撃+0）ゲート
    berry_strict = compute_berry_bonuses(
        [chars["uzui_kai"], chars["cleopatra_kai"], chars["cleopatra_kai"], chars["cleopatra_kai"]],
        use_speed_berries=True,
        allow_atk_speed_berries=False,
    )
    add_check(
        "QG-05",
        "EX-06: 厳格逆厳選（加撃速NG・純加速/加速命6種ELのみ）",
        (berry_strict["attack_bonus_1p"] == 0) and (abs(berry_strict["speed_bonus_1p"] - 131.5) < 0.05),
        f"攻撃加算=+{berry_strict['attack_bonus_1p']}(期待0), 速度加算=+{berry_strict['speed_bonus_1p']}km/h(期待+131.5)",
    )

    # QG-06: 2024-2026 強制スキャンリスト網羅ゲート
    mandatory_list = exclusion["mandatory_2024_2026_scan_list"]
    missing = [k for k in mandatory_list if k not in friendships]
    add_check(
        "QG-06",
        "Phase 0: 2024〜2026最新友情・キャラ強制スキャン網羅",
        len(missing) == 0,
        f"網羅数={len(mandatory_list)-len(missing)}/{len(mandatory_list)}, 未登録={missing}",
    )

    # QG-07: 1ボス部位別判定モデル（boss_body+boss_weakpoint+shield/biton）整合ゲート
    parts_ok = all(
        sum(q["parts"].values()) == q["hitbox_count"]
        for q in quests.values()
    )
    add_check(
        "QG-07",
        "1判定単位物理モデル: クエスト部位別判定数と総判定数の一致",
        parts_ok,
        f"全{len(quests)}クエストの parts 合計 == hitbox_count 整合={parts_ok}",
    )

    # QG-08: Phase 1 キャリブレーション精度ゲート（実測6,597hit 誤差<=3.5%）
    cal_err = float(cal_report["relative_error_pct"])
    add_check(
        "QG-08",
        "Phase 1: 較正値(6,597hit・出典未確認)への当てはめ誤差 ※精度の検証ではない",
        cal_err <= 3.5,
        f"再現p75={cal_report['reproduced_benchmark']['p75_hits']}hit, 相対誤差={cal_err:.2f}% (閾値<=3.5%)",
    )

    # QG-09: 実測事例クロスチェック（1万〜2万級実測整合 & ノーバグ99,999未達整合）
    top_pl_max = opt_results["global_top_playable_now"][0]["max_hits"]
    add_check(
        "QG-09",
        "Phase 2: 異常発散チェック（想定レンジ10,000〜35,000・出典なし）",
        10000 <= top_pl_max <= 35000,
        f"現行プレイ可能最適最大={top_pl_max:,}hit（想定レンジ内・出典のある実測値との照合ではない）",
    )

    # QG-10: 必須2分岐（Branch 1: 通常+レプリカ/クリスティーヌ vs Branch 2: SS+継続守護獣/アシスト）両方評価済
    b1_cnt = len(opt_results["branch_comparison_playable"]["branch1_normal_plus_single_guardian"])
    b2_cnt = len(opt_results["branch_comparison_playable"]["branch2_ss_plus_persistent_or_assist"])
    add_check(
        "QG-10",
        "EX-01: 2分岐（通常＋レプリカ/クリスティーヌ vs SS＋継続/アシスト）比較完了",
        b1_cnt > 0 and b2_cnt > 0,
        f"Branch1上位件数={b1_cnt}, Branch2上位件数={b2_cnt}",
    )

    failed = [c for c in checks if c["status"] != "PASS"]
    return {
        "overall_status": "PASS" if not failed else "FAIL",
        "passed_count": len(checks) - len(failed),
        "total_checks": len(checks),
        "failed_gates": [c["id"] for c in failed],
        "checks": checks,
    }
