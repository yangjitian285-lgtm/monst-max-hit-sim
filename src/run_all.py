"""
モンスト 理論上の最大ヒット数 検証・最適化プロジェクト v2.0 一括実行ドライバ
Phase 1 較正 → Phase 2 全探索（2分岐比較＋逆厳選比較）→ モンテカルロ →
感度分解＆アプローチE → Phase 0/2 クロスチェック品質ゲート → Phase 3 実戦ロガー生成
"""
from __future__ import annotations

import json
from typing import Any, Dict

from calibration import run_calibration
from field_logger import generate_phase3_log_templates
from hit_physics_sim import run_monte_carlo_suite
from party_optimizer import optimize_all_approaches
from physics_core import PROJECT_ROOT
from quality_gate import run_quality_gate
from sensitivity import run_sensitivity_and_limits

OUTPUT_DIR = PROJECT_ROOT / "output"


def build_text_report(result: Dict[str, Any]) -> str:
    lines = []
    lines.append("=" * 84)
    lines.append("モンスト 理論上の最大ヒット数 検証・最適化シミュレーション 最終レポート v2.0")
    lines.append("（排他マトリクス・2分岐強制比較・逆厳選・2024-26最新枠・部位別物理・品質ゲート完備）")
    lines.append("=" * 84)
    lines.append("【注意】数値はモデル上の試算です。1ターン25秒の強制停止、訓練場の1ダメ固定、較正基準6,597hitは公開情報で未確認。")
    lines.append("  訓練場のプレイは戦績にカウントされないとの記載あり（https://altema.jp/monsuto/kunrenjyo）。品質ゲートは内部整合チェックです。")
    lines.append("")

    # Quality Gate Summary
    qg = result["quality_gate"]
    lines.append(f"【Phase 0 / Phase 2 内部整合チェック（品質ゲート）：{qg['overall_status']} ({qg['passed_count']}/{qg['total_checks']})】")
    for c in qg["checks"]:
        lines.append(f"  [{c['status']}] {c['id']} {c['name']} :: {c['detail']}")
    lines.append("")

    # Phase 1
    cal = result["phase1_calibration"]
    rep = cal["reproduced_benchmark"]
    lines.append("【Phase 1：モデル較正（キャリブレーション）】")
    lines.append(f"  目標実測ベンチマーク : {cal['benchmark_target_hits']:,} ヒット（宇髄天元＠訓練場アンチテーゼ・ステ5）")
    lines.append(f"  較正後モデル再現値   : P75 = {rep['p75_hits']:,} hit / 平均 = {rep['mean_hits']:,.1f} hit / 最大 = {rep['max_hits']:,} hit (誤差 {cal['relative_error_pct']:.2f}%)")
    lines.append(f"  1フレーム/物理変数   : slash_scale={cal['calibrated_params']['uzui_slash_density_scale']}, "
                 f"timeout={cal['calibrated_params']['timeout_sec']}s, "
                 f"max_bullets={cal['calibrated_params']['max_concurrent_bullets']}, "
                 f"decimation_th={cal['calibrated_params']['frame_decimation_threshold']}/{cal['calibrated_params']['max_hits_per_frame']}hit/f")
    lines.append("")

    # Phase 2 2-Branch Comparison (EX-01)
    opt = result["phase2_optimization"]
    lines.append("【Phase 2：EX-01 必須2分岐比較（通常＋レプリカ/クリスティーヌ vs SS＋継続/アシスト）】")
    lines.append(f"  有効評価構成数: {opt['total_valid_configurations_evaluated']:,} 件 / 排他違反自動ブロック: {opt['constraint_rejections_blocked']:,} 件")
    for scope_label, key in [("訓練場（常設スタミナ0）", "branch_comparison_training"), ("現行プレイ可能（定期含む）", "branch_comparison_playable")]:
        lines.append(f"  ▼ {scope_label}")
        b1 = opt[key]["branch1_normal_plus_single_guardian"][0]
        b2 = opt[key]["branch2_ss_plus_persistent_or_assist"][0]
        lines.append(f"    [Branch 1: 通常＋単発超加速守護獣] 最大 {b1['max_hits']:,} / 平均 {b1['mean_hits']:,.1f} hit")
        lines.append(f"      クエスト: {b1['quest_name']}")
        lines.append(f"      編成    : {' / '.join(b1['party_names'])}")
        lines.append(f"      守護/実 : {b1['guardian_name']} | {b1['berry_info']['synergy_note']} | アシスト: {b1['assist_info']['reason']}")
        lines.append(f"    [Branch 2: SS＋継続守護獣/アシスト] 最大 {b2['max_hits']:,} / 平均 {b2['mean_hits']:,.1f} hit")
        lines.append(f"      クエスト: {b2['quest_name']}")
        lines.append(f"      編成    : {' / '.join(b2['party_names'])}")
        lines.append(f"      守護/実 : {b2['guardian_name']} | {b2['berry_info']['synergy_note']} | アシスト: {b2['assist_info']['reason']}")
    lines.append("")

    # Reverse Selection Comparison (EX-06)
    lines.append("【EX-06 逆厳選比較：非1ダメ環境での早期撃破回避（通常 vs 不利属性0.66倍 vs Lv1未振り×不利属性）】")
    for row in opt["reverse_spec_comparison"]:
        lines.append(
            f"  - {row['quest_id']:<18} | 1P={row['party_names'][0][:12]:<12} | {row['reverse_spec_mode']:<18} "
            f"| 平均 {row['mean_hits']:>7,.1f} / 最大 {row['max_hits']:>6,} | 早期撃破率 {row['early_kill_rate']*100:>5.1f}% | 終了:{row['best_turn_end_reason']}"
        )
    lines.append("")

    # Monte Carlo Suite
    lines.append("【Phase 2：高精度 2D部位別物理モンテカルロ検証（各120試行）】")
    for sc in result["phase2_monte_carlo"]:
        lines.append(f"  ■ {sc['scenario_label']}")
        lines.append(f"    クエスト   : {sc['quest_name']} | 部位構成={sc['parts_breakdown']}")
        lines.append(f"    4体編成    : {' / '.join(sc['party_names'])}")
        lines.append(f"    SS・守護獣 : SS={'ON' if sc['use_ss'] else 'OFF'} / {sc['guardian_name']} / 減速率緩和={int(sc['decel_reduction']*100)}%")
        lines.append(f"    アシスト   : {sc['assist_note']}")
        lines.append(f"    わくわく実 : {sc['berry_summary']}")
        lines.append(f"    稼働・終了 : 初速 {sc['effective_speed_kmh']:,.1f} km/h | 平均 {sc['avg_active_seconds']}s | 終了理由={sc['turn_end_reason_pct']}")
        lines.append(f"    ヒット統計 : 平均 {sc['mean_hits']:,.1f} (95%CI: {sc['ci95_range'][0]:,.1f}〜{sc['ci95_range'][1]:,.1f}) | P90 {sc['p90_hits']:,} | P99 {sc['p99_hits']:,} | 最大 {sc['max_hits']:,}")
        lines.append(f"    最高回内訳 : {sc['best_trial_breakdown']} (フレーム間引き/クリップ={sc['avg_frame_cap_clipped']})")
    lines.append("")

    # Sensitivity & Approach E
    sens = result["phase2_sensitivity_and_limits"]
    lines.append("【Phase 2：寄与分解（2025-26最新枠・厳格逆厳選・マサムネ約束 vs パトラッシュ）】")
    for row in sens["ablation_waterfall"]:
        sign = "+" if row["delta_mean"] >= 0 else ""
        lines.append(f"  {row['stage']:<54} | 平均 {row['mean']:>8,.1f} ({sign}{row['delta_mean']:>7,.1f}) | 最大 {row['max']:>7,} | 稼働 {row['avg_sec']:>4.2f}s")
    lines.append("")

    lines.append("  ▼ 1ボス部位判定数スイープ（本体1+弱点1+シールド2+雑魚可変）")
    for row in sens["hitbox_part_sensitivity"]:
        lines.append(f"    総判定数={row['total_hitboxes']:>2} (mob={row['parts']['mob']:>2}) → 平均 {row['mean']:>8,.1f} hit / 最大 {row['max']:>7,} hit")
    lines.append("")

    lines.append("  ▼ 強制停止タイムアウト秒数スイープ（宇宙壁加速・1ダメ不死）")
    for row in sens["timeout_sensitivity"]:
        lines.append(f"    timeout={row['timeout_sec']:>4.1f}s → 平均 {row['mean']:>8,.1f} hit / 最大 {row['max']:>7,} hit (間引き/クリップ平均 {row['avg_clipped']})")
    lines.append("")

    app_e = sens["approach_E_system_limits"]
    lines.append("【アプローチE：システム限界・99,999カンスト境界解析】")
    lines.append(f"  エンジン理論上限 ({app_e['fps']}fps × {app_e['timeout_sec']}s × {app_e['max_hits_per_frame']}hit/f) : {app_e['engine_hard_ceiling_hits']:,} ヒット")
    lines.append(f"  99,999到達必要密度 : {app_e['required_sustained_hits_per_sec_for_99999']:,.1f} hit/sec ({app_e['required_sustained_hits_per_frame_for_99999']} hit/frame × {app_e['timeout_sec']}s)")
    lines.append(f"  訓練場ピーク密度   : {app_e['achieved_training_peak_hits']:,} hit ({app_e['achieved_training_hits_per_sec']:,.1f} hit/sec) → 99,999まで {app_e['gap_factor_to_99999_from_training']}倍差")
    lines.append(f"  理論極限ピーク密度 : {app_e['achieved_extreme_legit_peak_hits']:,} hit ({app_e['achieved_extreme_legit_hits_per_sec']:,.1f} hit/sec) → 99,999まで {app_e['gap_factor_to_99999_from_extreme_legit']}倍差")
    lines.append(f"  正規99,999到達可否 : 訓練場={app_e['can_reach_99999_legit_training']} / 理論極限={app_e['can_reach_99999_legit_theoretical_no_bug']}")
    lines.append("")

    # Phase 3 Field Logger
    p3 = result["phase3_field_logger"]
    lines.append("【Phase 3：実戦フィードバック用ロガー生成完了】")
    lines.append(f"  CSVテンプレート : {p3['csv_path']}")
    lines.append(f"  JSONスキーマ例  : {p3['json_path']}")
    for d in p3["sample_diagnoses"]:
        lines.append(f"  - {d['log_id']} ({d['measured_hits']:,} hit): {d['diagnosis']}")
    lines.append("=" * 84)
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[Phase 1] Running v2.0 calibration against 6,597 hit benchmark...", flush=True)
    calibrated_params, cal_report = run_calibration()
    print(f"  Calibrated slash_scale={calibrated_params.uzui_slash_density_scale}, "
          f"p75={cal_report['reproduced_benchmark']['p75_hits']} (err={cal_report['relative_error_pct']}%)", flush=True)

    print("[Phase 2] Running v2.0 constrained optimization (2-Branch + Reverse Selection + 2024-26 Scan)...", flush=True)
    opt_results = optimize_all_approaches(calibrated_params)
    print(f"  Evaluated {opt_results['total_valid_configurations_evaluated']} valid configs "
          f"(blocked {opt_results['constraint_rejections_blocked']} EX-01 violations)", flush=True)

    print("[Phase 2] Running 2D part-hitbox Monte Carlo suite (120 trials/scenario)...", flush=True)
    mc_results = run_monte_carlo_suite(opt_results, calibrated_params, n_trials=120)

    print("[Phase 2] Running sensitivity decomposition & Approach E system limit analysis...", flush=True)
    sens_results = run_sensitivity_and_limits(calibrated_params)

    print("[Quality Gate] Running Phase 0 / Phase 2 Cross-Check Quality Gate (10 invariants)...", flush=True)
    qg_results = run_quality_gate(calibrated_params, cal_report, opt_results)
    print(f"  Quality Gate: {qg_results['overall_status']} ({qg_results['passed_count']}/{qg_results['total_checks']})", flush=True)

    print("[Phase 3] Generating real-play feedback logger templates & bottleneck diagnostics...", flush=True)
    p3_results = generate_phase3_log_templates()

    full_result: Dict[str, Any] = {
        "phase1_calibration": cal_report,
        "phase2_optimization": opt_results,
        "phase2_monte_carlo": mc_results,
        "phase2_sensitivity_and_limits": sens_results,
        "quality_gate": qg_results,
        "phase3_field_logger": p3_results,
    }

    json_path = OUTPUT_DIR / "max_hit_result.json"
    txt_path = OUTPUT_DIR / "max_hit_report.txt"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_result, f, ensure_ascii=False, indent=2)

    report_text = build_text_report(full_result)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\nSaved: {json_path}", flush=True)
    print(f"Saved: {txt_path}\n", flush=True)
    print(report_text, flush=True)


if __name__ == "__main__":
    main()
