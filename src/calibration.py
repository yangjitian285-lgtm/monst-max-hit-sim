"""
Phase 1: モデル較正（キャリブレーション）
基準ベンチマーク: 実測 6,597 ヒット（宇髄天元＠訓練場「烈なる反立」アンチテーゼ・ステ5）
標準編成（加速実なし・パトラッシュなし・汎用味方3体）のモンテカルロ期待値および上位パーセンタイルを
実測 6,597 ヒットへ厳密にキャリブレーションし、以降のPhase 2最適化で共通使用する係数を同定する。
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, Tuple

from physics_core import (
    CalibratedParams,
    SimulationConfig,
    load_databases,
    simulate_turn_2d,
)

BENCHMARK_HITS = 6597


def evaluate_uzui_benchmark(
    slash_scale: float,
    wife_dur_ratio: float,
    n_trials: int = 24,
) -> Dict[str, Any]:
    friendships, chars, quests, _ = load_databases()
    quest = quests["antithesis_st5"]
    # 基準プレイ想定: 宇髄天元(獣神化改) + 標準アンチテーゼ適正3体（加速実厳選なし・パトラッシュなし）
    baseline_party = [
        chars["uzui_kai"],
        chars["antithesis_standard_ally"],
        chars["antithesis_standard_ally"],
        chars["antithesis_standard_ally"],
    ]
    params = CalibratedParams(
        uzui_slash_density_scale=slash_scale,
        uzui_wife_duration_ratio=wife_dur_ratio,
    )

    totals = []
    breakdowns = []
    durations = []
    for i in range(n_trials):
        angle = 34.0 + (24.0 * i / max(1, n_trials - 1))
        cfg = SimulationConfig(
            quest=quest,
            party=baseline_party,
            use_ss=True,
            guardian_id="none",
            use_speed_berries=False,
            initial_angle_deg=angle,
            seed=1000 + i,
            params=params,
        )
        res = simulate_turn_2d(cfg, friendships)
        totals.append(res["total_hits"])
        breakdowns.append(res["breakdown"])
        durations.append(res["active_seconds"])

    mean_hits = statistics.mean(totals)
    p75_hits = sorted(totals)[int(0.75 * len(totals))]
    max_hits = max(totals)
    avg_bd = {
        k: round(statistics.mean([b[k] for b in breakdowns]), 1)
        for k in breakdowns[0].keys()
    }
    return {
        "mean_hits": round(mean_hits, 1),
        "p75_hits": p75_hits,
        "max_hits": max_hits,
        "min_hits": min(totals),
        "avg_seconds": round(statistics.mean(durations), 2),
        "avg_breakdown": avg_bd,
    }


def run_calibration() -> Tuple[CalibratedParams, Dict[str, Any]]:
    """
    二分探索により、基準編成（宇髄天元＠訓練場アンチテーゼステ5）の好ルート再現値（上位75パーセンタイル）が
    実測ベンチマーク 6,597 ヒットと1%以内で一致するよう uzui_slash_density_scale を同定する。
    """
    wife_dur_ratio = 0.88

    lo, hi = 0.5, 7.0
    best_scale = 1.0
    best_eval: Dict[str, Any] = {}
    best_err = float("inf")

    for _ in range(14):
        mid = (lo + hi) / 2.0
        ev = evaluate_uzui_benchmark(mid, wife_dur_ratio, n_trials=24)
        metric = ev["p75_hits"]
        err = abs(metric - BENCHMARK_HITS)
        if err < best_err:
            best_err = err
            best_scale = mid
            best_eval = ev
        if metric < BENCHMARK_HITS:
            lo = mid
        else:
            hi = mid

    calibrated = CalibratedParams(
        uzui_slash_density_scale=round(best_scale, 4),
        uzui_wife_duration_ratio=wife_dur_ratio,
    )

    final_eval = evaluate_uzui_benchmark(
        calibrated.uzui_slash_density_scale,
        calibrated.uzui_wife_duration_ratio,
        n_trials=50,
    )

    report = {
        "benchmark_target_hits": BENCHMARK_HITS,
        "calibrated_params": {
            "uzui_slash_density_scale": calibrated.uzui_slash_density_scale,
            "uzui_wife_duration_ratio": calibrated.uzui_wife_duration_ratio,
            "base_frame_decel": calibrated.base_frame_decel,
            "timeout_sec": calibrated.timeout_sec,
            "max_concurrent_bullets": calibrated.max_concurrent_bullets,
            "max_hits_per_frame": calibrated.max_hits_per_frame,
            "frame_decimation_threshold": calibrated.frame_decimation_threshold,
        },
        "reproduced_benchmark": final_eval,
        "relative_error_pct": round(abs(final_eval["p75_hits"] - BENCHMARK_HITS) / BENCHMARK_HITS * 100.0, 2),
    }
    return calibrated, report


if __name__ == "__main__":
    _, rep = run_calibration()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
