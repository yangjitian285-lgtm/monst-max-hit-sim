"""
Phase 3: 実戦フィードバック用ロガー ＆ ボトルネック自動診断モジュール
訓練場・実戦での試行結果（ステージ番号 / 残敵数 / 防御アップ有無 / ターン終了理由）を記録し、
どの制約がボトルネックで頭打ちになったかを一発特定・モデル較正へ逆入力できる構造を提供する。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from physics_core import PROJECT_ROOT

LOG_CSV_PATH = PROJECT_ROOT / "output" / "phase3_field_log.csv"
LOG_JSON_PATH = PROJECT_ROOT / "data" / "field_log_sample.json"

FIELD_LOG_COLUMNS = [
    "log_id",
    "date",
    "quest_id",
    "stage_number",
    "remaining_enemies",
    "defense_up_active",
    "turn_end_reason",        # enemy_wiped | speed_stopped | timeout_forced_stop
    "measured_hits",
    "party_1p_to_4p",
    "use_ss",
    "guardian_id",
    "berry_mode",             # pure_speed_6el | full_speed_9el | none
    "reverse_spec_mode",      # normal | disadvantage_elem | lv1_no_tas_disadv
    "shot_angle_note",
    "auto_bottleneck_diagnosis",
]


def diagnose_bottleneck(entry: Dict[str, Any]) -> str:
    """実測ログ1件からボトルネック原因と次の最適アクションを自動診断"""
    reason = entry["turn_end_reason"]
    def_up = bool(entry["defense_up_active"])
    rem_e = int(entry["remaining_enemies"])
    hits = int(entry["measured_hits"])

    if reason == "enemy_wiped":
        if not def_up:
            return "【早期撃破ボトルネック】防御アップ未発動のため途中撃破で打ち切り → 闇魔導士を最後に倒して1ダメ化を維持"
        return "【火力過多/低HP打ち切り】防御アップ中でも敵全滅 → 加撃速を外し純加速6種へ変更＋不利属性(0.66倍)/Lv1未振り逆厳選を検討"

    if reason == "timeout_forced_stop":
        return "【タイムアウト上限到達】稼働時間は完全飽和 → 単位時間ヒット密度UPが唯一の伸び代（ネオ改リング追加 / 残敵・判定数が多いボス2・3へ移行）"

    # speed_stopped
    if rem_e < 5:
        return f"【残敵・判定数不足】減速停止(残敵{rem_e}) → 判定密度が高いボス2/ボス3へ移動し、雑魚を減らさず防御アップを維持して撃つ"
    if not def_up:
        return "【防御アップ未適用リスク】減速停止だが防御アップなし → 雑魚が途中で削れるリスクあり。闇魔導士防御アップを徹底"
    if hits < 10000:
        return "【稼働時間・追従友情不足】減速停止で1万未満 → マサムネ(約束)アシストバブリーorパトラッシュ4T前発動＋ネオ改(リング&アクセラレータ)で稼働時間と追従密度を拡張"
    return "【高水準達成】減速停止で1万hit突破 → 射出角微調整（味方3体全触れ＆中央クラスタ滞在最大化）と加速実EL厳選で1.5万〜1.9万帯へ"


def generate_phase3_log_templates() -> Dict[str, Any]:
    """初期テンプレート（基準実測6,597hitのサンプル記録＋空の記入ガイド）を生成"""
    sample_entries: List[Dict[str, Any]] = [
        {
            "log_id": "RUN-000-BASELINE",
            "date": "2026-11-26",
            "quest_id": "antithesis_st5",
            "stage_number": 5,
            "remaining_enemies": 7,
            "defense_up_active": True,
            "turn_end_reason": "speed_stopped",
            "measured_hits": 6597,
            "party_1p_to_4p": "uzui_kai / standard / standard / standard",
            "use_ss": True,
            "guardian_id": "none",
            "berry_mode": "none",
            "reverse_spec_mode": "normal",
            "shot_angle_note": "基準実測ベンチマーク（闇魔導士防御アップ後に宇髄SS）",
        },
        {
            "log_id": "RUN-001-TEMPLATE-EARLYKILL",
            "date": "YYYY-MM-DD",
            "quest_id": "antithesis_boss2",
            "stage_number": 7,
            "remaining_enemies": 8,
            "defense_up_active": False,
            "turn_end_reason": "enemy_wiped",
            "measured_hits": 4200,
            "party_1p_to_4p": "uzui_kai / neo_resonance_kai / masamune_yakusoku / benzaiten_kai",
            "use_ss": True,
            "guardian_id": "none",
            "berry_mode": "pure_speed_6el",
            "reverse_spec_mode": "normal",
            "shot_angle_note": "記入例：光魔導士を最後に倒してしまい敵が途中で溶けたケース",
        },
        {
            "log_id": "RUN-002-TEMPLATE-TARGET",
            "date": "YYYY-MM-DD",
            "quest_id": "antithesis_boss2",
            "stage_number": 7,
            "remaining_enemies": 8,
            "defense_up_active": True,
            "turn_end_reason": "speed_stopped",
            "measured_hits": 14800,
            "party_1p_to_4p": "uzui_kai / neo_resonance_kai / masamune_yakusoku / benzaiten_kai",
            "use_ss": True,
            "guardian_id": "none",
            "berry_mode": "pure_speed_6el",
            "reverse_spec_mode": "normal",
            "shot_angle_note": "記入例：ボス2突入時マサムネ約束バブリー＋ネオ改事前SSアクセラレータ＋闇魔導士防御アップ",
        },
    ]

    for e in sample_entries:
        e["auto_bottleneck_diagnosis"] = diagnose_bottleneck(e)

    LOG_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELD_LOG_COLUMNS)
        writer.writeheader()
        for e in sample_entries:
            writer.writerow(e)

    with open(LOG_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_columns": FIELD_LOG_COLUMNS,
                "allowed_turn_end_reasons": ["enemy_wiped", "speed_stopped", "timeout_forced_stop"],
                "sample_and_baseline_logs": sample_entries,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "csv_path": "output/phase3_field_log.csv",
        "json_path": "data/field_log_sample.json",
        "sample_diagnoses": [
            {"log_id": e["log_id"], "measured_hits": e["measured_hits"], "diagnosis": e["auto_bottleneck_diagnosis"]}
            for e in sample_entries
        ],
    }


if __name__ == "__main__":
    print(json.dumps(generate_phase3_log_templates(), ensure_ascii=False, indent=2))
