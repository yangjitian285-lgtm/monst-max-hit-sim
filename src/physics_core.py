"""
モンスト 最大ヒット数 検証・最適化プロジェクト v2.0
共通物理・数理モデル (60fps 部位別判定 + 排他マトリクス + 逆厳選 + 2024-2026最新友情)
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# ============================================================
# 1. 排他制約・逆厳選仕様定数 (Exclusion Matrix v2.0 準拠)
# ============================================================

# わくわくの実（加速系・特級EL）
# 厳格な逆厳選ルール(EX-06): allow_atk_speed_berries=False の場合、
# 攻撃力が上がる「加撃速」3種を除外し、純粋加速＋加速命の6種EL（合計+131.5km/h・攻撃+0）のみ許可。
# 数値は特級ELの公開値（https://altema.jp/monsuto/wakuwakuminel、2026-11-26確認）。
# 同じ実を複数キャラに付けた場合の重ね掛け可否は未確認のため、各種類1個ずつで配分する。
SPEED_BERRIES_EL: Dict[str, Dict[str, Any]] = {
    "same_race_speed":      {"name": "同族・加速EL",   "speed": 36.6, "attack": 0,    "scope": "race"},
    "same_race_hp_speed":   {"name": "同族・加速命EL", "speed": 29.3, "attack": 0,    "scope": "race"},
    "same_race_atk_speed":  {"name": "同族・加撃速EL", "speed": 29.3, "attack": 2200, "scope": "race"},
    "same_hit_speed":       {"name": "撃種・加速EL",   "speed": 18.3, "attack": 0,    "scope": "hit_type"},
    "same_hit_hp_speed":    {"name": "撃種・加速命EL", "speed": 14.5, "attack": 0,    "scope": "hit_type"},
    "same_hit_atk_speed":   {"name": "撃種・加撃速EL", "speed": 14.5, "attack": 1100, "scope": "hit_type"},
    "same_type_speed":      {"name": "戦型・加速EL",   "speed": 18.3, "attack": 0,    "scope": "battle_type"},
    "same_type_hp_speed":   {"name": "戦型・加速命EL", "speed": 14.5, "attack": 0,    "scope": "battle_type"},
    "same_type_atk_speed":  {"name": "戦型・加撃速EL", "speed": 14.5, "attack": 1100, "scope": "battle_type"},
}

# 逆厳選（非1ダメ環境向け不死化倍率）
REVERSE_SPEC_MODES: Dict[str, Dict[str, Any]] = {
    "normal": {
        "name": "通常育成（Lv極・タス極・等倍属性・火力紋章なし）",
        "damage_mult": 1.0,
        "speed_mult": 1.0,
    },
    "disadvantage_elem": {
        "name": "逆厳選①：不利属性（与ダメ0.66倍・火力紋章なし）",
        "damage_mult": 0.66,
        "speed_mult": 1.0,
    },
    "lv1_no_tas_disadv": {
        "name": "逆厳選②：Lv1/タス未振り(攻0.28倍)×不利属性(0.66倍)=与ダメ0.185倍",
        "damage_mult": 0.185,
        "speed_mult": 0.88,  # 未タス・Lv1によるわずかな素速低下を保守的に反映
    },
}

# 守護獣カタログ（EX-01 / EX-04 準拠）
GUARDIAN_BEASTS: Dict[str, Dict[str, Any]] = {
    "none": {
        "name": "守護獣なし",
        "branch": "both",
        "persistent_turns": 0,
        "can_combine_with_ss": True,
        "speed_mult": 1.0,
        "decel_reduction": 0.0,
        "attack_mult": 1.0,
    },
    "patrasche_lv10": {
        "name": "パトラッシュ（Lv10：4T前発動→5T減速率25%緩和バブリー）",
        "branch": "branch2_ss_persistent",
        "persistent_turns": 5,
        "can_combine_with_ss": True,
        "speed_mult": 1.0,
        "decel_reduction": 0.25,
        "attack_mult": 1.0,
    },
    "replica_lv10": {
        "name": "レプリカ（Lv10：発動ターンのみ速度9倍・攻1.25倍）",
        "branch": "branch1_normal_single_guardian",
        "persistent_turns": 1,
        "can_combine_with_ss": False,
        "speed_mult": 9.0,
        "decel_reduction": 0.0,
        "attack_mult": 1.25,
    },
    "christine_lv10": {
        "name": "クリスティーヌ（Lv10：発動ターンのみ速度10倍）",
        "branch": "branch1_normal_single_guardian",
        "persistent_turns": 1,
        "can_combine_with_ss": False,
        "speed_mult": 10.0,
        "decel_reduction": 0.0,
        "attack_mult": 1.0,
    },
}


@dataclass
class CalibratedParams:
    """1フレーム / 1判定単位の物理制約モデル変数群"""
    fps: int = 60
    speed_to_px_per_sec: float = 2.55
    base_frame_decel: float = 0.9942
    wall_bounce_decel: float = 0.955
    enemy_pierce_decel: float = 0.968
    enemy_bounce_decel: float = 0.945
    stop_speed_px_per_sec: float = 85.0
    timeout_sec: float = 25.0                  # 1ターン強制停止タイムアウト (秒) ※公開情報で未確認の仮定値。結果はほぼこの値に比例する
    # 較正対象主要係数（Phase 1 で同定）
    uzui_slash_density_scale: float = 1.0
    uzui_wife_duration_ratio: float = 0.88
    # 1フレーム/1判定システム制約
    max_concurrent_bullets: int = 1200         # 画面内同時弾数上限
    max_hits_per_frame: int = 240              # 1フレーム最大ヒット上限
    frame_decimation_threshold: int = 160      # 高負荷フレーム間引き開始閾値（超過分は50%間引き）
    display_cap: int = 99999


@dataclass
class SimulationConfig:
    quest: Dict[str, Any]
    party: List[Dict[str, Any]]
    use_ss: bool = True
    guardian_id: str = "none"
    use_speed_berries: bool = True
    allow_atk_speed_berries: bool = False      # EX-06: デフォルトで加撃速NG（純加速＋加速命6種のみ）
    reverse_spec_mode: str = "normal"          # "normal" | "disadvantage_elem" | "lv1_no_tas_disadv"
    pre_bubbly_from_ally_ss: bool = False      # クレオパトラSS事前付与
    pre_neo_accelerator_active: bool = True    # ネオ改の事前SSアクセラレータ状態
    pre_friendship_bit_active: bool = False    # アポロX事前展開
    initial_angle_deg: Optional[float] = None
    seed: int = 42
    params: CalibratedParams = field(default_factory=CalibratedParams)


def load_databases() -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    with open(DATA_DIR / "friendships.json", "r", encoding="utf-8") as f:
        friendships = json.load(f)["friendships"]
    with open(DATA_DIR / "characters.json", "r", encoding="utf-8") as f:
        chars = {c["id"]: c for c in json.load(f)["characters"]}
    with open(DATA_DIR / "quests.json", "r", encoding="utf-8") as f:
        quests = {q["id"]: q for q in json.load(f)["quests"]}
    with open(DATA_DIR / "exclusion_matrix.json", "r", encoding="utf-8") as f:
        exclusion = json.load(f)
    return friendships, chars, quests, exclusion


# ============================================================
# 2. 排他制約チェック & 真獣神化アシスト & 逆厳選わくわく配分
# ============================================================

def evaluate_shin_jushinka_assist(party: List[Dict[str, Any]], quest: Dict[str, Any]) -> Dict[str, Any]:
    """
    EX-03: アシストスキル（マサムネ約束「各ボスマップ開始時に一定期間、バブリー状態になる」）
    - 公開情報の文面は「バブリー状態になる」で、他キャラへ付与するとは書かれていない
      （https://altema.jp/monsuto/hyoka/8717）。よってアシスト所持キャラ自身にのみ適用する。
    - ショットするのは1Pなので、1Pがアシスト所持者でボスマップのときだけ減速率緩和を適用する。
    - 緩和量 0.25 は未確認のモデル値。
    """
    has_masamune = any(u.get("assist_bubbly_on_boss_start", False) for u in party)
    p1 = party[0]
    if not has_masamune:
        return {"applied": False, "decel_reduction": 0.0, "reason": "マサムネ（約束）未編成"}
    if not p1.get("assist_bubbly_on_boss_start", False):
        return {"applied": False, "decel_reduction": 0.0, "reason": "EX-03: マサムネ（約束）のバブリーは自身のみ。1P以外に編成しても1Pには付与されない"}
    if not quest.get("is_boss_map", False):
        return {"applied": False, "decel_reduction": 0.0, "reason": "非ボスマップ（道中/中ボス面のため未発動）"}
    return {
        "applied": True,
        "decel_reduction": float(p1.get("assist_bubbly_decel_reduction", 0.25)),
        "reason": "マサムネ（約束）1P：ボス開始時に自身がバブリー状態（減速率緩和25%は仮定値）",
    }


def compute_berry_bonuses(
    party: List[Dict[str, Any]],
    use_speed_berries: bool,
    allow_atk_speed_berries: bool,
    reserve_soku_hissatsu_on_1p: bool = True,
) -> Dict[str, Any]:
    """EX-06 逆厳選ルール対応 わくわく加速実最適配分"""
    if not use_speed_berries:
        return {
            "speed_bonus_1p": 0.0,
            "attack_bonus_1p": 0,
            "equipped_berries": [],
            "slots_used": 0,
            "strict_no_atk_mode": not allow_atk_speed_berries,
            "synergy_note": "加速実なし（素ステータス）",
        }

    p1 = party[0]
    slots = [2 if reserve_soku_hissatsu_on_1p else 3, 3, 3, 3]
    equipped: List[Tuple[str, str, float, int]] = []

    ordered_keys = sorted(
        SPEED_BERRIES_EL.keys(),
        key=lambda k: SPEED_BERRIES_EL[k]["speed"],
        reverse=True,
    )

    for key in ordered_keys:
        b = SPEED_BERRIES_EL[key]
        if (not allow_atk_speed_berries) and b["attack"] > 0:
            continue
        scope = b["scope"]
        for idx in [1, 2, 3, 0]:
            if slots[idx] <= 0:
                continue
            unit = party[idx]
            if idx == 0 or unit[scope] == p1[scope]:
                slots[idx] -= 1
                equipped.append((f"{idx+1}P", b["name"], b["speed"], b["attack"]))
                break

    total_speed = round(sum(x[2] for x in equipped), 2)
    total_atk = sum(x[3] for x in equipped)
    mode_tag = "純加速/加速命限定(加撃速NG)" if not allow_atk_speed_berries else "加撃速含むフル加速(1ダメ環境)"
    return {
        "speed_bonus_1p": total_speed,
        "attack_bonus_1p": total_atk,
        "equipped_berries": [f"{s}:{n}(+{sp})" for s, n, sp, _ in equipped],
        "slots_used": len(equipped),
        "strict_no_atk_mode": not allow_atk_speed_berries,
        "synergy_note": f"{mode_tag} {len(equipped)}種EL合計 +{total_speed:.1f} km/h (攻撃+{total_atk})",
    }


def validate_hard_constraints(cfg: SimulationConfig) -> Tuple[bool, str]:
    """Exclusion Matrix (EX-01〜EX-06) 絶対制約チェック"""
    if len(cfg.party) != 4:
        return False, "パーティは4体必須"
    guardian = GUARDIAN_BEASTS[cfg.guardian_id]
    if cfg.use_ss and (not guardian["can_combine_with_ss"]):
        return False, f"EX-01違反: 同一ターンにSSと単発守護獣({guardian['name']})は併用不可"
    return True, "OK"


# ============================================================
# 3. 部位別判定 (1ボス＝本体＋弱点＋シールド/ビットン) & 2D物理 (60fps)
# ============================================================

@dataclass
class PartHitbox:
    part_type: str         # "boss_body", "boss_weakpoint", "shield", "biton", "mob"
    x: float
    y: float
    radius: float
    hp: float
    max_hp: float
    indestructible_part: bool = False
    last_hit_frame_by_actor: Dict[int, int] = field(default_factory=dict)

    @property
    def alive(self) -> bool:
        return self.indestructible_part or self.hp > 0


@dataclass
class MovingActor:
    actor_id: int
    role: str              # "main", "wife_clone", "vision_clone", "command_ally"
    hit_type: str
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    attack: float
    decel_reduction: float
    super_speed_wall_boost: bool
    wall_boost_used: bool = False
    active: bool = True
    max_lifetime_frames: int = 99999
    age_frames: int = 0
    aoe_ticks_per_sec: float = 0.0
    aoe_radius: float = 0.0
    aoe_damage: float = 0.0
    aoe_tick_accum: float = 0.0
    bound_diffusion_bullets: int = 0
    triggers_ally_friendship: bool = False
    # 2024-2026最新追従/壁反射友情ステート
    active_neo_rings_remaining: List[int] = field(default_factory=list)
    active_follow_pierce_timers: List[float] = field(default_factory=list)
    follow_pierce_accum: float = 0.0


def _build_stage_layout_by_parts(quest: Dict[str, Any], rng: random.Random) -> Tuple[
    List[PartHitbox], List[Tuple[float, float]], List[Tuple[float, float]]
]:
    """1ボス＝本体＋弱点＋シールド/ビットン＋雑魚の部位別当たり判定を配置"""
    w = quest["stage_width_px"]
    h = quest["stage_height_px"]
    cx, cy = w * 0.5, h * 0.48
    cluster = quest["enemy_overlap_cluster"]
    gap = quest["tight_gap_width_px"]
    hp_val = float(quest["enemy_hp_effective"])
    parts = quest["parts"]

    hitboxes: List[PartHitbox] = []
    spread_x = (1.0 - 0.72 * cluster) * 195.0 + 25.0
    spread_y = (1.0 - 0.72 * cluster) * 210.0 + 25.0

    # ボス本体
    for _ in range(parts.get("boss_body", 0)):
        hitboxes.append(PartHitbox("boss_body", cx, cy, 44.0, hp_val, hp_val))
    # ボス弱点（本体内にオフセット配置）
    for k in range(parts.get("boss_weakpoint", 0)):
        hitboxes.append(PartHitbox("boss_weakpoint", cx + 18.0 * (1 if k % 2 == 0 else -1), cy - 14.0, 22.0, hp_val, hp_val))
    # シールド（ボス周囲・狭い隙間形成）
    for k in range(parts.get("shield", 0)):
        ang = math.pi * k + 0.15
        sx = cx + math.cos(ang) * (44.0 + gap * 0.75)
        sy = cy + math.sin(ang) * (44.0 + gap * 0.55)
        # 1ダメ不死や書庫無敵シールドでは破壊されにくい高耐久（ただしサソリ面はHP共有検証のためそのまま）
        s_hp = hp_val
        hitboxes.append(PartHitbox("shield", sx, sy, 26.0, s_hp, s_hp))
    # ビットン
    for k in range(parts.get("biton", 0)):
        ang = math.pi * (k + 0.5)
        bx = cx + math.cos(ang) * (40.0 + gap * 0.6)
        by = cy + math.sin(ang) * (40.0 + gap * 0.6)
        hitboxes.append(PartHitbox("biton", bx, by, 24.0, hp_val, hp_val))
    # 雑魚敵
    n_mobs = parts.get("mob", 0)
    for i in range(n_mobs):
        if i == 0 and parts.get("boss_body", 0) > 0:
            ex, ey = cx + 44.0 + gap, cy
            rad = 34.0
        else:
            ang = (2.0 * math.pi * i) / max(1, n_mobs) + rng.uniform(-0.18, 0.18)
            dist_scale = rng.uniform(0.38, 1.0)
            ex = cx + math.cos(ang) * spread_x * dist_scale
            ey = cy + math.sin(ang) * spread_y * dist_scale
            rad = 30.0
        ex = max(rad + 18.0, min(w - rad - 18.0, ex))
        ey = max(rad + 18.0, min(h - rad - 18.0, ey))
        hitboxes.append(PartHitbox("mob", ex, ey, rad, hp_val, hp_val))

    vb_coords: List[Tuple[float, float]] = []
    if quest.get("has_vision_base"):
        pairs = quest.get("vision_base_pairs", 2)
        base_positions = [
            (w * 0.26, h * 0.72),
            (w * 0.74, h * 0.28),
            (w * 0.74, h * 0.72),
            (w * 0.26, h * 0.28),
        ]
        vb_coords = base_positions[: pairs * 2]

    ally_coords = [
        (cx - 115.0 + rng.uniform(-18, 18), cy + 125.0 + rng.uniform(-18, 18)),
        (cx + 115.0 + rng.uniform(-18, 18), cy + 110.0 + rng.uniform(-18, 18)),
        (cx + rng.uniform(-25, 25), cy - 135.0 + rng.uniform(-18, 18)),
    ]
    return hitboxes, vb_coords, ally_coords


def _apply_hit_damage(
    hb: PartHitbox,
    raw_damage: float,
    quest: Dict[str, Any],
    rev_dmg_mult: float,
) -> bool:
    if not hb.alive:
        return False
    cap = quest.get("damage_cap_per_hit")
    if cap is not None:
        dmg = float(cap)
    else:
        dmg = max(1.0, raw_damage * rev_dmg_mult)
    hb.hp -= dmg
    return True


def _apply_frame_hit_with_decimation(
    frame_hits: int,
    params: CalibratedParams,
    rng: random.Random,
) -> Tuple[bool, bool]:
    """
    1フレーム単位のヒット上限＆高負荷フレーム間引きモデル:
    - frame_hits >= max_hits_per_frame: ハードクリップ（不成立）
    - frame_hits >= frame_decimation_threshold: 50%フレーム間引き
    戻り値: (成立可否, 間引き/クリップ発生フラグ)
    """
    if frame_hits >= params.max_hits_per_frame:
        return False, True
    if frame_hits >= params.frame_decimation_threshold:
        if rng.random() < 0.5:
            return False, True
    return True, False


def _simulate_friendship_burst(
    fs_key: str,
    friendships_db: Dict[str, Any],
    hitboxes: List[PartHitbox],
    quest: Dict[str, Any],
    params: CalibratedParams,
    mult: int,
    rev_dmg_mult: float,
    rng: random.Random,
    actor_for_attach: Optional[MovingActor] = None,
) -> Tuple[int, float]:
    """1回分の友情発動（壁反射リング・追従貫通弾はactorへ装着して毎フレーム演算）"""
    fs = friendships_db[fs_key]
    cat = fs["category"]
    if cat == "acceleration":
        return 0, float(fs.get("speed_add_ratio", 0.8))
    if cat in ("copy", "support"):
        return 0, 0.0

    if cat == "wall_reflection_ring":
        # ネオリフレクションリング: 移動中キャラへ装着し、壁反射ごとにリング発射
        if actor_for_attach is not None:
            max_r = int(fs.get("max_rings_per_activation", 18))
            for _ in range(mult):
                actor_for_attach.active_neo_rings_remaining.append(max_r)
        return 0, 0.0

    if cat == "follow_pierce":
        # 超強鋭角3方向追従型貫通弾: 移動中キャラへ装着し、移動中毎フレーム追従ヒット
        if actor_for_attach is not None:
            max_sec = float(fs.get("max_follow_seconds", 6.5))
            for _ in range(mult):
                actor_for_attach.active_follow_pierce_timers.append(max_sec)
        return 0, 0.0

    alive_hbs = [hb for hb in hitboxes if hb.alive]
    if not alive_hbs:
        return 0, 0.0

    hits = 0
    base_dmg = float(fs.get("base_damage_per_hit", 10000))
    cluster = quest["enemy_overlap_cluster"]

    for _ in range(mult):
        alive_hbs = [hb for hb in hitboxes if hb.alive]
        if not alive_hbs:
            break

        if cat == "exponential_split":
            init_bullets = int(fs["bullet_count"])
            children = int(fs.get("split_children", 3))
            max_depth = int(fs.get("max_split_depth", 2))
            n_alive = len(alive_hbs)
            active_bullets = init_bullets
            total_spawned = init_bullets
            overlap_efficiency = cluster ** 2.2
            for _depth in range(max_depth + 1):
                alive_hbs = [hb for hb in hitboxes if hb.alive]
                if not alive_hbs or active_bullets <= 0:
                    break
                expected_hits_per_bullet = max(1.0, 1.0 + (n_alive - 1) * 0.42 * overlap_efficiency)
                eff_bullets = min(active_bullets, max(0, params.max_concurrent_bullets - total_spawned + active_bullets))
                if eff_bullets <= 0:
                    break
                n_checks = int(round(eff_bullets * expected_hits_per_bullet * rng.uniform(0.92, 1.08)))
                for k in range(n_checks):
                    hb = alive_hbs[k % len(alive_hbs)]
                    if _apply_hit_damage(hb, base_dmg, quest, rev_dmg_mult):
                        hits += 1
                split_prob = min(0.95, 0.12 + 0.90 * overlap_efficiency) * (len([h for h in hitboxes if h.alive]) / max(1, len(hitboxes)))
                next_bullets = int(round(eff_bullets * children * split_prob))
                remaining_cap = max(0, params.max_concurrent_bullets - total_spawned)
                active_bullets = min(next_bullets, remaining_cap)
                total_spawned += active_bullets

        elif cat == "ricochet_all":
            total_events = int(round(len(alive_hbs) * float(fs.get("hit_per_bullet_per_enemy", 2.0))))
            for k in range(total_events):
                hb = alive_hbs[k % len(alive_hbs)]
                if _apply_hit_damage(hb, base_dmg, quest, rev_dmg_mult):
                    hits += 1

        elif cat in ("multi_bullet", "bounce_bullet", "homing"):
            bullets = int(fs["bullet_count"])
            piercing = bool(fs["piercing"])
            wall_bounce = int(fs.get("wall_bounce", 0))
            hit_per_enemy = float(fs.get("hit_per_bullet_per_enemy", 1.0))
            n_alive = len(alive_hbs)
            if piercing:
                avg_enemies_hit = 1.0 + (n_alive - 1) * (0.22 + 0.42 * cluster + 0.10 * wall_bounce)
                avg_enemies_hit = min(float(n_alive) * (1.0 + 0.25 * wall_bounce), avg_enemies_hit)
            else:
                avg_enemies_hit = 1.0
            total_events = int(round(bullets * hit_per_enemy * avg_enemies_hit * rng.uniform(0.92, 1.08)))
            for k in range(total_events):
                hb = alive_hbs[k % len(alive_hbs)]
                if _apply_hit_damage(hb, base_dmg, quest, rev_dmg_mult):
                    hits += 1

        elif cat == "multi_tick":
            bullets = int(fs["bullet_count"])
            ticks = float(fs["hit_per_bullet_per_enemy"])
            n_alive = len(alive_hbs)
            avg_enemies_hit = 1.0 + (n_alive - 1) * (0.25 + 0.45 * cluster)
            total_events = int(round(bullets * ticks * avg_enemies_hit * rng.uniform(0.93, 1.07)))
            for k in range(total_events):
                hb = alive_hbs[k % len(alive_hbs)]
                if _apply_hit_damage(hb, base_dmg, quest, rev_dmg_mult):
                    hits += 1

        elif cat == "shotgun":
            bullets = int(fs["bullet_count"])
            total_events = int(round(bullets * rng.uniform(0.88, 1.0)))
            for k in range(total_events):
                hb = alive_hbs[k % min(2, len(alive_hbs))]
                if _apply_hit_damage(hb, base_dmg, quest, rev_dmg_mult):
                    hits += 1

        elif cat in ("delayed_bomb", "blast_trigger"):
            bullets = int(fs["bullet_count"])
            splash = 1.0 + (len(alive_hbs) - 1) * (0.28 + 0.35 * cluster) if fs.get("aoe_enemy_splash") else 1.25
            total_events = int(round(bullets * splash))
            for k in range(total_events):
                hb = alive_hbs[k % len(alive_hbs)]
                if _apply_hit_damage(hb, base_dmg, quest, rev_dmg_mult):
                    hits += 1

    return hits, 0.0


def simulate_turn_2d(
    cfg: SimulationConfig,
    friendships_db: Dict[str, Any],
) -> Dict[str, Any]:
    ok, msg = validate_hard_constraints(cfg)
    if not ok:
        return {"valid": False, "error": msg, "total_hits": 0}

    rng = random.Random(cfg.seed)
    p = cfg.params
    q = cfg.quest
    p1 = cfg.party[0]
    guardian = GUARDIAN_BEASTS[cfg.guardian_id]
    rev_spec = REVERSE_SPEC_MODES[cfg.reverse_spec_mode]
    rev_dmg_mult = float(rev_spec["damage_mult"])
    rev_spd_mult = float(rev_spec["speed_mult"])

    berry_info = compute_berry_bonuses(
        cfg.party,
        use_speed_berries=cfg.use_speed_berries,
        allow_atk_speed_berries=cfg.allow_atk_speed_berries,
    )
    assist_info = evaluate_shin_jushinka_assist(cfg.party, q)

    # EX-03: バブリー（減速率25%緩和）は同枠バフのため重複加算不可（最大値のみ適用）
    decel_red = max(
        float(guardian["decel_reduction"]),
        float(assist_info["decel_reduction"]),
        0.25 if cfg.pre_bubbly_from_ally_ss else 0.0,
    )

    hitboxes, vb_coords, ally_coords = _build_stage_layout_by_parts(q, rng)
    w, h = q["stage_width_px"], q["stage_height_px"]

    ss = p1["ss"]
    ss_type = ss["type"] if cfg.use_ss else "none"
    ss_speed_mult = float(ss.get("speed_mult", 1.0)) if cfg.use_ss else 1.0
    ss_atk_mult = float(ss.get("attack_mult", 1.0)) if cfg.use_ss else 1.0

    eff_speed_kmh = (
        (p1["base_speed"] * rev_spd_mult + berry_info["speed_bonus_1p"])
        * p1["dash_mult"]
        * ss_speed_mult
        * guardian["speed_mult"]
    )
    init_v = eff_speed_kmh * p.speed_to_px_per_sec
    eff_atk = (p1["base_attack"] + berry_info["attack_bonus_1p"]) * ss_atk_mult * guardian["attack_mult"]

    angle_rad = math.radians(cfg.initial_angle_deg if cfg.initial_angle_deg is not None else rng.uniform(32.0, 58.0))
    start_x, start_y = w * 0.24, h * 0.78
    actors: List[MovingActor] = []

    main_aoe_ticks = 0.0
    main_aoe_radius = 0.0
    main_aoe_dmg = 0.0
    main_bound_diff = 0
    main_triggers_ally = False

    if ss_type in ("clone_slash_explosion_run", "slash_explosion_run"):
        main_aoe_ticks = float(ss["aoe_slash_ticks_per_sec_per_body"]) * p.uzui_slash_density_scale
        main_aoe_radius = float(ss["aoe_radius_px"])
        main_aoe_dmg = float(ss["aoe_damage_per_tick"])
        main_triggers_ally = bool(ss.get("triggers_ally_friendship_on_explosion", False))
    elif ss_type == "bound_diffusion":
        main_bound_diff = int(ss.get("bullets_per_contact", 16))
    elif ss_type == "bound_pierce_bullets":
        # シュリ神化SS（敵にふれる毎に貫通弾を周囲に放つ）。以前は未処理でSS効果が0になっていた
        main_bound_diff = int(ss.get("pierce_bullets_per_contact", 16))

    actors.append(
        MovingActor(
            actor_id=0,
            role="main",
            hit_type=p1["hit_type"],
            x=start_x,
            y=start_y,
            vx=math.cos(angle_rad) * init_v,
            vy=-math.sin(angle_rad) * init_v,
            radius=22.0,
            attack=eff_atk,
            decel_reduction=decel_red,
            super_speed_wall_boost=bool(p1.get("super_speed_wall_boost", False)),
            aoe_ticks_per_sec=main_aoe_ticks,
            aoe_radius=main_aoe_radius,
            aoe_damage=main_aoe_dmg,
            bound_diffusion_bullets=main_bound_diff,
            triggers_ally_friendship=main_triggers_ally,
        )
    )
    next_actor_id = 1

    if ss_type == "clone_slash_explosion_run":
        for k in range(int(ss.get("clone_count", 3))):
            ang_w = angle_rad + math.radians((k - 1) * 34.0 + rng.uniform(-8, 8))
            wife_v = init_v * (0.94 + 0.04 * k)
            actors.append(
                MovingActor(
                    actor_id=next_actor_id,
                    role="wife_clone",
                    hit_type="pierce",
                    x=start_x + rng.uniform(-25, 25),
                    y=start_y + rng.uniform(-25, 25),
                    vx=math.cos(ang_w) * wife_v,
                    vy=-math.sin(ang_w) * wife_v,
                    radius=20.0,
                    attack=eff_atk * 0.45,
                    decel_reduction=decel_red * p.uzui_wife_duration_ratio,
                    super_speed_wall_boost=False,
                    aoe_ticks_per_sec=main_aoe_ticks * 0.88,
                    aoe_radius=main_aoe_radius * 0.92,
                    aoe_damage=main_aoe_dmg * 0.65,
                    triggers_ally_friendship=False,
                )
            )
            next_actor_id += 1

    if ss_type == "great_command":
        ally_spd_mult = float(ss.get("ally_speed_mult", 1.8))
        for i in range(1, 4):
            ally = cfg.party[i]
            ax, ay = ally_coords[i - 1]
            av = ally["base_speed"] * ally["dash_mult"] * ally_spd_mult * p.speed_to_px_per_sec
            a_ang = angle_rad + math.radians(rng.uniform(-18, 18))
            actors.append(
                MovingActor(
                    actor_id=next_actor_id,
                    role="command_ally",
                    hit_type=ally["hit_type"],
                    x=ax,
                    y=ay,
                    vx=math.cos(a_ang) * av,
                    vy=-math.sin(a_ang) * av,
                    radius=22.0,
                    attack=ally["base_attack"] * 1.5,
                    decel_reduction=0.0,
                    super_speed_wall_boost=bool(ally.get("super_speed_wall_boost", False)),
                )
            )
            next_actor_id += 1

    # EX-02: 味方友情発動回数（1ターン1回制限、友情×2のみ2回）
    ally_fs_remaining = [2 if cfg.party[i].get("friendship_x2", False) else 1 for i in range(1, 4)]
    p1_self_fs_triggered = False

    # EX-05: ビジョンベースは1ターン1回限り（本体のみ発動、分身SSの分身は不可）
    vision_base_triggered_this_turn = False
    vision_base_launch_count = 0

    hits_direct = 0
    hits_ss_aoe = 0
    hits_vision = 0
    hits_friendship = 0
    hits_post_burst = 0
    frame_cap_clipped = 0
    early_kill_truncated = False

    fps_scale = p.fps / 60.0
    max_frames = int(p.timeout_sec * p.fps)
    dt = 1.0 / p.fps
    last_active_frame = 0
    turn_end_reason = "speed_stopped"

    for frame in range(max_frames):
        alive_hbs = [hb for hb in hitboxes if hb.alive]
        if not alive_hbs:
            early_kill_truncated = True
            turn_end_reason = "enemy_wiped"
            break

        active_actors = [a for a in actors if a.active]
        if not active_actors:
            turn_end_reason = "speed_stopped"
            break

        last_active_frame = frame
        frame_hits = 0

        for actor in list(active_actors):
            actor.age_frames += 1
            if actor.age_frames > actor.max_lifetime_frames:
                actor.active = False
                continue

            actor.x += actor.vx * dt
            actor.y += actor.vy * dt

            wall_hit = False
            if actor.x < actor.radius:
                actor.x = actor.radius
                actor.vx = abs(actor.vx)
                wall_hit = True
            elif actor.x > w - actor.radius:
                actor.x = w - actor.radius
                actor.vx = -abs(actor.vx)
                wall_hit = True
            if actor.y < actor.radius:
                actor.y = actor.radius
                actor.vy = abs(actor.vy)
                wall_hit = True
            elif actor.y > h - actor.radius:
                actor.y = h - actor.radius
                actor.vy = -abs(actor.vy)
                wall_hit = True

            if wall_hit:
                if actor.role == "vision_clone":
                    actor.active = False
                    continue

                # 2025ネオ改「ネオリフレクションリング」: 壁反射ごとに高速リング射出（システム上限付き）
                if actor.active_neo_rings_remaining:
                    new_rem = []
                    ring_dmg = float(friendships_db["neo_reflection_ring"]["base_damage_per_hit"])
                    alive_now = [hb for hb in hitboxes if hb.alive]
                    for rem in actor.active_neo_rings_remaining:
                        if rem > 0 and alive_now:
                            # 1リングがステージ横断反射して平均 35%〜65% の密集判定を貫通
                            sweep_n = max(1, int(round(len(alive_now) * (0.35 + 0.35 * q["enemy_overlap_cluster"]))))
                            for k in range(sweep_n):
                                ok_hit, clipped = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                if not ok_hit:
                                    frame_cap_clipped += 1
                                    continue
                                hb = alive_now[(k + frame) % len(alive_now)]
                                if _apply_hit_damage(hb, ring_dmg, q, rev_dmg_mult):
                                    hits_friendship += 1
                                    frame_hits += 1
                            if rem - 1 > 0:
                                new_rem.append(rem - 1)
                    actor.active_neo_rings_remaining = new_rem

                if actor.super_speed_wall_boost and not actor.wall_boost_used:
                    actor.vx *= 1.35
                    actor.vy *= 1.35
                    actor.wall_boost_used = True
                elif q.get("has_accel_wall") or q.get("is_space_stage"):
                    boost = float(q.get("accel_wall_boost", 1.30))
                    spd = math.hypot(actor.vx, actor.vy)
                    max_spd = init_v * 2.6
                    scale = min(boost, max_spd / max(1.0, spd))
                    actor.vx *= scale
                    actor.vy *= scale
                else:
                    actor.vx *= p.wall_bounce_decel
                    actor.vy *= p.wall_bounce_decel

            # 2) 敵部位別判定との直接衝突
            cooldown = max(1, int(round((3 if actor.hit_type == "pierce" else 2) * fps_scale)))
            for hb in hitboxes:
                if not hb.alive:
                    continue
                dx = actor.x - hb.x
                dy = actor.y - hb.y
                dist_sq = dx * dx + dy * dy
                min_r = actor.radius + hb.radius
                if dist_sq <= min_r * min_r:
                    last_f = hb.last_hit_frame_by_actor.get(actor.actor_id, -99)
                    if frame - last_f >= cooldown:
                        ok_hit, clipped = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                        if ok_hit:
                            if _apply_hit_damage(hb, actor.attack, q, rev_dmg_mult):
                                frame_hits += 1
                                if actor.role == "vision_clone":
                                    hits_vision += 1
                                else:
                                    hits_direct += 1
                                hb.last_hit_frame_by_actor[actor.actor_id] = frame

                                if actor.bound_diffusion_bullets > 0:
                                    alive_now = [h2 for h2 in hitboxes if h2.alive]
                                    if alive_now:
                                        for k in range(actor.bound_diffusion_bullets):
                                            ok_b, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                            if not ok_b:
                                                frame_cap_clipped += 1
                                                break
                                            target = alive_now[k % len(alive_now)]
                                            if _apply_hit_damage(target, actor.attack * 0.25, q, rev_dmg_mult):
                                                hits_ss_aoe += 1
                                                frame_hits += 1
                        else:
                            frame_cap_clipped += 1

                        if actor.role != "vision_clone":
                            if actor.hit_type == "bounce":
                                dist = max(1e-3, math.sqrt(dist_sq))
                                nx, ny = dx / dist, dy / dist
                                dot = actor.vx * nx + actor.vy * ny
                                if dot < 0:
                                    actor.vx = (actor.vx - 2.0 * dot * nx) * p.enemy_bounce_decel
                                    actor.vy = (actor.vy - 2.0 * dot * ny) * p.enemy_bounce_decel
                            else:
                                actor.vx *= p.enemy_pierce_decel
                                actor.vy *= p.enemy_pierce_decel

            # 3) 宇髄天元SS: 日輪刀斬撃＆周囲爆発（高速バッチ判定：数学的等価）
            if actor.aoe_ticks_per_sec > 0:
                actor.aoe_tick_accum += actor.aoe_ticks_per_sec * dt
                n_ticks = int(actor.aoe_tick_accum)
                if n_ticks > 0:
                    actor.aoe_tick_accum -= n_ticks
                    ax, ay, ar = actor.x, actor.y, actor.aoe_radius
                    in_range = [
                        hb for hb in hitboxes
                        if hb.alive and (ax - hb.x) ** 2 + (ay - hb.y) ** 2 <= (ar + hb.radius) ** 2
                    ]
                    if in_range:
                        for _ in range(n_ticks):
                            for hb in in_range:
                                if not hb.alive:
                                    continue
                                ok_hit, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                if not ok_hit:
                                    frame_cap_clipped += 1
                                    continue
                                if _apply_hit_damage(hb, actor.aoe_damage, q, rev_dmg_mult):
                                    hits_ss_aoe += 1
                                    frame_hits += 1

            # 3b) メビウス「超強鋭角3方向追従型貫通弾」継続ヒット
            if actor.active_follow_pierce_timers:
                active_count = 0
                next_timers = []
                for t_rem in actor.active_follow_pierce_timers:
                    t_rem -= dt
                    if t_rem > 0:
                        active_count += 1
                        next_timers.append(t_rem)
                actor.active_follow_pierce_timers = next_timers
                if active_count > 0:
                    fp_dmg = float(friendships_db["sharp_3dir_follow_pierce"]["base_damage_per_hit"])
                    fp_rate = float(friendships_db["sharp_3dir_follow_pierce"]["ticks_per_sec_while_moving"]) * active_count
                    actor.follow_pierce_accum += fp_rate * dt
                    n_fp = int(actor.follow_pierce_accum)
                    if n_fp > 0:
                        actor.follow_pierce_accum -= n_fp
                        near_hbs = [
                            hb for hb in hitboxes
                            if hb.alive and (actor.x - hb.x) ** 2 + (actor.y - hb.y) ** 2 <= (165.0 + hb.radius) ** 2
                        ]
                        for _ in range(n_fp):
                            for hb in near_hbs[:3]:
                                ok_hit, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                if not ok_hit:
                                    frame_cap_clipped += 1
                                    continue
                                if _apply_hit_damage(hb, fp_dmg, q, rev_dmg_mult):
                                    hits_friendship += 1
                                    frame_hits += 1

            # 4) EX-05: ビジョンベース（1ターン1回限り・本体のみ発動・分身SSの分身は踏めない）
            if (
                q.get("has_vision_base")
                and (not vision_base_triggered_this_turn)
                and actor.role == "main"
            ):
                vb_life = max(1, int(round(120 * fps_scale)))
                for vb_idx, (vx_pos, vy_pos) in enumerate(vb_coords):
                    if (actor.x - vx_pos) ** 2 + (actor.y - vy_pos) ** 2 <= (actor.radius + 26.0) ** 2:
                        vision_base_triggered_this_turn = True
                        vision_base_launch_count += 1
                        pair_idx = vb_idx ^ 1
                        if pair_idx < len(vb_coords):
                            ox, oy = vb_coords[pair_idx]
                            # 仕様: 本体の素スピード依存・敵ヒット減速ほぼ0で直進
                            spd_v = (p1["base_speed"] + berry_info["speed_bonus_1p"]) * p.speed_to_px_per_sec * 1.15
                            ang_v = math.atan2(actor.vy, actor.vx)
                            actors.append(
                                MovingActor(
                                    actor_id=next_actor_id,
                                    role="vision_clone",
                                    hit_type="pierce",
                                    x=ox,
                                    y=oy,
                                    vx=math.cos(ang_v) * spd_v,
                                    vy=math.sin(ang_v) * spd_v,
                                    radius=24.0,
                                    attack=actor.attack * 0.85,
                                    decel_reduction=1.0,
                                    super_speed_wall_boost=False,
                                    max_lifetime_frames=vb_life,
                                )
                            )
                            next_actor_id += 1
                        break

            # 5) EX-02: 味方接触による友情コンボ起動（1ターン1回制限・分身SSの分身は再発動不可）
            if actor.role in ("main", "command_ally"):
                trigger_r = actor.radius + (105.0 if actor.triggers_ally_friendship else 30.0)
                for ally_idx in range(3):
                    if ally_fs_remaining[ally_idx] <= 0:
                        continue
                    ax, ay = ally_coords[ally_idx]
                    if (actor.x - ax) ** 2 + (actor.y - ay) ** 2 <= trigger_r * trigger_r:
                        ally_fs_remaining[ally_idx] -= 1
                        ally_unit = cfg.party[ally_idx + 1]
                        bit_mult = int(ally_unit.get("friendship_bit_mult", 1)) if cfg.pre_friendship_bit_active else 1

                        # ネオ改 事前SSアクセラレータ加速（接触時に加速付与）
                        if cfg.pre_neo_accelerator_active and ally_unit.get("pre_ss_accelerator_speed_add", 0.0) > 0:
                            spd_add_acc = float(ally_unit["pre_ss_accelerator_speed_add"])
                            for target_a in actors:
                                if not target_a.active:
                                    continue
                                if target_a.actor_id == actor.actor_id or target_a.role == "wife_clone":
                                    spd = math.hypot(target_a.vx, target_a.vy)
                                    add_f = spd_add_acc if target_a.actor_id == actor.actor_id else spd_add_acc * 0.65
                                    boost_v = init_v * add_f
                                    if spd > 1e-3:
                                        scale = (spd + boost_v) / spd
                                        target_a.vx *= scale
                                        target_a.vy *= scale

                        for slot_key in ("main_friendship", "sub_friendship"):
                            fs_key = ally_unit[slot_key]
                            if fs_key == "copy":
                                # EX-02: コピーは1Pのメイン友情のみ複製（copyable=Trueのみ）
                                copied_key = p1["main_friendship"]
                                if friendships_db[copied_key].get("copyable", True):
                                    f_hits, spd_add = _simulate_friendship_burst(
                                        copied_key, friendships_db, hitboxes, q, p, bit_mult, rev_dmg_mult, rng, actor_for_attach=actor
                                    )
                                    hits_friendship += f_hits
                                    if spd_add > 0:
                                        spd = math.hypot(actor.vx, actor.vy)
                                        if spd > 1e-3:
                                            scale = (spd + init_v * spd_add) / spd
                                            actor.vx *= scale
                                            actor.vy *= scale
                            else:
                                f_hits, spd_add = _simulate_friendship_burst(
                                    fs_key, friendships_db, hitboxes, q, p, bit_mult, rev_dmg_mult, rng, actor_for_attach=actor
                                )
                                hits_friendship += f_hits
                                if spd_add > 0:
                                    for target_a in actors:
                                        if not target_a.active:
                                            continue
                                        if target_a.actor_id == actor.actor_id or target_a.role == "wife_clone":
                                            spd = math.hypot(target_a.vx, target_a.vy)
                                            add_f = spd_add if target_a.actor_id == actor.actor_id else spd_add * 0.65
                                            boost_v = init_v * add_f
                                            if spd > 1e-3:
                                                scale = (spd + boost_v) / spd
                                                target_a.vx *= scale
                                                target_a.vy *= scale
                                if friendships_db[fs_key].get("triggers_ally_friendship") and not p1_self_fs_triggered:
                                    p1_self_fs_triggered = True
                                    p1_mult = 2 if p1.get("friendship_x2", False) else 1
                                    for p1_slot in ("main_friendship", "sub_friendship"):
                                        p1_h, _ = _simulate_friendship_burst(
                                            p1[p1_slot], friendships_db, hitboxes, q, p, p1_mult, rev_dmg_mult, rng, actor_for_attach=actor
                                        )
                                        hits_friendship += p1_h

            # 6) 毎フレーム減速
            if actor.role != "vision_clone":
                eff_gamma = 1.0 - (1.0 - p.base_frame_decel) * (1.0 - actor.decel_reduction)
                actor.vx *= eff_gamma
                actor.vy *= eff_gamma
                if math.hypot(actor.vx, actor.vy) < p.stop_speed_px_per_sec:
                    actor.active = False

    if (last_active_frame + 1) >= max_frames and not early_kill_truncated:
        turn_end_reason = "timeout_forced_stop"

    alive_after = [hb for hb in hitboxes if hb.alive]
    if alive_after and ss_type in ("clone_slash_explosion_run", "slash_explosion_run"):
        per_e = int(round(float(ss.get("post_stop_burst_hits_per_enemy", 6.0))))
        for hb in alive_after:
            for _ in range(per_e):
                if _apply_hit_damage(hb, main_aoe_dmg * 1.2, q, rev_dmg_mult):
                    hits_post_burst += 1

    total_raw = hits_direct + hits_ss_aoe + hits_vision + hits_friendship + hits_post_burst
    return {
        "valid": True,
        "total_hits": total_raw,
        "total_hits_capped": min(total_raw, p.display_cap),
        "reached_99999_cap": total_raw >= p.display_cap,
        "breakdown": {
            "direct": hits_direct,
            "ss_aoe_and_clones": hits_ss_aoe,
            "vision_base": hits_vision,
            "friendship": hits_friendship,
            "post_burst": hits_post_burst,
        },
        "active_seconds": round((last_active_frame + 1) * dt, 2),
        "turn_end_reason": turn_end_reason,
        "timed_out": turn_end_reason == "timeout_forced_stop",
        "early_kill_truncated": early_kill_truncated,
        "vision_base_launches": vision_base_launch_count,
        "alive_hitboxes_end": sum(1 for hb in hitboxes if hb.alive),
        "total_hitboxes_start": len(hitboxes),
        "parts_breakdown": q["parts"],
        "frame_cap_clipped": frame_cap_clipped,
        "berry_info": berry_info,
        "assist_info": assist_info,
        "reverse_spec_mode": cfg.reverse_spec_mode,
        "effective_speed_kmh": round(eff_speed_kmh, 2),
        "decel_reduction": decel_red,
    }
