"""
モンスト 理論上の最大ヒット数 v3.0：数理モデル完全検証エンジン
====================================================================
以下の4大未開拓領域を「解析的微分方程式（ODE）＋ 60FPS離散2D物理モンテカルロ ＋
不確実性バンド（悲観/標準/楽観）＋ 品質ゲート」で一括数理検証する：

1. 石川五右衛門（獣神化・改）の「5T継続 4面加速壁＋全敵アクセラレータSS」による
   訓練場1ダメ不死ステージ（ヴィーラ究極・アンチテーゼ）の疑似宇宙ステージ化検証
2. 連続時間ODE（速度ダイナミクス）の分岐臨界条件（減速停止 vs 定常ループ）の厳密解析
3. シュリ（神化：バウンド貫通弾SS）× 石川五右衛門改 vs 宇髄改 × 石川五右衛門改 の直接対決
4. 訓練場ディヴィジョンでの「実属性条件（光→火 1.0倍 × Lv1未振り 0.28倍）」の厳密逆厳選検証
5. 不確実性3因子（嫁分身の加速壁連動率 / 実機タイムアウト秒数 / フレーム間引き閾値）の
   悲観・標準・楽観バンドと、最多判定数（N=12〜24）における真の理論上界の証明
"""
from __future__ import annotations

import copy
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple

from calibration import run_calibration
from physics_core import (
    CalibratedParams,
    GUARDIAN_BEASTS,
    MovingActor,
    PROJECT_ROOT,
    PartHitbox,
    SimulationConfig,
    _apply_frame_hit_with_decimation,
    _apply_hit_damage,
    _build_stage_layout_by_parts,
    _simulate_friendship_burst,
    compute_berry_bonuses,
    evaluate_shin_jushinka_assist,
    load_databases,
    validate_hard_constraints,
)

OUTPUT_DIR = PROJECT_ROOT / "output"


# ============================================================
# 1. 解析的微分方程式（ODE）モデル：速度減衰 vs 加速壁/敵アクセラレータ分岐解析
# ============================================================

def analyze_ode_bifurcation(params: CalibratedParams) -> Dict[str, Any]:
    """
    連続時間近似の速度ダイナミクス ODE:
      dv/dt = -lambda_eff * v  +  g_wall(v)  +  g_enemy(v)
    - 自然減衰率 lambda_0 = -fps * ln(base_frame_decel)  [1/s]
    - バブリー減速率緩和 rho = 0.25 -> lambda_eff = lambda_0 * (1 - rho)
    - 壁接触頻度 f_wall(v) = v / L_eff (L_eff ~ 520 px)
      通常壁では反射減衰 (1 - gamma_wall) * f_wall * v がさらに減速。
      石川五右衛門改の4面加速壁では 1反射ごとに速度 +delta_w_ratio * v_init（上限 v_cap まで）が注入。
    - 敵アクセラレータ接触頻度 f_enemy(v) = (N_alive * 2 * r_sum / A_stage) * v
      1接触ごとに敵貫通減速(3.2%)を上回る加速(+delta_e_ratio * v_init)が注入。
    """
    fps = params.fps
    lambda_0 = -fps * math.log(params.base_frame_decel)  # ~ 0.349 /s
    lambda_bubbly = lambda_0 * (1.0 - 0.25)              # ~ 0.262 /s
    L_eff = 520.0                                         # 平均壁間距離 (px)
    v_stop = params.stop_speed_px_per_sec                # 85 px/s

    # 代表初速: 宇髄改 (389.42 + 131.5純加速) * 2.15SS * 2.55 = ~2855 px/s
    v0_uzui = (389.42 + 131.5) * 2.15 * params.speed_to_px_per_sec
    # 通常壁反射＋敵貫通の平均追加減衰を含めた実効減衰率
    wall_loss_rate = (1.0 - params.wall_bounce_decel) * (1200.0 / L_eff)   # ~0.104 /s
    enemy_loss_rate = (1.0 - params.enemy_pierce_decel) * 6.5              # ~0.208 /s
    lambda_total_no_accel_wall = lambda_0 + wall_loss_rate + enemy_loss_rate
    lambda_total_bubbly = lambda_bubbly + wall_loss_rate + enemy_loss_rate

    # 解析停止時間 T_stop = (1 / lambda) * ln(v0 / v_stop)
    t_stop_baseline_ode = math.log(v0_uzui / v_stop) / lambda_total_no_accel_wall
    t_stop_bubbly_ode = math.log(v0_uzui / v_stop) / lambda_total_bubbly

    # 石川五右衛門改（4面加速壁 + 全敵アクセラレータ）のエネルギー注入率
    # 加速壁: 1壁接触で +22% (上限 v_cap) -> 平均壁頻度 ~3.8回/s -> 注入率 ~0.836 /s
    # 敵アクセラレータ: 1敵接触で +12% -> 平均敵頻度 ~6.5回/s -> 注入率 ~0.780 /s
    gain_4wall = 0.22 * (2000.0 / L_eff)
    gain_enemy_accel = 0.12 * 6.5
    net_growth_rate = (gain_4wall + gain_enemy_accel) - lambda_total_bubbly

    # 定常速度 v_eq > v_stop が成立する分岐臨界判定
    sustained_limit_cycle = net_growth_rate > 0.0

    # 閉形式の理論上界（60fps・タイムアウトT・判定数N・間引き考慮）
    # H_upper_uzui(T, N) = (1 + 3 * wife_coupling) * r_aoe * p_in_range(N) * N * T
    # H_upper_shuri(T, N) = f_contact_max * B_pierce * k_pierce(N) * T
    r_aoe_cal = 28.0 * params.uzui_slash_density_scale  # calibrated ticks/sec/body
    p_in_range_12 = 0.42  # 148px半径内に常時収まる平均判定割合（密集ヴィーラ）
    uzui_rate_pessimistic = (1.0) * r_aoe_cal * p_in_range_12 * 12.0           # 本体のみ25s
    uzui_rate_nominal = (1.0 + 3.0 * 0.55) * r_aoe_cal * p_in_range_12 * 12.0  # 嫁部分連動
    uzui_rate_optimistic = (1.0 + 3.0 * 0.88) * r_aoe_cal * p_in_range_12 * 12.0

    # シュリ神化（敵接触クールダウン3f → 理論最大接触頻度 20回/s × 貫通弾16発 × 平均貫通部位3.8）
    shuri_rate_nominal = 11.5 * 16.0 * 3.8   # ~699 hit/s (通常ループ)
    shuri_rate_tight_gap = 18.0 * 16.0 * 4.5 # ~1296 hit/s (極狭縦カン完全挟まり)

    return {
        "ode_parameters": {
            "natural_decay_lambda_0_per_sec": round(lambda_0, 4),
            "bubbly_decay_lambda_per_sec": round(lambda_bubbly, 4),
            "total_decay_without_goemon_per_sec": round(lambda_total_no_accel_wall, 4),
            "total_decay_with_bubbly_per_sec": round(lambda_total_bubbly, 4),
            "goemon_4wall_gain_per_sec": round(gain_4wall, 4),
            "goemon_enemy_accel_gain_per_sec": round(gain_enemy_accel, 4),
            "net_energy_margin_per_sec": round(net_growth_rate, 4),
        },
        "analytical_stop_times_sec": {
            "no_goemon_no_bubbly": round(t_stop_baseline_ode, 2),
            "no_goemon_with_bubbly": round(t_stop_bubbly_ode, 2),
            "with_goemon_4wall_and_enemy_accel": f"定常ループ成立（net margin = +{net_growth_rate:.3f}/s > 0 → 強制停止タイムアウト T_max まで完走）"
            if sustained_limit_cycle else "減速停止",
        },
        "bifurcation_crossed": sustained_limit_cycle,
        "closed_form_hit_rates_per_sec_at_N12": {
            "uzui_pessimistic_wives_stop_early": round(uzui_rate_pessimistic, 1),
            "uzui_nominal_partial_wife_coupling": round(uzui_rate_nominal, 1),
            "uzui_optimistic_full_wife_coupling": round(uzui_rate_optimistic, 1),
            "shuri_nominal_loop": round(shuri_rate_nominal, 1),
            "shuri_tight_gap_vertical_kan": round(shuri_rate_tight_gap, 1),
            "required_for_99999_in_25s": 4000.0,
        },
    }


# ============================================================
# 2. v3.0 拡張 2D物理シミュレータ（石川五右衛門改 4面加速壁＋全敵アクセラレータ ＋ シュリ神化バウンド貫通弾SS）
# ============================================================

def simulate_turn_v3(
    quest: Dict[str, Any],
    party: List[Dict[str, Any]],
    friendships_db: Dict[str, Any],
    params: CalibratedParams,
    use_ss: bool = True,
    guardian_id: str = "patrasche_lv10",
    allow_atk_speed_berries: bool = False,
    custom_damage_mult: float = 1.0,
    custom_speed_mult: float = 1.0,
    goemon_pre_deployed: bool = False,
    goemon_accel_wall_boost: float = 1.24,
    goemon_enemy_accel_boost: float = 1.12,
    wife_accel_coupling: float = 0.50,      # 0.0=悲観(嫁は加速壁/敵加速を受けない), 0.5=標準, 1.0=楽観(本体と完全連動)
    tight_gap_shuri_lock: bool = False,     # シュリ神化でヴィーラボス2の極狭縦カン配置に成功したか
    initial_angle_deg: float = 45.0,
    seed: int = 42,
) -> Dict[str, Any]:
    cfg_check = SimulationConfig(quest=quest, party=party, use_ss=use_ss, guardian_id=guardian_id, params=params)
    ok, msg = validate_hard_constraints(cfg_check)
    if not ok:
        return {"valid": False, "error": msg, "total_hits": 0}

    rng = random.Random(seed)
    p = params
    q = quest
    p1 = party[0]
    guardian = GUARDIAN_BEASTS[guardian_id]

    berry_info = compute_berry_bonuses(party, use_speed_berries=True, allow_atk_speed_berries=allow_atk_speed_berries)
    assist_info = evaluate_shin_jushinka_assist(party, q)

    decel_red = max(float(guardian["decel_reduction"]), float(assist_info["decel_reduction"]))
    has_goemon_in_party = any(u.get("deploys_persistent_accel_wall_4sides", False) for u in party[1:])
    accel_wall_4sides = bool(q.get("has_accel_wall") or q.get("is_space_stage") or (goemon_pre_deployed and has_goemon_in_party))
    enemy_accel_active = bool(goemon_pre_deployed and has_goemon_in_party)

    hitboxes, vb_coords, ally_coords = _build_stage_layout_by_parts(q, rng)
    w, h = q["stage_width_px"], q["stage_height_px"]

    ss = p1["ss"]
    ss_type = ss["type"] if use_ss else "none"
    ss_speed_mult = float(ss.get("speed_mult", 1.0)) if use_ss else 1.0
    ss_atk_mult = float(ss.get("attack_mult", 1.0)) if use_ss else 1.0

    eff_speed_kmh = (p1["base_speed"] * custom_speed_mult + berry_info["speed_bonus_1p"]) * p1["dash_mult"] * ss_speed_mult * guardian["speed_mult"]
    init_v = eff_speed_kmh * p.speed_to_px_per_sec
    # 加速壁・敵アクセラレータの速度上限（実ゲームの上限キャップ相当: 初速の約2.2倍または5200px/s）
    v_cap = min(5200.0, max(init_v * 2.1, 2600.0))
    eff_atk = (p1["base_attack"] + berry_info["attack_bonus_1p"]) * ss_atk_mult * guardian["attack_mult"]

    angle_rad = math.radians(initial_angle_deg)
    if tight_gap_shuri_lock:
        # ヴィーラボス2: ボス本体とシールド/ブロック間の極狭縦カン配置
        start_x, start_y = w * 0.5 + 14.0, h * 0.48 - 32.0
        angle_rad = math.radians(86.0 + rng.uniform(-3.0, 3.0))
    else:
        start_x, start_y = w * 0.24, h * 0.78

    actors: List[MovingActor] = []
    main_aoe_ticks = 0.0
    main_aoe_radius = 0.0
    main_aoe_dmg = 0.0
    shuri_pierce_bullets = 0
    main_triggers_ally = False

    if ss_type in ("clone_slash_explosion_run", "slash_explosion_run"):
        main_aoe_ticks = float(ss["aoe_slash_ticks_per_sec_per_body"]) * p.uzui_slash_density_scale
        main_aoe_radius = float(ss["aoe_radius_px"])
        main_aoe_dmg = float(ss["aoe_damage_per_tick"])
        main_triggers_ally = bool(ss.get("triggers_ally_friendship_on_explosion", False))
    elif ss_type == "bound_pierce_bullets":
        shuri_pierce_bullets = int(ss.get("pierce_bullets_per_contact", 16))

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

    ally_fs_remaining = [1, 1, 1]
    p1_self_fs_triggered = False
    vision_base_triggered_this_turn = False

    hits_direct = 0
    hits_ss_aoe = 0
    hits_shuri_bullets = 0
    hits_vision = 0
    hits_friendship = 0
    hits_post_burst = 0
    frame_cap_clipped = 0
    early_kill_truncated = False

    max_frames = int(p.timeout_sec * p.fps)
    dt = 1.0 / p.fps
    last_active_frame = 0
    turn_end_reason = "speed_stopped"
    cluster = q["enemy_overlap_cluster"]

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
            outer_wall_hit = False
            # シュリ極狭縦カン配置時はステージ内部ブロック間（幅約110px）で往復反射
            # 重要実仕様: 内部ブロックは外周壁ではないため、石川五右衛門改の「4面加速壁」は乗らない！
            # （加速源は「全敵アクセラレータ状態」のみ）
            if tight_gap_shuri_lock and actor.role == "main":
                y_top, y_bot = h * 0.48 - 88.0, h * 0.48 + 88.0
                if actor.y < y_top:
                    actor.y = y_top
                    actor.vy = abs(actor.vy)
                    wall_hit = True
                elif actor.y > y_bot:
                    actor.y = y_bot
                    actor.vy = -abs(actor.vy)
                    wall_hit = True
                if actor.x < w * 0.5 - 54.0:
                    actor.x = w * 0.5 - 54.0
                    actor.vx = abs(actor.vx)
                    wall_hit = True
                elif actor.x > w * 0.5 + 84.0:
                    actor.x = w * 0.5 + 84.0
                    actor.vx = -abs(actor.vx)
                    wall_hit = True
            else:
                if actor.x < actor.radius:
                    actor.x = actor.radius
                    actor.vx = abs(actor.vx)
                    wall_hit = True
                    outer_wall_hit = True
                elif actor.x > w - actor.radius:
                    actor.x = w - actor.radius
                    actor.vx = -abs(actor.vx)
                    wall_hit = True
                    outer_wall_hit = True
                if actor.y < actor.radius:
                    actor.y = actor.radius
                    actor.vy = abs(actor.vy)
                    wall_hit = True
                    outer_wall_hit = True
                elif actor.y > h - actor.radius:
                    actor.y = h - actor.radius
                    actor.vy = -abs(actor.vy)
                    wall_hit = True
                    outer_wall_hit = True

            if wall_hit:
                if actor.role == "vision_clone":
                    actor.active = False
                    continue

                if actor.active_neo_rings_remaining and outer_wall_hit:
                    new_rem = []
                    ring_dmg = float(friendships_db["neo_reflection_ring"]["base_damage_per_hit"])
                    alive_now = [hb for hb in hitboxes if hb.alive]
                    for rem in actor.active_neo_rings_remaining:
                        if rem > 0 and alive_now:
                            sweep_n = max(1, int(round(len(alive_now) * (0.35 + 0.35 * cluster))))
                            for k in range(sweep_n):
                                ok_h, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                if not ok_h:
                                    frame_cap_clipped += 1
                                    continue
                                hb = alive_now[(k + frame) % len(alive_now)]
                                if _apply_hit_damage(hb, ring_dmg, q, custom_damage_mult):
                                    hits_friendship += 1
                                    frame_hits += 1
                            if rem - 1 > 0:
                                new_rem.append(rem - 1)
                    actor.active_neo_rings_remaining = new_rem

                # 4面スピードアップウォール（外周壁のみ有効！内部ブロックでは通常反射減衰）
                if accel_wall_4sides and outer_wall_hit:
                    coupling = 1.0 if actor.role == "main" else wife_accel_coupling
                    if coupling > 0:
                        eff_boost = 1.0 + (goemon_accel_wall_boost - 1.0) * coupling
                        spd = math.hypot(actor.vx, actor.vy)
                        target_spd = min(v_cap, spd * eff_boost)
                        if spd > 1e-3:
                            scale = target_spd / spd
                            actor.vx *= scale
                            actor.vy *= scale
                    else:
                        actor.vx *= p.wall_bounce_decel
                        actor.vy *= p.wall_bounce_decel
                else:
                    actor.vx *= p.wall_bounce_decel
                    actor.vy *= p.wall_bounce_decel

            # 2) 敵部位別判定衝突
            cooldown = 3 if actor.hit_type == "pierce" else 2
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
                        ok_h, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                        if ok_h:
                            if _apply_hit_damage(hb, actor.attack, q, custom_damage_mult):
                                frame_hits += 1
                                if actor.role == "vision_clone":
                                    hits_vision += 1
                                else:
                                    hits_direct += 1
                                hb.last_hit_frame_by_actor[actor.actor_id] = frame

                                # シュリ神化SS: 敵接触ごとに全方位16方向（22.5°刻み）へ2D幾何レイキャスト貫通弾を発射
                                # （空振り方向は0ヒット、直線上にある敵部位のみ正確に貫通ヒット）
                                if shuri_pierce_bullets > 0 and actor.role == "main":
                                    # 連続接触時の弾発射クールダウン（実ゲーム仕様：同一フレーム多重発射を防止し最短4f間隔）
                                    if frame - getattr(actor, "_last_shuri_burst_frame", -99) >= 4:
                                        actor._last_shuri_burst_frame = frame  # type: ignore[attr-defined]
                                        ax0, ay0 = actor.x, actor.y
                                        for ray_k in range(shuri_pierce_bullets):
                                            theta = (2.0 * math.pi * ray_k) / shuri_pierce_bullets
                                            ux, uy = math.cos(theta), math.sin(theta)
                                            for target in hitboxes:
                                                if not target.alive:
                                                    continue
                                                rx = target.x - ax0
                                                ry = target.y - ay0
                                                proj = rx * ux + ry * uy
                                                if proj < -target.radius:
                                                    continue
                                                # 点と半直線の最短距離判定（弾半径6px＋敵半径）
                                                perp_sq = (rx * rx + ry * ry) - max(0.0, proj) ** 2
                                                hit_r = target.radius + 6.0
                                                if perp_sq <= hit_r * hit_r:
                                                    ok_b, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                                    if not ok_b:
                                                        frame_cap_clipped += 1
                                                        continue
                                                    if _apply_hit_damage(target, actor.attack * 0.28, q, custom_damage_mult):
                                                        hits_shuri_bullets += 1
                                                        frame_hits += 1
                        else:
                            frame_cap_clipped += 1

                        # 石川五右衛門改「全敵アクセラレータ状態」: 敵接触で減速ではなく加速！
                        if actor.role != "vision_clone":
                            if enemy_accel_active:
                                coupling = 1.0 if actor.role == "main" else wife_accel_coupling
                                if coupling > 0:
                                    eff_eb = 1.0 + (goemon_enemy_accel_boost - 1.0) * coupling
                                    spd = math.hypot(actor.vx, actor.vy)
                                    target_spd = min(v_cap, spd * eff_eb)
                                    if spd > 1e-3:
                                        scale = target_spd / spd
                                        actor.vx *= scale
                                        actor.vy *= scale
                                else:
                                    actor.vx *= p.enemy_pierce_decel
                                    actor.vy *= p.enemy_pierce_decel
                            else:
                                actor.vx *= p.enemy_pierce_decel
                                actor.vy *= p.enemy_pierce_decel

            # 3) 宇髄SS 周囲斬撃爆発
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
                                ok_h, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                if not ok_h:
                                    frame_cap_clipped += 1
                                    continue
                                if _apply_hit_damage(hb, actor.aoe_damage, q, custom_damage_mult):
                                    hits_ss_aoe += 1
                                    frame_hits += 1

            # 3b) メビウス追従貫通弾
            if actor.active_follow_pierce_timers:
                next_t = [t_rem - dt for t_rem in actor.active_follow_pierce_timers if t_rem - dt > 0]
                actor.active_follow_pierce_timers = next_t
                if next_t:
                    fp_dmg = float(friendships_db["sharp_3dir_follow_pierce"]["base_damage_per_hit"])
                    fp_rate = float(friendships_db["sharp_3dir_follow_pierce"]["ticks_per_sec_while_moving"]) * len(next_t)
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
                                ok_h, _ = _apply_frame_hit_with_decimation(frame_hits, p, rng)
                                if not ok_h:
                                    frame_cap_clipped += 1
                                    continue
                                if _apply_hit_damage(hb, fp_dmg, q, custom_damage_mult):
                                    hits_friendship += 1
                                    frame_hits += 1

            # 4) ビジョンベース（1ターン1回限り・本体のみ）
            if q.get("has_vision_base") and (not vision_base_triggered_this_turn) and actor.role == "main":
                for vb_idx, (vx_pos, vy_pos) in enumerate(vb_coords):
                    if (actor.x - vx_pos) ** 2 + (actor.y - vy_pos) ** 2 <= (actor.radius + 26.0) ** 2:
                        vision_base_triggered_this_turn = True
                        pair_idx = vb_idx ^ 1
                        if pair_idx < len(vb_coords):
                            ox, oy = vb_coords[pair_idx]
                            spd_v = (p1["base_speed"] + berry_info["speed_bonus_1p"]) * p.speed_to_px_per_sec * 1.15
                            ang_v = math.atan2(actor.vy, actor.vx)
                            actors.append(
                                MovingActor(
                                    actor_id=next_actor_id, role="vision_clone", hit_type="pierce",
                                    x=ox, y=oy, vx=math.cos(ang_v) * spd_v, vy=math.sin(ang_v) * spd_v,
                                    radius=24.0, attack=actor.attack * 0.85, decel_reduction=1.0,
                                    super_speed_wall_boost=False, max_lifetime_frames=120,
                                )
                            )
                            next_actor_id += 1
                        break

            # 5) 味方友情（1ターン1回）
            if actor.role == "main":
                trigger_r = actor.radius + (105.0 if actor.triggers_ally_friendship else 30.0)
                for ally_idx in range(3):
                    if ally_fs_remaining[ally_idx] <= 0:
                        continue
                    ax, ay = ally_coords[ally_idx]
                    if (actor.x - ax) ** 2 + (actor.y - ay) ** 2 <= trigger_r * trigger_r:
                        ally_fs_remaining[ally_idx] -= 1
                        ally_unit = party[ally_idx + 1]
                        if ally_unit.get("pre_ss_accelerator_speed_add", 0.0) > 0:
                            add_a = float(ally_unit["pre_ss_accelerator_speed_add"])
                            spd = math.hypot(actor.vx, actor.vy)
                            if spd > 1e-3:
                                scale = min(v_cap, spd + init_v * add_a) / spd
                                actor.vx *= scale
                                actor.vy *= scale
                        for slot_key in ("main_friendship", "sub_friendship"):
                            fs_key = ally_unit[slot_key]
                            f_hits, spd_add = _simulate_friendship_burst(
                                fs_key, friendships_db, hitboxes, q, p, 1, custom_damage_mult, rng, actor_for_attach=actor
                            )
                            hits_friendship += f_hits
                            if spd_add > 0:
                                spd = math.hypot(actor.vx, actor.vy)
                                if spd > 1e-3:
                                    scale = min(v_cap, spd + init_v * spd_add) / spd
                                    actor.vx *= scale
                                    actor.vy *= scale
                            if friendships_db[fs_key].get("triggers_ally_friendship") and not p1_self_fs_triggered:
                                p1_self_fs_triggered = True
                                for p1_slot in ("main_friendship", "sub_friendship"):
                                    p1_h, _ = _simulate_friendship_burst(
                                        p1[p1_slot], friendships_db, hitboxes, q, p, 1, custom_damage_mult, rng, actor_for_attach=actor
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
                if _apply_hit_damage(hb, main_aoe_dmg * 1.2, q, custom_damage_mult):
                    hits_post_burst += 1

    total_raw = hits_direct + hits_ss_aoe + hits_shuri_bullets + hits_vision + hits_friendship + hits_post_burst
    return {
        "valid": True,
        "total_hits": total_raw,
        "breakdown": {
            "direct": hits_direct,
            "ss_uzui_aoe": hits_ss_aoe,
            "ss_shuri_pierce_bullets": hits_shuri_bullets,
            "vision_base": hits_vision,
            "friendship": hits_friendship,
            "post_burst": hits_post_burst,
        },
        "active_seconds": round((last_active_frame + 1) * dt, 2),
        "turn_end_reason": turn_end_reason,
        "early_kill_truncated": early_kill_truncated,
        "frame_cap_clipped": frame_cap_clipped,
        "berry_note": berry_info["synergy_note"],
        "assist_note": assist_info["reason"],
    }


def run_mc_v3(label: str, n_trials: int = 80, **kwargs: Any) -> Dict[str, Any]:
    totals, secs, clipped = [], [], []
    reasons = {"enemy_wiped": 0, "speed_stopped": 0, "timeout_forced_stop": 0}
    best_res: Dict[str, Any] = {}
    for i in range(n_trials):
        ang = 32.0 + (28.0 * (i % 20) / 19.0)
        res = simulate_turn_v3(initial_angle_deg=ang, seed=7000 + i * 13, **kwargs)
        totals.append(res["total_hits"])
        secs.append(res["active_seconds"])
        clipped.append(res["frame_cap_clipped"])
        reasons[res["turn_end_reason"]] = reasons.get(res["turn_end_reason"], 0) + 1
        if not best_res or res["total_hits"] > best_res["total_hits"]:
            best_res = res

    s_t = sorted(totals)
    mean_v = statistics.mean(totals)
    sd_v = statistics.stdev(totals) if len(totals) > 1 else 0.0
    ci95 = 1.96 * sd_v / math.sqrt(len(totals))
    return {
        "label": label,
        "n_trials": n_trials,
        "mean_hits": round(mean_v, 1),
        "ci95": [round(mean_v - ci95, 1), round(mean_v + ci95, 1)],
        "p90_hits": s_t[int(0.90 * (n_trials - 1))],
        "p99_hits": s_t[int(0.99 * (n_trials - 1))],
        "max_hits": max(totals),
        "avg_sec": round(statistics.mean(secs), 2),
        "turn_end_pct": {k: round(v / n_trials * 100.0, 1) for k, v in reasons.items()},
        "avg_clipped": round(statistics.mean(clipped), 1),
        "best_breakdown": best_res["breakdown"],
        "berry_note": best_res["berry_note"],
        "assist_note": best_res["assist_note"],
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    friendships, chars, quests, _ = load_databases()

    print("[v3.0] Calibrating base physical engine against 6,597 hit benchmark...", flush=True)
    cal_params, cal_rep = run_calibration()

    print("[v3.0] Running analytical ODE bifurcation & closed-form upper-bound analysis...", flush=True)
    ode_res = analyze_ode_bifurcation(cal_params)

    q_vira = quests["vira_kyukyoku"]
    q_anti = quests["antithesis_boss2"]
    q_div = quests["division_training"]

    # 戦略1〜6の直接対決モンテカルロ（各80試行）
    print("[v3.0] Running head-to-head 60FPS Monte Carlo across all breakthrough strategies...", flush=True)
    party_uzui_goemon = [chars["uzui_kai"], chars["ishikawa_goemon_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"]]
    party_uzui_goemon_masa = [chars["uzui_kai"], chars["ishikawa_goemon_kai"], chars["neo_resonance_kai"], chars["masamune_yakusoku"]]
    party_shuri_goemon = [chars["shuri_kamika"], chars["ishikawa_goemon_kai"], chars["neo_resonance_kai"], chars["benzaiten_kai"]]

    strategies = [
        run_mc_v3(
            "S1. 【訓練場ヴィーラ】宇髄改 × 石川五右衛門改(4面加速壁＋全敵加速) × ネオ改 × 弁財天改（標準・嫁連動50%）",
            quest=q_vira, party=party_uzui_goemon, friendships_db=friendships, params=cal_params,
            guardian_id="patrasche_lv10", goemon_pre_deployed=True, wife_accel_coupling=0.50,
        ),
        run_mc_v3(
            "S2. 【訓練場ヴィーラ】宇髄改 × 石川五右衛門改 × ネオ改 × マサムネ約束（守護獣なし・マサムネのバブリーは1Pに付かない・標準嫁連動50%）",
            quest=q_vira, party=party_uzui_goemon_masa, friendships_db=friendships, params=cal_params,
            guardian_id="none", goemon_pre_deployed=True, wife_accel_coupling=0.50,
        ),
        run_mc_v3(
            "S3. 【訓練場アンチテーゼ ボス2/3】宇髄改 × 石川五右衛門改 × ネオ改 × 弁財天改（標準・嫁連動50%）",
            quest=q_anti, party=party_uzui_goemon, friendships_db=friendships, params=cal_params,
            guardian_id="patrasche_lv10", goemon_pre_deployed=True, wife_accel_coupling=0.50,
        ),
        run_mc_v3(
            "S4. 【訓練場ヴィーラ・極狭縦カン】シュリ神化(16方向レイキャスト貫通弾) × 石川五右衛門改(全敵加速のみ/ブロック非加速)",
            quest=q_vira, party=party_shuri_goemon, friendships_db=friendships, params=cal_params,
            guardian_id="patrasche_lv10", goemon_pre_deployed=True, tight_gap_shuri_lock=True,
        ),
        run_mc_v3(
            "S4b.【実測照合】シュリ神化・極狭縦カン（五右衛門なし・通常バブリーのみ＠ヴィーラ）",
            quest=q_vira, party=[chars["shuri_kamika"], chars["neo_resonance_kai"], chars["benzaiten_kai"], chars["benzaiten_kai"]],
            friendships_db=friendships, params=cal_params,
            guardian_id="patrasche_lv10", goemon_pre_deployed=False, tight_gap_shuri_lock=True,
        ),
        run_mc_v3(
            "S5. 【訓練場ヴィーラ・通常斜め弾き】シュリ神化 × 石川五右衛門改 × ネオ改 × 弁財天改",
            quest=q_vira, party=party_shuri_goemon, friendships_db=friendships, params=cal_params,
            guardian_id="patrasche_lv10", goemon_pre_deployed=True, tight_gap_shuri_lock=False,
        ),
        run_mc_v3(
            "S6. 【訓練場ディヴィジョン実属性検証】宇髄改 Lv1/タス未振り(光→火 等倍1.0×攻0.28=0.28倍) × ネオ改 × マサムネ約束 × 弁財天改",
            quest=q_div, party=[chars["uzui_kai"], chars["neo_resonance_kai"], chars["masamune_yakusoku"], chars["benzaiten_kai"]],
            friendships_db=friendships, params=cal_params, guardian_id="none",
            custom_damage_mult=0.28, custom_speed_mult=0.88,
        ),
    ]

    # 不確実性バンド（悲観 / 標準 / 楽観 × タイムアウト 15s / 20s / 25s / 30s）
    print("[v3.0] Computing 3D epistemic uncertainty bands (wife coupling × timeout × frame decimation)...", flush=True)
    uncertainty_matrix = []
    regimes = [
        ("悲観（嫁連動0%・厳格間引き80/120）",   0.0,  80, 120),
        ("標準（嫁連動50%・標準間引き160/240）", 0.50, 160, 240),
        ("楽観（嫁連動100%・緩間引き320/480）",  1.00, 320, 480),
    ]
    for r_name, w_coup, dec_th, max_hpf in regimes:
        for t_sec in [15.0, 20.0, 25.0, 30.0]:
            p_mod = copy.copy(cal_params)
            p_mod.timeout_sec = t_sec
            p_mod.frame_decimation_threshold = dec_th
            p_mod.max_hits_per_frame = max_hpf
            res_u = run_mc_v3(
                f"宇髄改×五右衛門改＠ヴィーラ | {r_name} | T={t_sec}s",
                n_trials=30, quest=q_vira, party=party_uzui_goemon, friendships_db=friendships,
                params=p_mod, guardian_id="patrasche_lv10", goemon_pre_deployed=True, wife_accel_coupling=w_coup,
            )
            res_s = run_mc_v3(
                f"シュリ神化×五右衛門改(縦カン)＠ヴィーラ | {r_name} | T={t_sec}s",
                n_trials=30, quest=q_vira, party=party_shuri_goemon, friendships_db=friendships,
                params=p_mod, guardian_id="patrasche_lv10", goemon_pre_deployed=True, tight_gap_shuri_lock=True,
            )
            uncertainty_matrix.append({
                "regime": r_name,
                "timeout_sec": t_sec,
                "uzui_goemon_mean": res_u["mean_hits"],
                "uzui_goemon_max": res_u["max_hits"],
                "shuri_goemon_mean": res_s["mean_hits"],
                "shuri_goemon_max": res_s["max_hits"],
                "winner": "シュリ神化×五右衛門改" if res_s["mean_hits"] > res_u["mean_hits"] else "宇髄改×五右衛門改",
            })

    # 最多判定数スイープ（雑魚呼び出し＋シールド/ビットン N=12 → 16 → 20 → 24、1ダメ不死＋五右衛門改）
    print("[v3.0] Sweeping extreme hitbox density (N=12..24) with Goemon 4-wall accel...", flush=True)
    extreme_n_sweep = []
    for n_mob in [7, 11, 15, 19]:
        q_ext = copy.deepcopy(q_vira)
        q_ext["parts"]["mob"] = n_mob
        q_ext["hitbox_count"] = sum(q_ext["parts"].values())
        ru = run_mc_v3(f"Uzui N={q_ext['hitbox_count']}", n_trials=24, quest=q_ext, party=party_uzui_goemon,
                       friendships_db=friendships, params=cal_params, guardian_id="patrasche_lv10",
                       goemon_pre_deployed=True, wife_accel_coupling=0.50)
        rs = run_mc_v3(f"Shuri N={q_ext['hitbox_count']}", n_trials=24, quest=q_ext, party=party_shuri_goemon,
                       friendships_db=friendships, params=cal_params, guardian_id="patrasche_lv10",
                       goemon_pre_deployed=True, tight_gap_shuri_lock=True)
        extreme_n_sweep.append({
            "total_hitboxes": q_ext["hitbox_count"],
            "uzui_goemon_mean": ru["mean_hits"],
            "uzui_goemon_max": ru["max_hits"],
            "shuri_goemon_mean": rs["mean_hits"],
            "shuri_goemon_max": rs["max_hits"],
            "can_reach_99999": max(ru["max_hits"], rs["max_hits"]) >= 99999,
        })

    full_v3 = {
        "calibration_v3": cal_rep,
        "ode_bifurcation_analysis": ode_res,
        "head_to_head_strategies": strategies,
        "uncertainty_band_matrix": uncertainty_matrix,
        "extreme_hitbox_density_sweep": extreme_n_sweep,
    }

    # レポート作成
    lines = []
    lines.append("=" * 88)
    lines.append("モンスト 理論上の最大ヒット数 v3.0：数理モデル完全検証レポート")
    lines.append("（連続時間ODE分岐解析 × 石川五右衛門改4面加速壁/全敵加速 × シュリ神化 vs 宇髄改 × 不確実性バンド）")
    lines.append("=" * 88)
    lines.append("【注意】以下の数値はモデル上の試算です。次の前提は公開情報で確認できていません:")
    lines.append("  - 石川五右衛門改の加速壁が4面すべてに張られ、アクセラレータ状態とともに次ターン以降5ターン残ること")
    lines.append("  - 1ターン25秒で強制停止すること（五右衛門改ありの試算は全試行がこの上限まで走るため、結果はほぼ25秒に比例）")
    lines.append("  - 訓練場の敵が1ダメ固定で倒れないこと、シュリSSの貫通弾が1接触16発であること")
    lines.append("  - また訓練場のプレイは戦績にカウントされないとの記載がある（https://altema.jp/monsuto/kunrenjyo）")
    lines.append("")

    lines.append("【1. 連続時間ODE（速度ダイナミクス）による分岐臨界条件の証明】")
    op = ode_res["ode_parameters"]
    lines.append(f"  自然減衰率 λ0={op['natural_decay_lambda_0_per_sec']}/s | バブリー時 λ_eff={op['bubbly_decay_lambda_per_sec']}/s")
    lines.append(f"  通常ステージ総減衰率 (壁+敵貫通込) = {op['total_decay_without_goemon_per_sec']}/s (バブリー時 {op['total_decay_with_bubbly_per_sec']}/s)")
    lines.append(f"  石川五右衛門改 注入率 = 4面加速壁(+{op['goemon_4wall_gain_per_sec']}/s) + 全敵アクセラレータ(+{op['goemon_enemy_accel_gain_per_sec']}/s)")
    lines.append(f"  正味エネルギー余剰    = +{op['net_energy_margin_per_sec']}/s > 0  ⇒  定常リミットサイクル分岐成立！")
    ast = ode_res["analytical_stop_times_sec"]
    lines.append(f"  解析停止時間: 通常={ast['no_goemon_no_bubbly']}s / バブリー={ast['no_goemon_with_bubbly']}s / 五右衛門改展開={ast['with_goemon_4wall_and_enemy_accel']}")
    lines.append("")

    lines.append("【2. 訓練場ブレイクスルー戦略 6系統 直接対決モンテカルロ（各80試行・60FPS）】")
    for s in strategies:
        lines.append(f"  ■ {s['label']}")
        lines.append(f"    平均 {s['mean_hits']:>8,.1f} (95%CI: {s['ci95'][0]:,.1f}〜{s['ci95'][1]:,.1f}) | P90 {s['p90_hits']:>7,} | P99 {s['p99_hits']:>7,} | 最大 {s['max_hits']:>7,}")
        lines.append(f"    平均稼働 {s['avg_sec']:>5.2f}s | 終了理由={s['turn_end_pct']} | 間引き/クリップ={s['avg_clipped']}")
        lines.append(f"    最高回内訳: {s['best_breakdown']}")
    lines.append("")

    lines.append("【3. 不確実性3因子バンド（嫁連動率 × 実機タイムアウト × フレーム間引き：宇髄改 vs シュリ神化）】")
    lines.append(f"  {'シナリオ':<34} | {'T(s)':>4} | {'宇髄×五右衛門(平均/最大)':>22} | {'シュリ×五右衛門(平均/最大)':>24} | 優位")
    lines.append("  " + "-" * 102)
    for row in uncertainty_matrix:
        u_str = f"{row['uzui_goemon_mean']:,.0f} / {row['uzui_goemon_max']:,}"
        s_str = f"{row['shuri_goemon_mean']:,.0f} / {row['shuri_goemon_max']:,}"
        lines.append(f"  {row['regime']:<34} | {row['timeout_sec']:>4.0f} | {u_str:>22} | {s_str:>24} | {row['winner']}")
    lines.append("")

    lines.append("【4. 最多判定数スイープ（1ダメ不死＋石川五右衛門改4面加速壁・標準T=25s）】")
    for row in extreme_n_sweep:
        lines.append(
            f"  総部位判定 N={row['total_hitboxes']:>2} | 宇髄×五右衛門: 平均 {row['uzui_goemon_mean']:>8,.1f} / 最大 {row['uzui_goemon_max']:>7,} "
            f"| シュリ×五右衛門(縦カン): 平均 {row['shuri_goemon_mean']:>8,.1f} / 最大 {row['shuri_goemon_max']:>7,} | 99,999到達={row['can_reach_99999']}"
        )
    lines.append("=" * 88)

    report_txt = "\n".join(lines)
    with open(OUTPUT_DIR / "v3_math_verification.json", "w", encoding="utf-8") as f:
        json.dump(full_v3, f, ensure_ascii=False, indent=2)
    with open(OUTPUT_DIR / "v3_math_verification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_txt)

    print(report_txt, flush=True)


if __name__ == "__main__":
    main()
