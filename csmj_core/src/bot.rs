//! Fast heuristic Changsha Mahjong Bot (Baseline anchor & zero-data BC bootstrapper).

use crate::hand_eval::{is_tenpai_normal, shanten_all, waiting_tiles};
use crate::state::{GameState, Phase};
use crate::tile::{is_258, rank_of, suit_of, Action, Meld, MeldKind, Tile, TileCounts, NUM_TILE_TYPES};

/// Estimate remaining visible-available copies of each tile (from `seat`'s legal perspective).
fn unseen_counts(state: &GameState, seat: usize) -> [u8; NUM_TILE_TYPES] {
    let mut seen = state.hands[seat];
    for p in 0..4 {
        for &t in &state.discards[p] {
            seen[t as usize] = seen[t as usize].saturating_add(1);
        }
        for m in &state.melds[p] {
            if m.kind == MeldKind::AnGang && p != seat {
                continue;
            }
            let (tiles, len) = m.tiles();
            for &t in &tiles[..len] {
                seen[t as usize] = seen[t as usize].saturating_add(1);
            }
        }
    }
    let mut rem = [0u8; NUM_TILE_TYPES];
    for t in 0..NUM_TILE_TYPES {
        rem[t] = 4u8.saturating_sub(seen[t]);
    }
    rem
}

/// Score a 13-tile hand (`counts` + `melds`) — higher is better.
/// Balances minimum Changsha shanten, Big Hu proximity (258/QYS/7P/PPH), and tile acceptance (ukeire).
fn evaluate_hand13(counts: &TileCounts, melds: &[Meld], unseen: &[u8; NUM_TILE_TYPES]) -> f32 {
    let sb = shanten_all(counts, melds);

    // Effective shanten weighted slightly toward high-value Big Hu routes when close
    let mut route_score = -(sb.overall as f32) * 100.0;
    // Bonus when a Big Hu route is within 1 step of overall shanten (7 pts vs 2 pts!)
    let best_big = sb
        .seven_pairs
        .min(sb.jiang_jiang_hu)
        .min(sb.peng_peng_hu)
        .min(sb.qing_yi_se);
    if best_big <= sb.overall {
        route_score += 45.0;
    } else if best_big == sb.overall + 1 && best_big <= 2 {
        route_score += 18.0;
    }

    // If Tenpai (overall == 0), count exact waiting tiles & expected score!
    if sb.overall == 0 {
        let waits = waiting_tiles(counts, melds);
        let mut ev = 0.0f32;
        for (wt, res) in waits {
            ev += (unseen[wt as usize] as f32) * (res.base_score as f32);
        }
        return route_score + ev * 6.0;
    }

    // For shanten >= 1: approximate tile acceptance (ukeire) by testing tiles that reduce shanten
    let mut ukeire = 0.0f32;
    let mut test = *counts;
    for t in 0..NUM_TILE_TYPES {
        let avail = unseen[t];
        if avail == 0 || test[t] >= 4 {
            continue;
        }
        // Quick neighborhood filter: only test tiles adjacent to existing hand or 2/5/8
        let s = t / 9;
        let r = t % 9;
        let near = test[t] > 0
            || (r >= 1 && test[t - 1] > 0)
            || (r + 1 < 9 && test[t + 1] > 0)
            || (r >= 2 && test[t - 2] > 0)
            || (r + 2 < 9 && test[t + 2] > 0)
            || is_258(t as Tile)
            || (sb.qing_yi_se <= sb.overall + 1 && (0..9).any(|k| test[s * 9 + k] > 0));
        if !near {
            continue;
        }
        test[t] += 1;
        let after = shanten_all(&test, melds);
        if after.overall < sb.overall {
            ukeire += avail as f32;
        }
        test[t] -= 1;
    }

    // Tie-breaker: slight preference for keeping 2/5/8 pairs and middle tiles (3..7)
    let mut shape_bonus = 0.0f32;
    for t in 0..NUM_TILE_TYPES {
        let c = counts[t];
        if c == 0 {
            continue;
        }
        if is_258(t as Tile) {
            shape_bonus += if c >= 2 { 2.5 } else { 0.8 };
        }
        let r = rank_of(t as Tile);
        if (2..=6).contains(&r) {
            shape_bonus += 0.3 * (c as f32);
        }
    }

    route_score + ukeire * 2.5 + shape_bonus
}

/// Choose a strong heuristic action for `state.current_player()`.
pub fn choose_heuristic_action(state: &GameState) -> usize {
    let seat = state.current_player().expect("Terminal state has no action");
    let mask = state.legal_actions_mask();

    // 1. Always take Hu when legal (basic heuristic; RL will learn when to strategically pass Hu!)
    if mask[Action::HU_ID] {
        return Action::HU_ID;
    }

    let unseen = unseen_counts(state, seat);
    let hand = &state.hands[seat];
    let melds = &state.melds[seat];

    match &state.phase {
        Phase::PlayTurn { .. } => {
            // Check KaiGang vs BuZhang first
            for t in 0..NUM_TILE_TYPES {
                // Only KaiGang if remaining hand after removing the gang is already Tenpai!
                if mask[Action::KAI_GANG_BASE + t] {
                    if state.gang_locked[seat] {
                        return Action::KAI_GANG_BASE + t;
                    }
                    let mut h_after = *hand;
                    let mut m_after = melds.clone();
                    if h_after[t] == 4 {
                        h_after[t] = 0;
                        m_after.push(Meld {
                            kind: MeldKind::AnGang,
                            tile: t as Tile,
                            from_seat: seat as u8,
                            is_kai_gang: true,
                        });
                    } else {
                        h_after[t] -= 1;
                    }
                    if is_tenpai_normal(&h_after, &m_after) {
                        return Action::KAI_GANG_BASE + t;
                    }
                }
                // BuZhang is safe (doesn't lock hand) if it doesn't worsen shanten
                if mask[Action::BU_ZHANG_BASE + t] {
                    let cur_sh = shanten_all(hand, melds).overall;
                    let mut h_after = *hand;
                    let mut m_after = melds.clone();
                    if h_after[t] == 4 {
                        h_after[t] = 0;
                        m_after.push(Meld {
                            kind: MeldKind::AnGang,
                            tile: t as Tile,
                            from_seat: seat as u8,
                            is_kai_gang: false,
                        });
                    } else {
                        h_after[t] -= 1;
                    }
                    let new_sh = shanten_all(&h_after, &m_after).overall;
                    if new_sh <= cur_sh {
                        return Action::BU_ZHANG_BASE + t;
                    }
                }
            }

            // Pick discard maximizing evaluate_hand13
            let mut best_action = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for t in 0..NUM_TILE_TYPES {
                if !mask[t] {
                    continue;
                }
                let mut h13 = *hand;
                h13[t] -= 1;
                let mut sc = evaluate_hand13(&h13, melds, &unseen);
                // Slight defensive preference: safer to discard tiles already seen in rivers
                let seen_copies = 4u8.saturating_sub(unseen[t]);
                sc += (seen_copies as f32) * 0.4;
                if sc > best_score {
                    best_score = sc;
                    best_action = t;
                }
            }
            best_action
        }
        Phase::RespondDiscard { tile, .. } => {
            let t = *tile as usize;
            let base_score = evaluate_hand13(hand, melds, &unseen);

            let mut best_action = Action::PASS_ID;
            let mut best_score = base_score + 25.0; // threshold so we don't recklessly open hand

            // Evaluate MingKaiGang (only if Tenpai!)
            if mask[Action::KAI_GANG_BASE + t] {
                let mut h_after = *hand;
                h_after[t] -= 3;
                let mut m_after = melds.clone();
                m_after.push(Meld {
                    kind: MeldKind::MingGang,
                    tile: *tile,
                    from_seat: 0,
                    is_kai_gang: true,
                });
                if is_tenpai_normal(&h_after, &m_after) {
                    return Action::KAI_GANG_BASE + t;
                }
            }

            // Evaluate Pon
            if mask[Action::PON_ID] {
                let mut h_after = *hand;
                h_after[t] -= 2;
                let mut m_after = melds.clone();
                m_after.push(Meld {
                    kind: MeldKind::Pon,
                    tile: *tile,
                    from_seat: 0,
                    is_kai_gang: false,
                });
                let pon_best = best_discard_score(&h_after, &m_after, &unseen);
                // Extra incentive for Pon if chasing PengPengHu / JiangJiangHu / QingYiSe
                if pon_best > best_score {
                    best_score = pon_best;
                    best_action = Action::PON_ID;
                }
            }

            // Evaluate Chi (Left/Mid/Right)
            let chi_cases = [
                (Action::CHI_LEFT_ID, t + 1, t + 2, t),
                (Action::CHI_MID_ID, t.wrapping_sub(1), t + 1, t.wrapping_sub(1)),
                (Action::CHI_RIGHT_ID, t.wrapping_sub(2), t.wrapping_sub(1), t.wrapping_sub(2)),
            ];
            for (act_id, p1, p2, low) in chi_cases {
                if !mask[act_id] {
                    continue;
                }
                // Don't break a close SevenPairs / PengPengHu / JiangJiangHu just to Chi
                let sb_before = shanten_all(hand, melds);
                if sb_before.seven_pairs <= 1
                    || sb_before.jiang_jiang_hu <= 2
                    || sb_before.peng_peng_hu <= 1
                {
                    continue;
                }
                let mut h_after = *hand;
                h_after[p1] -= 1;
                h_after[p2] -= 1;
                let mut m_after = melds.clone();
                m_after.push(Meld {
                    kind: MeldKind::Chi,
                    tile: low as Tile,
                    from_seat: 0,
                    is_kai_gang: false,
                });
                let chi_best = best_discard_score(&h_after, &m_after, &unseen);
                if chi_best > best_score + 15.0 {
                    best_score = chi_best;
                    best_action = act_id;
                }
            }

            best_action
        }
        Phase::AskSea { .. } => {
            // Draw Sea if currently Tenpai (chance for HaidiLaoYue Big Hu!), else Pass to avoid HaidiPao
            if is_tenpai_normal(hand, melds) {
                Action::DRAW_SEA_ID
            } else {
                Action::PASS_ID
            }
        }
        Phase::RespondKaiGangSelf { .. }
        | Phase::RespondQiangGang { .. }
        | Phase::RespondGangPao { .. } => Action::PASS_ID,
        Phase::Terminal => unreachable!(),
    }
}

fn best_discard_score(counts14: &TileCounts, melds: &[Meld], unseen: &[u8; NUM_TILE_TYPES]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for t in 0..NUM_TILE_TYPES {
        if counts14[t] == 0 {
            continue;
        }
        let mut h13 = *counts14;
        h13[t] -= 1;
        let sc = evaluate_hand13(&h13, melds, unseen);
        if sc > best {
            best = sc;
        }
    }
    best
}

/// Fast uniform-random legal action selector (useful for fuzz/stress testing).
pub fn choose_random_action(state: &GameState, rng: &mut crate::rng::FastRng) -> usize {
    let mask = state.legal_actions_mask();
    let mut legal = [0usize; crate::tile::NUM_ACTIONS];
    let mut n = 0usize;
    for (id, &ok) in mask.iter().enumerate() {
        if ok {
            legal[n] = id;
            n += 1;
        }
    }
    debug_assert!(n > 0);
    legal[rng.gen_range(n)]
}

/// Simple suit-concentration helper (kept for potential bot tuning).
#[allow(dead_code)]
fn dominant_suit_count(counts: &TileCounts) -> u8 {
    let mut s = [0u8; 3];
    for (t, &c) in counts.iter().enumerate() {
        s[suit_of(t as Tile) as usize] += c;
    }
    s[0].max(s[1]).max(s[2])
}
