//! Compact tensor feature encoding for Actor (legal imperfect-info) and Oracle Critic (full-info).
//!
//! Layout: `[CHANNELS, 27]` f32 flattened in row-major order (`c * 27 + tile`),
//! directly suited for 27-token Transformers or 1D-ResNets.
//!
//! Route A+V2 Upgrade (`ACTOR_OBS_CHANNELS = 92`):
//! - 0..62 : Original raw board, melds, rivers, unseen counts, locks, phase, dealer position
//! - 62..66: Discard recency per relative player (0.0 = never discarded, 1.0 = most recent discard)
//! - 66..72: Current hand 5-route Changsha shanten breakdown (overall, pinghu, 7p, jjh, pph, qys)
//! - 72..80: Per-tile discard efficiency & tenpai EV map (aligned directly to the 27 tile tokens)
//! - 80..92: Opponent Big-Hu alarms (JJH / QYS suit danger / PPH / meld count) & Genbutsu safety

use crate::hand_eval::{shanten_all, waiting_tiles};
use crate::state::{GameState, Phase};
use crate::tile::{is_258, suit_of, Action, Meld, MeldKind, Tile, NUM_PLAYERS, NUM_TILE_TYPES};

pub const ACTOR_OBS_CHANNELS: usize = 92;
pub const ACTOR_OBS_SIZE: usize = ACTOR_OBS_CHANNELS * NUM_TILE_TYPES;

/// Extra privileged planes concatenated for Oracle Critic (CTDE):
/// -  0..12: 3 opponents' (rel 1, 2, 3) true concealed hand counts (4 thermometer planes each)
/// - 12..16: Remaining wall exact tile counts (4 thermometer planes)
/// - 16..19: 3 opponents' pass_hu_locked flags (broadcast)
pub const ORACLE_EXTRA_CHANNELS: usize = 19;
pub const ORACLE_OBS_CHANNELS: usize = ACTOR_OBS_CHANNELS + ORACLE_EXTRA_CHANNELS;
pub const ORACLE_OBS_SIZE: usize = ORACLE_OBS_CHANNELS * NUM_TILE_TYPES;

#[inline]
fn write_thermometer_4(buf: &mut [f32], base_ch: usize, counts: &[u8; NUM_TILE_TYPES]) {
    for t in 0..NUM_TILE_TYPES {
        let c = counts[t];
        if c >= 1 {
            buf[base_ch * NUM_TILE_TYPES + t] = 1.0;
        }
        if c >= 2 {
            buf[(base_ch + 1) * NUM_TILE_TYPES + t] = 1.0;
        }
        if c >= 3 {
            buf[(base_ch + 2) * NUM_TILE_TYPES + t] = 1.0;
        }
        if c >= 4 {
            buf[(base_ch + 3) * NUM_TILE_TYPES + t] = 1.0;
        }
    }
}

#[inline]
fn fill_plane(buf: &mut [f32], ch: usize, val: f32) {
    let start = ch * NUM_TILE_TYPES;
    for x in &mut buf[start..start + NUM_TILE_TYPES] {
        *x = val;
    }
}

#[inline]
fn norm_shanten(sh: i32) -> f32 {
    (sh.clamp(0, 8) as f32) / 8.0
}

/// Encode legal Actor observation for `viewer` seat into `out` (length >= `ACTOR_OBS_SIZE`).
pub fn encode_actor_obs(state: &GameState, viewer: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= ACTOR_OBS_SIZE);
    out[..ACTOR_OBS_SIZE].fill(0.0);

    // 0..4: Own concealed hand
    write_thermometer_4(out, 0, &state.hands[viewer]);

    // Track all visible tiles (own hand + all public melds + all discards + own AnGangs)
    let mut visible = state.hands[viewer];

    // 4..20: Melds for rel seats 0..4
    for rel in 0..NUM_PLAYERS {
        let seat = (viewer + rel) % NUM_PLAYERS;
        let mut meld_counts = [0u8; NUM_TILE_TYPES];
        for m in &state.melds[seat] {
            if m.kind == MeldKind::AnGang && seat != viewer {
                continue;
            }
            let (tiles, len) = m.tiles();
            for &t in &tiles[..len] {
                meld_counts[t as usize] = meld_counts[t as usize].saturating_add(1);
                visible[t as usize] = visible[t as usize].saturating_add(1);
            }
        }
        write_thermometer_4(out, 4 + rel * 4, &meld_counts);
    }

    // 20..36: Discards for rel seats 0..4, 36..40: latest discard, 62..66: discard recency
    for rel in 0..NUM_PLAYERS {
        let seat = (viewer + rel) % NUM_PLAYERS;
        let river = &state.discards[seat];
        let mut disc_counts = [0u8; NUM_TILE_TYPES];
        let rlen = river.len().max(1) as f32;
        for (idx, &t) in river.iter().enumerate() {
            let ti = t as usize;
            disc_counts[ti] = disc_counts[ti].saturating_add(1);
            visible[ti] = visible[ti].saturating_add(1);
            // Later discards overwrite earlier ones with a higher recency score in (0, 1]
            out[(62 + rel) * NUM_TILE_TYPES + ti] = ((idx + 1) as f32) / rlen;
        }
        write_thermometer_4(out, 20 + rel * 4, &disc_counts);
        if let Some(&last_t) = river.last() {
            out[(36 + rel) * NUM_TILE_TYPES + last_t as usize] = 1.0;
        }
    }

    // Also include flipped KaiGang tiles if currently visible in RespondKaiGangSelf
    if let Phase::RespondKaiGangSelf { flipped, .. } = state.phase {
        for &t in &flipped {
            visible[t as usize] = visible[t as usize].saturating_add(1);
        }
    }

    // 40..44: Remaining unseen tiles (4 - visible)
    let mut unseen_rem = [0u8; NUM_TILE_TYPES];
    for t in 0..NUM_TILE_TYPES {
        unseen_rem[t] = 4u8.saturating_sub(visible[t]);
    }
    write_thermometer_4(out, 40, &unseen_rem);

    // 44..48: gang_locked per rel seat
    for rel in 0..NUM_PLAYERS {
        let seat = (viewer + rel) % NUM_PLAYERS;
        if state.gang_locked[seat] {
            fill_plane(out, 44 + rel, 1.0);
        }
    }

    // 48: own pass_hu_locked
    if state.pass_hu_locked[viewer] {
        fill_plane(out, 48, 1.0);
    }

    // 49: normalized wall remaining
    fill_plane(out, 49, (state.wall_rem() as f32) / 55.0);

    // 50: sea indicator
    if state.is_sea_draw || matches!(state.phase, Phase::AskSea { .. }) {
        fill_plane(out, 50, 1.0);
    }

    // 51: constant 2/5/8 mask plane
    for t in 0..NUM_TILE_TYPES {
        if is_258(t as u8) {
            out[51 * NUM_TILE_TYPES + t] = 1.0;
        }
    }

    // 52..54: Target tile(s) & 54..58: Phase indicator
    match &state.phase {
        Phase::PlayTurn { seat } => {
            fill_plane(out, 54, 1.0);
            if *seat == viewer {
                if let Some(t) = state.just_drew {
                    out[52 * NUM_TILE_TYPES + t as usize] = 1.0;
                }
            }
        }
        Phase::RespondDiscard { tile, .. } => {
            fill_plane(out, 55, 1.0);
            out[52 * NUM_TILE_TYPES + *tile as usize] = 1.0;
        }
        Phase::RespondKaiGangSelf { flipped, .. } | Phase::RespondGangPao { flipped, .. } => {
            fill_plane(out, 56, 1.0);
            out[52 * NUM_TILE_TYPES + flipped[0] as usize] = 1.0;
            out[53 * NUM_TILE_TYPES + flipped[1] as usize] = 1.0;
        }
        Phase::RespondQiangGang { tile, .. } => {
            fill_plane(out, 56, 1.0);
            out[52 * NUM_TILE_TYPES + *tile as usize] = 1.0;
        }
        Phase::AskSea { .. } => {
            fill_plane(out, 57, 1.0);
        }
        Phase::Terminal => {}
    }

    // 58..62: viewer relative position to dealer
    let rel_dealer = (viewer + NUM_PLAYERS - state.dealer) % NUM_PLAYERS;
    fill_plane(out, 58 + rel_dealer, 1.0);

    // ========================================================================
    // Route A: Legal Self-Hand Changsha Shanten & Per-Tile Discard Efficiency
    // ========================================================================
    let hand = &state.hands[viewer];
    let melds = &state.melds[viewer];
    let sb_now = shanten_all(hand, melds);

    // 66..72: Current hand 5-route shanten breakdown
    fill_plane(out, 66, norm_shanten(sb_now.overall));
    fill_plane(out, 67, norm_shanten(sb_now.ping_hu));
    fill_plane(out, 68, norm_shanten(sb_now.seven_pairs));
    fill_plane(out, 69, norm_shanten(sb_now.jiang_jiang_hu));
    fill_plane(out, 70, norm_shanten(sb_now.peng_peng_hu));
    fill_plane(out, 71, norm_shanten(sb_now.qing_yi_se));

    // Default non-hand tiles in shanten-after planes to 1.0
    fill_plane(out, 73, 1.0);
    fill_plane(out, 74, 1.0);

    match &state.phase {
        Phase::PlayTurn { seat } if *seat == viewer => {
            // Evaluate each tile in hand as a candidate discard
            let mut sh_after = [99i32; NUM_TILE_TYPES];
            let mut big_after = [99i32; NUM_TILE_TYPES];
            let mut min_overall = 99i32;
            let mut min_big = 99i32;

            for t in 0..NUM_TILE_TYPES {
                if hand[t] == 0 {
                    continue;
                }
                let mut h13 = *hand;
                h13[t] -= 1;
                let sb = shanten_all(&h13, melds);
                let best_big = sb
                    .seven_pairs
                    .min(sb.jiang_jiang_hu)
                    .min(sb.peng_peng_hu)
                    .min(sb.qing_yi_se);
                sh_after[t] = sb.overall;
                big_after[t] = best_big;
                if sb.overall < min_overall {
                    min_overall = sb.overall;
                }
                if best_big < min_big {
                    min_big = best_big;
                }

                out[73 * NUM_TILE_TYPES + t] = norm_shanten(sb.overall);
                out[74 * NUM_TILE_TYPES + t] = norm_shanten(best_big);

                if sb.overall == 0 {
                    out[75 * NUM_TILE_TYPES + t] = 1.0;
                    let waits = waiting_tiles(&h13, melds);
                    let mut wait_copies = 0u32;
                    let mut wait_ev = 0u32;
                    for (wt, res) in waits {
                        let avail = unseen_rem[wt as usize] as u32;
                        wait_copies += avail;
                        wait_ev += avail * (res.base_score as u32);
                    }
                    out[76 * NUM_TILE_TYPES + t] = ((wait_copies as f32) / 16.0).min(1.0);
                    out[77 * NUM_TILE_TYPES + t] = ((wait_ev as f32) / 64.0).min(1.0);
                }
            }

            // 72: best overall shanten discard indicator; 78: best big-hu shanten discard indicator
            for t in 0..NUM_TILE_TYPES {
                if hand[t] == 0 {
                    continue;
                }
                if sh_after[t] == min_overall {
                    out[72 * NUM_TILE_TYPES + t] = 1.0;
                }
                if big_after[t] == min_big && min_big <= 4 {
                    out[78 * NUM_TILE_TYPES + t] = 1.0;
                }
            }
        }
        Phase::RespondDiscard { tile, .. } => {
            // 78: mark current waiting tiles if Tenpai (13-tile hand)
            if sb_now.overall == 0 {
                for (wt, res) in waiting_tiles(hand, melds) {
                    out[78 * NUM_TILE_TYPES + wt as usize] = 1.0;
                    out[77 * NUM_TILE_TYPES + wt as usize] = ((res.base_score as f32) / 21.0).min(1.0);
                }
            }
            // 79: best shanten improvement if claiming Pon or Chi on `tile`
            let mask = state.legal_actions_mask();
            let ti = *tile as usize;
            let mut best_claim_sh = sb_now.overall;
            if mask[Action::PON_ID] && hand[ti] >= 2 {
                let mut h_after = *hand;
                h_after[ti] -= 2;
                let mut m_after = melds.clone();
                m_after.push(Meld {
                    kind: MeldKind::Pon,
                    tile: *tile,
                    from_seat: 0,
                    is_kai_gang: false,
                });
                let sh = best_post_claim_shanten(&h_after, &m_after);
                if sh < best_claim_sh {
                    best_claim_sh = sh;
                }
            }
            let chi_opts = [
                (Action::CHI_LEFT_ID, ti + 1, ti + 2, ti),
                (Action::CHI_MID_ID, ti.wrapping_sub(1), ti + 1, ti.wrapping_sub(1)),
                (Action::CHI_RIGHT_ID, ti.wrapping_sub(2), ti.wrapping_sub(1), ti.wrapping_sub(2)),
            ];
            for (aid, p1, p2, low) in chi_opts {
                if mask[aid] {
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
                    let sh = best_post_claim_shanten(&h_after, &m_after);
                    if sh < best_claim_sh {
                        best_claim_sh = sh;
                    }
                }
            }
            let gain = ((sb_now.overall - best_claim_sh).clamp(-2, 2) as f32) / 2.0;
            fill_plane(out, 79, gain);
        }
        Phase::AskSea { .. } => {
            if sb_now.overall == 0 {
                for (wt, res) in waiting_tiles(hand, melds) {
                    out[78 * NUM_TILE_TYPES + wt as usize] = 1.0;
                    out[77 * NUM_TILE_TYPES + wt as usize] = ((res.base_score as f32) / 21.0).min(1.0);
                }
            }
        }
        _ => {}
    }

    // ========================================================================
    // V2 Defense & Opponent Big-Hu Alarm Planes (80..92, 100% legal public info)
    // ========================================================================
    let mut opp_disc_presence = [0u8; NUM_TILE_TYPES];
    let mut max_pph_alarm = 0.0f32;

    for rel in 1..NUM_PLAYERS {
        let seat = (viewer + rel) % NUM_PLAYERS;
        let opp_melds = &state.melds[seat];
        let opp_river = &state.discards[seat];
        let open_melds: Vec<&Meld> = opp_melds.iter().filter(|m| m.kind != MeldKind::AnGang).collect();
        let n_melds = opp_melds.len();
        let n_open = open_melds.len();

        // 80..83: Opponent total meld count / 4.0
        fill_plane(out, 80 + (rel - 1), (n_melds as f32) / 4.0);

        // Count opponent discards by suit & 258
        let mut suit_disc = [0usize; 3];
        let mut non258_disc = 0usize;
        let mut disc_258 = 0usize;
        let mut has_disc = [false; NUM_TILE_TYPES];
        for &t in opp_river {
            let ti = t as usize;
            suit_disc[suit_of(t) as usize] += 1;
            if is_258(t) {
                disc_258 += 1;
            } else {
                non258_disc += 1;
            }
            if !has_disc[ti] {
                has_disc[ti] = true;
                opp_disc_presence[ti] += 1;
            }
        }

        // 83..86: Opponent JiangJiangHu (将将胡) alarm
        let all_open_258 = n_open > 0 && open_melds.iter().all(|m| m.all_258());
        let jjh_alarm = if all_open_258 && n_open >= 2 && disc_258 == 0 {
            1.0
        } else if all_open_258 && n_open >= 2 {
            0.75
        } else if all_open_258 && n_open == 1 && non258_disc >= 3 && disc_258 == 0 {
            0.5
        } else if n_open == 0 && non258_disc >= 6 && disc_258 == 0 {
            0.4
        } else {
            0.0
        };
        if jjh_alarm > 0.0 {
            fill_plane(out, 83 + (rel - 1), jjh_alarm);
        }

        // 86..89: Opponent QingYiSe (清一色) per-suit danger map (lights up the 9 tiles of suspected suit!)
        let single_open_suit: Option<usize> = if n_open > 0 {
            let s0 = open_melds[0].suit() as usize;
            if open_melds.iter().all(|m| m.suit() as usize == s0) {
                Some(s0)
            } else {
                None
            }
        } else {
            None
        };
        for s in 0..3 {
            let other_disc = opp_river.len() - suit_disc[s];
            let qys_score = match single_open_suit {
                Some(ms) if ms == s && n_open >= 2 && suit_disc[s] <= 1 => 1.0,
                Some(ms) if ms == s && n_open >= 2 => 0.7,
                Some(ms) if ms == s && n_open == 1 && other_disc >= 4 && suit_disc[s] == 0 => 0.65,
                None if n_open == 0 && other_disc >= 7 && suit_disc[s] == 0 => 0.5,
                _ => 0.0,
            };
            if qys_score > 0.0 {
                let base = (86 + (rel - 1)) * NUM_TILE_TYPES + s * 9;
                for k in 0..9 {
                    out[base + k] = qys_score;
                }
            }
        }

        // 90: Genbutsu safe tiles against high-threat opponents (gang_locked OR >=3 melds)
        let is_high_threat = state.gang_locked[seat] || n_melds >= 3;
        if is_high_threat {
            for t in 0..NUM_TILE_TYPES {
                if has_disc[t] {
                    out[90 * NUM_TILE_TYPES + t] = 1.0;
                }
            }
        }

        // 91: PengPengHu (碰碰胡) alarm
        let all_open_triplets = n_open > 0 && open_melds.iter().all(|m| m.is_triplet_or_gang());
        let pph_alarm = if all_open_triplets && n_open >= 3 {
            1.0
        } else if all_open_triplets && n_open == 2 {
            0.75
        } else if all_open_triplets && n_open == 1 && opp_river.len() >= 5 {
            0.35
        } else {
            0.0
        };
        if pph_alarm > max_pph_alarm {
            max_pph_alarm = pph_alarm;
        }
    }

    // 89: Fraction of opponents who already discarded tile `t` (general genbutsu safety)
    for t in 0..NUM_TILE_TYPES {
        out[89 * NUM_TILE_TYPES + t] = (opp_disc_presence[t] as f32) / 3.0;
    }

    // 91: Max PengPengHu alarm across opponents
    if max_pph_alarm > 0.0 {
        fill_plane(out, 91, max_pph_alarm);
    }
}

fn best_post_claim_shanten(counts14: &[u8; NUM_TILE_TYPES], melds: &[Meld]) -> i32 {
    let mut best = 99i32;
    for t in 0..NUM_TILE_TYPES {
        if counts14[t] == 0 {
            continue;
        }
        let mut h13 = *counts14;
        h13[t] -= 1;
        let sh = shanten_all(&h13, melds).overall;
        if sh < best {
            best = sh;
        }
    }
    best
}

/// Encode ONLY the 19 privileged Oracle extra planes into `extra_out` (length >= `ORACLE_EXTRA_CHANNELS * 27`).
pub fn encode_oracle_extra(state: &GameState, viewer: usize, extra_out: &mut [f32]) {
    let extra_size = ORACLE_EXTRA_CHANNELS * NUM_TILE_TYPES;
    debug_assert!(extra_out.len() >= extra_size);
    extra_out[..extra_size].fill(0.0);

    // 3 opponents' true hands (rel = 1, 2, 3)
    for rel in 1..NUM_PLAYERS {
        let seat = (viewer + rel) % NUM_PLAYERS;
        let base_ch = (rel - 1) * 4;
        write_thermometer_4(extra_out, base_ch, &state.hands[seat]);
    }

    // Exact remaining wall distribution
    let mut wall_counts = [0u8; NUM_TILE_TYPES];
    for &t in &state.wall[state.wall_head..state.wall_tail] {
        wall_counts[t as usize] = wall_counts[t as usize].saturating_add(1);
    }
    write_thermometer_4(extra_out, 12, &wall_counts);

    // Opponents' pass_hu_locked flags
    for rel in 1..NUM_PLAYERS {
        let seat = (viewer + rel) % NUM_PLAYERS;
        if state.pass_hu_locked[seat] {
            fill_plane(extra_out, 16 + (rel - 1), 1.0);
        }
    }
}

/// Encode full-information Oracle Critic observation (Actor obs + privileged hidden state)
/// into `out` (length >= `ORACLE_OBS_SIZE`).
pub fn encode_oracle_obs(state: &GameState, viewer: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= ORACLE_OBS_SIZE);
    encode_actor_obs(state, viewer, &mut out[..ACTOR_OBS_SIZE]);
    encode_oracle_extra(state, viewer, &mut out[ACTOR_OBS_SIZE..ORACLE_OBS_SIZE]);
}
