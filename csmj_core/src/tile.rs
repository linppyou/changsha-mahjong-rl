//! Tile representation, melds, and unified 88-action space for Changsha Mahjong.

pub const NUM_TILE_TYPES: usize = 27;
pub const TOTAL_TILES: usize = 108;
pub const NUM_PLAYERS: usize = 4;
pub const NUM_ACTIONS: usize = 88;

/// TileId in 0..27:
/// - 0..9:   1m..9m (万)
/// - 9..18:  1p..9p (筒)
/// - 18..27: 1s..9s (条)
pub type Tile = u8;

/// Tile histogram over the 27 tile types.
pub type TileCounts = [u8; NUM_TILE_TYPES];

#[inline]
pub const fn suit_of(t: Tile) -> u8 {
    t / 9
}

#[inline]
pub const fn rank_of(t: Tile) -> u8 {
    t % 9 // 0..8 corresponding to numbers 1..9
}

#[inline]
pub const fn tile_number(t: Tile) -> u8 {
    (t % 9) + 1 // 1..=9
}

#[inline]
pub const fn is_258(t: Tile) -> bool {
    let r = t % 9;
    r == 1 || r == 4 || r == 7
}

pub fn tile_name(t: Tile) -> String {
    let suit = match t / 9 {
        0 => "m",
        1 => "p",
        2 => "s",
        _ => "?",
    };
    format!("{}{}", (t % 9) + 1, suit)
}

pub fn parse_tile(s: &str) -> Option<Tile> {
    let bytes = s.as_bytes();
    if bytes.len() != 2 {
        return None;
    }
    let num = bytes[0].checked_sub(b'1')?;
    if num >= 9 {
        return None;
    }
    let suit = match bytes[1] {
        b'm' | b'M' => 0,
        b'p' | b'P' => 1,
        b's' | b'S' => 2,
        _ => return None,
    };
    Some(suit * 9 + num)
}

/// Parse compact hand notation like "1m1m2m3m5p5p" into TileCounts.
pub fn parse_hand(s: &str) -> TileCounts {
    let mut counts = [0u8; NUM_TILE_TYPES];
    let mut digits: Vec<u8> = Vec::new();
    for b in s.bytes() {
        match b {
            b'1'..=b'9' => digits.push(b - b'1'),
            b'm' | b'M' => {
                for d in digits.drain(..) {
                    counts[d as usize] += 1;
                }
            }
            b'p' | b'P' => {
                for d in digits.drain(..) {
                    counts[(9 + d) as usize] += 1;
                }
            }
            b's' | b'S' => {
                for d in digits.drain(..) {
                    counts[(18 + d) as usize] += 1;
                }
            }
            b' ' | b',' | b'_' => {}
            _ => panic!("Invalid char in hand string: {}", b as char),
        }
    }
    assert!(digits.is_empty(), "Trailing digits without suit in '{}'", s);
    counts
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeldKind {
    /// Sequence starting at `tile` (tile, tile+1, tile+2)
    Chi,
    /// Exposed triplet of `tile`
    Pon,
    /// Exposed kong from another player's discard (either BuZhang or KaiGang)
    MingGang,
    /// Concealed kong from own hand (either BuZhang or KaiGang)
    AnGang,
    /// Added kong upgraded from a Pon (either BuZhang or KaiGang)
    JiaGang,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Meld {
    pub kind: MeldKind,
    /// For Chi: lowest tile of sequence. For Pon/Gang: the repeated tile.
    pub tile: Tile,
    /// Seat of player who supplied the claimed tile (own seat for AnGang).
    pub from_seat: u8,
    /// Whether this gang was a KaiGang (true) or BuZhang (false); false for Chi/Pon.
    pub is_kai_gang: bool,
}

impl Meld {
    #[inline]
    pub fn is_open(&self) -> bool {
        !matches!(self.kind, MeldKind::AnGang)
    }

    #[inline]
    pub fn is_sequence(&self) -> bool {
        matches!(self.kind, MeldKind::Chi)
    }

    #[inline]
    pub fn is_triplet_or_gang(&self) -> bool {
        !self.is_sequence()
    }

    /// Returns all tile types present in this meld (3 for Chi/Pon, 4 for Gang).
    pub fn tiles(&self) -> ([Tile; 4], usize) {
        match self.kind {
            MeldKind::Chi => ([self.tile, self.tile + 1, self.tile + 2, 0], 3),
            MeldKind::Pon => ([self.tile, self.tile, self.tile, 0], 3),
            MeldKind::MingGang | MeldKind::AnGang | MeldKind::JiaGang => {
                ([self.tile, self.tile, self.tile, self.tile], 4)
            }
        }
    }

    #[inline]
    pub fn all_258(&self) -> bool {
        match self.kind {
            MeldKind::Chi => false, // Any sequence of 3 consecutive ranks cannot be all 2/5/8
            _ => is_258(self.tile),
        }
    }

    #[inline]
    pub fn suit(&self) -> u8 {
        suit_of(self.tile)
    }
}

/// Unified 88-action discrete action space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Discard(Tile), // 0..=26
    ChiLeft,       // 27: target is lowest  (t, t+1, t+2)
    ChiMid,        // 28: target is middle  (t-1, t, t+1)
    ChiRight,      // 29: target is highest (t-2, t-1, t)
    Pon,           // 30
    BuZhang(Tile), // 31..=57
    KaiGang(Tile), // 58..=84
    Hu,            // 85
    Pass,          // 86
    DrawSea,       // 87
}

impl Action {
    pub const CHI_LEFT_ID: usize = 27;
    pub const CHI_MID_ID: usize = 28;
    pub const CHI_RIGHT_ID: usize = 29;
    pub const PON_ID: usize = 30;
    pub const BU_ZHANG_BASE: usize = 31;
    pub const KAI_GANG_BASE: usize = 58;
    pub const HU_ID: usize = 85;
    pub const PASS_ID: usize = 86;
    pub const DRAW_SEA_ID: usize = 87;

    #[inline]
    pub const fn to_id(self) -> usize {
        match self {
            Action::Discard(t) => t as usize,
            Action::ChiLeft => Self::CHI_LEFT_ID,
            Action::ChiMid => Self::CHI_MID_ID,
            Action::ChiRight => Self::CHI_RIGHT_ID,
            Action::Pon => Self::PON_ID,
            Action::BuZhang(t) => Self::BU_ZHANG_BASE + t as usize,
            Action::KaiGang(t) => Self::KAI_GANG_BASE + t as usize,
            Action::Hu => Self::HU_ID,
            Action::Pass => Self::PASS_ID,
            Action::DrawSea => Self::DRAW_SEA_ID,
        }
    }

    #[inline]
    pub const fn from_id(id: usize) -> Option<Self> {
        match id {
            0..=26 => Some(Action::Discard(id as u8)),
            27 => Some(Action::ChiLeft),
            28 => Some(Action::ChiMid),
            29 => Some(Action::ChiRight),
            30 => Some(Action::Pon),
            31..=57 => Some(Action::BuZhang((id - 31) as u8)),
            58..=84 => Some(Action::KaiGang((id - 58) as u8)),
            85 => Some(Action::Hu),
            86 => Some(Action::Pass),
            87 => Some(Action::DrawSea),
            _ => None,
        }
    }
}
