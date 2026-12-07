//! Multi-threaded vectorized Changsha Mahjong environment (`VecEnv`) using std::thread::scope.
//! Zero external threading dependencies; feeds large batches directly to PyTorch.

use crate::obs::{encode_actor_obs, encode_oracle_obs, ACTOR_OBS_SIZE, ORACLE_OBS_SIZE};
use crate::state::GameState;
use crate::tile::{NUM_ACTIONS, NUM_PLAYERS};

pub struct VecEnv {
    pub envs: Vec<GameState>,
    pub num_threads: usize,
    next_seed: u64,
    step_counter: usize,
}

pub struct StepBatchResult {
    /// Flattened `[num_envs, ACTOR_OBS_SIZE]` f32 for the *next* acting player in each env.
    pub actor_obs: Vec<f32>,
    /// Flattened `[num_envs, ORACLE_OBS_SIZE]` f32 for the *next* acting player in each env.
    pub oracle_obs: Vec<f32>,
    /// Flattened `[num_envs, NUM_ACTIONS]` bool legal mask for the *next* acting player.
    pub action_masks: Vec<bool>,
    /// Seat ID (`0..4`) of the *next* acting player in each env.
    pub current_players: Vec<u8>,
    /// Whether the action just executed ended the episode (env was auto-reset afterwards).
    pub dones: Vec<bool>,
    /// Terminal base rewards `[num_envs, 4]` (all 0.0 when `done == false`).
    pub base_rewards: Vec<f32>,
    /// Terminal eval rewards with 2-bird 2^m `[num_envs, 4]` (all 0.0 when `done == false`).
    pub eval_rewards: Vec<f32>,
}

impl VecEnv {
    pub fn new(num_envs: usize, base_seed: u64, num_threads: usize) -> Self {
        let threads = num_threads.max(1);
        let mut envs = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            envs.push(GameState::new(base_seed.wrapping_add(i as u64), i % NUM_PLAYERS));
        }
        Self {
            envs,
            num_threads: threads,
            next_seed: base_seed.wrapping_add(num_envs as u64),
            step_counter: 1,
        }
    }

    #[inline]
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    pub fn alloc_reset_seeds(&mut self, n: usize) -> (Vec<u64>, Vec<usize>) {
        let mut reset_seeds = Vec::with_capacity(n);
        let mut reset_dealers = Vec::with_capacity(n);
        let offset = self.step_counter;
        self.step_counter = self.step_counter.wrapping_add(1);
        for i in 0..n {
            reset_seeds.push(self.next_seed);
            reset_dealers.push((i + offset) % NUM_PLAYERS);
            self.next_seed = self.next_seed.wrapping_add(1);
        }
        (reset_seeds, reset_dealers)
    }

    /// Extract current observations & masks for all envs in parallel.
    pub fn observe(&self) -> StepBatchResult {
        let n = self.envs.len();
        let mut actor_obs = vec![0.0f32; n * ACTOR_OBS_SIZE];
        let mut oracle_obs = vec![0.0f32; n * ORACLE_OBS_SIZE];
        let mut action_masks = vec![false; n * NUM_ACTIONS];
        let mut current_players = vec![0u8; n];
        let dones = vec![false; n];
        let base_rewards = vec![0.0f32; n * NUM_PLAYERS];
        let eval_rewards = vec![0.0f32; n * NUM_PLAYERS];

        let chunk = (n + self.num_threads - 1) / self.num_threads;
        std::thread::scope(|s| {
            let mut env_chunks = self.envs.chunks(chunk);
            let mut a_chunks = actor_obs.chunks_mut(chunk * ACTOR_OBS_SIZE);
            let mut o_chunks = oracle_obs.chunks_mut(chunk * ORACLE_OBS_SIZE);
            let mut m_chunks = action_masks.chunks_mut(chunk * NUM_ACTIONS);
            let mut p_chunks = current_players.chunks_mut(chunk);

            while let (Some(ec), Some(ac), Some(oc), Some(mc), Some(pc)) = (
                env_chunks.next(),
                a_chunks.next(),
                o_chunks.next(),
                m_chunks.next(),
                p_chunks.next(),
            ) {
                s.spawn(move || {
                    for i in 0..ec.len() {
                        let env = &ec[i];
                        let p = env.current_player().unwrap_or(0);
                        pc[i] = p as u8;
                        encode_actor_obs(
                            env,
                            p,
                            &mut ac[i * ACTOR_OBS_SIZE..(i + 1) * ACTOR_OBS_SIZE],
                        );
                        encode_oracle_obs(
                            env,
                            p,
                            &mut oc[i * ORACLE_OBS_SIZE..(i + 1) * ORACLE_OBS_SIZE],
                        );
                        let mask = env.legal_actions_mask();
                        mc[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS].copy_from_slice(&mask);
                    }
                });
            }
        });

        StepBatchResult {
            actor_obs,
            oracle_obs,
            action_masks,
            current_players,
            dones,
            base_rewards,
            eval_rewards,
        }
    }

    /// Step all `num_envs` in parallel with `actions[i]`, auto-resetting finished rounds.
    pub fn step(&mut self, actions: &[usize]) -> StepBatchResult {
        let n = self.envs.len();
        assert_eq!(actions.len(), n);

        let (reset_seeds, reset_dealers) = self.alloc_reset_seeds(n);

        let mut actor_obs = vec![0.0f32; n * ACTOR_OBS_SIZE];
        let mut oracle_obs = vec![0.0f32; n * ORACLE_OBS_SIZE];
        let mut action_masks = vec![false; n * NUM_ACTIONS];
        let mut current_players = vec![0u8; n];
        let mut dones = vec![false; n];
        let mut base_rewards = vec![0.0f32; n * NUM_PLAYERS];
        let mut eval_rewards = vec![0.0f32; n * NUM_PLAYERS];

        let chunk = (n + self.num_threads - 1) / self.num_threads;
        std::thread::scope(|s| {
            let mut env_chunks = self.envs.chunks_mut(chunk);
            let mut act_chunks = actions.chunks(chunk);
            let mut seed_chunks = reset_seeds.chunks(chunk);
            let mut dealer_chunks = reset_dealers.chunks(chunk);
            let mut a_chunks = actor_obs.chunks_mut(chunk * ACTOR_OBS_SIZE);
            let mut o_chunks = oracle_obs.chunks_mut(chunk * ORACLE_OBS_SIZE);
            let mut m_chunks = action_masks.chunks_mut(chunk * NUM_ACTIONS);
            let mut p_chunks = current_players.chunks_mut(chunk);
            let mut d_chunks = dones.chunks_mut(chunk);
            let mut br_chunks = base_rewards.chunks_mut(chunk * NUM_PLAYERS);
            let mut er_chunks = eval_rewards.chunks_mut(chunk * NUM_PLAYERS);

            while let (
                Some(ec),
                Some(actc),
                Some(sc),
                Some(dlc),
                Some(ac),
                Some(oc),
                Some(mc),
                Some(pc),
                Some(dc),
                Some(brc),
                Some(erc),
            ) = (
                env_chunks.next(),
                act_chunks.next(),
                seed_chunks.next(),
                dealer_chunks.next(),
                a_chunks.next(),
                o_chunks.next(),
                m_chunks.next(),
                p_chunks.next(),
                d_chunks.next(),
                br_chunks.next(),
                er_chunks.next(),
            ) {
                s.spawn(move || {
                    for i in 0..ec.len() {
                        ec[i].step(actc[i]);
                        if ec[i].is_terminal() {
                            dc[i] = true;
                            for p in 0..NUM_PLAYERS {
                                brc[i * NUM_PLAYERS + p] = ec[i].outcome.base_rewards[p] as f32;
                                erc[i * NUM_PLAYERS + p] = ec[i].outcome.eval_rewards[p] as f32;
                            }
                            ec[i] = GameState::new(sc[i], dlc[i]);
                        }
                        let p = ec[i].current_player().unwrap_or(0);
                        pc[i] = p as u8;
                        encode_actor_obs(
                            &ec[i],
                            p,
                            &mut ac[i * ACTOR_OBS_SIZE..(i + 1) * ACTOR_OBS_SIZE],
                        );
                        encode_oracle_obs(
                            &ec[i],
                            p,
                            &mut oc[i * ORACLE_OBS_SIZE..(i + 1) * ORACLE_OBS_SIZE],
                        );
                        let mask = ec[i].legal_actions_mask();
                        mc[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS].copy_from_slice(&mask);
                    }
                });
            }
        });

        StepBatchResult {
            actor_obs,
            oracle_obs,
            action_masks,
            current_players,
            dones,
            base_rewards,
            eval_rewards,
        }
    }
}
