use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray1};
use pyo3::prelude::*;

use csmj_core::bot::choose_heuristic_action;
use csmj_core::obs::{ACTOR_OBS_CHANNELS, ORACLE_OBS_CHANNELS};
use csmj_core::tile::{NUM_ACTIONS, NUM_PLAYERS, NUM_TILE_TYPES};
use csmj_core::vec_env::{StepBatchResult, VecEnv};

type PyStepTuple<'py> = (
    Bound<'py, PyArray3<f32>>,  // actor_obs: [N, ACTOR_OBS_CHANNELS, 27]
    Bound<'py, PyArray3<f32>>,  // oracle_obs: [N, ORACLE_OBS_CHANNELS, 27]
    Bound<'py, PyArray2<bool>>, // action_masks: [N, 88]
    Bound<'py, PyArray1<u8>>,   // current_players: [N]
    Bound<'py, PyArray1<bool>>, // dones: [N]
    Bound<'py, PyArray2<f32>>,  // base_rewards: [N, 4]
    Bound<'py, PyArray2<f32>>,  // eval_rewards: [N, 4]
);

fn pack_batch<'py>(
    py: Python<'py>,
    n: usize,
    res: StepBatchResult,
) -> PyResult<PyStepTuple<'py>> {
    let actor = PyArray1::from_vec(py, res.actor_obs)
        .reshape([n, ACTOR_OBS_CHANNELS, NUM_TILE_TYPES])?;
    let oracle = PyArray1::from_vec(py, res.oracle_obs)
        .reshape([n, ORACLE_OBS_CHANNELS, NUM_TILE_TYPES])?;
    let masks = PyArray1::from_vec(py, res.action_masks).reshape([n, NUM_ACTIONS])?;
    let players = PyArray1::from_vec(py, res.current_players);
    let dones = PyArray1::from_vec(py, res.dones);
    let base_rew = PyArray1::from_vec(py, res.base_rewards).reshape([n, NUM_PLAYERS])?;
    let eval_rew = PyArray1::from_vec(py, res.eval_rewards).reshape([n, NUM_PLAYERS])?;
    Ok((actor, oracle, masks, players, dones, base_rew, eval_rew))
}

#[pyclass]
pub struct PyVecEnv {
    inner: VecEnv,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, base_seed=42, num_threads=8))]
    pub fn new(num_envs: usize, base_seed: u64, num_threads: usize) -> Self {
        Self {
            inner: VecEnv::new(num_envs, base_seed, num_threads),
        }
    }

    pub fn observe<'py>(&self, py: Python<'py>) -> PyResult<PyStepTuple<'py>> {
        let n = self.inner.num_envs();
        let res = py.allow_threads(|| self.inner.observe());
        pack_batch(py, n, res)
    }

    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<PyStepTuple<'py>> {
        let act_vec: Vec<usize> = actions.as_slice()?.iter().map(|&a| a as usize).collect();
        let n = self.inner.num_envs();
        let res = py.allow_threads(|| self.inner.step(&act_vec));
        pack_batch(py, n, res)
    }

    /// Compute heuristic bot actions for all current envs in parallel (for BC bootstrap or eval).
    pub fn heuristic_actions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let acts: Vec<i64> = py.allow_threads(|| {
            let n = self.inner.num_envs();
            let threads = self.inner.num_threads;
            let chunk = (n + threads - 1) / threads;
            let mut out = vec![0i64; n];
            std::thread::scope(|s| {
                for (ec, oc) in self.inner.envs.chunks(chunk).zip(out.chunks_mut(chunk)) {
                    s.spawn(move || {
                        for (env, dst) in ec.iter().zip(oc.iter_mut()) {
                            *dst = choose_heuristic_action(env) as i64;
                        }
                    });
                }
            });
            out
        });
        PyArray1::from_vec(py, acts)
    }
}

#[pymodule]
fn csmj_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("NUM_TILE_TYPES", NUM_TILE_TYPES)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("NUM_PLAYERS", NUM_PLAYERS)?;
    m.add("ACTOR_OBS_CHANNELS", ACTOR_OBS_CHANNELS)?;
    m.add("ORACLE_OBS_CHANNELS", ORACLE_OBS_CHANNELS)?;
    m.add_class::<PyVecEnv>()?;
    Ok(())
}
