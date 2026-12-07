"""Zero-copy ctypes Python binding to the native Rust `csmj_core` shared library.

Exposes the exact same `PyVecEnv` API as PyO3 while requiring zero external Rust crates
and zero per-step buffer reallocations.
"""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path

import numpy as np

NUM_TILE_TYPES = 27
NUM_ACTIONS = 88
NUM_PLAYERS = 4
ACTOR_OBS_CHANNELS = 92
ORACLE_OBS_CHANNELS = 111


def _load_library() -> ctypes.CDLL:
    repo_root = Path(__file__).resolve().parent.parent
    system = platform.system()
    if system == "Windows":
        lib_name = "csmj_core.dll"
    elif system == "Darwin":
        lib_name = "libcsmj_core.dylib"
    else:
        lib_name = "libcsmj_core.so"

    candidates = [
        repo_root / "csmj_core" / "target" / "release" / lib_name,
        repo_root / "csmj_core" / "target" / "debug" / lib_name,
        Path(__file__).resolve().parent / lib_name,
    ]
    for path in candidates:
        if path.exists():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib
    raise FileNotFoundError(
        f"Could not find {lib_name}. Build it with: cd csmj_core && cargo build --release"
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_size_t = ctypes.c_size_t
    c_uint64 = ctypes.c_uint64
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.csmj_vec_new.argtypes = [c_size_t, c_uint64, c_size_t]
    lib.csmj_vec_new.restype = c_void_p

    lib.csmj_vec_free.argtypes = [c_void_p]
    lib.csmj_vec_free.restype = None

    lib.csmj_vec_observe.argtypes = [c_void_p, f32_p, f32_p, u8_p, u8_p]
    lib.csmj_vec_observe.restype = None

    lib.csmj_vec_step.argtypes = [
        c_void_p, i64_p, f32_p, f32_p, u8_p, u8_p, u8_p, f32_p, f32_p,
    ]
    lib.csmj_vec_step.restype = None

    lib.csmj_vec_heuristic_actions.argtypes = [c_void_p, i64_p]
    lib.csmj_vec_heuristic_actions.restype = None

    # Single-game interactive API
    lib.csmj_game_new.argtypes = [c_uint64, c_size_t]
    lib.csmj_game_new.restype = c_void_p

    lib.csmj_game_free.argtypes = [c_void_p]
    lib.csmj_game_free.restype = None

    lib.csmj_game_step.argtypes = [c_void_p, c_size_t]
    lib.csmj_game_step.restype = ctypes.c_int32

    lib.csmj_game_observe.argtypes = [c_void_p, ctypes.c_int32, f32_p, f32_p, u8_p]
    lib.csmj_game_observe.restype = ctypes.c_int32

    lib.csmj_game_heuristic_action.argtypes = [c_void_p]
    lib.csmj_game_heuristic_action.restype = ctypes.c_int64

    lib.csmj_game_state_json.argtypes = [c_void_p, ctypes.c_int32, ctypes.c_uint8, u8_p, c_size_t]
    lib.csmj_game_state_json.restype = c_size_t


_LIB = _load_library()


class PyVecEnv:
    """High-speed multi-threaded Changsha Mahjong VecEnv backed by native Rust `csmj_core`."""

    def __init__(self, num_envs: int, base_seed: int = 42, num_threads: int = 8) -> None:
        self.num_envs = int(num_envs)
        self._ptr = _LIB.csmj_vec_new(self.num_envs, int(base_seed), int(num_threads))
        if not self._ptr:
            raise RuntimeError("Failed to allocate native csmj_core VecEnv")

        # Pre-allocated contiguous buffers (zero per-step allocation!)
        self._actor_obs = np.empty((self.num_envs, ACTOR_OBS_CHANNELS, NUM_TILE_TYPES), dtype=np.float32)
        self._oracle_obs = np.empty((self.num_envs, ORACLE_OBS_CHANNELS, NUM_TILE_TYPES), dtype=np.float32)
        self._masks_u8 = np.empty((self.num_envs, NUM_ACTIONS), dtype=np.uint8)
        self._masks_bool = self._masks_u8.view(np.bool_)
        self._players = np.empty((self.num_envs,), dtype=np.uint8)
        self._dones_u8 = np.empty((self.num_envs,), dtype=np.uint8)
        self._dones_bool = self._dones_u8.view(np.bool_)
        self._base_rew = np.zeros((self.num_envs, NUM_PLAYERS), dtype=np.float32)
        self._eval_rew = np.zeros((self.num_envs, NUM_PLAYERS), dtype=np.float32)
        self._heur_acts = np.empty((self.num_envs,), dtype=np.int64)

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _LIB.csmj_vec_free(ptr)
            self._ptr = None

    def observe(self):
        self._dones_u8.fill(0)
        self._base_rew.fill(0.0)
        self._eval_rew.fill(0.0)
        _LIB.csmj_vec_observe(
            self._ptr,
            self._actor_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._oracle_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._masks_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._players.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return (
            self._actor_obs,
            self._oracle_obs,
            self._masks_bool,
            self._players,
            self._dones_bool,
            self._base_rew,
            self._eval_rew,
        )

    def step(self, actions: np.ndarray):
        acts = np.ascontiguousarray(actions, dtype=np.int64)
        if acts.shape != (self.num_envs,):
            raise ValueError(f"Expected actions shape ({self.num_envs},), got {acts.shape}")
        _LIB.csmj_vec_step(
            self._ptr,
            acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self._actor_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._oracle_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._masks_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._players.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._dones_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._base_rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._eval_rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return (
            self._actor_obs,
            self._oracle_obs,
            self._masks_bool,
            self._players,
            self._dones_bool,
            self._base_rew,
            self._eval_rew,
        )

    def heuristic_actions(self) -> np.ndarray:
        _LIB.csmj_vec_heuristic_actions(
            self._ptr,
            self._heur_acts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        return self._heur_acts.copy()


class PyGame:
    """Single-game interactive wrapper for Human-vs-AI Web Table & Replay Analysis."""

    def __init__(self, seed: int = 42, dealer: int = 0) -> None:
        self._ptr = _LIB.csmj_game_new(int(seed), int(dealer))
        if not self._ptr:
            raise RuntimeError("Failed to allocate native GameState")
        self._actor_obs = np.empty((ACTOR_OBS_CHANNELS, NUM_TILE_TYPES), dtype=np.float32)
        self._oracle_obs = np.empty((ORACLE_OBS_CHANNELS, NUM_TILE_TYPES), dtype=np.float32)
        self._mask_u8 = np.empty((NUM_ACTIONS,), dtype=np.uint8)
        self._mask_bool = self._mask_u8.view(np.bool_)
        self._json_buf = (ctypes.c_uint8 * 32768)()

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _LIB.csmj_game_free(ptr)
            self._ptr = None

    def step(self, action_id: int) -> bool:
        return bool(_LIB.csmj_game_step(self._ptr, int(action_id)))

    def observe(self, viewer: int = -1):
        seat = int(
            _LIB.csmj_game_observe(
                self._ptr,
                int(viewer),
                self._actor_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._oracle_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )
        return seat, self._actor_obs.copy(), self._oracle_obs.copy(), self._mask_bool.copy()

    def heuristic_action(self) -> int:
        return int(_LIB.csmj_game_heuristic_action(self._ptr))

    def state_json(self, viewer: int = 0, reveal_all: bool = False) -> str:
        need = int(
            _LIB.csmj_game_state_json(
                self._ptr,
                int(viewer),
                1 if reveal_all else 0,
                self._json_buf,
                len(self._json_buf),
            )
        )
        if need > len(self._json_buf):
            self._json_buf = (ctypes.c_uint8 * (need + 1024))()
            need = int(
                _LIB.csmj_game_state_json(
                    self._ptr,
                    int(viewer),
                    1 if reveal_all else 0,
                    self._json_buf,
                    len(self._json_buf),
                )
            )
        return bytes(self._json_buf[:need]).decode("utf-8")
