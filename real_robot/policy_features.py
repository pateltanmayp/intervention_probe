"""pi0.5 policy wrapper that also returns the features the failure detector uses (JAX models only).

Every request samples N action chunks from N noise draws in one batch; the first is the chunk the robot
executes, so behaviour is the same as the plain policy. The response is what pi_study.py reads from the plain
policy (actions, and the per-token hidden state as diagnostics.hidden_final) plus:

    chunks         (N, H, 8)   float32  all N action chunks (absolute joint positions + gripper)
    hidden_mean    (N, 1024)   float16  action-expert final-layer output at the last denoising step, mean over
                                        the action tokens
    hidden_tokens  (H, 1024)   float32  the same per action token, first (executed) sample only
    prefix_mean    (2048,)     float16  PaliGemma output over the image and prompt tokens, masked mean

The prefix is encoded once and its KV cache shared by the N rows, so extra samples only cost denoising steps.
"""

import logging
import time

import einops
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
from openpi.models import pi0
from openpi.shared import nnx_utils


def sample_with_features(self, observation, noise, num_steps=10):
    """`Pi0.sample_actions` for a batch of identical observations, also returning the prefix output and the
    last denoising step's action-token output."""
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]

    first = jax.tree.map(lambda x: x[:1], observation)
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(first)
    prefix_attn_mask = pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    (prefix_out, _), kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
    m = prefix_mask[..., None].astype(prefix_out.dtype)
    prefix_mean = (prefix_out * m).sum(1) / m.sum(1)
    kv_cache = jax.tree.map(lambda x: jnp.broadcast_to(x, (x.shape[0], batch_size, *x.shape[2:])), kv_cache)
    prefix_mask = jnp.broadcast_to(prefix_mask, (batch_size, prefix_mask.shape[1]))

    def step(carry):
        x_t, time, _ = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens], mask=full_attn_mask, positions=positions,
            kv_cache=kv_cache, adarms_cond=[None, adarms_cond],
        )
        hidden = suffix_out[:, -self.action_horizon:]
        return x_t + dt * self.action_out_proj(hidden), time + dt, hidden.astype(jnp.float32)

    width = self.action_out_proj.in_features
    hidden0 = jnp.zeros((batch_size, self.action_horizon, width), jnp.float32)
    x_0, _, hidden = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0, hidden0))
    return x_0, hidden, prefix_mean.astype(jnp.float32)


class FeaturePolicy:
    def __init__(self, policy, samples, example):
        """policy: an openpi Policy (JAX); example: an observation used to find the plain policy's hidden-state
        key(s) and to check that sample 0 reproduces the plain policy."""
        self._p = policy
        self._n = samples
        model = policy._model
        self._shape = (model.action_horizon, model.action_dim)
        type(model).sample_with_features = sample_with_features
        self._sample = nnx_utils.module_jit(model.sample_with_features)
        self._check(example)

    @property
    def metadata(self):
        return self._p.metadata

    def reset(self):
        pass

    def infer(self, obs, *, noise=None):
        inputs = self._p._input_transform(jax.tree.map(lambda x: x, obs))
        batch = jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x)[None], (self._n, *np.shape(x))), inputs)
        self._p._rng, rng = jax.random.split(self._p._rng)
        draws = jax.random.normal(rng, (self._n, *self._shape))
        if noise is not None:      # executed sample's noise given (only for _check)
            draws = draws.at[0].set(jnp.asarray(noise))
        start = time.monotonic()
        actions, hidden, prefix = self._sample(_model.Observation.from_dict(batch), draws)
        actions, hidden, prefix = (np.asarray(a) for a in (actions, hidden, prefix))
        infer_ms = (time.monotonic() - start) * 1000
        chunks = np.stack([self._p._output_transform({"state": np.asarray(inputs["state"]), "actions": a})["actions"]
                           for a in actions])
        return {
            "actions": chunks[0],
            "diagnostics": {"hidden_final": hidden[0]},
            "chunks": chunks.astype(np.float32),
            "hidden_mean": hidden.mean(1).astype(np.float16),
            "hidden_tokens": hidden[0],
            "prefix_mean": prefix[0].astype(np.float16),
            "policy_timing": {"infer_ms": infer_ms},
        }

    def _check(self, example):
        """Same noise for the plain policy and sample 0: actions, and the hidden state if the plain policy
        returns one (diagnostics.hidden_final, with OPENPI_LOG_HIDDEN=1), should agree to bfloat16 precision."""
        noise = np.random.default_rng(0).standard_normal(self._shape).astype(np.float32)
        try:
            ref = self._p.infer(example, noise=noise)
        except TypeError:    # a Policy.infer without the noise argument: nothing to compare
            logging.warning("feature policy check skipped: the plain policy's infer() takes no noise")
            return
        got = self.infer(example, noise=noise)
        msg = (f"feature policy check ({self._n} samples): max |actions - plain| = "
               f"{np.abs(got['actions'] - ref['actions']).max():.4f}")
        ref_hidden = (ref.get("diagnostics") or {}).get("hidden_final")
        if ref_hidden is None:
            msg += f"; the plain policy returns no diagnostics.hidden_final (keys {sorted(ref)})"
        else:
            diff = np.abs(got["hidden_tokens"] - np.asarray(ref_hidden, np.float32)).max()
            msg += f"; max |hidden - plain diagnostics.hidden_final| = {diff:.4f}"
        logging.info(msg)
        logging.info("feature policy: %.0f ms per call", self.infer(example)["policy_timing"]["infer_ms"])
