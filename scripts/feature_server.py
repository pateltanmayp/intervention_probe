"""pi0.5 policy server that also returns the policy's internal features (run with the openpi venv).

Every request samples N action chunks from N noise draws in one batch. The first is the
chunk the robot executes; the response adds, as float16:

    hidden_mean    (N, 1024)  action-expert final-layer output, mean over the action tokens,
                              at the last denoising step (the paper's `hidden_final`)
    hidden_tokens  (H, 1024)  the same per action token, first sample only
    prefix_mean    (2048,)    PaliGemma output over the image and prompt tokens, masked mean
    chunks         (N, H, 8)  all N action chunks (absolute joint positions + gripper)

    .venv/bin/python ../../scripts/feature_server.py --port 8000 --samples 6
"""

import argparse
import logging
import time

import einops
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
from openpi.models import pi0
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.shared import nnx_utils
from openpi.training import config as _config


def sample_with_features(self, rng, observation, num_steps=10):
    """`Pi0.sample_actions`, also returning the prefix output and the last step's suffix output.
    All batch rows hold the same observation, so the prefix is encoded once and its KV cache shared."""
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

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
    def __init__(self, policy, samples):
        self._p = policy
        self._n = samples
        model = policy._model
        type(model).sample_with_features = sample_with_features
        self._sample = nnx_utils.module_jit(model.sample_with_features)

    @property
    def metadata(self):
        return self._p.metadata

    def reset(self):
        pass

    def infer(self, obs):
        inputs = self._p._input_transform(jax.tree.map(lambda x: x, obs))
        batch = jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x)[None], (self._n, *np.shape(x))), inputs)
        self._p._rng, rng = jax.random.split(self._p._rng)
        start = time.monotonic()
        actions, hidden, prefix = self._sample(rng, _model.Observation.from_dict(batch))
        actions, hidden, prefix = (np.asarray(a) for a in (actions, hidden, prefix))
        infer_ms = (time.monotonic() - start) * 1000
        chunks = np.stack([self._p._output_transform({"state": np.asarray(inputs["state"]), "actions": a})["actions"]
                           for a in actions])
        return {
            "actions": chunks[0],
            "chunks": chunks.astype(np.float32),
            "hidden_mean": hidden.mean(1).astype(np.float16),
            "hidden_tokens": hidden[0].astype(np.float16),
            "prefix_mean": prefix[0].astype(np.float16),
            "policy_timing": {"infer_ms": infer_ms},
        }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--config", default="pi05_droid_jointpos")
    p.add_argument("--dir", default="gs://openpi-assets-simeval/pi05_droid_jointpos")
    args = p.parse_args()
    policy = policy_config.create_trained_policy(_config.get_config(args.config), args.dir)
    fp = FeaturePolicy(policy, args.samples)
    websocket_policy_server.WebsocketPolicyServer(fp, host="127.0.0.1", port=args.port, metadata=fp.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
