#!/usr/bin/env python3
"""π0.5 LIBERO policy server that batches concurrent requests on the GPU.

Speaks the openpi websocket protocol, so ``openpi_client.WebsocketClientPolicy``
clients work unchanged. Uses the openpi policy's own transforms and model; each
batch element gets its own noise sample. Run with the openpi venv::

    XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 ~/openpi/.venv/bin/python batched_policy_server.py --port 8001
"""

import argparse
import asyncio
import concurrent.futures
import queue
import threading

import jax
import jax.numpy as jnp
import numpy as np
import websockets.asyncio.server as _server
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.shared import download
from openpi.training import config as _config
from openpi_client import msgpack_numpy

BATCH_SIZES = (1, 2, 4, 8, 16, 32)


class BatchedPolicy:
    def __init__(self, seed: int):
        self.policy = policy_config.create_trained_policy(
            _config.get_config("pi05_libero"), download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero")
        )
        self.rng = jax.random.key(seed)
        # Compile every batch size (and grab cuBLAS workspace) before sim clients take GPU memory.
        dummy = self.policy._input_transform({
            "observation/image": np.zeros((224, 224, 3), np.uint8),
            "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
            "observation/state": np.zeros(8, np.float32),
            "prompt": "warm up",
        })
        for size in BATCH_SIZES:
            self._infer([dummy] * size)
        self.requests = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            items = [self.requests.get()]
            while len(items) < BATCH_SIZES[-1] and not self.requests.empty():
                items.append(self.requests.get())
            try:
                for (_, fut, loop), out in zip(items, self._infer([i[0] for i in items])):
                    loop.call_soon_threadsafe(fut.set_result, out)
            except Exception as exc:
                for _, fut, loop in items:
                    loop.call_soon_threadsafe(fut.set_exception, exc)

    def _infer(self, inputs):
        size = next(b for b in BATCH_SIZES if b >= len(inputs))
        padded = inputs + [inputs[-1]] * (size - len(inputs))
        batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *padded)
        self.rng, key = jax.random.split(self.rng)
        res = self.policy._sample_actions(key, _model.Observation.from_dict(batch))
        actions = np.asarray(res[0] if isinstance(res, tuple) else res)
        states = np.asarray(batch["state"])
        return [
            self.policy._output_transform({"state": states[i], "actions": actions[i]}) for i in range(len(inputs))
        ]


async def serve(policy: BatchedPolicy, port: int):
    pool = concurrent.futures.ThreadPoolExecutor(16)

    async def handler(ws):
        packer = msgpack_numpy.Packer()
        await ws.send(packer.pack(policy.policy.metadata))
        loop = asyncio.get_running_loop()
        async for message in ws:
            obs = msgpack_numpy.unpackb(message)
            inputs = await loop.run_in_executor(pool, policy.policy._input_transform, obs)
            fut = loop.create_future()
            policy.requests.put((inputs, fut, loop))
            await ws.send(packer.pack(await fut))

    async with _server.serve(handler, "0.0.0.0", port, compression=None, max_size=None) as server:
        print(f"serving on port {port}", flush=True)
        await server.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    asyncio.run(serve(BatchedPolicy(args.seed), args.port))


if __name__ == "__main__":
    main()
