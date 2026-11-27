"""Action chunk inference and the DexJoCo OpenPI websocket transport."""
import asyncio
import json
from pathlib import Path

import numpy as np
import torch
from .dexjoco98 import simulator_action, state98
from .image_pipeline import collate98
from .vendor import msgpack_numpy


class TaskPolicy:
    @torch.no_grad()
    def infer(self, observation: dict) -> dict:
        raw = np.asarray(observation["state"], dtype=np.float32)
        if raw.shape != (self.metadata["native_state_dim"],) or not np.isfinite(raw).all():
            raise ValueError("incorrect_native_observation")
        task = observation.get("prompt")
        if not isinstance(task, str) or not 0 < len(task) <= 2048:
            raise ValueError("invalid_task_prompt")
        state = torch.from_numpy(raw.copy())
        converted = state98(state, self.robot_type)
        sample = {
            **converted,
            "action": torch.zeros(50, 98),
            "action_mask": converted["state_mask"].expand(50, 98),
            "robot_type": self.robot_type,
            "task": task,
        }
        images = []
        for key in self.camera_keys:
            value = np.asarray(observation[key])
            if value.shape != (224, 224, 3) or value.dtype != np.uint8:
                raise ValueError("expected_real224_rgb_uint8:" + key)
            images.append(torch.from_numpy(value.copy()).permute(2, 0, 1).float() / 255)
        batch = {
            key: value.cuda()
            for key, value in collate98([self.pipeline.encode_images(sample, images)]).items()
        }
        prediction = self.policy.predict_action_chunk(batch).cpu()[0]
        if prediction.shape != (50, 98) or not torch.isfinite(prediction).all():
            raise ValueError("invalid_model_action_chunk")
        physical = self.pipeline.normalization.transform(
            "action", prediction, sample["action_mask"], inverse=True
        )
        actions = simulator_action(physical, state, self.robot_type).float().numpy()
        if actions.shape != (50, self.metadata["native_action_dim"]) or not np.isfinite(actions).all():
            raise ValueError("invalid_physical_policy_output")
        return {"actions": actions}


async def serve(policy: TaskPolicy, host: str, port: int, ready: Path):
    import websockets.asyncio.server

    lock = asyncio.Lock()
    packer = msgpack_numpy.Packer()

    async def handler(connection):
        await connection.send(packer.pack(policy.metadata))
        async for message in connection:
            if not isinstance(message, bytes):
                await connection.close(code=1003, reason="binary msgpack required")
                return
            try:
                observation = msgpack_numpy.unpackb(message)
                async with lock:
                    response = await asyncio.to_thread(policy.infer, observation)
                await connection.send(packer.pack(response))
            except Exception as error:
                await connection.send(type(error).__name__ + ": " + str(error)[:1000])
                await connection.close(code=1011)
                return

    async with websockets.asyncio.server.serve(handler, host, port, max_size=16 * 1024 * 1024, max_queue=2):
        ready.write_text(json.dumps({"host": host, "port": port, "metadata": policy.metadata}))
        await asyncio.Future()
