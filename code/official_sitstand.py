"""Run the pinned Pollen Robotics SitStand actor using its embedded normalization."""

from hashlib import sha256
from pathlib import Path

import torch

REVISION = "236d1835b03ac7b45d962efbf2fe3a6940206112"
URL = f"https://huggingface.co/pollen-robotics/microduck-policies/resolve/{REVISION}/alpha_sitstand.onnx"
DIGEST = "a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254"


def load_native_actor(data, checkpoint, device):
    """Read the original RSL-RL MLP and running stats without importing its optimizer."""
    from model import ActorCritic

    params = Path(checkpoint).parent / "params" / "env.yaml"
    if (
        not params.is_file()
        or "mjlab_microduck.tasks.mdp.SitStandCommand " not in params.read_text()
    ):
        raise ValueError("无法确认原生训练任务，请保留同目录的 params/env.yaml 坐站配置")
    state = data["actor_state_dict"]
    actor = ActorCritic.build_mlp(61, (512, 256, 128), 14)
    actor.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
    mean = state["obs_normalizer._mean"].to(device)
    scale = state["obs_normalizer._std"].to(device) + 0.01
    actor.eval().to(device)

    class NativePolicy:
        def act_inference(self, obs):
            return actor((obs - mean) / scale)

    step = int(data["infos"]["env_state"]["common_step_counter"])
    return (
        NativePolicy(),
        int(data["iter"]) + 1,
        {
            "task": "Mjlab-SitStand-Flat-MicroDuck",
            "env_steps": step,
            "num_steps_per_env": 24,
        },
    )


class OfficialSitStand:
    def __init__(self, path):
        import onnx
        import onnxruntime as ort

        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError(f"仅支持已验证的坐站模型 {URL}")
        model = onnx.load_model_from_string(raw)
        # The exported MLP has batch size 1. All layers are batch independent.
        for entry in [*model.graph.input, *model.graph.output]:
            entry.type.tensor_type.shape.dim[0].dim_param = "batch"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )

    def act_inference(self, obs):
        (actions,) = self.session.run(["actions"], {"obs": obs.detach().cpu().numpy()})
        return torch.from_numpy(actions).to(obs.device)
