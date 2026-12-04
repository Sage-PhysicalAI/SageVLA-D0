# SageVLA D0 agent guide

Start here for SageVLA D0 post-training and same-host Flexiv deployment. Run
the documented commands from the repository root.

| Goal | Read in this order |
| --- | --- |
| Prepare private training data | [Training environment](tutorials/installation.md#data-preparation-and-post-training), [data preparation and file formats](posttrain/data-format.md), [training checks](posttrain/README.md#check-before-training) |
| Train or resume Sys1/Sys0 | [Post-training guide and configuration](posttrain/README.md), [Revo2 template](posttrain/configs/sagevla_d0.example.json) or [Wuji template](posttrain/configs/sagevla_d0.wuji.example.json) |
| Load a checkpoint and validate deployment | [Deployment guide](deployment/README.md), [server environment](tutorials/installation.md#model-server), [client environment](tutorials/installation.md#sagevla-d0-client-environment), [interface contract](deployment/interface.md) |
| Build a client or integrate a station | [Deployment interface contract](deployment/interface.md), [Revo2 template](deployment/configs/sagevla_d0.example.json) or [Wuji template](deployment/configs/sagevla_d0.wuji.example.json) |

Use SageVLA-D0-Base (350,000 pretraining updates) to initialize System 1 for task-specific post-training. See the [checkpoint format expected by the training launcher](posttrain/README.md#configure-private-assets).
Task datasets, task prompts, post-training weights, normalization statistics
and station configuration come from the user and belong in private files.
Preserve camera and joint slot order when passing assets between stages.

For training, use the documented one-rank data and weight checks before an
eight-GPU run. For deployment, start with `--mock`. Use `--execute` only when
the user requests physical execution and supplies a calibrated station
configuration. Report the command and the checks actually completed,
including accepted plans and measured rates for a deployment run.

The [post-training launcher](posttrain/train.sh) runs [posttrain/train.py](posttrain/train.py).
Deployment starts from [deployment/serve.py](deployment/serve.py) and
[deployment/client.py](deployment/client.py). The shared policy lives in
[src/lerobot/policies/sagevla_d0](src/lerobot/policies/sagevla_d0).
