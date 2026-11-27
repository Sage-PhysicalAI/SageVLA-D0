"""Fail-closed contract for stock joint pretraining, never DexJoCo fine-tuning."""

import logging


def _require(condition, message):
    if not condition:
        raise ValueError("PRETRAIN32_CONTRACT: " + message)


def validate_pretrain_config(cfg):
    p, d = cfg.policy, cfg.dataset
    _require(not cfg.resume and not p.pretrained_path, "policy must start fresh without A1.5 base/resume")
    _require((p.max_state_dim, p.max_action_dim, d.max_state_dim, d.max_action_dim) == (32, 32, 32, 32), "state/action must be stock 32/32 throughout")
    _require(not p.gradient_checkpointing, "gradient checkpointing must be disabled")
    _require(d.max_prompt_length == 650, "robot prompt length must be 650")
    _require((p.action_token_min, p.action_token_max) == (248077, 250124), "action IDs changed")
    _require(cfg.batch_size == 16 and cfg.num_workers == 8 and cfg.steps == 600000, "batch/workers/steps changed")
    _require(cfg.save_freq == 5000, "checkpoint cadence changed")
    _require(d.action_mode == "delta" and d.use_external_stats, "delta/stats contract changed")
    _require(cfg.vqa_dataset.weight == 0.15, "VQA sampling weight changed")
    for transform in d.data_transforms.inputs:
        kind = type(transform).__name__
        if kind == "FASTInternVLAA15ActionTokenizerTransformFn":
            _require((transform.max_action_dim, transform.max_action_tokens) == (32, 256), "FAST dimension/length mismatch")
            _require((transform.fast_action_clip_min, transform.fast_action_clip_max) == (-1.0, 1.0), "historical FAST input bounds changed")
        if kind == "PadStateAndActionTransformFn":
            _require((transform.max_state_dim, transform.max_action_dim) == (32, 32), "padding dimensions mismatch")
        if kind == "InternVLAA15ChatProcessorTransformFn":
            _require((transform.max_state_dim, transform.max_length) == (32, 650), "robot processor mismatch")
    processors = [t for t in cfg.vqa_dataset.data_transforms.inputs if type(t).__name__ == "InternVLAA15VQAProcessorTransformFn"]
    _require(len(processors) == 1 and processors[0].max_length == 650, "VQA processor mismatch")
    _require((cfg.optimizer.lr, tuple(cfg.optimizer.betas), cfg.optimizer.weight_decay, cfg.optimizer.grad_clip_norm) == (5e-5, (0.9, 0.95), 0.01, 1.0), "optimizer changed")
    _require((cfg.scheduler.num_warmup_steps, cfg.scheduler.num_decay_steps, cfg.scheduler.peak_lr, cfg.scheduler.decay_lr) == (2000, 600000, 5e-5, 5e-5), "scheduler changed")


def validate_pretrain_model(policy):
    model = policy.model
    backbone = model.qwen3_5_with_expert.qwen3_5
    rows = backbone.get_input_embeddings().weight.shape[0]
    _require(rows > 250124 and backbone.lm_head.weight.shape[0] > 250124, "embedding/head does not cover action interval")
    _require(model.action_in_proj.in_features == 32 and model.action_out_proj.out_features == 32, "action projections are not 32-D")
    if hasattr(model, "state_proj"):
        _require(model.state_proj.in_features == 32, "state projection is not 32-D")
    logging.info("PRETRAIN32_MODEL_PASS initialization=fresh input_embedding_rows=%s action_range=248077:250124 state_dim=32 action_dim=32", rows)
