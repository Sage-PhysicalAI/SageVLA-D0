"""Instance-local evaluation prefix alignment with FAST-only joint training."""

from copy import deepcopy

PROMPT_CONTRACT = "joint98-fast-only-action-prefix-v1"
OUTPUTS = {"action": "Action"}
OLD_SUFFIX = "; Output: <Subtask, Action>"
NEW_SUFFIX = "; Output: <Action>"


class ActionOnlyProcessor:
    """Change only the final directive before the original chat templating."""

    def __init__(self, original, variant):
        if variant not in OUTPUTS:
            raise ValueError("invalid_prompt_variant")
        self.original = original
        self.suffix = "; Output: <" + OUTPUTS[variant] + ">"

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, *args, **kwargs):
        return self.original(*args, **kwargs)

    def apply_chat_template(self, messages, **kwargs):
        if kwargs != {"tokenize": False, "add_generation_prompt": True}:
            raise ValueError("joint_eval_generation_template_required")
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError("joint_eval_system_user_only")
        messages = deepcopy(messages)
        content = messages[1]["content"]
        texts = [item for item in content if item["type"] == "text"]
        if len(texts) != 1 or not texts[0]["text"].endswith(OLD_SUFFIX):
            raise ValueError("joint_eval_directive_seam_changed")
        texts[0]["text"] = texts[0]["text"][: -len(OLD_SUFFIX)] + self.suffix
        return self.original.apply_chat_template(messages, **kwargs)


def action_only_eval(chat, variant):
    """Clone only this chat; retain stock classes and state-validation wrappers."""
    if chat.mode != "eval":
        raise ValueError("evaluation_only_no_training_mutation")
    if isinstance(chat.processor, ActionOnlyProcessor):
        raise ValueError("joint_eval_prompt_already_aligned")
    result = object.__new__(type(chat))
    result.__dict__.update(vars(chat))
    if "original" in vars(chat):
        # StateTextChat keeps all checks, including full98 text and inactive zeros.
        result.original = action_only_eval(chat.original, variant)
    else:
        result.processor = ActionOnlyProcessor(chat.processor, variant)
    return result
