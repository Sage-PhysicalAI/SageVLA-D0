"""Small static transform registry; YAML never evaluates Python code."""
from copy import deepcopy
import re
import unicodedata

import numpy as np
import pyarrow as pa

TRANSFORMS = {
    "resize": ({"cameras": "all", "interpolation": "bilinear", "fit": "letterbox", "intrinsics": {}}, ("width", "height")),
    "color_space": ({"cameras": "all"}, ("target",)),
    "swap_red_blue": ({"cameras": "all"}, ()),
    "prompt": ({"mode": "normalize", "mapping": {}, "on_error": "error"}, ("target_language",)),
    "derive": ({"stage": "output", "params": {}}, ("function", "inputs", "output", "shape", "dtype")),
}


def _difference(inputs, params, timestamps):
    a = np.asarray(inputs[0], dtype=float)
    result = np.empty_like(a)
    result[0] = params.get("initial", 0.0)
    result[1:] = np.diff(a, axis=0)
    if params.get("normalize_time", False) and len(a) > 1:
        dt = np.diff(timestamps)
        if not np.isfinite(dt).all() or (dt <= 0).any():
            raise ValueError("Derivative requires valid timestamps")
        result[1:] /= dt.reshape((-1,) + (1,) * (a.ndim - 1))
    return result


DERIVED = {
    "select": (lambda inputs, p, ts: np.asarray(inputs[0]).reshape(len(ts), -1)[:, p["dims"]], {"dims"}),
    "difference": (_difference, {"initial", "normalize_time"}),
    "norm": (lambda inputs, p, ts: np.linalg.norm(np.asarray(inputs[0]).reshape(len(ts), -1), axis=1, keepdims=True), set()),
    "concat": (lambda inputs, p, ts: np.concatenate([np.asarray(x).reshape(len(ts), -1) for x in inputs], axis=1), set()),
}


def validate_transforms(dataset):
    from .config import ConfigError, keys, choice, number, strings
    transforms = dataset.setdefault("transforms", [])
    if not isinstance(transforms, list):
        raise ConfigError("transforms must be a list")
    outputs, prompt_count = set(), 0
    for transform in transforms:
        keys(transform, ["name", "params"], "transform")
        name = transform.get("name")
        if name not in TRANSFORMS:
            raise ConfigError(f"Unknown transform: {name}")
        defaults, required = TRANSFORMS[name]
        p = transform.setdefault("params", {})
        keys(p, [*defaults, *required], "transform." + name)
        for key in required:
            if key not in p:
                raise ConfigError(f"{name}: missing {key}")
        for key, value in defaults.items():
            p.setdefault(key, deepcopy(value))
        if name in {"resize", "color_space", "swap_red_blue"}:
            if "images" not in dataset["schema"]:
                raise ConfigError(f"{name} requires schema.images color_space and pixel_range")
            if p["cameras"] != "all":
                strings(p["cameras"], name + ".cameras")
                if not p["cameras"]:
                    raise ConfigError(f"{name}: cameras cannot be empty")
        if name == "resize":
            number(p["width"], "resize.width", 2, integer=True)
            number(p["height"], "resize.height", 2, integer=True)
            if p["width"] % 2 or p["height"] % 2:
                raise ConfigError("H.264 output width and height must be even")
            choice(p["interpolation"], ["nearest", "bilinear", "bicubic", "area"], "resize.interpolation")
            choice(p["fit"], ["stretch", "letterbox", "crop"], "resize.fit")
            if not isinstance(p["intrinsics"], dict) or any(not isinstance(x, str) for x in p["intrinsics"].values()):
                raise ConfigError("resize.intrinsics must map camera names to 3x3 matrix fields")
        if name == "color_space":
            choice(p["target"], ["RGB", "BGR"], "color_space.target")
        if name == "prompt":
            prompt_count += 1
            if prompt_count > 1:
                raise ConfigError("Only one prompt transform per dataset is supported")
            if not isinstance(p["target_language"], str) or not p["target_language"]:
                raise ConfigError("prompt.target_language must be explicit")
            choice(p["mode"], ["normalize", "mapping"], "prompt.mode")
            choice(p["on_error"], ["error", "keep_original"], "prompt.on_error")
            if not isinstance(p["mapping"], dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in p["mapping"].items()):
                raise ConfigError("prompt.mapping must map strings to nonempty strings")
            if p["mode"] == "normalize" and p["target_language"] not in {"zh", "zh-CN", "Chinese"}:
                raise ConfigError("Built-in normalization supports Chinese; use mode: mapping for translation")
        if name == "derive":
            if p["function"] not in DERIVED:
                raise ConfigError(f"Unknown derived function: {p['function']}")
            keys(p["params"], DERIVED[p["function"]][1], "derive.params")
            strings(p["inputs"], "derive.inputs")
            if not p["inputs"] or (p["function"] != "concat" and len(p["inputs"]) != 1):
                raise ConfigError("Derived function requires one input, or multiple for concat")
            if p["function"] == "select":
                dims = p["params"].get("dims")
                if not isinstance(dims, list) or not dims or any(type(d) is not int or d < 0 for d in dims):
                    raise ConfigError("derive select requires nonnegative dims")
            if not isinstance(p["output"], str) or not p["output"] or p["output"] in outputs:
                raise ConfigError("Derived output names must be unique nonempty strings")
            outputs.add(p["output"])
            choice(p["stage"], ["check", "output"], "derive.stage")
            if not isinstance(p["shape"], list) or not p["shape"] or any(type(x) is not int or x < 1 for x in p["shape"]):
                raise ConfigError("derive.shape must be positive dimensions")
            try:
                dtype = np.dtype(p["dtype"])
            except TypeError as exc:
                raise ConfigError("Invalid derived dtype") from exc
            if dtype.kind not in "biuf":
                raise ConfigError("Derived dtype must be numeric")


def derived_feature(transform):
    p = transform["params"]
    return {"dtype": p["dtype"], "shape": p["shape"], "names": None}


def apply_derived(table, transforms, stage):
    ts = np.asarray(table["timestamp"].to_pylist(), dtype=float).reshape(-1)
    for transform in transforms:
        if transform["name"] != "derive" or transform["params"]["stage"] != stage:
            continue
        p = transform["params"]
        inputs = [np.asarray(table[key].to_pylist()) for key in p["inputs"]]
        value = np.asarray(DERIVED[p["function"]][0](inputs, p["params"], ts), dtype=p["dtype"])
        if value.shape != (len(table), *p["shape"]):
            raise ValueError(f"{p['output']}: derived shape {value.shape}, expected {(len(table), *p['shape'])}")
        if not np.isfinite(value).all():
            raise ValueError(f"{p['output']}: derived values are nonfinite")
        table = table.append_column(p["output"], pa.array(value.tolist(), type=arrow_type(p["dtype"], p["shape"])))
    return table


def arrow_type(dtype, shape):
    result = pa.from_numpy_dtype(np.dtype(dtype))
    for size in reversed(shape):
        result = pa.list_(result, size)
    return result


def prepare_prompts(dataset, tasks):
    config = next((t["params"] for t in dataset["transforms"] if t["name"] == "prompt"), None)
    result, rows = {}, []
    for text in sorted(set(tasks.values())):
        error = None
        translated = text
        if config:
            try:
                if config["mode"] == "mapping":
                    translated = config["mapping"][text]
                else:
                    translated = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()
                    if not re.search(r"[\u3400-\u9fff]", translated):
                        raise ValueError("Chinese normalization requires Chinese input; use mapping to translate")
            except (KeyError, ValueError) as exc:
                if config["on_error"] == "error":
                    raise ValueError(f"Prompt conversion failed for {text!r}: {exc}") from exc
                error = str(exc)
                translated = text
            rows.append({"original": text, "result": translated, "target_language": config["target_language"], "error": error})
        result[text] = translated
    return result, rows


def resize_geometry(width, height, target_width, target_height, fit):
    if fit == "stretch":
        return target_width, target_height, target_width / width, target_height / height, 0, 0
    scale = min(target_width / width, target_height / height) if fit == "letterbox" else max(target_width / width, target_height / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    ox = (target_width - w) // 2
    oy = (target_height - h) // 2
    return w, h, w / width, h / height, ox, oy


def transform_image(image, camera, transforms, input_color):
    import cv2
    color = input_color
    geometry = np.eye(3)
    for transform in transforms:
        if transform["name"] not in {"resize", "color_space", "swap_red_blue"}:
            continue
        p = transform["params"]
        if p["cameras"] != "all" and camera not in p["cameras"]:
            continue
        if transform['name'] == 'swap_red_blue':
            # Repair already encoded swapped channels while retaining the encoder
            # pixel convention; color_space alone intentionally preserves colors.
            image = image[..., ::-1]
            continue
        if transform["name"] == "color_space":
            if p["target"] != color:
                image = image[..., ::-1]
            color = p["target"]
            continue
        height, width = image.shape[:2]
        w, h, sx, sy, ox, oy = resize_geometry(width, height, p["width"], p["height"], p["fit"])
        interpolation = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC, "area": cv2.INTER_AREA}[p["interpolation"]]
        resized = cv2.resize(image, (w, h), interpolation=interpolation)
        if p["fit"] == "letterbox":
            image = np.zeros((p["height"], p["width"], 3), dtype=np.uint8)
            image[oy:oy + h, ox:ox + w] = resized
        elif p["fit"] == "crop":
            image = resized[-oy:-oy + p["height"], -ox:-ox + p["width"]]
        else:
            image = resized
        geometry = np.array([[sx, 0, ox], [0, sy, oy], [0, 0, 1]]) @ geometry
    return np.ascontiguousarray(image), color, geometry


def update_intrinsics(table, transforms, camera_shapes):
    from .config import ConfigError
    for transform in transforms:
        if transform["name"] != "resize":
            continue
        p = transform["params"]
        for camera, field in p["intrinsics"].items():
            height, width = camera_shapes[camera][:2]
            w, h, sx, sy, ox, oy = resize_geometry(width, height, p["width"], p["height"], p["fit"])
            matrix = np.asarray(table[field].to_pylist())
            if matrix.shape[1:] != (3, 3):
                raise ConfigError(f"{field}: camera intrinsics must be a 3x3 matrix")
            matrix = np.array([[sx, 0, ox], [0, sy, oy], [0, 0, 1]]) @ matrix
            table = table.set_column(table.column_names.index(field), field, pa.array(matrix.tolist(), type=table[field].type))
        for camera in camera_shapes:
            if p["cameras"] == "all" or camera in p["cameras"]:
                camera_shapes[camera] = (p["height"], p["width"], 3)
    return table
