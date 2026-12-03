"""New finite mixed route: four persistent spawn workers, true batch four.

Uses the unchanged trajectory validators/progress accounting. M1 has separate
audits and cannot pretend to satisfy a trajectory QC check.
"""
from lerobot.datasets.pretraining_layout import asset_name

import io, json, os
from pathlib import Path
import torch
import trajectory_input as trajectory
from mixed_progress import trajectory_collate
from mixed_join import join, MODEL_KEYS

ROOT = Path(__file__).resolve().parent
M1 = Path(os.environ["D0_TRAIN_DATA_ROOT"])


class MixedWindows(torch.utils.data.Dataset):
    def make_reader(self, root_map):
        from mounted_records import MountedRecords
        return MountedRecords(M1 / asset_name("vision_language/index"), os.environ["D0_M1_RECORD_ROOT"], root_map)

    def __init__(self, close_indices):
        self.trajectory = trajectory.BatchWindows("qualification")
        self.trajectory.close_after_samples = set(close_indices)
        self.reader = None
        self.processor = None
        self.decoder = None

    @property
    def runtime(self):
        return self.trajectory.runtime

    @property
    def original(self):
        return self.trajectory.original

    def publish_error(self, *args):
        return self.trajectory.publish_error(*args)

    def __getitem__(self, row):
        if row["kind"] == "trajectory":
            value = self.trajectory[row["draw"]]
            value["kind"] = "trajectory"
            value["close_worker"] = row["close_worker"]
            return value
        if row["kind"] != "m1":
            raise ValueError("unrecognized task")
        if self.reader is None:
            from lerobot.datasets.vqa_dataset import VQADataset
            from torchvision.transforms import ToTensor
            from native_m1 import NativeM1Pipeline

            catalog = json.loads((M1 / asset_name("vision_language/index") / "CATALOG.json").read_text())
            assert catalog["complete"]
            self.reader = self.make_reader(catalog["root_map"])
            self.decoder = object.__new__(VQADataset)
            self.decoder._to_tensor = ToTensor()
            self.processor = NativeM1Pipeline(
                os.environ["INTERNVLA_QWEN_PATH"]
            )
        from lerobot.datasets.vqa_dataset import llava_to_openai

        sample = self.reader.sample98(
            row["manifest"],
            row["row"],
            decode_image=lambda b: self.decoder._load_image(io.BytesIO(b)),
            convert_conversation=llava_to_openai,
        )
        sample = self.processor(sample)
        sequence_audit = sample["m1_sequence_audit"]
        sample.update(
            egoverse_contract_id=torch.tensor(1),
            wrist_frame_mode_id=torch.tensor(0),
            hand_qc_degraded=torch.tensor(False),
            fast_quality_policy_id=torch.tensor(1),
            action_is_pad=torch.zeros(50, dtype=torch.bool),
        )
        sample = {k: sample[k] for k in MODEL_KEYS}
        sample["m1_sequence_audit"] = sequence_audit
        audit = dict(
            kind="m1",
            manifest=row["manifest"],
            row=row["row"],
            ordinal=row["ordinal"],
            annotationlib_worker_cache=trajectory.annotationlib_receipt(),
            source_write=0,
            sequence=sequence_audit,
        )
        return dict(
            kind="m1", processed=sample, audit=audit, close_worker=row["close_worker"]
        )


def collate(values):
    if len(values) != 4 or any(v["kind"] not in ("trajectory", "m1") for v in values):
        raise ValueError("exact four-item mixed batch required")
    dataset = torch.utils.data.get_worker_info().dataset
    real = [v for v in values if v["kind"] == "trajectory"]
    if len({v["audit"]["sample_index"] for v in real}) != len(real):
        raise ValueError("duplicate trajectory audit identity")
    audits = trajectory_collate(real)["audits"] if real else []
    by_id = {a["sample_index"]: a for a in audits}
    ordered = []
    for value in values:
        if value["kind"] == "trajectory":
            audit = by_id[value["audit"]["sample_index"]]
            assert (
                audit["condition_token_check"]
                and audit["progress_identity_verified"]
                and audit["no_resampling_on_failure"]
            )
            sequence = value["processed"]["trajectory_sequence_audit"]
            assert (
                sequence["protected_prefix_complete"] and not sequence["synthetic_eos"]
            )
            ordered.append(dict(audit, kind="trajectory", trajectory_sequence=sequence))
        else:
            ordered.append(value["audit"])
    from transformers import AutoTokenizer

    if not hasattr(dataset, "tokenizer"):
        dataset.tokenizer = AutoTokenizer.from_pretrained(
            os.environ["INTERNVLA_QWEN_PATH"],
            local_files_only=True,
        )
    batch = join(
        [v["processed"] for v in values],
        pad_token_id=dataset.tokenizer.pad_token_id,
        padding_side=dataset.tokenizer.padding_side,
    )
    if len({v["close_worker"] for v in values}) != 1:
        raise ValueError("batch close flag")
    closed = None
    if values[0]["close_worker"]:
        closed = close_worker(dataset)
    return dict(
        batch=batch,
        audits=ordered,
        worker=torch.utils.data.get_worker_info().id,
        collate_calls=1,
        closed=closed,
    )


def close_worker(dataset):
    receipt = None
    if dataset.original is not None:
        dataset.original.pipeline.close()
        receipt = dataset.original.pipeline.closed_receipt()
    if dataset.reader is not None:
        dataset.reader.close()
    from native_advice import metrics

    live = metrics()["live_owned"]
    assert live == 0, "owned native descriptors must close"
    return dict(passed=True, transport=receipt, native_live=live, m1_closed=True)


def loader(stream, generator=None):
    dataset = MixedWindows([])
    dataset.trajectory.purpose = "formal"
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=stream,
        num_workers=4,
        multiprocessing_context="spawn",
        persistent_workers=True,
        prefetch_factor=2,
        pin_memory=False,
        timeout=120,
        worker_init_fn=trajectory.worker_init,
        collate_fn=collate,
        generator=generator if generator is not None else torch.Generator().manual_seed(42),
    )
