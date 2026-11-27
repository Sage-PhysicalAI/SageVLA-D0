"""Original mixed pipeline plus isolated v203 source services, true BS4."""

import importlib.util
import os
from pathlib import Path
import torch
import trajectory_input as trajectory
from mixed_progress import trajectory_collate
from mixed_join import join
from source_service import request

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "frozen_mixed_input", ROOT.parent / "formal64-v1/mixed_input64.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

# Change exactly the reader import; all frozen record/decode/processor logic stays intact.
import inspect
import textwrap
_reader_source = textwrap.dedent(inspect.getsource(base.MixedWindows.__getitem__))
_reader_before = 'from mounted_records import MountedRecords'
_reader_after = 'from gpfs_m1_reader import MountedRecords'
assert _reader_source.count(_reader_before) == 1
_reader_scope = dict(base.__dict__)
exec(compile(_reader_source.replace(_reader_before, _reader_after),
             '<v6-gpfs-m1-reader-only>', 'exec'), _reader_scope)
base.MixedWindows.__getitem__ = _reader_scope['__getitem__']


class MixedWindows(base.MixedWindows):
    def __getitem__(self, row):
        from stall_probe import current, input_identity
        with current().operation('getitem', input_identity(row)):
            return self._original_getitem(row)

    def _original_getitem(self, row):
        if row["kind"] == "m1" or row["draw"]["component"].startswith("original:"):
            return super().__getitem__(row)
        d = row["draw"]
        name = d["component"].removeprefix("GR00T:")
        packet = dict(
            ordinal=d["valid_window_ordinal"],
            profile=d["profile"],
            sample_index=d["sample_index"],
        )
        r = request(Path(os.environ["PT_FORMAL_TELEMETRY"]) / "v210", name, packet)
        assert r["request"] == packet and r["detail"]["source"] == name
        out = r["processed"]
        seq = out["trajectory_sequence_audit"]
        state = out["state_text_audit"]
        assert (
            seq["protected_prefix_complete"]
            and not seq["synthetic_eos"]
            and seq["kept_tokens"] <= 1536
        )
        assert state["full_state_visible"] and state["state_dimensions"] == 98
        assert tuple(out["action"].shape) == (50, 98) and tuple(
            out["state_mask"].shape
        ) == (98,)
        audit = dict(
            kind="trajectory",
            adapter="v210",
            sample_index=d["sample_index"],
            component=d["component"],
            valid_window_ordinal=d["valid_window_ordinal"],
            profile=d["profile"],
            source_write=0,
            source_service_pid=r["pid"],
            no_resampling_on_failure=True,
            source_service_timing=r["service_timing"],
            source_cache=r["cache"],
            trajectory_sequence=seq,
            state_text=state,
            source=r["detail"],
        )
        return dict(
            kind="trajectory",
            processed=out,
            audit=audit,
            close_worker=row["close_worker"],
        )


def worker_init(worker):
    from stall_probe import install
    probe = install(os.environ['PT_STALL_ROOT'], 'worker', int(os.environ['RANK']), worker)
    with probe.operation('worker_init', {}):
        trajectory.worker_init(worker)


def collate(values):
    from stall_probe import current
    with current().operation('collate', {}):
        return original_collate(values)


def original_collate(values):
    if len(values) != 4:
        raise ValueError("true BS4")
    dataset = torch.utils.data.get_worker_info().dataset
    old = [
        v
        for v in values
        if v["kind"] == "trajectory" and v["audit"].get("adapter") != "v210"
    ]
    audited = trajectory_collate(old)["audits"] if old else []
    by_id = {a["sample_index"]: a for a in audited}
    ordered = []
    for v in values:
        if v["kind"] == "trajectory" and v["audit"].get("adapter") != "v210":
            a = by_id[v["audit"]["sample_index"]]
            assert all(
                a[k]
                for k in (
                    "condition_token_check",
                    "progress_identity_verified",
                    "no_resampling_on_failure",
                )
            )
            ordered.append(
                dict(
                    a,
                    kind="trajectory",
                    trajectory_sequence=v["processed"]["trajectory_sequence_audit"],
                )
            )
        else:
            ordered.append(v["audit"])
    if not hasattr(dataset, "tokenizer"):
        from transformers import AutoTokenizer

        dataset.tokenizer = AutoTokenizer.from_pretrained(
            "/path/to/private-resource",
            local_files_only=True,
        )
    batch = join(
        [v["processed"] for v in values],
        pad_token_id=dataset.tokenizer.pad_token_id,
        padding_side=dataset.tokenizer.padding_side,
    )
    assert len({v["close_worker"] for v in values}) == 1
    closed = base.close_worker(dataset) if values[0]["close_worker"] else None
    return dict(
        batch=batch,
        audits=ordered,
        worker=torch.utils.data.get_worker_info().id,
        collate_calls=1,
        closed=closed,
    )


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
        timeout=180,
        worker_init_fn=worker_init,
        collate_fn=collate,
        generator=generator
        if generator is not None
        else torch.Generator().manual_seed(42),
    )
