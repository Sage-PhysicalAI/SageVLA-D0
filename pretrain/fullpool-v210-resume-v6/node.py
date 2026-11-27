"""Eight owned eight-GPU nodes; scoped topology only, unchanged owned reaper."""
import importlib.util, inspect, json, os, socket, sys, shutil
from pathlib import Path
from contract import ROOT, PRIVATE, R, RECIPE, atomic, capacity


def main():
    node = int(sys.argv[1]); nodes = RECIPE["world_size"] // 8
    assert 0 <= node < nodes
    assert json.loads((ROOT / "PREPARED.json").read_text())["formal_launch_admitted"]
    old = R / "formal-ego98-production-v19"
    sys.path.insert(0, str(old))
    from gpu_visibility import prepare_visible
    from admission import runtime_admission
    prepare_visible(os.environ)
    resource = runtime_admission()
    assert resource["cpu_quota_cores"] is None or resource["cpu_quota_cores"] >= 108
    assert resource["memory_limit_bytes"] >= 640 * 2**30 and os.path.ismount("/path/to/private-resource")
    assert Path("/dev/infiniband").is_dir() and os.environ.get("NCCL_IB_DISABLE", "0") != "1"
    # Both immutable indexes and packs must resolve onto GPFS before model loading.
    import stat
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields = line.split(); split = fields.index('-')
        mounts.append((fields[4], fields[split+1]))
    for name in ('manifest-index-v2', 'full-pack-v2'):
        path = Path(os.environ.get("D0_TRAIN_DATA_ROOT", "/path/to/private-resource")) / name
        assert not path.is_symlink() and path.resolve(strict=True) == path
        matching = [(p, fs) for p, fs in mounts if str(path) == p or str(path).startswith(p.rstrip('/') + '/')]
        assert max(matching, key=lambda x: len(x[0]))[1] == 'gpfs'
        info = (path / 'index.sqlite').lstat()
        assert stat.S_ISREG(info.st_mode) and info.st_size > 0
    atomic(ROOT / f'NODE{node}_M1_GPFS.json', dict(passed=True,
        row_index='manifest-index-v2', pack_root='full-pack-v2',
        no_mount_access=True, no_write=True, before_model_load=True), exclusive=True)
    capacity(remaining_saves=80); os.environ["PT_M1_RELEASE"] = str(PRIVATE)
    spec = importlib.util.spec_from_file_location("elastic_owned_lifecycle", old / "node_supervisor.py")
    owner = importlib.util.module_from_spec(spec); spec.loader.exec_module(owner)
    from segment_phase import retirement_aware_channels
    from stall_probe import diagnostic_channels
    owner.StackChannels = diagnostic_channels(retirement_aware_channels(owner.StackChannels), ROOT)
    original_env = owner.rank_environment
    def rank_environment(*args):
        return dict(original_env(*args), WORLD_SIZE=str(RECIPE["world_size"]))
    owner.rank_environment = rank_environment
    source = inspect.getsource(owner.rendezvous)
    assert source.count("nodes=8") == 1 and source.count("'formal64-owned-v12',8,8") == 1
    source = source.replace("nodes=8", f"nodes={nodes}").replace("'formal64-owned-v12',8,8", f"'formal64-owned-v12',{nodes},8")
    exec(compile(source, "<elastic-node-rendezvous>", "exec"), owner.__dict__)
    host = socket.gethostbyname(socket.gethostname()); port = None
    if node == 0:
        with socket.socket() as sock:
            sock.bind((host, 0)); port = sock.getsockname()[1]
    rv = owner.rendezvous(ROOT, node, host, port)
    result = owner.supervise(ROOT, node, [sys.executable, "-B", str(ROOT / "train.py")],
        resource, rv["master_addr"], rv["master_port"], deadline=3888000)
    owned = json.loads((ROOT / f"NODE{node}_OWNED_PATHS.json").read_text())
    absent = {k: not os.path.lexists(owned[k]) for k in ("ram", "trace", "scratch")}
    progress = Path("/dev/shm") / ("pt-progress-" + PRIVATE.name)
    if result["groups_closed"] and progress.exists():
        assert not progress.is_symlink() and progress.parent == Path("/dev/shm")
        shutil.rmtree(progress)
    absent["private_progress"] = not os.path.lexists(progress)
    atomic(ROOT / f"NODE{node}_FINAL_OWNED.json", dict(node=node,
        passed=result["passed"] and all(absent.values()), groups_closed=result["groups_closed"],
        owned_paths_absent=absent, owned_cache_bytes=0 if all(absent.values()) else None), exclusive=True)
    return 0 if result["passed"] and all(absent.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
