"""Produce a self-contained replay of the searches and rational volume checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[2]
OLD = STUDY.parent/"icml_revision_20261220/results"
DATA = STUDY/"results/supplement"
SELECTOR = "eval/algorithm/surrogate_face_befs.py"


def release_source():
    """Extract the three experimental modes from the repository search implementation."""
    s = (REPO/SELECTOR).read_text()
    def omit(first, stop, replacement=""):
        nonlocal s
        i = s.index(first)
        s = s[:i] + replacement + s[s.index(stop,i):]
    omit("def solve_plackett_luce_temp", "def select_face_stratified")
    omit("    selection_rule: str", "    face_cap:", '    selection_rule: str = "face_stratified"\n')
    omit("        # A separate stream", "        try:\n            while frontier")
    omit('                    if self.selection_rule in ("dpp"', '                elif self.mode == "exact_score":',
         '''                    acq, _, mean_fe = self.scorer.score_single_face_mutations(
                        configuration, parent_rest, single_muts, extra_restrictions=extra_rests or None
                    )
''')
    omit('                    elif self.selection_rule in ("top_m",', '                    elif self.selection_rule == "face_stratified":')
    s = s.split("\n\n@dataclass\nclass CyoptGACachedAlgorithm")[0].rstrip()+"\n"
    s = s.replace("weights_only=False","weights_only=True")
    s = s.replace(" and cached GA baseline", "")
    compile(s, SELECTOR, "exec")
    return s.encode()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def package(directory):
    # Reuse the published anonymous environment, original pool and nine frozen networks.
    with ZipFile(OLD/"supplement/cyjump.zip") as old:
        files = {p[7:]:old.read(p) for p in old.namelist() if p.startswith("cyjump/") and
                 (p.startswith("cyjump/weights/") or p[7:] in ("pool.json","environment.yml","requirements.txt"))}
        cfg = json.loads(old.read("cyjump/config.json"))
        reference = json.loads(old.read("cyjump/reference.json"))
    cfg.pop("jitter", None)
    cfg["search"] = dict(pool_size=128,mutations_per_parent=16,selection_rule="face_stratified",face_cap=1)
    for name,entry in cfg["ensembles"].items():
        folder = (STUDY.parent/"zero_shot_prior_20261124/checkpoints/phase4" if name=="volume"
                  else STUDY.parent/"multi_objective_prior_20261129/checkpoints"/entry["objective"]/"r2")
        for member in entry["members"]:
            data = files[member["checkpoint"]]
            assert digest(data) == member["sha256"]
            checkpoint = folder/f"r2_v2_s{member['seed']}.pt"
            if checkpoint.is_file():
                assert data == checkpoint.read_bytes()
    files["config.json"] = (json.dumps(cfg,indent=2)+"\n").encode()
    for pkg, names in {
        "core":"cy_bounded_cache cy_state_history cy_process_runtime cytools_config cy_two_face_data mori_extremal_rays two_face_geometry_v2 two_face_invariant_features",
        "mdp":"cy_rollout cy_state_record cy_geometry_worker cy_graph",
        "eval":"config rollout",
        "eval/algorithm":"base rl cyopt_ga face_mutation",
        "models":"cy_state_surrogate",
    }.items():
        files[pkg+"/__init__.py"] = b""
        for module in names.split():
            path = f"{pkg}/{module}.py"
            files[path] = (REPO/path).read_bytes()
    for path in (REPO/"reward_functions").glob("*.py"):
        files[str(path.relative_to(REPO))] = path.read_bytes()
    files[SELECTOR] = release_source()
    path = "core/cytools_config.py"
    files[path] = files[path].replace(b'"/home/yiranwang/mosek/mosek.lic"',
                                     b'str(Path.home() / "mosek" / "mosek.lic")')
    for filename in ("certificate.py","verify.py"):
        files[filename] = (OLD.parent/"scripts"/filename).read_bytes()
    files["cpu_pyg.py"] = (STUDY.parent/"icml_permutation_20261220/scripts/cpu_pyg.py").read_bytes()
    files["replay.py"] = (STUDY/"scripts/replay.py").read_bytes()
    files["README.md"] = (STUDY/"configs/replay.md").read_bytes()
    for filename in ("instances.csv","starts.jsonl","per_start.csv","volume_repeats.csv","exact_runs.csv"):
        files[filename] = (DATA/filename).read_bytes()
    pool = json.loads(files["pool.json"])
    indices = {tuple(c["dna"]):i for i,c in enumerate(pool["candidates"])}
    assert len(indices) == 128
    for name in cfg["ensembles"]:
        source = OLD/"h35" if name=="volume" else STUDY/f"results/{name}_h35"
        with (source/"queries/quota_r0/p0_s0.jsonl").open() as stream:
            assert json.loads(next(stream))["query"] == 0
            reference[name]["selection"] = [indices[tuple(json.loads(next(stream))["dna"])] for _ in range(16)]
    files["reference.json"] = (json.dumps(reference)+"\n").encode()
    files["SHA256SUMS"] = "".join(f"{digest(data)}  {name}\n" for name,data in sorted(files.items())).encode()
    for name, data in files.items():
        path = directory/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.suffix in (".py",".json",".md",".yml",".txt"):
            assert b"/home/yiranwang" not in data and b"dpp" not in data.lower(), name
        path.write_bytes(data)
    env = dict(os.environ, PYTHONPATH=str(directory),CPU_ONLY_PYG="1",CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable,"replay.py","check"],cwd=directory,env=env,check=True)
    with ZipFile(DATA/"cyjump.zip","w",ZIP_DEFLATED,compresslevel=6) as archive:
        for name, data in sorted(files.items()):
            archive.writestr("cyjump/"+name,data)


if __name__ == "__main__":
    with TemporaryDirectory(dir=STUDY/"results") as temporary:
        package(Path(temporary))
