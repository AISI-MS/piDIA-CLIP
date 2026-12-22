#!/usr/bin/env python3
"""Build a DIA-NN-compatible target library from refined DIA-CLIP reports.

Default: validate and print a plan. Pass --execute to build a new version.
Uses the supplied inference project's completion signature and parent-index code.
"""
import argparse
from contextlib import contextmanager
import datetime
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / 'engine'))
from CandidatePolicy import BY_MODE

pa.set_cpu_count(4)
pa.set_io_thread_count(4)

LOG = logging.getLogger("library_builder")
COLUMNS = ["Precursor.Id", "Modified.Sequence", "Precursor.Charge", "Stripped.Sequence",
           "Decoy", "piDIA-CLIP.Q.Value", "piDIA-CLIP.PEP", "Quantity.Quality",
           "parent_index", "parent_family", "Protein.Ids"]
KEY = ["Modified.Sequence", "Precursor.Charge"]
FRAGMENT_KEY = ["Precursor.Id", "Fragment.Type", "Fragment.Charge",
                "Fragment.Series.Number", "Fragment.Loss.Type"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_config(path, output_override=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    require(isinstance(cfg, dict), "Configuration must be a YAML mapping")
    for field in ["source_project", "jobs_file", "output_dir"]:
        cfg[field] = str(Path(cfg[field]).expanduser().resolve())
    if output_override:
        cfg["output_dir"] = str(Path(output_override).expanduser().resolve())
    require(cfg.get("mode") in BY_MODE, "Unknown candidate mode")
    require(cfg.get("q_column") == "piDIA-CLIP.Q.Value", "Use the refined DIA-CLIP q column")
    cfg["q_threshold"] = float(cfg["q_threshold"])
    require(0 < cfg["q_threshold"] <= 1, "q_threshold must be in (0, 1]")
    require(isinstance(cfg.get("runs"), list) and len(cfg["runs"]) > 0,
            "Explicit donor run list is required; no automatic donor expansion")
    require(len(set(cfg["runs"])) == len(cfg["runs"]), "Duplicate donor run")
    rt = cfg["rt_check"]
    require(0 < float(rt["anchor_q"]) <= cfg["q_threshold"], "Invalid RT anchor threshold")
    require(int(rt["min_common_anchors"]) > 0, "Invalid minimum anchor count")
    require(float(rt["max_abs_median"]) > 0 and float(rt["max_p95_absolute"]) > 0,
            "RT bounds must be positive")
    out = Path(cfg["output_dir"])
    project = Path(cfg["source_project"])
    require(out != project and project not in out.parents,
            "Output must be separate from the source inference project")
    return cfg


def runtime(cfg):
    scripts = Path(cfg["source_project"])
    require((scripts / "State.py").is_file(), "Source inference project not found")
    sys.path.insert(0, str(scripts))
    from Args import Args
    from State import signature, completed, identity
    from Refinement.Parents import compact_index
    return Args, signature, completed, identity, compact_index


def resolve_donors(cfg, rt):
    Args, signature, completed, identity, _ = rt
    jobs = json.loads(Path(cfg["jobs_file"]).read_text())
    chosen = []
    for run in cfg["runs"]:
        matches = [j for j in jobs if j["run"] == run and j["mode"] == cfg["mode"]]
        require(len(matches) == 1, f"{run}: expected one job in requested mode")
        job = matches[0]
        args = Args(job["config"])
        policy = BY_MODE[cfg["mode"]]
        expected_source = policy.source
        require(args.get_config("Input", "candidate_source") == expected_source,
                f"{run}: wrong candidate source")
        require(all(Path(x).is_file() for x in job["inputs"]), f"{run}: missing source inputs")
        source_out = Path(job["out_dir"])
        require(completed(source_out / "complete.json", signature(args, "results")),
                f"{run}: source completion signature invalid")
        report = source_out / 'calibrated.parquet'
        _, library_key = policy.columns(policy.target)
        library = Path(args.get_config("Infer", library_key)).resolve()
        require(report.is_file() and library.is_file(), f"{run}: missing report/library")
        require(set(COLUMNS) <= set(pq.ParquetFile(report).schema_arrow.names),
                f"{run}: required refined report columns missing")
        snapshots = [identity(x) for x in [report, library, Path(job["config"]), source_out / "complete.json"]]
        chosen.append(dict(run=run, report=report, library=library, snapshots=snapshots,
                           config=Path(job["config"]), source_out=source_out,
                           target_version=policy.target))
    # Stable order fixes the reference run and floating-point-independent tie resolution.
    chosen.sort(key=lambda x: x["run"])
    return chosen


def check_inputs_unchanged(donors, rt):
    Args, signature, completed, identity, _ = rt
    for donor in donors:
        for before in donor["snapshots"]:
            require(identity(before["path"]) == before, f"Input changed during build: {before['path']}")
        require(completed(donor["source_out"] / "complete.json",
                          signature(Args(donor["config"]), "results")),
                f"Source job changed during build: {donor['run']}")


def select_precursors(cfg, donors):
    observations = []
    audits = []
    for donor in donors:
        table = ds.dataset(donor["report"]).to_table(
            columns=COLUMNS + ["Candidate.Source.Version"], filter=(ds.field("Decoy") == 0) &
            (ds.field(cfg["q_column"]) <= cfg["q_threshold"]))
        frame = table.to_pandas()
        require(frame["Candidate.Source.Version"].astype(str).eq(donor["target_version"]).all(),
                f"{donor['run']}: target version mismatch")
        require(len(frame) > 0, f"{donor['run']}: no eligible target precursors")
        require(not frame["Precursor.Id"].duplicated().any(), "Duplicate precursor in source report")
        require(not frame[KEY + ["Precursor.Id", "Stripped.Sequence"]].isna().any().any(),
                "Null precursor identity")
        values = frame[["piDIA-CLIP.Q.Value", "piDIA-CLIP.PEP"]].to_numpy()
        require(np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all(),
                "Invalid source q/PEP")
        frame["donor_run"] = donor["run"]
        frame["donor_library"] = str(donor["library"])
        observations.append(frame)
        audits.append(dict(run=donor["run"], eligible=len(frame), input_identities=donor["snapshots"]))
        LOG.info("ELIGIBLE %s %d", donor["run"], len(frame))
    all_selected = pd.concat(observations, ignore_index=True)
    unique = all_selected.drop_duplicates(KEY + ["Precursor.Id"])
    require(not unique.duplicated(KEY).any() and not unique.duplicated("Precursor.Id").any(),
            "Precursor.Id and modified sequence/charge are not one-to-one")
    best = (all_selected.sort_values(
        ["piDIA-CLIP.PEP", "piDIA-CLIP.Q.Value", "Quantity.Quality", "donor_run"],
        ascending=[True, True, False, True], kind="stable")
        .drop_duplicates(KEY).copy())
    best["support_runs"] = best["Precursor.Id"].map(all_selected.groupby("Precursor.Id").size())
    best = best.sort_values("Precursor.Id", kind="stable").reset_index(drop=True)
    best["new_parent_index"] = np.arange(len(best), dtype=np.int64)
    return all_selected, best, observations, audits


def check_rt(cfg, donors, observations):
    tables = {}
    for donor, selected in zip(donors, observations):
        ids = selected.loc[selected["piDIA-CLIP.Q.Value"] <= cfg["rt_check"]["anchor_q"], "Precursor.Id"]
        frame = ds.dataset(donor["library"]).to_table(
            columns=["Precursor.Id", "RT"],
            filter=(ds.field("Decoy") == 0) & ds.field("Precursor.Id").isin(ids.tolist())).to_pandas()
        require(frame.groupby("Precursor.Id")["RT"].nunique(dropna=False).le(1).all(),
                f"{donor['run']}: inconsistent within-precursor RT")
        tables[donor["run"]] = frame.drop_duplicates("Precursor.Id").set_index("Precursor.Id")["RT"]
    reference = donors[0]["run"]
    result = []
    for donor in donors:
        common = pd.concat([tables[donor["run"]].rename("x"), tables[reference].rename("y")], axis=1).dropna()
        require(len(common) >= (1 if len(donors) == 1 else cfg["rt_check"]["min_common_anchors"]), "Insufficient shared RT anchors")
        delta = (common.x - common.y).to_numpy()
        require(np.isfinite(delta).all(), "Non-finite RT residual")
        median, p95 = float(np.median(delta)), float(np.quantile(np.abs(delta), .95))
        require(abs(median) < cfg["rt_check"]["max_abs_median"] and p95 < cfg["rt_check"]["max_p95_absolute"],
                f"{donor['run']}: RT scale disagreement, median={median}, p95={p95}")
        result.append(dict(run=donor["run"], reference=reference, anchors=len(common),
                           median_difference=median, p95_absolute_difference=p95,
                           action="retain donor empirical aligned library RT"))
    return result


def assemble_library(donors, best):
    blocks = []
    for donor in donors:
        selected = best.loc[best.donor_run == donor["run"]]
        if selected.empty:
            continue
        wanted = selected["Precursor.Id"].tolist()
        frame = ds.dataset(donor["library"]).to_table(
            filter=(ds.field("Decoy") == 0) & ds.field("Precursor.Id").isin(wanted)).to_pandas()
        require(set(frame["Precursor.Id"]) == set(wanted), "Missing selected donor fragment blocks")
        meta = frame[["Precursor.Id", *KEY, "Stripped.Sequence", "Protein.Ids"]].drop_duplicates()
        require(not meta["Precursor.Id"].duplicated().any(), "Inconsistent precursor metadata in fragment block")
        joined = meta.merge(selected[["Precursor.Id", *KEY, "Stripped.Sequence", "Protein.Ids"]],
                            on="Precursor.Id", validate="one_to_one", suffixes=("_lib", "_report"))
        for col in KEY + ["Stripped.Sequence"]:
            require((joined[col + "_lib"] == joined[col + "_report"]).all(), f"Library/report mismatch: {col}")
        canon = lambda s: ";".join(sorted(set(str(s).split(";")) - {""}))
        require((joined["Protein.Ids_lib"].fillna("").map(canon) ==
                 joined["Protein.Ids_report"].fillna("").map(canon)).all(), "Library/report protein mismatch")
        frame["_fragment_order"] = frame.groupby("Precursor.Id", sort=False).cumcount()
        frame["Protein.Ids"] = frame["Protein.Ids"].fillna("").map(canon)
        for col in ["Q.Value", "Peptidoform.Q.Value", "PG.Q.Value"]:
            frame[col] = np.float32(0)  # Import placeholders, not calibrated FDR.
        frame["Flags"] = np.int64(0)
        frame = frame.drop(columns=["Fragment.Score", "Source.Id", "Trace"], errors="ignore")
        blocks.append(frame)
        LOG.info("FRAGMENTS %s %d", donor["run"], len(frame))
    frame = pd.concat(blocks, ignore_index=True).sort_values(
        ["Precursor.Id", "_fragment_order"], kind="stable").drop(columns="_fragment_order")
    require(frame["Precursor.Id"].nunique() == len(best) and frame.Decoy.eq(0).all(), "Invalid target library")
    require(not frame.duplicated(FRAGMENT_KEY).any(), "Duplicate fragment annotation")
    for col in ["Precursor.Mz", "Product.Mz", "RT", "Relative.Intensity"]:
        require(np.isfinite(frame[col]).all(), f"Invalid {col}")
    require(frame["Precursor.Mz"].gt(0).all() and frame["Product.Mz"].gt(0).all(), "Nonpositive m/z")
    require(frame["Relative.Intensity"].ge(0).all() and
            frame.groupby("Precursor.Id")["Relative.Intensity"].max().gt(0).all(), "Invalid fragment intensity")
    # pandas can promote DIA-NN string fields to Arrow large_string on re-export.
    # DIA-NN 2.0 expects 32-bit string offsets even for small project libraries.
    schema = pa.schema([
        f.with_type(pa.string()) if pa.types.is_large_string(f.type) else f
        for f in pq.ParquetFile(donors[0]["library"]).schema_arrow if f.name in frame.columns
    ])
    require(set(schema.names) == set(frame.columns), "Unexpected library columns")
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False).replace_schema_metadata(None)
    require(all(table[c].null_count == 0 for c in table.column_names), "Null in required DIA-NN library field")
    return table


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "build.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (out / "build.complete.json").exists(),
                "Output is frozen. Choose a new --output-dir; completed libraries are never overwritten.")
        require(not (out / "project.target.parquet").exists(),
                "An incomplete library exists. Preserve it and choose a new output directory.")
        yield


def compare_reference(path, reference, out):
    result = dict(reference=str(reference), equal_schema=False, equal_values=False)
    a, b = pq.ParquetFile(path), pq.ParquetFile(reference)
    require(a.metadata.num_rows == b.metadata.num_rows, "Reference row count differs")
    require(a.schema_arrow.equals(b.schema_arrow, check_metadata=False), "Reference schema differs")
    result["equal_schema"] = True
    for left, right in zip(a.iter_batches(batch_size=65536), b.iter_batches(batch_size=65536)):
        require(left.equals(right), "Reference fragment values/order differ")
    result.update(equal_values=True, rows=a.metadata.num_rows,
                  output_sha256=sha256(path), reference_sha256=sha256(reference))
    write_json(out / "reference_comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--execute", action="store_true", help="Build; without this flag validate/plan only")
    parser.add_argument("--output-dir", help="New output version directory")
    parser.add_argument("--compare-reference", type=Path, help="Require exact schema/row/order equality to a library")
    cli = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(cli.config, cli.output_dir)
    rt = runtime(cfg)
    donors = resolve_donors(cfg, rt)
    LOG.info("Validated %d donors; q <= %s; output=%s", len(donors), cfg["q_threshold"], cfg["output_dir"])
    if not cli.execute:
        print(json.dumps(dict(action="plan only", runs=[x["run"] for x in donors], config=cfg), indent=2))
        return
    out = Path(cfg["output_dir"])
    with output_lock(out):
        handler = logging.FileHandler(out / "build.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(handler)
        write_json(out / "resolved_config.json", cfg)
        all_selected, best, observations, audits = select_precursors(cfg, donors)
        alignment = check_rt(cfg, donors, observations)
        table = assemble_library(donors, best)
        best.to_parquet(out / "precursor_provenance.parquet", index=False)
        all_selected.to_parquet(out / "eligible_observations.parquet", index=False)
        write_json(out / "rt_alignment_audit.json", alignment)
        path = out / "project.target.parquet"
        temp = out / "project.target.building.parquet"
        pq.write_table(table, temp, compression="snappy", use_dictionary=False)
        require(pq.ParquetFile(temp).schema_arrow.equals(table.schema), "Parquet schema round-trip mismatch")
        temp.replace(path)
        index, audit = rt[4](path, out / "cache/parent_index")
        parents = pd.read_parquet(index)
        require(parents.parent_precursor.tolist() == best["Precursor.Id"].tolist(), "Parent index mismatch")
        if cli.compare_reference:
            compare_reference(path, cli.compare_reference, out)
        check_inputs_unchanged(donors, rt)
        artifacts = [path, out / "precursor_provenance.parquet", out / "eligible_observations.parquet",
                     out / "rt_alignment_audit.json", out / "resolved_config.json", index, audit]
        receipt = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       donor_count=len(donors), mode=cfg["mode"], target_source_version=donors[0]["target_version"],
                       removed_source_fields=["Fragment.Score", "Source.Id", "Trace"],
                       threshold=cfg["q_threshold"], q_column=cfg["q_column"],
                       precursors=len(best), fragments=len(table), donors=audits,
                       library=rt[3](path), sha256=sha256(path), parent_index=str(index),
                       parent_index_audit=str(audit), artifacts=[rt[3](x) for x in artifacts],
                       builder_sha256=sha256(__file__),
                       input_q_fields="zero import placeholders; not calibrated library/protein FDR",
                       runtime_import_validation="Not performed by builder; validate actual search report target/decoy mappings before rescoring")
        write_json(out / "build.complete.json", receipt)
        LOG.info("LIBRARY_COMPLETE precursors=%d fragments=%d sha256=%s", len(best), len(table), receipt["sha256"])


if __name__ == "__main__":
    main()
