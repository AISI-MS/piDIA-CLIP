"""Filter entrapment candidates against one or more target libraries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq
import yaml


def canonicalize_il(sequences):
    """Normalize lookup keys only. The original XIC peptide stays unchanged."""
    return pc.replace_substring(pc.cast(sequences, pa.string()), "I", "L")


def library_batches(path):
    if path.suffix.lower() == ".parquet":
        source = pq.ParquetFile(path)
        names = source.schema_arrow.names
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            names = next(csv.reader(stream, delimiter="\t"))
    if "Stripped.Sequence" not in names:
        raise ValueError(f"Missing Stripped.Sequence in {path}")
    columns = ["Stripped.Sequence"] + (["Decoy"] if "Decoy" in names else [])
    if path.suffix.lower() == ".parquet":
        return source.iter_batches(columns=columns, use_threads=False)
    return arrow_csv.open_csv(
        path, parse_options=arrow_csv.ParseOptions(delimiter="\t"),
        convert_options=arrow_csv.ConvertOptions(include_columns=columns),
    )


def load_reference(paths):
    """Use the union of target sequences, excluding library decoys."""
    chunks = []
    for path in paths:
        for batch in library_batches(path):
            if "Decoy" in batch.schema.names:
                batch = batch.filter(pc.equal(pc.cast(batch["Decoy"], pa.int64()), 0))
            keys = pc.utf8_trim_whitespace(pc.drop_null(batch["Stripped.Sequence"]))
            keys = keys.filter(pc.not_equal(keys, ""))
            chunks.append(pc.unique(canonicalize_il(keys)))
    reference = pc.unique(pa.chunked_array(chunks, type=pa.string()))
    if not len(reference):
        raise ValueError(f"No target sequences in {paths}")
    return reference


def filter_table(table, reference):
    keys = canonicalize_il(table["peptide"])
    absent = pc.invert(pc.is_in(keys, value_set=reference))
    selected = pc.and_(pc.equal(table["label"], 1), pc.and_(pc.is_valid(keys), absent))
    filtered = table.filter(selected)
    index = filtered.schema.get_field_index("label")
    field = filtered.schema.field(index)
    return filtered.set_column(index, field, pa.repeat(pa.scalar(0, field.type), len(filtered)))


def process_file(paths, reference, batch_size):
    source, output = paths
    file = pq.ParquetFile(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".entrapment-") as staging:
        temporary = Path(staging) / "output.partial"
        with pq.ParquetWriter(temporary, file.schema_arrow, compression="zstd") as writer:
            for batch in file.iter_batches(batch_size=batch_size, use_threads=False):
                table = filter_table(pa.Table.from_batches([batch]), reference)
                writer.write_table(table)
                count += len(table)
        # Reserve the name exclusively, including on filesystems without hard links.
        output.touch(exist_ok=False)
        try:
            os.replace(temporary, output)
        except OSError:
            output.unlink(missing_ok=True)
            raise
    return source, output, file.metadata.num_rows, count


def plan(path):
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Expected a YAML configuration file")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    general = config["General"]
    workers, batch_size = general.get("workers", 1), general.get("batch_size", 1024)
    if any(type(n) is not int or n <= 0 for n in (workers, batch_size)):
        raise ValueError("workers and batch_size must be positive integers")
    report = (path.parent / general["report_path"]).resolve()
    if report.suffix.lower() != ".csv" or os.path.lexists(report):
        raise ValueError(f"Choose a new CSV report path: {report}")
    datasets = config["Datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Datasets must be a nonempty list")
    groups = []
    outputs = set()
    inputs = {(path.parent / d["input_dir"]).resolve() for d in datasets}
    for dataset in datasets:
        source_dir = (path.parent / dataset["input_dir"]).resolve()
        dest = (path.parent / dataset["output_dir"]).resolve()
        if dest in inputs:
            raise ValueError(f"Keep unfiltered XIC files separate from training data: {dest}")
        libraries = dataset["libraries"]
        if not isinstance(libraries, list) or not libraries:
            raise ValueError("libraries must be a nonempty list of target library paths")
        libraries = [(path.parent / p).resolve() for p in libraries]
        for lib in libraries:
            if not lib.is_file():
                raise FileNotFoundError(lib)
        tasks = []
        for source in sorted(source_dir.glob("*.infopos.rtinfo.intinfo.v8.parquet")):
            schema = pq.read_schema(source)
            if ((schema.metadata or {}).get(b"xic_schema_version") != b"8.1"
                    or not {"label", "peptide"}.issubset(schema.names)):
                raise ValueError(f"Expected XIC 8.1 with label and peptide: {source}")
            output = dest / source.with_suffix(".libfilter.fix.target.t2d.parquet").name
            if output in outputs or os.path.lexists(output):
                raise FileExistsError(f"Output collision: {output}")
            outputs.add(output)
            tasks.append((source, output))
        if not tasks:
            raise ValueError(f"No infopos XIC 8.1 files found in {source_dir}")
        groups.append((dataset["name"], libraries, tasks))
    return report, workers, batch_size, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Write results. Default only previews paths.")
    args = parser.parse_args()
    report, workers, batch_size, groups = plan(args.config.resolve())
    if not args.execute:
        for name, libraries, tasks in groups:
            print(f"{name} reference libraries:", *libraries)
            for source, output in tasks:
                print(f"{source} -> {output}")
        return
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", newline="", encoding="utf-8") as stream, ThreadPoolExecutor(workers) as pool:
        writer = csv.writer(stream)
        writer.writerow(["species", "source", "output", "input_rows", "output_rows"])
        for name, libraries, tasks in groups:
            reference = load_reference(libraries)
            jobs = [pool.submit(process_file, paths, reference, batch_size) for paths in tasks]
            for job in jobs:
                result = job.result()
                writer.writerow((name, *result))
                stream.flush()
                print(f"{name} {result[1]} ({result[3]} of {result[2]} rows)", flush=True)


if __name__ == "__main__":
    main()
