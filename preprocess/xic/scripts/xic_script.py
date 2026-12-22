"""Extract XICs from one or more YAML configurations and save them as Parquet files."""
import argparse

import yaml

from XIC import XICConfig, XICManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", metavar="YAML", help="One extraction template")
    group.add_argument("--configs", nargs="+", metavar="YAML", help="Reuse the same mzML across tasks")
    parser.add_argument("--output-dir", help="Override General.output_dir for every task")
    parser.add_argument("--dry-run", action="store_true", help="Check input paths and output conflicts")
    args = parser.parse_args()
    try:
        configs = [XICConfig.from_file(p) for p in (args.configs or [args.config])]
        manager = XICManager(configs, output_dir=args.output_dir)
        if args.dry_run:
            for group in manager.build_plan().raw_groups:
                for task in group.tasks:
                    print(f"{task.raw_path} [{task.config.filter}] -> {task.output_path}")
            return
        summary = manager.run()
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Completed {len(summary.results)} outputs, {summary.total_rows} rows "
          f"in {summary.total_seconds:.3f}s", flush=True)


if __name__ == "__main__":
    main()
