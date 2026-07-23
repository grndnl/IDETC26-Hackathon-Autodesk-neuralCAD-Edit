"""Trim the hackathon dataset for distribution (48 text tasks, paper-matching features)."""
import os
import os.path as osp
import shutil

from src.utils.args import parse_args
from src.utils.process_config import load_config
from src.utils.db import DatabaseManager


def remove_empty_dirs(root_dir, relative_dirs):
    for rel in relative_dirs:
        abs_path = osp.join(root_dir, rel)
        if not osp.isdir(abs_path):
            continue
        if not os.listdir(abs_path):
            os.rmdir(abs_path)
            print(f"Removed empty directory: {abs_path}")
        else:
            shutil.rmtree(abs_path)
            print(f"Removed directory: {abs_path}")


def main():
    args = parse_args()
    config = load_config(args.config)
    dbm = DatabaseManager(config)

    print("Before slimming:")
    dbm.print_db_schema_counts()

    dbm.compact_breps_to_referenced()
    dbm.remove_brep_extension_files("smt")
    dbm.remove_brep_extension_files("f3d")
    dbm.cleanup_orphan_files()

    # Drop legacy collections through mongita so the db metadata is updated too
    # (a bare rmtree of the collection dir leaves them in list_collection_names()).
    dbm.drop_legacy_collection("breps_v2")
    for name in ("cots", "rankings"):
        if name in dbm.db.list_collection_names() and dbm.db[name].count_documents({}) == 0:
            dbm.drop_legacy_collection(name)

    print("\nAfter slimming:")
    dbm.print_db_schema_counts()

    brep_count = dbm.breps.count_documents({})
    feature_count = sum(1 for brep in dbm.breps.find() if brep.get("feature_dino"))
    print(f"Breps with feature_dino: {feature_count} / {brep_count}")

    root = dbm.root_dir
    dbm.close_connection()

    # Remove empty/unused directories LAST, once the DB connection is closed, so that
    # DatabaseManager.make_dirs() cannot recreate them on a subsequent init.
    remove_empty_dirs(root, [
        "model_cots",
        "model_rankings",
        "model_edits",
        osp.join("export", "frame_videos"),
        "export",
        "frames",
    ])


if __name__ == "__main__":
    main()
