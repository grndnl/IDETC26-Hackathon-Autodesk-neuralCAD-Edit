"""Quick sanity check after dataset slimming."""
from src.utils.process_config import load_config
from src.utils.db import DatabaseManager
from src.utils.extract_features import extract_dino
import os.path as osp


def main():
    config = load_config("src/config/edit_192_external.json")
    dbm = DatabaseManager(config)
    print("Schema counts:")
    dbm.print_db_schema_counts()

    brep_count = dbm.breps.count_documents({})
    feature_count = sum(1 for brep in dbm.breps.find() if brep.get("feature_dino"))
    print(f"Breps with feature_dino: {feature_count} / {brep_count}")

    request = dbm.requests.find_one({"modality": "text"})
    if request:
        brep_id = request["brep_start"]
        before = dbm.breps.find_one({"_id": brep_id})
        has_before = bool(before and before.get("feature_dino"))
        frame_path = dbm.get_brep_images(brep_id)
        frame_path = osp.join(dbm.root_dir, frame_path[0]) if frame_path else None
        extract_dino(dbm, config, [{"brep_id": brep_id, "frame_path": frame_path}])
        after = dbm.breps.find_one({"_id": brep_id})
        has_after = bool(after and after.get("feature_dino"))
        print(f"extract_dino idempotent for sample brep: before={has_before}, after={has_after}")

    dbm.close_connection()


if __name__ == "__main__":
    main()
