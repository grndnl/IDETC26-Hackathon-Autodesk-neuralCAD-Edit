import json
import os
import pprint

from mongita import MongitaClientDisk


CONFIG = "src/config/edit_192_external.json"

REQUEST_ID = (
    "4S7JQK6ZQMAD25GL_1758863141.735564"
)


with open(
    CONFIG,
    "r",
    encoding="utf-8",
) as f:
    config = json.load(f)


db = MongitaClientDisk(
    host=os.path.join(
        config["storage_dir"]["path"],
        "mongita_db",
    )
)[
    config["db_name"]
]


request = db["requests"].find_one(
    {
        "_id": REQUEST_ID
    }
)


gt_edit = db["edits"].find_one(
    {
        "request": REQUEST_ID,
        "user": request["user"],
    }
)


print("\nREQUEST")
print(REQUEST_ID)

print("\nGT EDIT")
print(gt_edit["_id"])

print("\nGT BREP")
print(gt_edit["brep_end"])

print("\nEVENT COUNT")
print(
    len(
        gt_edit.get(
            "events",
            [],
        )
    )
)


for i, event in enumerate(
    gt_edit.get(
        "events",
        []
    )
):
    print(
        "\n======================================"
    )

    print(
        "EVENT",
        i
    )

    print(
        "======================================"
    )

    pprint.pp(
        event,
        width=160,
        sort_dicts=False,
    )