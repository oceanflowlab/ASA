"""Attach existing target validation COCO to a generated MRT dataset.

This creates an evaluation annotation file only. Target validation images stay
in place; their filenames become relative to the generated JPEGImages folder.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dataset", type=Path, required=True)
    parser.add_argument("--target-annotations", type=Path, required=True,
                        help="Existing target validation COCO JSON")
    parser.add_argument("--target-images", type=Path, required=True,
                        help="Directory relative to which target COCO filenames resolve")
    args = parser.parse_args(argv)
    # Keep the selected dataset names and relative topology across symlinks.
    generated = Path(os.path.abspath(args.generated_dataset))
    image_root = generated / "JPEGImages"
    if not image_root.is_dir():
        raise ValueError("Generated JPEGImages directory does not exist: " + str(image_root))
    output = generated / "annotations" / (generated.name + "_val_cocostyle.json")
    if output.exists():
        raise FileExistsError("Validation annotation already exists: " + str(output))
    coco = json.loads(args.target_annotations.read_text())
    if not {"images", "annotations", "categories"} <= coco.keys() or not coco["images"]:
        raise ValueError("Expected a nonempty target validation COCO dataset")
    for image in coco["images"]:
        target_image = Path(os.path.abspath(args.target_images / image["file_name"]))
        if not target_image.is_file():
            raise FileNotFoundError(str(target_image))
        image["file_name"] = os.path.relpath(str(target_image), str(image_root))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(coco, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print("Attached %d validation images / %d annotations to %s" %
          (len(coco["images"]), len(coco["annotations"]), output))


if __name__ == "__main__":
    main()
