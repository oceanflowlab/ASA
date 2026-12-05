"""Portable benchmark defaults taken from the original MRT evaluation scripts."""

BENCHMARKS = {
    "voc2clip": dict(source_dataset="VOC0712", target_dataset="clipart",
                     num_classes=22, align_img_size=1),
    "voc2water": dict(source_dataset="VOC0712_6", target_dataset="watercolor",
                      num_classes=8, align_img_size=1),
    "sim2city": dict(source_dataset="sim10k", target_dataset="cityscapes_car_only",
                     num_classes=4, align_img_size=0),
    "city2foggy": dict(source_dataset="cityscapes", target_dataset="foggy_cityscapes",
                       num_classes=9, align_img_size=0),
}

# Total validation batch sizes in the unchanged original eval.sh scripts.
# The portable evaluator defaults to 1 to fit shared GPUs; padding can produce
# small numerical differences when batches contain different image sizes.
ORIGINAL_EVAL_BATCH_SIZES = {"voc2clip": 4, "voc2water": 4,
                             "sim2city": 16, "city2foggy": 8}
