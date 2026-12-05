"""Crop foreground instances from a baseline DAOD model's scored COCO predictions."""
if __package__:
    from .crop_bank import main
else:
    from crop_bank import main


if __name__ == "__main__":
    main()
