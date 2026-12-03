import csv

import numpy as np
import pytest
from PIL import Image

from scripts.visualize import render


def test_render_saved_maps_and_missing_archive(tmp_path):
    run = tmp_path / "runs" / "experiment"
    data = tmp_path / "data"
    image = data / "bottle/test/good/000.png"
    image.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(image)
    maps = run / "bottle/maps/test/good"
    maps.mkdir(parents=True)
    np.save(maps / "000.npy", np.full((4, 5), 0.25, dtype=np.float32))
    with (run / "bottle/prediction_index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "label", "orig_h", "orig_w"])
        writer.writeheader()
        writer.writerow(dict(sample_id="bottle/test/good/000.png", label=0, orig_h=4, orig_w=5))
    ids = ["bottle/test/good/000.png"]
    output = tmp_path / "figures"
    assert render(run, data, "bottle", ids, output) == 1
    assert len(list(output.glob("*.png"))) == 1
    with pytest.raises(FileExistsError):
        render(run, data, "bottle", ids, output)
    (maps / "000.npy").unlink()
    with pytest.raises(FileNotFoundError, match="归档"):
        render(run, data, "bottle", ids, output)
