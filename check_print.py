"""Compare the embedded model raster in the five-page PDF with the PNG. Needs pikepdf."""

from pathlib import Path

import numpy as np
import pikepdf
from PIL import Image

with pikepdf.open("print.pdf") as pdf:
    assert len(pdf.pages) == 5
    page = pdf.pages[0]
    assert list(page.MediaBox) == [0, 0, 612, 792]
    (image,) = page.get_images().values()
    assert str(image.ColorSpace) == "/DeviceGray" and image.BitsPerComponent == 8
    assert image.Width == image.Height == 2304
    cells = np.frombuffer(image.read_bytes(), np.uint8).reshape(192, 12, 192, 12)
    png = np.asarray(Image.open(Path("cat.png")))
    np.testing.assert_array_equal(
        cells, np.broadcast_to(png[:, None, :, None], cells.shape)
    )
    print("Page 1 matches cat.png at all 36,864 cells, each repeated 12 × 12 times.")
