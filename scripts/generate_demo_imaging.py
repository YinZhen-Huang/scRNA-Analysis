from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.draw import disk
from tifffile import imwrite


def write_demo_imaging(output_dir: Path) -> Path:
    rng = np.random.default_rng(2026)
    output_dir.mkdir(parents=True, exist_ok=True)

    height, width = 256, 256
    image = np.zeros((4, height, width), dtype=np.float32)
    marker_profiles = [
        (0.95, 0.18, 0.12),
        (0.18, 0.95, 0.18),
        (0.14, 0.18, 0.95),
    ]

    for index in range(105):
        center_y = int(rng.integers(24, height - 24))
        center_x = int(rng.integers(24, width - 24))
        radius = int(rng.integers(5, 11))
        cell_type = index % len(marker_profiles)
        rr, cc = disk((center_y, center_x), radius, shape=(height, width))
        image[0, rr, cc] += rng.uniform(0.75, 1.15)
        for channel_offset, weight in enumerate(marker_profiles[cell_type], start=1):
            image[channel_offset, rr, cc] += rng.uniform(0.75, 1.2) * weight

        halo_rr, halo_cc = disk((center_y, center_x), radius + 4, shape=(height, width))
        image[1:, halo_rr, halo_cc] += rng.uniform(0.02, 0.08)

    for channel in range(image.shape[0]):
        image[channel] = gaussian_filter(image[channel], sigma=1.0)
        image[channel] += rng.normal(0.03, 0.012, size=(height, width))
        image[channel] = np.clip(image[channel], 0, None)
        image[channel] /= max(float(image[channel].max()), 1e-6)

    output_path = output_dir / "demo_fluorescence_dapi_cd3_cd68_epcam.tif"
    imwrite(output_path, (image * 65535).astype(np.uint16), photometric="minisblack")
    return output_path


if __name__ == "__main__":
    path = write_demo_imaging(Path("scrna_studio_data") / "demo")
    print(path.resolve())
