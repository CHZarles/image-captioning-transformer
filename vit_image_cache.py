import os
from io import BytesIO

import requests
from PIL import Image, UnidentifiedImageError


FLICKR_FARMS = (1, 6, 9)
FLICKR_SERVER = 65535


def build_flickr_candidate_urls(image_info):
    filename = image_info["filename"]
    photo_name, _ = os.path.splitext(filename)
    photo_id, secret = photo_name.split("_", 1)
    return [
        f"https://farm{farm}.staticflickr.com/{FLICKR_SERVER}/{photo_id}_{secret}.jpg"
        for farm in FLICKR_FARMS
    ]


def ensure_local_image(
    image_info,
    image_cache_dir,
    retries=3,
    timeout=15,
    request_get=requests.get,
):
    os.makedirs(image_cache_dir, exist_ok=True)

    local_path = os.path.join(image_cache_dir, image_info["filename"])
    if os.path.exists(local_path):
        return local_path

    urls = build_flickr_candidate_urls(image_info)
    for _ in range(retries):
        for url in urls:
            try:
                response = request_get(url, timeout=timeout)
                if response.status_code != 200:
                    continue

                image = Image.open(BytesIO(response.content)).convert("RGB")
                image.save(local_path)
                return local_path
            except (OSError, ValueError, UnidentifiedImageError, requests.RequestException):
                continue

    return None
