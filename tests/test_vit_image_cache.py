import tempfile
import unittest
from pathlib import Path

from vit_image_cache import build_flickr_candidate_urls, ensure_local_image


class FlickrImageCacheHelpersTest(unittest.TestCase):
    def test_build_flickr_candidate_urls_returns_expected_farms(self):
        image_info = {"filename": "2513260012_03d33305cf.jpg"}

        urls = build_flickr_candidate_urls(image_info)

        self.assertEqual(
            urls,
            [
                "https://farm1.staticflickr.com/65535/2513260012_03d33305cf.jpg",
                "https://farm6.staticflickr.com/65535/2513260012_03d33305cf.jpg",
                "https://farm9.staticflickr.com/65535/2513260012_03d33305cf.jpg",
            ],
        )

    def test_ensure_local_image_returns_none_after_all_retries(self):
        image_info = {"filename": "2513260012_03d33305cf.jpg"}
        calls = []

        class Response:
            status_code = 404
            content = b""

        def fake_get(url, timeout):
            calls.append((url, timeout))
            return Response()

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = ensure_local_image(
                image_info,
                tmpdir,
                retries=2,
                timeout=7,
                request_get=fake_get,
            )

            self.assertIsNone(local_path)
            self.assertEqual(len(calls), 6)
            self.assertTrue(Path(tmpdir).exists())
            self.assertFalse(Path(tmpdir, image_info["filename"]).exists())
            self.assertEqual(
                [url for url, _ in calls],
                build_flickr_candidate_urls(image_info) * 2,
            )
            self.assertTrue(all(timeout == 7 for _, timeout in calls))


if __name__ == "__main__":
    unittest.main()
