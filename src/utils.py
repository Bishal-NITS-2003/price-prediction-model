import os
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests


def _download_image_requests(image_link, savefolder, timeout=10, headers=None):
    """Download a single image using requests and save to savefolder.

    Returns (image_link, True/False, message)
    """
    if not isinstance(image_link, str) or image_link.strip() == "":
        return (image_link, False, "invalid link")

    filename = Path(image_link).name
    image_save_path = os.path.join(savefolder, filename)
    if os.path.exists(image_save_path):
        return (image_link, True, "exists")

    headers = headers or {"User-Agent": "python-requests/urllib3"}
    try:
        resp = requests.get(image_link, stream=True, timeout=timeout, headers=headers)
        resp.raise_for_status()
        # Write in chunks to avoid high memory usage
        with open(image_save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return (image_link, True, "ok")
    except requests.exceptions.HTTPError as he:
        return (image_link, False, f"HTTP Error {resp.status_code}: {he}")
    except Exception as ex:
        # remove partially written file if present
        try:
            if os.path.exists(image_save_path):
                os.remove(image_save_path)
        except Exception:
            pass
        return (image_link, False, str(ex))


def download_images(image_links, download_folder, max_workers=None, show_progress=True):
    """Download a sequence/iterable of image URLs into download_folder.

    Uses a thread pool (IO-bound work) which avoids spawning new Python processes
    and the memory/paging issues seen with multiprocessing on Windows.

    - max_workers: number of threads (default: min(32, len(image_links) or 1))
    - returns a tuple (success_count, failure_count)
    """
    if not os.path.exists(download_folder):
        os.makedirs(download_folder, exist_ok=True)

    # Convert to list to allow len() and multiple passes if it's an iterator
    try:
        total = len(image_links)
        iterable = list(image_links)
    except Exception:
        iterable = list(image_links)
        total = len(iterable)

    if total == 0:
        return (0, 0)

    if max_workers is None:
        # For IO-bound tasks threads can be relatively high, but don't go crazy
        max_workers = min(32, max(4, total)) if total < 100 else min(64, (os.cpu_count() or 4) * 5)

    successes = 0
    failures = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_download_image_requests, link, download_folder): link for link in iterable}
        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(iterator, total=total)
        for fut in iterator:
            try:
                link, ok, msg = fut.result()
                if ok:
                    successes += 1
                else:
                    failures += 1
                    print(f"Warning: Not able to download - {link}\n{msg}")
            except Exception as ex:
                failures += 1
                link = futures.get(fut, "<unknown>")
                print(f"Warning: Not able to download - {link}\n{ex}")

    return (successes, failures)