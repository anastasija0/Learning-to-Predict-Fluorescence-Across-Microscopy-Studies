from html.parser import HTMLParser
from urllib.parse import unquote, urljoin

import requests

from scraping.config import ACCESSION

API = "https://www.ebi.ac.uk/biostudies/api/v1/studies"


def study_url(accession=ACCESSION):
    """
        Returns just the information about the entire directory
    """
    info = requests.get(f"{API}/{accession}/info", timeout=30)
    info.raise_for_status()
    ftp_link = info.json()["ftpLink"]
    return ftp_link.replace("ftp://", "https://", 1).rstrip("/") + "/"


class LinkCollector(HTMLParser):
    """
        Collects all <a> elements from the HTML
    """
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def list_folder(url):
    page = requests.get(url, timeout=60)
    page.raise_for_status()
    collector = LinkCollector()
    collector.feed(page.text)

    folders, files = [], []
    for href in collector.hrefs:
        full = urljoin(url, href)
        if href.startswith("?") or not full.startswith(url) or full == url:
            continue
        if full.endswith("/"):
            folders.append(full)
        else:
            files.append(full)
    return folders, files


def walk(url, root):
    folders, files = list_folder(url)
    for file_url in files:
        yield unquote(file_url[len(root):])
    for folder_url in folders:
        print(" listing", unquote(folder_url[len(root):]))
        yield from walk(folder_url, root)


def name(url):
    return unquote(url.rstrip("/").rsplit("/", 1)[-1])


if __name__ == "__main__":
    root = study_url()
    print("study root:", root)

    folders, files = list_folder(root)
    print(f"\nroot: {len(folders)} folders {[name(f) for f in folders]}, {len(files)} files {[name(f) for f in files]}")

    images = root + "Files/Images/"
    studies, _ = list_folder(images)
    print(f"\nFiles/Images/: {len(studies)} study folders, e.g. {[name(s) for s in studies[:5]]}")

    _, study_files = list_folder(studies[0])
    print(f"\n{name(studies[0])}: {len(study_files)} files, first 10:")
    for f in study_files[:10]:
        print("  ", name(f))
