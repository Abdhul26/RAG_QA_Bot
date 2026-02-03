import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import os


def is_same_domain(base_url, target_url):
    return urlparse(base_url).netloc == urlparse(target_url).netloc


def crawl_website(start_url, max_pages=5):
    visited = set()
    to_visit = [start_url]

    os.makedirs("data/raw_pages", exist_ok=True)

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)

        if url in visited:
            continue

        print(f"Crawling: {url}")
        visited.add(url)

        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.text, "html.parser")

            text = soup.get_text(separator=" ", strip=True)

            filename = url.replace("https://", "").replace("/", "_")
            with open(f"data/raw_pages/{filename}.txt", "w", encoding="utf-8") as f:
                f.write(text)

            for link in soup.find_all("a", href=True):
                full_url = urljoin(url, link["href"])
                if is_same_domain(start_url, full_url):
                    to_visit.append(full_url)

        except Exception as e:
            print(f"Failed to crawl {url}: {e}")
