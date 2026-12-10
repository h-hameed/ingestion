from bs4 import BeautifulSoup


def parse_html(path):
    """Extract the page's main text without navigation or scripts."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup(["nav", "footer", "script", "style"]):
        tag.decompose()
    main = soup.find("main") or soup.find("body") or soup
    return main.get_text(separator="\n", strip=True)
