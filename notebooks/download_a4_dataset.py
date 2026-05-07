from icrawler.builtin import BingImageCrawler

queries = [
    "paper taped on room wall real photo",
    "A4 sheet attached to wall indoors",
    "white paper on classroom wall",
    "paper on bedroom wall real image",
    "paper attached to office wall",
    "paper on concrete wall real photo",
    "A4 paper held near wall",
    "document attached to wall room",
    "paper on painted wall indoors",
    "paper stuck to wall perspective"
]

for query in queries:
    crawler = BingImageCrawler(
        storage={'root_dir': 'datasets/a4_dataset/images'}
    )

    crawler.crawl(
        keyword=query,
        max_num=120
    )

print("Dataset download complete.") 