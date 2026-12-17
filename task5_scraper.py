"""
Task 5: Web Data Extraction & Analysis
Scrapes books.toscrape.com -> cleans -> EDA -> exports CSV/Excel

Install: pip install requests beautifulsoup4 pandas matplotlib openpyxl
Run:     python task5_scraper.py
"""

import time
import requests
import pandas as pd
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup

BASE = "https://books.toscrape.com/catalogue/"
START = BASE + "page-1.html"
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
HEADERS = {"User-Agent": "Mozilla/5.0 (educational scraping task)"}

# Set False for a faster run (skips per-book category fetch, ~1000 requests)
FETCH_CATEGORIES = True


# ---------- 1. SCRAPE ----------
def scrape_page(url):
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    r.encoding = "utf-8"
    soup = BeautifulSoup(r.text, "html.parser")

    books = []
    for item in soup.select("article.product_pod"):
        title = item.h3.a["title"]
        price = item.select_one("p.price_color").text
        rating = item.select_one("p.star-rating")["class"][1]
        stock = item.select_one("p.instock.availability").text.strip()
        link = BASE + item.h3.a["href"].replace("../", "")
        books.append({"title": title, "price": price,
                      "rating": rating, "availability": stock, "url": link})

    nxt = soup.select_one("li.next a")
    next_url = BASE + nxt["href"] if nxt else None
    return books, next_url


def scrape_all(max_pages=50):
    url, data = START, []
    for page in range(1, max_pages + 1):
        if not url:
            break
        try:
            books, url = scrape_page(url)
            data.extend(books)
            print(f"Page {page}: {len(books)} books")
            time.sleep(0.5)  # be polite to the server
        except requests.RequestException as e:
            print(f"Error on page {page}: {e}")
            break
    return pd.DataFrame(data)


def add_categories(df):
    """Visit each book page to get its category (slower, but richer data)."""
    cats = []
    for i, url in enumerate(df["url"], 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            r.encoding = "utf-8"
            soup = BeautifulSoup(r.text, "html.parser")
            cats.append(soup.select("ul.breadcrumb li a")[2].text.strip())
        except Exception:
            cats.append(None)
        if i % 100 == 0:
            print(f"Categories fetched: {i}/{len(df)}")
        time.sleep(0.2)
    df["category"] = cats
    return df


# ---------- 2. CLEAN ----------
def clean(df):
    df = df.drop_duplicates(subset="title").copy()
    df["price"] = df["price"].str.replace(r"[^\d.]", "", regex=True).astype(float)
    df["rating"] = df["rating"].map(RATING_MAP)
    df["in_stock"] = df["availability"].str.contains("In stock")
    df = df.drop(columns=["availability"])
    df = df.dropna(subset=["title", "price"]).reset_index(drop=True)
    return df


# ---------- 3. EDA ----------
def analyze(df):
    print("\n===== DATASET INFO =====")
    print(df.shape)
    print(df.describe())

    print("\n===== RATING DISTRIBUTION =====")
    print(df["rating"].value_counts().sort_index())

    print("\n===== AVG PRICE BY RATING =====")
    print(df.groupby("rating")["price"].mean().round(2))

    print("\nCorrelation (price vs rating):",
          round(df["price"].corr(df["rating"]), 3))

    if "category" in df.columns:
        print("\n===== TOP 10 CATEGORIES =====")
        print(df["category"].value_counts().head(10))
        print("\n===== AVG PRICE BY CATEGORY (top 10 priciest) =====")
        print(df.groupby("category")["price"].mean()
                .sort_values(ascending=False).head(10).round(2))

    print("\n===== 5 MOST EXPENSIVE =====")
    print(df.nlargest(5, "price")[["title", "price", "rating"]])


def visualize(df):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].hist(df["price"], bins=25, color="#2a7ca3", edgecolor="white")
    axes[0, 0].set_title("Price Distribution")
    axes[0, 0].set_xlabel("Price (£)")

    df["rating"].value_counts().sort_index().plot(
        kind="bar", ax=axes[0, 1], color="#2a7ca3")
    axes[0, 1].set_title("Rating Distribution")
    axes[0, 1].set_xlabel("Rating (stars)")

    df.groupby("rating")["price"].mean().plot(
        kind="bar", ax=axes[1, 0], color="#2a7ca3")
    axes[1, 0].set_title("Average Price by Rating")
    axes[1, 0].set_ylabel("Avg Price (£)")

    if "category" in df.columns:
        df["category"].value_counts().head(10).plot(
            kind="barh", ax=axes[1, 1], color="#2a7ca3")
        axes[1, 1].set_title("Top 10 Categories")
        axes[1, 1].invert_yaxis()
    else:
        axes[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig("eda_charts.png", dpi=150)
    print("\nCharts saved -> eda_charts.png")


# ---------- 4. EXPORT ----------
def export(df):
    df.to_csv("books_data.csv", index=False, encoding="utf-8-sig")
    df.to_excel("books_data.xlsx", index=False)
    print("Exported -> books_data.csv, books_data.xlsx")


# ---------- MAIN ----------
if __name__ == "__main__":
    df = scrape_all()
    df = clean(df)
    if FETCH_CATEGORIES:
        df = add_categories(df)
    analyze(df)
    visualize(df)
    export(df)
