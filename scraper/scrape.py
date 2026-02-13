import requests
from bs4 import BeautifulSoup
import pandas as pd
import datetime
import time

BASE_URL = "https://webscraper.io"
CATEGORY_URL = "https://webscraper.io/test-sites/e-commerce/static/computers/laptops"

response = requests.get(CATEGORY_URL)
soup = BeautifulSoup(response.text, "html.parser")

products = soup.find_all("div", class_="thumbnail")

data = []

for product in products:
    
    relative_link = product.find("a")["href"]
    product_url = BASE_URL + relative_link
    product_id = relative_link.split("/")[-1]  # simple ID
    
    product_response = requests.get(product_url)
    product_soup = BeautifulSoup(product_response.text, "html.parser")
    
    try:
        name = product_soup.find("h4", class_="title").text.strip()
    except:
        name = "N/A"
    
    try:
        description = product_soup.find("p", class_="description").text.strip()
    except:
        description = "N/A"
    
    try:
        rating = len(product_soup.find_all("span", class_="glyphicon-star"))
    except:
        rating = 0
    
    review_date = datetime.date.today()
    verified = False
    
    data.append({
        "product_name": name,
        "product_id": product_id,
        "review_text": description,
        "review_rating": rating,
        "review_date": review_date,
        "reviewer_verified": verified
    })
    
    time.sleep(1)

df = pd.DataFrame(data)
df.to_csv("A:\\ecommerce_sentiment_project\\data\\reviews.csv", index=False)

print("Scraping complete. Data saved.")
