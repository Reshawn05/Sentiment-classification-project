Overview
I built an end-to-end sentiment classification system which includes: Scraping, Preprocessing, Model training, and API deployment.
Scraping
For scraping I used an e-commerce test site and stored the dataset as csv and complied with robots.txt
Extracted fields:
* Product Name
* Product ID
* Review Text
* Review Rating
* Review Date
* Reviewer Verified
Scraped data is stored in: data/reviews.csv
Modeling
The Initial scraped dataset was very small and imbalanced so for better performance and better accuracy I integrated an IMDb dataset. Then Trained a Logistic Regression model with TF-IDF
API
Built using FastAPI which returns the sentiment and confidence score
How to Run
* Execute this command in a terminal: uvicorn api.main:app –reload
* Click on the address (eg: http://127.0.0.1:8000/)
* A webpage will be opened, click on Post/predict option and a dropdown will appear.
* Next click on the button Try it out.
* Type your review in place of string and click on execute
* Scroll to the bottom near Response body tab the output will be displayed there.
Requirements
Install dependencies:
pip install -r requirements.txt

