"""
Script to generate a sample retail sales dataset for analysis.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# Set seed so we get the same data every time
np.random.seed(42)

NUM_RECORDS = 1000
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 12, 31)

print("Generating dataset...")

# --- Create each column ---

# Transaction IDs
transaction_ids = [f"TXN-{str(i).zfill(4)}" for i in range(1, NUM_RECORDS + 1)]

# Random dates between 2023 and 2024
date_range = (END_DATE - START_DATE).days
dates = [START_DATE + timedelta(days=np.random.randint(0, date_range)) for _ in range(NUM_RECORDS)]
dates.sort()

# Customer IDs (some customers buy multiple times)
customer_ids = [f"CUST-{np.random.randint(1, 600):04d}" for _ in range(NUM_RECORDS)]

# Gender
genders = np.random.choice(["Male", "Female"], size=NUM_RECORDS)

# Age (between 18 and 65)
ages = np.random.randint(18, 66, size=NUM_RECORDS).astype(float)
# Add some missing values (~3%)
ages[np.random.choice(NUM_RECORDS, size=30, replace=False)] = np.nan

# Product categories
categories = ["Electronics", "Clothing", "Home & Kitchen", "Books", "Sports", "Beauty", "Groceries"]
product_categories = np.random.choice(categories, size=NUM_RECORDS, p=[0.18, 0.25, 0.17, 0.13, 0.10, 0.09, 0.08])

# Quantity (mostly 1 or 2 items)
quantities = np.random.choice([1, 2, 3, 4, 5], size=NUM_RECORDS, p=[0.45, 0.25, 0.15, 0.10, 0.05])

# Price depends on category
price_ranges = {
    "Electronics": (50, 1200),
    "Clothing": (15, 200),
    "Home & Kitchen": (10, 400),
    "Books": (5, 50),
    "Sports": (20, 300),
    "Beauty": (8, 120),
    "Groceries": (2, 60),
}

prices = []
for cat in product_categories:
    low, high = price_ranges[cat]
    prices.append(round(np.random.uniform(low, high), 2))

prices = np.array(prices)
total_amounts = np.round(quantities * prices, 2)

# Payment method
payment_methods = np.random.choice(
    ["Credit Card", "Debit Card", "Cash", "UPI", "Net Banking"],
    size=NUM_RECORDS,
    p=[0.30, 0.25, 0.15, 0.20, 0.10]
)

# Region
regions = np.random.choice(["North", "South", "East", "West"], size=NUM_RECORDS)

# Customer rating (1-5), with some missing
ratings = np.random.choice([1, 2, 3, 4, 5], size=NUM_RECORDS, p=[0.05, 0.10, 0.25, 0.35, 0.25]).astype(float)
ratings[np.random.choice(NUM_RECORDS, size=70, replace=False)] = np.nan

# --- Build the DataFrame ---
df = pd.DataFrame({
    "Transaction_ID": transaction_ids,
    "Date": dates,
    "Customer_ID": customer_ids,
    "Gender": genders,
    "Age": ages,
    "Product_Category": product_categories,
    "Quantity": quantities,
    "Price_per_Unit": prices,
    "Total_Amount": total_amounts,
    "Payment_Method": payment_methods,
    "Region": regions,
    "Rating": ratings,
})

# Save to CSV
output_path = os.path.join("data", "retail_sales.csv")
df.to_csv(output_path, index=False)

print(f"Done! Saved {len(df)} records to {output_path}")
print(f"Columns: {list(df.columns)}")
