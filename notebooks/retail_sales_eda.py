"""
Retail Sales - Exploratory Data Analysis (EDA)
Author: Sanjay Sai
Date: August 2026

This script analyzes a retail sales dataset to find patterns
in customer purchases, popular products, and sales trends.
"""

# --- Step 1: Import Libraries ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set plot style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120

# Create folder for saving charts
os.makedirs("visualizations", exist_ok=True)


# --- Step 2: Load the Dataset ---

print("=" * 50)
print("STEP 2: Loading the dataset")
print("=" * 50)

df = pd.read_csv("data/retail_sales.csv", parse_dates=["Date"])

print(f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns\n")

# Look at first few rows
print("First 5 rows:")
print(df.head())
print()

# Check data types
print("Data types:")
print(df.dtypes)
print()

# Basic statistics
print("Basic statistics:")
print(df.describe().round(2))


# --- Step 3: Data Cleaning ---

print("\n" + "=" * 50)
print("STEP 3: Data Cleaning")
print("=" * 50)

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Fill missing Age with median (middle value)
median_age = df["Age"].median()
df["Age"] = df["Age"].fillna(median_age).astype(int)
print(f"\nFilled missing Age with median: {median_age}")

# Fill missing Rating with most common value (mode)
mode_rating = df["Rating"].mode()[0]
df["Rating"] = df["Rating"].fillna(mode_rating).astype(int)
print(f"Filled missing Rating with mode: {mode_rating}")

# Check for duplicates
duplicates = df.duplicated().sum()
print(f"\nDuplicate rows found: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"Removed duplicates. New shape: {df.shape}")

# Add useful columns from the Date
df["Month"] = df["Date"].dt.month
df["Month_Name"] = df["Date"].dt.strftime("%b")
df["Year"] = df["Date"].dt.year
df["Day_of_Week"] = df["Date"].dt.day_name()

print("\nData cleaning complete!")
print(f"Final dataset: {df.shape[0]} rows, {df.shape[1]} columns")


# --- Step 4: Sales by Product Category ---

print("\n" + "=" * 50)
print("STEP 4: Sales by Product Category")
print("=" * 50)

# Count transactions per category
category_counts = df["Product_Category"].value_counts()
print("\nTransactions per category:")
print(category_counts)

# Plot bar chart
plt.figure(figsize=(10, 6))
colors = sns.color_palette("Set2", len(category_counts))
bars = plt.barh(category_counts.index, category_counts.values, color=colors)
plt.xlabel("Number of Transactions")
plt.title("Number of Transactions by Product Category")
plt.tight_layout()
plt.savefig("visualizations/01_transactions_by_category.png")
plt.close()
print("\nSaved: visualizations/01_transactions_by_category.png")

# Total revenue per category
revenue_by_cat = df.groupby("Product_Category")["Total_Amount"].sum().sort_values(ascending=True)
print("\nTotal revenue per category:")
print(revenue_by_cat.round(2))

plt.figure(figsize=(10, 6))
plt.barh(revenue_by_cat.index, revenue_by_cat.values, color=sns.color_palette("Set2", len(revenue_by_cat)))
plt.xlabel("Total Revenue ($)")
plt.title("Total Revenue by Product Category")
plt.tight_layout()
plt.savefig("visualizations/02_revenue_by_category.png")
plt.close()
print("Saved: visualizations/02_revenue_by_category.png")


# --- Step 5: Customer Age Distribution ---

print("\n" + "=" * 50)
print("STEP 5: Customer Demographics")
print("=" * 50)

print(f"\nAverage customer age: {df['Age'].mean():.0f}")
print(f"Youngest customer: {df['Age'].min()}")
print(f"Oldest customer: {df['Age'].max()}")

plt.figure(figsize=(10, 5))
plt.hist(df["Age"], bins=25, color="skyblue", edgecolor="white")
plt.axvline(df["Age"].mean(), color="red", linestyle="--", label=f"Mean: {df['Age'].mean():.0f}")
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Customer Age Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("visualizations/03_age_distribution.png")
plt.close()
print("Saved: visualizations/03_age_distribution.png")

# Gender split
print(f"\nGender distribution:")
print(df["Gender"].value_counts())


# --- Step 6: Payment Method Analysis ---

print("\n" + "=" * 50)
print("STEP 6: Payment Methods")
print("=" * 50)

payment_counts = df["Payment_Method"].value_counts()
print(payment_counts)

plt.figure(figsize=(8, 8))
plt.pie(payment_counts.values, labels=payment_counts.index,
        autopct="%1.1f%%", startangle=140,
        colors=sns.color_palette("pastel"))
plt.title("Payment Method Distribution")
plt.tight_layout()
plt.savefig("visualizations/04_payment_methods.png")
plt.close()
print("\nSaved: visualizations/04_payment_methods.png")


# --- Step 7: Monthly Sales Trend ---

print("\n" + "=" * 50)
print("STEP 7: Monthly Sales Trend")
print("=" * 50)

# Group by month and calculate total revenue
monthly_sales = df.groupby(df["Date"].dt.to_period("M"))["Total_Amount"].sum()
monthly_sales.index = monthly_sales.index.to_timestamp()

print(f"\nHighest revenue month: {monthly_sales.idxmax().strftime('%B %Y')} (${monthly_sales.max():,.0f})")
print(f"Lowest revenue month: {monthly_sales.idxmin().strftime('%B %Y')} (${monthly_sales.min():,.0f})")

plt.figure(figsize=(12, 5))
plt.plot(monthly_sales.index, monthly_sales.values, marker="o", color="steelblue", linewidth=2)
plt.fill_between(monthly_sales.index, monthly_sales.values, alpha=0.2, color="steelblue")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")
plt.title("Monthly Revenue Trend (2023-2024)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/05_monthly_trend.png")
plt.close()
print("Saved: visualizations/05_monthly_trend.png")


# --- Step 8: Heatmap - Average Spending by Category and Region ---

print("\n" + "=" * 50)
print("STEP 8: Category vs Region Heatmap")
print("=" * 50)

# Create a pivot table
pivot = df.pivot_table(values="Total_Amount", index="Product_Category",
                       columns="Region", aggfunc="mean")
print("\nAverage spending by Category and Region:")
print(pivot.round(0).to_string())

plt.figure(figsize=(10, 6))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5)
plt.title("Average Transaction Amount by Category and Region")
plt.tight_layout()
plt.savefig("visualizations/06_heatmap.png")
plt.close()
print("\nSaved: visualizations/06_heatmap.png")


# --- Step 9: Correlation Between Numerical Columns ---

print("\n" + "=" * 50)
print("STEP 9: Correlation Analysis")
print("=" * 50)

numeric_cols = ["Age", "Quantity", "Price_per_Unit", "Total_Amount", "Rating"]
correlation = df[numeric_cols].corr()
print("\nCorrelation matrix:")
print(correlation.round(2).to_string())

plt.figure(figsize=(8, 6))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, vmin=-1, vmax=1)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("visualizations/07_correlation.png")
plt.close()
print("\nSaved: visualizations/07_correlation.png")


# --- Step 10: Top Customers ---

print("\n" + "=" * 50)
print("STEP 10: Top 10 Customers")
print("=" * 50)

top_customers = df.groupby("Customer_ID")["Total_Amount"].sum().nlargest(10)
print("\nTop 10 customers by total spending:")
print(top_customers.round(2))

plt.figure(figsize=(10, 6))
plt.barh(top_customers.index, top_customers.values, color="steelblue")
plt.xlabel("Total Spending ($)")
plt.title("Top 10 Customers by Total Spending")
plt.tight_layout()
plt.savefig("visualizations/08_top_customers.png")
plt.close()
print("\nSaved: visualizations/08_top_customers.png")


# --- Step 11: Summary and Findings ---

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)

total_revenue = df["Total_Amount"].sum()
avg_order = df["Total_Amount"].mean()
total_customers = df["Customer_ID"].nunique()

print(f"""
Key Numbers:
- Total Revenue: ${total_revenue:,.2f}
- Total Transactions: {len(df)}
- Average Order Value: ${avg_order:,.2f}
- Unique Customers: {total_customers}

Key Findings:
1. Clothing has the most transactions, but Electronics 
   brings in the most revenue because of higher prices.

2. Most customers are between 25-45 years old.

3. Credit Card and UPI are the most popular payment methods,
   showing that digital payments are widely used.

4. Monthly revenue shows some ups and downs, which could be
   related to seasonal shopping patterns.

5. The average customer rating is about {df['Rating'].mean():.1f}/5,
   which means there is room for improvement.

Recommendations:
1. Run more promotions for Electronics during peak months
2. Create loyalty programs for top-spending customers
3. Focus marketing on the 25-45 age group
4. Look into why some months have lower sales
""")

print("Analysis complete! Check the visualizations/ folder for all charts.")
