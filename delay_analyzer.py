import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Create visuals folder
os.makedirs('visuals', exist_ok=True)

# Load data
df = pd.read_csv('data/flights.csv')

# Create FL_DATE from YEAR, MONTH, DAY
df['FL_DATE'] = pd.to_datetime(df[['YEAR', 'MONTH', 'DAY']])

# Filter rows with missing values in key columns
df = df.dropna(subset=['DEPARTURE_DELAY', 'AIRLINE', 'SCHEDULED_DEPARTURE'])

# Extract hour from scheduled time
df['HOUR'] = (df['SCHEDULED_DEPARTURE'].astype(int) // 100).astype(int)

# Create delay flag (delayed if > 15 mins)
df['DELAYED'] = (df['DEPARTURE_DELAY'] > 15).astype(int)

# ----------------------------------------
# Heatmap of delays by airline and hour
# ----------------------------------------

pivot = df.pivot_table(index='AIRLINE', columns='HOUR', values='DELAYED', aggfunc='mean')

plt.figure(figsize=(12,6))
sns.heatmap(pivot, cmap='Reds', annot=True, fmt=".2f")
plt.title("Proportion of Delayed Flights by Airline and Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Airline")
plt.tight_layout()
plt.savefig('visuals/delay_heatmap.png')
plt.close()

print("✅ Heatmap saved as visuals/delay_heatmap.png")

# ----------------------------------------
# Delay Causes Analysis (Robust to Missing Columns)
# ----------------------------------------

all_delay_causes = ['WEATHER_DELAY', 'CARRIER_DELAY', 'NAS_DELAY', 'SECURITY_DELAY', 'LATE_AIRCRAFT_DELAY']

# Check which causes exist
present_causes = [col for col in all_delay_causes if col in df.columns]

if present_causes:
    # Convert to numeric and fill NaNs with 0
    for col in present_causes:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    cause_sums = df[present_causes].sum()

    plt.figure(figsize=(8,6))
    cause_sums.sort_values().plot(kind='barh', color='skyblue')
    plt.title("Total Minutes of Delay by Cause")
    plt.xlabel("Total Delay Minutes")
    plt.ylabel("Cause of Delay")
    plt.tight_layout()
    plt.savefig('visuals/delay_causes.png')
    plt.close()

    print("✅ Delay causes bar chart saved as visuals/delay_causes.png")
else:
    print("⚠️ No delay cause columns found in the dataset. Skipping delay cause plot.")
