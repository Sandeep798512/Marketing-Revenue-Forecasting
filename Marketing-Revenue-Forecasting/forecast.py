import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def generate_historical_data():
    """Generates 12 months of synthetic historical marketing data."""
    print("📦 Step 1: Generating historical ad-spend and revenue data...")
    np.random.seed(42)
    
    # 12 Months data (Jan 2025 to Dec 2025)
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    # Simulating increasing ad spends ($5,000 to $25,000) with some random noise
    ad_spend = np.array([5000, 7200, 8500, 11000, 12500, 14000, 16500, 18000, 19500, 21000, 23000, 25000])
    
    # Revenue logic: Revenue = 2.3 * Spend + some random variation (representing real market trends)
    noise = np.random.normal(0, 3000, 12)
    revenue = (ad_spend * 2.3) + noise
    
    df = pd.DataFrame({
        'Month': months,
        'Ad_Spend_USD': ad_spend,
        'Revenue_USD': np.round(revenue, 2)
    })
    
    df.to_csv('historical_marketing_data.csv', index=False)
    print("✅ historical_marketing_data.csv saved successfully!")
    return df

def train_forecasting_model(df):
    """Trains a Linear Regression model to predict predictability of revenue."""
    print("\n🤖 Step 2: Training Linear Regression Forecasting Model...")
    
    X = df[['Ad_Spend_USD']].values  # Feature: Independent Variable
    y = df['Revenue_USD'].values     # Target: Dependent Variable
    
    model = LinearRegression()
    model.fit(X, y)
    
    print("✅ Model trained successfully!")
    return model

def make_future_predictions(model):
    """Takes input for next quarter budget planning and forecasts revenue."""
    print("\n🔮 Step 3: Forecasting Future Revenue Predictability...")
    
    # Let's forecast for next 3 tentative scenarios/months budget planning
    future_spends = np.array([[28000], [32000], [35000]]) 
    predicted_revenues = model.predict(future_spends)
    
    scenarios = ['Scenario A (Conservative)', 'Scenario B (Moderate)', 'Scenario C (Aggressive)']
    
    print("\n📊 --- INMOBI FORECASTING REPORT ---")
    for i in range(len(future_spends)):
        spend = future_spends[i][0]
        rev = predicted_revenues[i]
        expected_roi = ((rev - spend) / spend) * 100
        print(f" [{scenarios[i]}] Planned Spend: ${spend:,} | Predicted Revenue: ${rev:,.2f} | Expected ROI: {expected_roi:.2f}%")
        
    return future_spends, predicted_revenues

def plot_forecast(df, model, future_spends, predicted_revenues):
    """Generates a professional plot showing historical trends vs future projections."""
    print("\n📈 Step 4: Generating performance visualization graph...")
    
    X_hist = df['Ad_Spend_USD'].values
    y_hist = df['Revenue_USD'].values
    
    plt.figure(figsize=(10, 6))
    
    # Plotting Historical Data
    plt.scatter(X_hist, y_hist, color='#1f77b4', s=100, label='Historical Data (Past 12 Months)', zorder=3)
    
    # Plotting Regression Line (Trendline)
    X_line = np.linspace(X_hist.min(), future_spends.max(), 100).reshape(-1, 1)
    y_line = model.predict(X_line)
    plt.plot(X_line, y_line, color='#ff7f0e', linestyle='--', linewidth=2, label='Predictive Trendline')
    
    # Plotting Forecasted Scenarios
    plt.scatter(future_spends, predicted_revenues, color='#2ca02c', marker='*', s=250, label='Future Forecasted Scenarios', zorder=4)
    
    # Formatting Graph
    plt.title('Ad Spend vs Revenue Predictability Tool (Linear Regression)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Media Spend ($)', fontsize=12)
    plt.ylabel('Generated Revenue ($)', fontsize=12)
    plt.get_current_fig_manager().set_window_title('InMobi Analyst Project - Forecasting Tool')
    plt.legend(fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    print("📌 Close the graph window to complete the script execution.")
    plt.show()

if __name__ == "__main__":
    # Execution pipeline
    df = generate_historical_data()
    model = train_forecasting_model(df)
    future_spends, predicted_revenues = make_future_predictions(model)
    plot_forecast(df, model, future_spends, predicted_revenues)