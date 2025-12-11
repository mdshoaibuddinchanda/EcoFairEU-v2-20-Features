import torch, pandas as pd, numpy as np, matplotlib.pyplot as plt, folium
from folium.plugins import HeatMap
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from fair_model import EcoFairEU
import os

print("Loading data...")
df = pd.read_pickle('data/process/processed_df.pkl')

# Sequence creation
seq_length = 24
seq = []
for i in range(seq_length, len(df)-1):
    window = df.iloc[i-seq_length:i]
    seq.append(window[['pm25','no2','hour']].values)
X = np.array(seq)
y = df['pm25'].values[seq_length:-1]
urban = df['is_urban'].values[seq_length:-1]
lat_lon = df[['latitude','longitude']].values[seq_length:-1]

X_train, X_test, y_train, y_test, u_train, u_test, ll_train, ll_test = train_test_split(
    X, y, urban, lat_lon, test_size=0.2, random_state=42)

print("Loading best model...")
model = EcoFairEU().cuda() if torch.cuda.is_available() else EcoFairEU()
model.lin.fit(X_train.reshape(len(X_train), -1), y_train)
model.load_state_dict(torch.load('experiments/checkpoints/best_model.pt'))
model.eval()

print("Generating predictions...")
# Eval & Viz
with torch.no_grad():
    pred_test, _ = model(torch.tensor(X_test).float().cuda() if torch.cuda.is_available() else torch.tensor(X_test).float(), torch.tensor(u_test).bool().cuda() if torch.cuda.is_available() else torch.tensor(u_test).bool())
    pred_test = pred_test.cpu().numpy() if torch.cuda.is_available() else pred_test.numpy()

urban_rmse = root_mean_squared_error(y_test[u_test==1], pred_test[u_test==1])
rural_rmse = root_mean_squared_error(y_test[u_test==0], pred_test[u_test==0])
print(f"Urban RMSE: {urban_rmse:.2f} | Rural RMSE: {rural_rmse:.2f} | Gap: {rural_rmse - urban_rmse:.2f}")

print("Creating forecast plot...")
plt.figure(figsize=(10,4))
plt.plot(y_test[:200], label='True PM2.5')
plt.plot(pred_test[:200], label='EcoFairEU Forecast')
plt.legend(); plt.title('24-Hour Air Quality Forecast')
os.makedirs('experiments/results', exist_ok=True)
plt.savefig('experiments/results/forecast.png', dpi=200)
print("Forecast plot saved!")

# Create interactive heatmap
print("Generating interactive heatmap...")
m = folium.Map(location=[50.0, 10.0], zoom_start=6, tiles='OpenStreetMap')

# Add title
title_html = '''
             <div style="position: fixed; 
                         top: 10px; left: 50px; width: 400px; height: 50px; 
                         background-color: white; border:2px solid grey; z-index:9999; 
                         font-size:16px; font-weight: bold; padding: 10px">
             <p>EcoFairEU Air Quality Forecast - PM2.5 Hotspots</p>
             </div>
             '''
m.get_root().html._children[len(m.get_root().html._children)] = folium.Element(title_html) # type: ignore

# Create heatmap data
heat_data = [[ll_test[i, 0], ll_test[i, 1], float(pred_test[i])] for i in range(len(pred_test))]

# Add heatmap layer
HeatMap(heat_data, 
        min_opacity=0.3,
        max_val=max(pred_test),
        radius=15,
        blur=20,
        gradient={0.4: 'blue', 0.6: 'lime', 0.8: 'yellow', 1.0: 'red'}).add_to(m)

html_path = 'experiments/results/EU_hotspots_forecast.html'
m.save(html_path)
print(f"Interactive heatmap saved to {html_path}")
print(f"Total predictions visualized: {len(pred_test)}")
print("All done! Open the HTML file in a browser to view the interactive map.")
