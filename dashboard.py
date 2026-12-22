# Import required libraries
import dash
from dash import dcc, html, Input, Output, dash_table  # Dash components

import plotly.graph_objs as go  # For plots
import pandas as pd  # For data handling
import numpy as np  # For numerical calculations
from datetime import datetime, timedelta  # For generating timestamps

# Initialize the Dash app with Bootstrap theme
app = dash.Dash(__name__, title='Urban Echo | Dubai Internet City')
server = app.server  # Needed for deploying on servers like Heroku

# Define your noise categories
categories = ['Busy Street', 'Construction', 'Traffic', 'Crowd']

# Function to simulate random data (replace this with your real data in deployment)
def generate_sample_data(seed=42):
    rng = np.random.default_rng(seed)
    times = [datetime(2025, 3, 3, 9, 45) - timedelta(minutes=5 * i) for i in reversed(range(10))]  # Create 10 time slots
    records = []
    for t in times:
        for _ in range(100):  # 100 data points per time slot
            records.append({
                'Time': t.strftime("%H:%M"),
                'Hour': t.hour,
                'Noise Category': rng.choice(categories),
                'dB': rng.normal(65, 10),
                'Temperature': rng.normal(30, 2),
                'Humidity': rng.normal(60, 10),
                'Latitude': rng.uniform(25.072, 25.080),
                'Longitude': rng.uniform(55.142, 55.152),
                'Confidence': rng.uniform(0.7, 1.0)
            })
    return pd.DataFrame(records)

# Generate the full dataset
df_full = generate_sample_data()

# Predefined noise zones in Dubai Internet City (latitude, longitude, noise level)
# Here zones are approximate and static for demo purposes
noise_zones = [
    # High noise level zones (red)
    {'lat': 25.077, 'lon': 55.145, 'level': 'High'},
    {'lat': 25.078, 'lon': 55.150, 'level': 'High'},
    # Average noise zones (yellow)
    {'lat': 25.075, 'lon': 55.147, 'level': 'Average'},
    {'lat': 25.073, 'lon': 55.143, 'level': 'Average'},
    # Quiet zones (green)
    {'lat': 25.076, 'lon': 55.148, 'level': 'Quiet'},
    {'lat': 25.074, 'lon': 55.149, 'level': 'Quiet'},
]

# Layout of the dashboard
app.layout = html.Div([

    html.Header([
        html.Div("DUBAI INTERNET CITY    /    SIMULATED DATA", className="tag"),
        html.H1("Urban Echo"),
        html.P("Explore sound levels across six reference zones. Select a source and move the time slider."),
    ]),
    dcc.Dropdown(id="noise-type-filter", options=categories, multi=True, value=categories,
                 placeholder="Choose a sound source"),
    dcc.Slider(id="time-slider", min=0, max=9, value=9, step=None,
               marks=dict(enumerate(df_full["Time"].unique()))),
    html.Div(id="alert-box"),
    html.Div([dcc.Graph(id=name, config={"displayModeBar": False}) for name in (
        "line-graph", "category-bar", "animated-map", "gauge-graph",
        "pie-graph", "histogram", "temp-humidity-line", "hourly-boxplot"
    )], className="charts"),
    html.H2("Highest simulated confidence scores"),
    html.Div(id="confidence-list"),
    html.H2("Selected readings"),
    # Raw data table
    dash_table.DataTable(
        id='noise-table',
        columns=[{"name": i, "id": i} for i in ['Time', 'Noise Category', 'dB', 'Temperature', 'Humidity']],
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'left', 'padding': '5px'},
        style_header={'color':'#111','backgroundColor': 'lightgrey', 'fontWeight': 'bold'},
        page_size=10,
        style_data={'backgroundColor': '#222', 'color': 'white'}
    ),

], className="shell")

# Callback to update all graphs and components based on slider + dropdown inputs
@app.callback(
    [
        Output('animated-map', 'figure'),
        Output('line-graph', 'figure'),
        Output('category-bar', 'figure'),
        Output('pie-graph', 'figure'),
        Output('histogram', 'figure'),
        Output('temp-humidity-line', 'figure'),
        Output('hourly-boxplot', 'figure'),
        Output('gauge-graph', 'figure'),
        Output('confidence-list', 'children'),
        Output('alert-box', 'children'),
        Output('noise-table', 'data'),
    ],
    [
        Input('time-slider', 'value'),
        Input('noise-type-filter', 'value'),
    ]
)
def update_dashboard(time_idx, selected_noise_types):
    selected_noise_types = selected_noise_types or []
    # Filter by time
    times = sorted(df_full['Time'].unique())
    current_time = times[time_idx]
    dff = df_full[df_full['Time'] == current_time]

    # Filter by selected categories
    if selected_noise_types:
        dff = dff[dff['Noise Category'].isin(selected_noise_types)]
    else:
        dff = dff.iloc[0:0]  # Empty DataFrame

    # Line chart: noise over time
    line_fig = go.Figure()
    for cat in selected_noise_types:
        df_cat = df_full[df_full['Noise Category'] == cat]
        avg_by_time = df_cat.groupby('Time', sort=False)['dB'].mean()
        line_fig.add_trace(go.Scatter(x=avg_by_time.index, y=avg_by_time.values, mode='lines+markers', name=cat))
    line_fig.update_layout(title='Noise Levels Over Time', template='plotly_dark')

    # Bar chart: average dB by category
    grouped = dff.groupby('Noise Category').mean(numeric_only=True)
    category_bar = go.Figure([go.Bar(x=grouped.index, y=grouped['dB'])])
    category_bar.update_layout(title='Avg dB by Category', template='plotly_dark')

    # Pie chart: distribution by noise type
    pie_fig = go.Figure([go.Pie(
        labels=dff['Noise Category'].value_counts().index,
        values=dff['Noise Category'].value_counts().values,
        hole=0.4
    )])
    pie_fig.update_layout(title='Noise Category Distribution', template='plotly_dark')

    # Histogram: noise level distribution
    hist_fig = go.Figure([go.Histogram(x=dff['dB'], nbinsx=20)])
    hist_fig.update_layout(title='Noise Level Distribution (dB)', template='plotly_dark')

    # Temperature & Humidity Line Graph
    temp_hum_fig = go.Figure()
    for metric, color in zip(['Temperature', 'Humidity'], ['skyblue', 'lime']):
        trend = []
        time_points = []
        for t in times[max(0, time_idx-9):time_idx+1]:
            vals = df_full[df_full['Time'] == t][metric]
            time_points.append(t)
            trend.append(vals.mean() if not vals.empty else None)
        temp_hum_fig.add_trace(go.Scatter(x=time_points, y=trend, mode='lines+markers', name=metric, line=dict(color=color)))
    temp_hum_fig.update_layout(title='Temperature & Humidity Over Time', template='plotly_dark')

    # Boxplot of noise levels by hour
    box_fig = go.Figure()
    for cat in selected_noise_types:
        box_fig.add_trace(go.Box(y=df_full[df_full['Noise Category'] == cat]['dB'], name=cat))
    box_fig.update_layout(title='Noise Level Distribution by Category', template='plotly_dark')

    # Gauge: average dB
    avg_db = dff['dB'].mean() if not dff.empty else 0
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_db,
        title={'text': "Average Noise Level (dB)"},
        gauge={'axis': {'range': [0, 120]},
               'bar': {'color': "lime" if avg_db < 70 else "red"}}
    ))
    gauge_fig.update_layout(template='plotly_dark')

    # Map figure with Dubai Internet City noise zones + scatter points for classified noise points
    map_fig = go.Figure()

    # Add noise zones colored by level
    level_color = {'High': 'red', 'Average': 'yellow', 'Quiet': 'green'}
    for zone in noise_zones:
        map_fig.add_trace(go.Scattermap(
            lat=[zone['lat']],
            lon=[zone['lon']],
            mode='markers',
            marker=dict(size=15, color=level_color[zone['level']], opacity=0.7),
            name=f"{zone['level']} Noise Zone"
        ))

    # Add current noise points (classified points at current time)
    if not dff.empty:
        # Map category to colors
        category_colors = {
            'Busy Street': 'red',
            'Construction': 'orange',
            'Traffic': 'yellow',
            'Crowd': 'blue'
        }
        map_fig.add_trace(go.Scattermap(
            lat=dff['Latitude'],
            lon=dff['Longitude'],
            mode='markers',
            marker=dict(
                size=10,
                color=dff['Noise Category'].map(category_colors),
                opacity=0.8
            ),
            text=dff['Noise Category'],
            name='Classified Noise Points'
        ))

    # Map layout config for Dubai Internet City
    map_fig.update_layout(
        map_style="open-street-map",
        map=dict(
            center=go.layout.map.Center(lat=25.076, lon=55.147),
            zoom=13.8
        ),
        margin={"r":0,"t":0,"l":0,"b":0},
        legend=dict(bgcolor='rgba(0,0,0,0.5)', font=dict(color='white'))
    )

    # Classified noise categories with confidence text
    confidence_texts = []
    if not dff.empty:
        # Display top 5 by confidence, with category and confidence in %
        top5 = dff.sort_values('Confidence', ascending=False).head(5)
        for i, row in top5.iterrows():
            confidence_texts.append(
                html.Div(f"{row['Noise Category']}: Confidence {row['Confidence']*100:.1f}%", style={'color': 'white'})
            )
    else:
        confidence_texts.append(html.Div("No data for selected filters and time.", style={'color': 'white'}))

    # Alert if noise is above threshold at current time (e.g. avg > 75 dB)
    alert_msg = ""
    if avg_db > 75:
        alert_msg = "Demo threshold exceeded · mean above 75 dB"

    if dff.empty:
        gauge_fig = go.Figure()
        gauge_fig.add_annotation(text="Select a sound source", showarrow=False)
    palette = ["#42dec1", "#ffae73", "#81a6ff", "#ed91ca"]
    for fig in (line_fig, category_bar, pie_fig, hist_fig, temp_hum_fig, box_fig, gauge_fig, map_fig):
        fig.update_layout(template="plotly_dark", paper_bgcolor="#102333", plot_bgcolor="#102333",
                          font=dict(family="Arial", color="#dbe8f4"), colorway=palette,
                          margin=dict(l=48, r=24, t=64, b=48), height=345,
                          legend=dict(orientation="h", y=-0.20))
    category_bar.update_traces(marker_color="#42dec1")
    line_fig.update_yaxes(title="dB")
    category_bar.update_yaxes(title="dB")
    map_fig.update_layout(margin=dict(l=0,r=0,t=0,b=0), showlegend=False)
    # Data table updated
    table_data = dff[['Time', 'Noise Category', 'dB', 'Temperature', 'Humidity']].to_dict('records')

    return (
        map_fig,
        line_fig,
        category_bar,
        pie_fig,
        hist_fig,
        temp_hum_fig,
        box_fig,
        gauge_fig,
        confidence_texts,
        alert_msg,
        table_data
    )

if __name__ == "__main__":
    app.run()
