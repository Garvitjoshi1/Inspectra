import datetime
import ephem
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


def fetch_market_data(ticker, start_date, end_date):
    """Fetches historical financial market data."""
    print(f"Fetching data for {ticker}...")
    df = yf.download(ticker, start=start_date, end=end_date)

    # Handle multi-index column outputs from newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df[["Close"]].copy()


def calculate_astronomical_cycles(date_series):
    """Calculates lunar phases and planet tracking for a given list of dates."""
    lunar_phases = []
    mercury_longitudes = []
    mars_longitudes = []

    # Initialize ephem objects
    gate = ephem.Observer()
    mercury = ephem.Mercury()
    mars = ephem.Mars()

    print("Computing astronomical data series...")
    for date in date_series:
        # Convert timestamp to ephem date format
        ephem_date = ephem.Date(date.strftime("%Y/%m/%d %H:%M:%S"))
        gate.date = ephem_date

        # 1. Calculate Lunar Phase (percentage illumination)
        moon = ephem.Moon(gate)
        lunar_phases.append(moon.phase)

        # 2. Calculate Geocentric Longitudes (Vedic/Sidereal mapping tracking)
        mercury.compute(gate)
        # Convert radians to degrees (0-360)
        mercury_longitudes.append(np.degrees(mercury.hlon))

        mars.compute(gate)
        mars_longitudes.append(np.degrees(mars.hlon))

    return lunar_phases, mercury_longitudes, mars_longitudes


def analyze_market_astronomy(ticker, start, end):
    # 1. Get Data
    market_df = fetch_market_data(ticker, start, end)
    market_df = market_df.reset_index()

    # 2. Compute Astronomical Time-Series
    moons, mercurys, mars_list = calculate_astronomical_cycles(market_df["Date"])

    market_df["Moon_Phase"] = moons
    market_df["Mercury_Longitude"] = mercurys
    market_df["Mars_Longitude"] = mars_list

    # 3. Feature Engineering: Find Specific Key Alignments
    # Example: Mark Full Moons (Illumination > 99%) and New Moons (Illumination < 1%)
    market_df["Full_Moon"] = market_df["Moon_Phase"] >= 99.0
    market_df["New_Moon"] = market_df["Moon_Phase"] <= 1.0

    # Example: Detect Mercury Change in Direction (Proxy for Tracking Retrograde)
    market_df["Mercury_Diff"] = market_df["Mercury_Longitude"].diff()

    # 4. Visualization & Plotting
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    # Plot Financial Asset Target Price
    ax1.plot(
        market_df["Date"],
        market_df["Close"],
        label=f"{ticker} Price",
        color="black",
        linewidth=1.5,
    )

    # Overlay Full Moon and New Moon Event Signals on the Price Chart
    full_moons = market_df[market_df["Full_Moon"]]
    new_moons = market_df[market_df["New_Moon"]]

    ax1.scatter(
        full_moons["Date"],
        full_moons["Close"],
        color="gold",
        label="Full Moon Peak Alignment",
        s=40,
        zorder=5,
    )
    ax1.scatter(
        new_moons["Date"],
        new_moons["Close"],
        color="darkblue",
        label="New Moon Trough Alignment",
        s=40,
        zorder=5,
    )

    ax1.set_title(
        f"Financial Market Correlation with Astronomical Cycles ({ticker})",
        fontsize=14,
        fontweight="bold",
    )
    ax1.set_ylabel("Asset Closing Price ($)", fontsize=12)
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Plot Geocentric Planetary Wave Cycles underneath
    ax2.plot(
        market_df["Date"],
        market_df["Mercury_Longitude"],
        label="Mercury Orbital Degree (0-360°)",
        color="crimson",
        alpha=0.7,
    )
    ax2.plot(
        market_df["Date"],
        market_df["Mars_Longitude"],
        label="Mars Orbital Degree (0-360°)",
        color="purple",
        alpha=0.7,
    )
    ax2.set_ylabel("Degrees in Sky", fontsize=12)
    ax2.set_xlabel("Time Horizon Line", fontsize=12)
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()

    return market_df


# --- CONFIGURATION & EXECUTION RUN ---
# Define parameters (Uses Bitcoin to track unfiltered, continuous 24/7 global sentiment)
TICKER_ASSET = "BTC-USD"
START = "2024-01-01"
END = "2026-01-01"

# Run calculation engine
data_matrix = analyze_market_astronomy(TICKER_ASSET, START, END)
