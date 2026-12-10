"""Paths, constants and the project's fixed design decisions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "hotel_bookings.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

SEED = 42
TARGET = "is_canceled"

# Temporal split by arrival date: train on the past, tune on late 2016, lock away 2017.
TRAIN_END = "2016-09-30"
VAL_END = "2016-12-31"  # validation = Oct-Dec 2016; test = Jan-Aug 2017

# Columns that are only filled in after the booking is made -> they leak the answer.
LEAKY_COLS = [
    "reservation_status",        # is the outcome itself
    "reservation_status_date",   # date of cancellation / check-out
    "assigned_room_type",        # known at check-in
    "booking_changes",           # accumulates after booking
    "required_car_parking_spaces",  # logged at check-in
]

# 27 booking-time model features: 18 as recorded, 5 cleaned, 4 engineered.
CAT_FEATURES = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "agent",
]
NUM_FEATURES = [
    "lead_time", "arrival_month", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled", "days_in_waiting_list",
    "adr", "total_of_special_requests", "has_company",
    # engineered
    "total_nights", "kids", "arrival_weekday", "block_size",
]
FEATURES = CAT_FEATURES + NUM_FEATURES
TOP_N_CATEGORIES = 50  # rivals only: agent & country top-N in training data, rest -> "other"

# Tuned CatBoost settings (see notebook 02)
BEST_PARAMS = dict(depth=4, learning_rate=0.02)

# Plot palette (matches the presentation)
BLUE = "#2878d6"
ORANGE = "#eb6834"
GREEN = "#1aaa78"
GREY = "#86867f"
LIGHT = "#c2c2b6"
INK = "#4a4a4a"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
