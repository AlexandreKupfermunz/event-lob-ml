"""Which quarterly contract to use: the roll rule of the project (journal, 2026-12-22).

The contracts expire on the third Friday of March (H), June (M), September (U) and December (Z).
We change to the next contract from the Monday before this Friday.
Example: the June 2025 contract expires on Friday 06-20. Until Sunday 06-15 we use M5, from Monday 06-16 U5.
"""

import datetime

MARKETS = ["NQ", "ES"]                # order of the merged stream and of the folder names
CONTRACTS_FIELD = "{contracts}"
EXPIRY_MONTHS = {3: "H", 6: "M", 9: "U", 12: "Z"}
FRIDAY = 4


def find_expiry(year, month):
    """Third Friday of a month."""
    first_day = datetime.date(year, month, 1)
    days_to_friday = (FRIDAY - first_day.weekday()) % 7
    return first_day + datetime.timedelta(days=days_to_friday + 14)


def find_roll_monday(year, month):
    """First day with the next contract."""
    return find_expiry(year, month) - datetime.timedelta(days=4)


def find_contract(market, day):
    """Contract of one day. market: "NQ" or "ES". Example: ("NQ", 2025-02-03) gives "NQH5"."""
    for year in [day.year, day.year + 1]:
        for month, letter in EXPIRY_MONTHS.items():
            if day < find_roll_monday(year, month):
                return market + letter + str(year % 10)
    raise ValueError("No contract found for " + day.isoformat())


def find_week_contract(market, sunday):
    """Contract of a whole week, from its Monday. A roll in the middle of the week is refused."""
    monday = sunday + datetime.timedelta(days=1)
    friday = sunday + datetime.timedelta(days=5)
    contract = find_contract(market, monday)
    if find_contract(market, friday) != contract:
        raise ValueError("The contract changes during the week of " + sunday.isoformat())
    return contract


def fill_contracts(folder, session_name):
    """Replaces {contracts}, {NQ} and {ES} in a folder. Examples for 2025-03-24:
    ".../{contracts}/v2" gives ".../NQM5_ESM5/v2", and ".../{NQ}/features" gives ".../NQM5/features".

    So one config can read sessions of several contracts. A folder without these fields does not change.
    """
    if "{" not in str(folder):
        return str(folder)
    day = datetime.date.fromisoformat(session_name)
    contracts = [find_contract(market, day) for market in MARKETS]
    filled = str(folder).replace(CONTRACTS_FIELD, "_".join(contracts))
    for market, contract in zip(MARKETS, contracts):
        filled = filled.replace("{" + market + "}", contract)
    return filled
