# AI Grid Operator

**CMSC 471 (Artificial Intelligence) final project.** A simulated Maryland-style power grid, run hour by hour over 2023–2026 on real demand and weather data, by four operators: **no AI**, **hill-climbing search**, **deep Q-learning**, and a **hybrid** of the two. Each operator's only lever is opening and closing line breakers. They use it to keep homes powered and lines within their limits, at the lowest cost.

![The AI Grid Operator web page: the grid map, live stats and charts](docs/screenshot.png)

*The results page. The map shows every line's load. Dashed lines were switched off by the AI or are down after a fault. Rings mark the breakers the AI changed this hour.*

---

## Results

Averages per day over **1,361 test days** (2023-01-01 to 2026-11-15). Every operator faced the same weather, demand and line faults.

| Operator | Homes without power (MWh/day) | Protection trips / day | Overload (MWh/day) | Cost per MWh delivered |
|---|---|---|---|---|
| No AI | 1,228.8 | 2.15 | 4.9 | $34.89 |
| Search (hill climbing) | **28.7** | **0.05** | **0.1** | $30.84 |
| Deep Q-learning | 103.2 | 0.23 | 0.3 | $31.16 |
| Hybrid (DQN + hill climbing) | 36.0 | 0.06 | **0.1** | **$30.61** |

- **Search** cuts unserved demand by **98%**, the hybrid by 97%, and deep Q-learning by 92%. Deep Q-learning learned only from practice on earlier years.
- **The hybrid** delivers power at the lowest cost per MWh.
- **The Bayesian demand forecast** averages **2.6% error**, against 3.5% for PJM's own day-ahead forecast and 7.4% for "same as two days ago". Its 90% range held the real demand 94% of the time.

![Results table from the web page](docs/results.png)

---

## How the AI works

Each hour the operator sees the grid's **state** (275 numbers: each switchable line's loading, whether it is open or faulted, the hour, demand and unserved demand). It picks up to 3 **actions** (flip one of 90 line breakers, or stop). Its **reward** is how much the move lowers the hour's cost:

| Cost | Rate | Why it is there |
|---|---|---|
| Line use | set price per MWh | some lines are more expensive to use |
| Losses | $40 per MWh lost | grow with the **square** of a line's flow, so spreading power out is cheaper |
| Wheeling | $8/MWh | power that detours through a neighbouring market's wires |
| Switching | $20 per breaker operation | no flipping breakers for nothing |
| Overload | $3,000/MWh above a line's limit | keeps lines safe |
| Unserved demand | $5,000/MWh (value of lost load) | keeping homes powered comes first |

After the operator moves, the grid's own rules apply. Lines above 110% of their limit trip for 4 hours, and areas cut off from the main grid go dark. Random faults (about one every two days, lasting 4–24 hours) keep the problem changing.

| Operator | Method |
|---|---|
| **No AI** | Every breaker stays closed (the baseline) |
| **Search** | Steepest-ascent hill climbing. Line sensitivities estimate every possible flip in one matrix step. The best 4 are checked in a full simulation, including protection trips, and the best is made. This repeats up to 3 times an hour. |
| **Deep Q-learning** | A PyTorch network (275 → 128 → 128 → 91) estimates each action's value. It first learns from the search operator's moves (Deep Q-learning from Demonstrations), then practises on 3,000 days from 2019–2022 with ε-greedy exploration, experience replay, a Double DQN target and Huber loss. The best checkpoint on 40 held-out days is kept. |
| **Hybrid** | The network shortlists its top 5 moves (15 when trouble is expected), and the search tests each one in the grid model before making the best |

Two more pieces support the operators:

- **Bayesian demand forecast.** 24 Bayesian linear regression models, one per hour of the day, issued at 07:00 the day before. Each gives a forecast with a 90% range and keeps learning as new days arrive.
- **Battery planning.** Dynamic programming plans each battery's day from forecast prices, allowing for 90% round-trip efficiency and wear.

![Demand forecast vs actual, and the battery plan](docs/forecast_battery.png)

---

## Run it

Run all commands from the project folder. Tested with Python 3.13.

**1. See the results.** This needs no packages:

```bash
python3 -m http.server 8000 --directory frontend
```

Open http://localhost:8000.
- Switch operators at the top left.
- Pick a day with **◀ / ▶**, and press **▶ Play** to run it hour by hour.
- **AI activity** lists every breaker the AI changed and why.
- Every **ⓘ** explains its part of the page.

**2. Run the simulation** (one month, about 3 seconds, leaves the page unchanged):

```bash
python3 -m pip install -r requirements.txt
python3 run_simulation.py --to 2023-01-31 --no-write
```

**3. Full run over 2023–2026** (rewrites the page's data):

```bash
python3 run_simulation.py            # uses the saved network
python3 run_simulation.py --retrain  # trains the network again (much longer)
```

<details>
<summary><b>Rebuild everything from scratch</b> (download data, train the forecast and the network)</summary>

1. Get a free EIA API key at https://www.eia.gov/opendata/register.php, then copy the template and put your key in `.env`:
   ```bash
   cp .env.example .env
   ```
2. Download EIA data (rerun if it times out; it resumes):
   ```bash
   python3 eia_fetch.py --full-years 2019 2026
   python3 eia_fetch.py
   ```
3. Download weather and sunlight from Open-Meteo (no key needed):
   ```bash
   python3 weather_fetch.py --first 2019 --last 2026
   python3 weather_fetch.py --solar --first 2019 --last 2026
   ```
4. Train the demand forecast and build the 2023–2026 test hours (about a minute):
   ```bash
   python3 build_test_hours.py --no-cache
   ```
5. Rebuild the 2019–2022 practice days:
   ```bash
   rm models/train_hours.json
   python3 build_practice_days.py
   ```
6. Train the network and run the simulation:
   ```bash
   python3 run_simulation.py --retrain
   ```

</details>

---

## How the files connect

```mermaid
flowchart TD
    EF[eia_fetch.py] --> EC[data_prep/eia_client.py]
    WF[weather_fetch.py] --> EC
    EF -.-> CSV[(data/*.csv)]
    WF -.-> CSV
    CSV -.-> BT[build_test_hours.py]
    CSV -.-> BP[build_practice_days.py]
    BT --> DP[data_prep/ helpers]
    BP --> DP
    BT -.-> TH[(data/test_hours.json)]
    BP -.-> TR[(models/train_hours.json)]
    TH -.-> RS[run_simulation.py]
    TR -.-> RS
    RS --> GN[grid_network.py]
    RS --> GP[grid_physics.py]
    RS --> DQ[deep_q_learning.py]
    DQ --> GP
    RS <-.-> PT[(models/dqn_trips.pt)]
    RS -.-> FE[(frontend/data.js + data/)]
    FE -.-> WEB[frontend/index.html]
```

Solid arrows mean "imports". Dotted arrows show data files being written or read.

| File | What it does |
|---|---|
| `grid_physics.py` | Power flow (DC), costs and penalties, protection trips, random faults, and the **hill-climbing operator** |
| `deep_q_learning.py` | The **deep Q-network**, its training (DQfD, Double DQN, replay), and the **hybrid** |
| `run_simulation.py` | Runs all four operators over every hour of 2023–2026 in parallel and writes the page's data |
| `grid_network.py` | The invented 50-substation grid, hourly dispatch, and **battery planning** by dynamic programming |
| `data_prep/demand_forecast.py` | The **Bayesian demand forecast** |
| `data_prep/hourly_inputs.py`, `market_prices.py`, `solar_output.py`, `eia_data.py` | Turn the raw data into each hour's demand, prices and solar output |
| `data_prep/model_cache.py` | Retrains the forecast only when its data, code or settings change |
| `build_test_hours.py`, `build_practice_days.py` | Build the 2023–2026 test hours and the 2019–2022 practice days |
| `eia_fetch.py`, `weather_fetch.py`, `data_prep/eia_client.py` | Download the data, with a cache so a rerun resumes |
| `frontend/index.html` | The interactive results page (plain HTML, CSS and JavaScript) |

---

## Data and libraries

- **Demand:** hourly PJM demand and PJM's day-ahead forecast from the U.S. Energy Information Administration (EIA Form 930 API), scaled so the towns peak at 650 MW.
- **Weather and sunlight:** Open-Meteo hourly temperatures for PJM's big cities and Baltimore sunlight, with the forecasts made 1 and 2 days earlier.
- **Prices:** modelled, not real market prices. A supply curve is built on PJM's actual fuel mix each hour.
- **The grid itself is invented** (fixed seed 471), so every run is reproducible.
- **Libraries:** Python standard library, **NumPy** and **PyTorch**. No reinforcement-learning or power-system library is used: the search, Q-learning, forecast, battery planner and physics are all written out in the project's code.

## Limitations and next steps

- DC power flow ignores voltage and reactive power. Prices are modelled, and faults hit lines at random rather than clustering in storms.
- Deep Q-learning still trails search on reliability, and it flips breakers more often.
- **Next steps:**
  - A graph neural network that matches the grid's shape
  - Looking several hours ahead (beam search or Monte Carlo tree search)
  - N−1 security checks
  - AC power flow on a standard test grid such as IEEE 118-bus
