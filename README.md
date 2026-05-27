# Advertising Optimisation — Reinforcement Learning

Solves the **Multi-Armed Bandit problem** for online ad selection using two classic reinforcement learning strategies — **Upper Confidence Bound (UCB)** and **Thompson Sampling** — to maximise click-through rates (CTR) with minimal wasted impressions.

## Problem Statement

A business is running 10 different ad variants and wants to figure out which one generates the most clicks. The challenge is the **exploration vs. exploitation trade-off**: showing only the best-known ad misses the chance to discover a better one, but exploring too much wastes impressions on poor performers.

Reinforcement Learning solves this by learning on the fly — dynamically allocating more impressions to better-performing ads as evidence accumulates.

## Dataset

**File:** `Ads_CTR_Optimisation.csv`

- **10,000 rows** — each row represents one round (user impression)
- **10 columns** — each column represents one ad variant
- **Values:** `1` if the user clicked the ad, `0` if they did not
- The dataset simulates the ground-truth reward for each ad at each round

---

## Algorithms

### Model 1 — Upper Confidence Bound (`Upper_Confidence_Bound.py`)

UCB is a **deterministic, optimism-based** strategy. At each round it selects the ad with the highest upper confidence bound — a score that combines the ad's known average reward with an exploration bonus that shrinks as more data is gathered.

**UCB Formula:**

```
Upper Bound(i) = avg_reward(i) + sqrt( (3/2) * log(n) / selections(i) )
```

- `avg_reward(i)` — average CTR of ad `i` so far
- `n` — current round number
- `selections(i)` — number of times ad `i` has been shown

Ads that haven't been tried yet are assigned an infinite upper bound, ensuring every ad is explored at least once before exploitation begins.

**Parameters:**
- `N = 1000` rounds simulated
- `d = 10` ad variants

---

### Model 2 — Thompson Sampling (`Thompson_s_Sampling.py`)

Thompson Sampling is a **probabilistic, Bayesian** strategy. It maintains a **Beta distribution** for each ad representing the current belief about its true CTR, then at each round samples from those distributions and picks the ad with the highest sample.

- A click updates the ad's Beta distribution with a success: `Beta(α+1, β)`
- A non-click updates it with a failure: `Beta(α, β+1)`

Over time, distributions for high-performing ads concentrate around their true CTR and are sampled more often, naturally balancing exploration and exploitation.

**Parameters:**
- `N = 200` rounds simulated
- `d = 10` ad variants

---

## Comparison

| | UCB | Thompson Sampling |
|---|---|---|
| Approach | Deterministic (confidence intervals) | Probabilistic (Bayesian sampling) |
| Exploration strategy | Optimism under uncertainty | Posterior sampling |
| Rounds simulated | 1000 | 200 |
| Requires randomness | No | Yes (`random.betavariate`) |
| Convergence | Slower — needs sufficient history | Faster — adapts from round 1 |
| Best suited for | Stable reward distributions | Dynamic or noisy environments |

Thompson Sampling is generally considered superior in practice as it converges to the optimal ad faster and handles uncertainty more naturally.

## Output

Both scripts produce a **histogram** showing how many times each of the 10 ads was selected over the simulated rounds. A heavily skewed histogram (one ad chosen far more than others) indicates the algorithm has successfully identified the best-performing ad.

## Requirements

```
numpy
pandas
matplotlib
```

Install with:
```bash
pip install numpy pandas matplotlib
```

## Usage

```bash
# Run Upper Confidence Bound
python Upper_Confidence_Bound.py

# Run Thompson Sampling
python Thompson_s_Sampling.py
```

Ensure `Ads_CTR_Optimisation.csv` is in the same directory as the scripts.
