# NBA Hall of Fame Induction Predictor

A logistic regression model, built from scratch in Python without any ML libraries, that predicts the probability of an NBA player being inducted into the Naismith Basketball Hall of Fame.

I built this as my two-year senior research project (Sep 2024 – May 2026) at the Ocean Lakes High School Math & Science Academy. I wrote every part of the model by hand: the sigmoid function, the loss function, gradient descent, and the evaluation metrics. I didn't use scikit-learn, TensorFlow, or PyTorch, because I wanted to understand how machine learning works under the hood.

## Results

The test set is only 20 players, so a single train/test split can swing a lot depending on which players end up in it. To get a reliable number, I trained and tested the model on 200 different random splits and averaged the results:

| Metric    | Training | Test  | Test range across splits |
|-----------|----------|-------|--------------------------|
| Accuracy  | 0.91     | 0.89  | 0.70 – 1.00              |
| Precision | 0.94     | 0.91  | 0.67 – 1.00              |
| Recall    | 0.87     | 0.87  | 0.60 – 1.00              |

The test scores are close to the training scores, which means the model generalizes to players it hasn't seen instead of memorizing the training data.

Training loss drops from 0.69 to about 0.3 over 100 epochs:

![Loss vs. epochs](loss_curve.png)

### Predictions for active players

I also ran the model on 27 active and recently retired players who aren't eligible for the Hall of Fame yet, using stats from before the 2025-26 season. Average predicted probability across the 200 runs:

| Player | HOF Probability |
|---|---|
| LeBron James | 100.0% |
| Chris Paul | 99.7% |
| Kevin Durant | 99.6% |
| Stephen Curry | 98.7% |
| James Harden | 94.6% |
| Giannis Antetokounmpo | 93.3% |
| Kawhi Leonard | 85.0% |
| Nikola Jokić | 69.4% |
| Jayson Tatum | 58.2% |
| Joel Embiid | 49.6% |
| Shai Gilgeous-Alexander | 20.6% |
| Luka Dončić | 19.4% |

Run `evaluate_splits.py` to see all 27. Players early in their careers, like Luka and SGA, score low because the model only sees the accolades they've earned so far, not where their careers are heading.

## How It Works

### Data

[`SeniorProject_Data.csv`](SeniorProject_Data.csv) holds:

- **100 retired players** with labels: 50 Hall of Famers (1) and 50 non-Hall of Famers (0)
- **27 active players** whose Hall of Fame status isn't decided yet

Sources: [Basketball Reference](https://www.basketball-reference.com/) for accolades, ESPN for career averages, olympics.com for Olympic medals, and the official FIBA website for FIBA World Cup medals.

### Features

Each player is described by 7 career stats:

1. NBA championships
2. MVP awards
3. All-NBA team selections
4. All-Defensive team selections
5. All-Star selections
6. International medal score: Olympic and FIBA World Cup medals, scored as gold = 1.5, silver = 1.0, bronze = 0.5 and added together
7. Career production: career points + rebounds + assists per game

### Model

Logistic regression, written from scratch:

- **Prediction:** a weighted sum of the 7 features plus a bias, passed through a sigmoid function to get a probability between 0 and 1
- **Loss:** binary cross-entropy
- **Training:** batch gradient descent with a learning rate of 0.01 for 100 epochs, shuffling the training data every epoch
- **Classification:** a probability of 0.5 or higher counts as a predicted Hall of Famer

All-Star and All-NBA selections end up with the largest weights. Career production ends up with a slightly negative weight. This is likely because production overlaps heavily with All-Star and All-NBA selections, so once the model accounts for those accolades, raw stats add little on their own.

### Evaluation

Each run randomly picks 10 Hall of Famers and 10 non-Hall of Famers as the test set and trains on the other 80. Accuracy, precision, and recall are calculated from scratch using true and false positive and negative counts.

## Files

| File | What it does |
|---|---|
| `hof_model.py` | Loads the data, trains the model, scores it on one random split, prints active-player predictions, and plots the loss curve |
| `evaluate_splits.py` | Repeats training and testing over 200 random splits and averages the results |
| `SeniorProject_Data.csv` | The dataset |
| `loss_curve.png` | Training loss over 100 epochs |

## Running It

```bash
git clone https://github.com/karthikmure25/[REPO-NAME].git
cd Modeling-NBA-HOF-Induction-Using-Machine-Learning
pip install pandas matplotlib
python hof_model.py          # one train/test split
python evaluate_splits.py    # averaged over 200 splits
```

pandas is only used to read the CSV, and matplotlib is only used to plot the loss curve. The model itself uses plain Python and the `math` module.

## What I Learned

- How logistic regression learns, from the math behind each gradient descent update to turning outputs into probabilities
- Why you test on data the model hasn't seen, and why one small test set isn't enough to trust a single score
- How to explain ML concepts to a non-technical audience. I presented this project in a 15-minute talk with a research poster.

## Links

- [Project portfolio](https://sites.google.com/view/mureseniorprojectportfolio)

## Author

Karthikeya Mure, Computer Science at the University of Maryland
[GitHub](https://github.com/karthikmure25) · [LinkedIn](https://linkedin.com/in/karthikeya-mure-9905bb387)
